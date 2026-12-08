"""Neural Pairwise Outfit Compatibility Scorer treinado no dataset real Polyvore Outfits (V3).

Diferença fundamental entre Similaridade Visual e Compatibilidade de Look:
- Similaridade cosseno Fashion-CLIP aproxima itens visualmente parecidos;
- Este módulo treina um **Scorer Neural Siamês Simétrico** (PyTorch) sobre looks reais
  curados por humanos no dataset público **Polyvore Outfits** (`xthan/polyvore-dataset`,
  splits oficiais disjuntos `train_no_dup`, `valid_no_dup`, `test_no_dup`) com
  *Type-Aware Hard Negatives* (mesma categoria-alvo, outro look), operando no espaço
  latente compartilhado de 512 dimensões do Fashion-CLIP.

Os pesos treinados são exportados em `float16` (`data/processed/polyvore_compat_scorer.npz`,
~75 KB) para inferência pura em NumPy (< 0,5 ms por consulta) tanto no local quanto no Cloud.

Uso:
    python -m src.compatibility_model
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tarfile
import time
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from sklearn.metrics import average_precision_score, roc_auc_score
import truststore
from urllib3.util.retry import Retry

from src.config import (
    POLYVORE_META_JSON,
    POLYVORE_RAW_DIR,
    POLYVORE_SCORER_NPZ,
    POLYVORE_TAR_URL,
    RANDOM_STATE,
)
from src.embeddings import FashionCLIPEmbedder

truststore.inject_into_ssl()

# Mapeamento de palavras-chave dos títulos Polyvore para os 4 slots do Manequim
_PV_CALCADO = ("shoe", "sneaker", "boot", "sandal", "heel", "pump", "loafer", "flat", "slipper", "mule", "oxford", "trainer", "wedge")
_PV_INFERIOR = ("jean", "pant", "trouser", "short", "skirt", "legging", "chino", "culotte", "jogger", "denim bottom")
_PV_SUPERIOR = ("shirt", "top", "blouse", "sweater", "jacket", "coat", "blazer", "hoodie", "cardigan", "tee", "t-shirt", "polo", "knit", "vest", "tunic", "pullover")
_PV_ACESSORIO = ("bag", "tote", "clutch", "handbag", "backpack", "purse", "wallet", "sunglass", "eyewear", "watch", "belt", "hat", "cap", "beanie", "scarf", "necklace", "earring", "bracelet", "ring")


def _infer_polyvore_slot(name: str) -> str | None:
    low = str(name or "").lower()
    if not low or "dress" in low or "jumpsuit" in low or "romper" in low:
        return None
    if any(k in low for k in _PV_CALCADO):
        return "calcado"
    if any(k in low for k in _PV_ACESSORIO):
        return "acessorio"
    if any(k in low for k in _PV_INFERIOR):
        return "inferior"
    if any(k in low for k in _PV_SUPERIOR):
        return "superior"
    return None


def _download_and_extract_polyvore(raw_dir: Path = POLYVORE_RAW_DIR) -> dict[str, Path]:
    """Baixa e extrai os JSONs oficiais disjuntos do Polyvore Outfits (8.4 MB)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    tar_path = raw_dir / "polyvore.tar.gz"
    if not tar_path.exists() or tar_path.stat().st_size < 1_000_000:
        session = requests.Session()
        retry = Retry(total=4, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers.update({"User-Agent": "busca-visual-moda-v3/1.0"})
        with session.get(POLYVORE_TAR_URL, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with tar_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 18):
                    if chunk:
                        f.write(chunk)

    needed = ("train_no_dup.json", "valid_no_dup.json", "test_no_dup.json")
    found: dict[str, Path] = {}
    for fname in needed:
        matches = list(raw_dir.rglob(fname))
        if matches:
            found[fname] = matches[0]

    if len(found) < len(needed):
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                base = Path(member.name).name
                if base in needed and member.isfile():
                    dst = raw_dir / base
                    with tf.extractfile(member) as src_f:  # type: ignore[union-attr]
                        if src_f is not None:
                            dst.write_bytes(src_f.read())
                            found[base] = dst
    return found


def _parse_polyvore_split(json_path: Path, max_outfits: int, rng: np.random.Generator) -> list[list[tuple[str, str]]]:
    """Extrai outfits válidos contendo >= 2 slots distintos entre (superior, inferior, calcado, acessorio)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    outfits: list[list[tuple[str, str]]] = []
    for entry in data:
        items = entry.get("items", [])
        slot_items: dict[str, str] = {}
        for it in items:
            nm = str(it.get("name") or "").strip()
            slot = _infer_polyvore_slot(nm)
            if slot is not None and slot not in slot_items and len(nm) >= 4:
                slot_items[slot] = nm
        if len(slot_items) >= 2:
            outfits.append(list(slot_items.items()))
    if len(outfits) > max_outfits:
        chosen = rng.choice(len(outfits), size=max_outfits, replace=False)
        outfits = [outfits[int(i)] for i in chosen]
    return outfits


def _build_type_aware_pairs(
    outfits: list[list[tuple[str, str]]],
    text_to_idx: dict[str, int],
    rng: np.random.Generator,
    neg_ratio: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constrói pares compatíveis (y=1) e Type-Aware Hard Negatives (y=0, mesma categoria-alvo)."""
    by_slot: dict[str, list[int]] = {"superior": [], "inferior": [], "calcado": [], "acessorio": []}
    for outfit in outfits:
        for slot, nm in outfit:
            by_slot[slot].append(text_to_idx[nm])
    slot_pools = {s: np.asarray(list(set(v)), dtype=np.int64) for s, v in by_slot.items() if v}

    idx_a: list[int] = []
    idx_b: list[int] = []
    labels: list[float] = []

    for outfit in outfits:
        n_it = len(outfit)
        for i in range(n_it):
            for j in range(i + 1, n_it):
                s_a, nm_a = outfit[i]
                s_b, nm_b = outfit[j]
                if s_a == s_b:
                    continue
                ia, ib = text_to_idx[nm_a], text_to_idx[nm_b]
                idx_a.append(ia)
                idx_b.append(ib)
                labels.append(1.0)

                pool_b = slot_pools.get(s_b)
                if pool_b is not None and len(pool_b) > 2:
                    for _ in range(neg_ratio):
                        neg_b = int(pool_b[int(rng.integers(0, len(pool_b)))])
                        if neg_b == ib:
                            neg_b = int(pool_b[(int(rng.integers(1, len(pool_b)))) % len(pool_b)])
                        idx_a.append(ia)
                        idx_b.append(neg_b)
                        labels.append(0.0)

    return (
        np.asarray(idx_a, dtype=np.int64),
        np.asarray(idx_b, dtype=np.int64),
        np.asarray(labels, dtype=np.float32),
    )


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def _layer_norm_np(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


class PolyvoreCompatibilityScorer:
    """Inferência pura em NumPy (< 0,5 ms) do Scorer Neural Siamês treinado no Polyvore."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.proj_w = weights["proj_w"].astype(np.float32)       # (512, 64)
        self.proj_b = weights["proj_b"].astype(np.float32)       # (64,)
        self.ln_g = weights["ln_g"].astype(np.float32)           # (64,)
        self.ln_b = weights["ln_b"].astype(np.float32)           # (64,)
        self.fc1_w = weights["fc1_w"].astype(np.float32)         # (192, 32)
        self.fc1_b = weights["fc1_b"].astype(np.float32)         # (32,)
        self.fc2_w = weights["fc2_w"].astype(np.float32)         # (32, 1)
        self.fc2_b = weights["fc2_b"].astype(np.float32)         # (1,)

    @classmethod
    def load(cls, path: Path = POLYVORE_SCORER_NPZ) -> "PolyvoreCompatibilityScorer | None":
        if not path.exists():
            return None
        npz = np.load(path, allow_pickle=False)
        return cls({k: npz[k] for k in npz.files})

    def project(self, emb: np.ndarray) -> np.ndarray:
        x = np.asarray(emb, dtype=np.float32)
        h = x @ self.proj_w + self.proj_b
        h = _layer_norm_np(h, self.ln_g, self.ln_b)
        return _gelu_np(h)

    def score_pairs(self, emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
        """Retorna probabilidade de compatibilidade [0, 1] simétrica para pares (N, 512) x (N, 512)."""
        za = self.project(emb_a)
        zb = self.project(emb_b)
        feat = np.concatenate([0.5 * (za + zb), np.abs(za - zb), za * zb], axis=-1)
        h1 = _gelu_np(feat @ self.fc1_w + self.fc1_b)
        logits = (h1 @ self.fc2_w + self.fc2_b).reshape(-1)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

    def score_candidates_against_anchors(
        self,
        anchor_vecs: np.ndarray,
        cand_vecs: np.ndarray,
    ) -> np.ndarray:
        """Calcula compatibilidade média [0, 1] de cada candidato (M, 512) contra K peças travadas (K, 512)."""
        a_mat = np.atleast_2d(np.asarray(anchor_vecs, dtype=np.float32))
        c_mat = np.atleast_2d(np.asarray(cand_vecs, dtype=np.float32))
        za_all = self.project(a_mat)    # (K, 64)
        zc_all = self.project(c_mat)    # (M, 64)

        scores_accum = np.zeros(len(c_mat), dtype=np.float64)
        for k in range(len(za_all)):
            za = np.broadcast_to(za_all[k : k + 1], zc_all.shape)
            feat = np.concatenate([0.5 * (za + zc_all), np.abs(za - zc_all), za * zc_all], axis=-1)
            h1 = _gelu_np(feat @ self.fc1_w + self.fc1_b)
            logits = (h1 @ self.fc2_w + self.fc2_b).reshape(-1)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            scores_accum += probs
        return (scores_accum / max(1, len(za_all))).astype(np.float64)


def train_polyvore_compatibility_scorer(
    max_train_outfits: int = 3500,
    max_valid_outfits: int = 600,
    max_test_outfits: int = 1000,
    epochs: int = 22,
    out_npz: Path = POLYVORE_SCORER_NPZ,
    out_meta: Path = POLYVORE_META_JSON,
) -> dict[str, Any]:
    """Baixa Polyvore Outfits, codifica itens no Fashion-CLIP, treina MLP Siamês e avalia no teste."""
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    torch.manual_seed(RANDOM_STATE)
    rng = np.random.default_rng(RANDOM_STATE)

    files = _download_and_extract_polyvore()
    train_outfits = _parse_polyvore_split(files["train_no_dup.json"], max_train_outfits, rng)
    valid_outfits = _parse_polyvore_split(files["valid_no_dup.json"], max_valid_outfits, rng)
    test_outfits = _parse_polyvore_split(files["test_no_dup.json"], max_test_outfits, rng)

    # Coleta títulos únicos e codifica no espaço Fashion-CLIP (512-d) em lote
    all_texts: list[str] = sorted(
        {nm for split in (train_outfits, valid_outfits, test_outfits) for o in split for _, nm in o}
    )
    text_to_idx = {t: i for i, t in enumerate(all_texts)}

    clip_emb = FashionCLIPEmbedder()
    embs_parts: list[np.ndarray] = []
    batch_sz = 256
    for i in range(0, len(all_texts), batch_sz):
        batch_t = [f"fashion item: {t}" for t in all_texts[i : i + batch_sz]]
        embs_parts.append(clip_emb.encode_texts(batch_t))
    text_embs = np.vstack(embs_parts).astype(np.float32)

    tr_a, tr_b, tr_y = _build_type_aware_pairs(train_outfits, text_to_idx, rng, neg_ratio=2)
    va_a, va_b, va_y = _build_type_aware_pairs(valid_outfits, text_to_idx, rng, neg_ratio=1)
    te_a, te_b, te_y = _build_type_aware_pairs(test_outfits, text_to_idx, rng, neg_ratio=1)

    class _SiameseNet(nn.Module):
        def __init__(self, in_dim: int = 512, proj_dim: int = 64, hidden: int = 32) -> None:
            super().__init__()
            self.proj = nn.Linear(in_dim, proj_dim)
            self.ln = nn.LayerNorm(proj_dim)
            self.act = nn.GELU()
            self.drop = nn.Dropout(0.25)
            self.fc1 = nn.Linear(proj_dim * 3, hidden)
            self.fc2 = nn.Linear(hidden, 1)

        def forward(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
            za = self.act(self.ln(self.proj(xa)))
            zb = self.act(self.ln(self.proj(xb)))
            feat = torch.cat([0.5 * (za + zb), torch.abs(za - zb), za * zb], dim=-1)
            h = self.drop(self.act(self.fc1(feat)))
            return self.fc2(h).squeeze(-1)

    model = _SiameseNet(in_dim=int(text_embs.shape[1]), proj_dim=64, hidden=32)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    emb_tensor = torch.from_numpy(text_embs)
    va_ta = emb_tensor[va_a]
    va_tb = emb_tensor[va_b]

    best_va_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    tr_order = np.arange(len(tr_y))
    bs = 512

    for _ep in range(epochs):
        model.train()
        rng.shuffle(tr_order)
        for i in range(0, len(tr_order), bs):
            sl = tr_order[i : i + bs]
            xa = emb_tensor[tr_a[sl]]
            xb = emb_tensor[tr_b[sl]]
            yy = torch.from_numpy(tr_y[sl])
            opt.zero_grad()
            logits = model(xa, xb)
            loss = loss_fn(logits, yy)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(va_ta, va_tb)).numpy()
        va_auc = float(roc_auc_score(va_y, va_probs))
        if va_auc > best_va_auc:
            best_va_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Exporta pesos leves em float16 (~75 KB) para inferência pura NumPy
    weights_f16 = {
        "proj_w": model.proj.weight.detach().cpu().numpy().T.astype(np.float16),
        "proj_b": model.proj.bias.detach().cpu().numpy().astype(np.float16),
        "ln_g": model.ln.weight.detach().cpu().numpy().astype(np.float16),
        "ln_b": model.ln.bias.detach().cpu().numpy().astype(np.float16),
        "fc1_w": model.fc1.weight.detach().cpu().numpy().T.astype(np.float16),
        "fc1_b": model.fc1.bias.detach().cpu().numpy().astype(np.float16),
        "fc2_w": model.fc2.weight.detach().cpu().numpy().T.astype(np.float16),
        "fc2_b": model.fc2.bias.detach().cpu().numpy().astype(np.float16),
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **weights_f16)

    # Avaliação rigorosa no split oficial de TESTE (usando exatamente o scorer NumPy salvo!)
    scorer = PolyvoreCompatibilityScorer.load(out_npz)
    assert scorer is not None

    te_emb_a = text_embs[te_a]
    te_emb_b = text_embs[te_b]
    cos_scores = np.sum(te_emb_a * te_emb_b, axis=1)
    nn_scores = scorer.score_pairs(te_emb_a, te_emb_b)

    cos_auc = float(roc_auc_score(te_y, cos_scores))
    nn_auc = float(roc_auc_score(te_y, nn_scores))
    cos_ap = float(average_precision_score(te_y, cos_scores))
    nn_ap = float(average_precision_score(te_y, nn_scores))

    # Fill-in-the-Blank (FITB) no teste: 1 peça real do outfit vs 3 hard negatives da mesma categoria
    test_by_slot: dict[str, list[int]] = {"superior": [], "inferior": [], "calcado": [], "acessorio": []}
    for outfit in test_outfits:
        for s, nm in outfit:
            test_by_slot[s].append(text_to_idx[nm])
    test_pools = {s: np.asarray(list(set(v)), dtype=np.int64) for s, v in test_by_slot.items() if len(set(v)) >= 5}

    fitb_cos_hits: list[float] = []
    fitb_nn_hits: list[float] = []
    for outfit in test_outfits:
        if len(outfit) < 2:
            continue
        target_pos = int(rng.integers(0, len(outfit)))
        t_slot, t_nm = outfit[target_pos]
        pool = test_pools.get(t_slot)
        if pool is None:
            continue
        t_idx = text_to_idx[t_nm]
        anchors = np.asarray([text_embs[text_to_idx[nm]] for k, (_, nm) in enumerate(outfit) if k != target_pos])
        negs = pool[pool != t_idx]
        if len(negs) < 3:
            continue
        neg_pick = rng.choice(negs, size=3, replace=False).tolist()
        cand_ids = [t_idx] + neg_pick
        cand_embs = text_embs[cand_ids]

        # Score Cosine médio contra âncoras vs Score Neural Siamês médio contra âncoras
        c_cos = (cand_embs @ anchors.T).mean(axis=1)
        c_nn = scorer.score_candidates_against_anchors(anchors, cand_embs)
        fitb_cos_hits.append(1.0 if int(np.argmax(c_cos)) == 0 else 0.0)
        fitb_nn_hits.append(1.0 if int(np.argmax(c_nn)) == 0 else 0.0)

    metrics = {
        "gerado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "Polyvore Outfits (xthan/polyvore-dataset, splits oficiais disjuntos)",
        "espaco_latente": clip_emb.model_name,
        "outfits_treino": int(len(train_outfits)),
        "outfits_validacao": int(len(valid_outfits)),
        "outfits_teste": int(len(test_outfits)),
        "itens_unicos_codificados": int(len(all_texts)),
        "pares_treino": int(len(tr_y)),
        "pares_teste": int(len(te_y)),
        "valid_auc_roc": round(best_va_auc, 4),
        "teste_pairwise": {
            "baseline_cosseno_clip": {
                "auc_roc": round(cos_auc, 4),
                "average_precision": round(cos_ap, 4),
            },
            "neural_polyvore_v3": {
                "auc_roc": round(nn_auc, 4),
                "average_precision": round(nn_ap, 4),
            },
            "ganho_auc_pp": round((nn_auc - cos_auc) * 100.0, 2),
        },
        "teste_fill_in_the_blank_4_opcoes": {
            "n_questoes_fitb": int(len(fitb_nn_hits)),
            "aleatorio_pct": 25.0,
            "baseline_cosseno_clip_pct": round(float(np.mean(fitb_cos_hits)) * 100.0, 2),
            "neural_polyvore_v3_pct": round(float(np.mean(fitb_nn_hits)) * 100.0, 2),
            "ganho_fitb_pp": round((float(np.mean(fitb_nn_hits)) - float(np.mean(fitb_cos_hits))) * 100.0, 2),
        },
        "tamanho_pesos_kb": round(out_npz.stat().st_size / 1024.0, 2),
        "duracao_segundos": round(time.perf_counter() - t0, 2),
    }
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    out_meta.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina Neural Polyvore Outfit Compatibility Scorer V3.")
    parser.add_argument("--epochs", type=int, default=22)
    args = parser.parse_args()
    m = train_polyvore_compatibility_scorer(epochs=args.epochs)
    print(
        f"Polyvore Scorer V3 treinado em {m['duracao_segundos']}s | "
        f"Pesos: {m['tamanho_pesos_kb']} KB"
    )
    print("Pairwise Teste:", m["teste_pairwise"])
    print("FITB 4-opções :", m["teste_fill_in_the_blank_4_opcoes"])


if __name__ == "__main__":
    main()
