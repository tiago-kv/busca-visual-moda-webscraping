"""Extração de embeddings multimodais Fashion-CLIP, baseline HSV e índice FAISS.

Suporta:
- ``FashionCLIPEmbedder``: ``patrickjohncyh/fashion-clip`` (ViT-B/32, 512-d) com fallback
  para ``openai/clip-vit-base-patch32`` e detecção automática CUDA/CPU;
- ``HSVColorDescriptor``: descritor clássico de cor/histograma espacial (96-d) para baseline justo;
- Persistência do índice completo em ``data/processed/index/`` (ignorado no Git) + exportação
  da amostra balanceada leve ``data/processed/demo_embeddings_f16.npz`` (< 1 MB) para boot rápido no cloud.

Uso:
    python -m src.embeddings
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import truststore

from src.config import (
    CATALOG_PARQUET,
    CATEGORIES,
    DEMO_CLOUD_MAX_ITEMS,
    DEMO_EMBEDDINGS_NPZ,
    FALLBACK_CLIP_MODEL,
    FULL_EMBEDDINGS_NPY,
    FULL_FAISS_INDEX,
    FULL_HSV_NPY,
    INDEX_DIR,
    INDEX_META_JSON,
    PRIMARY_CLIP_MODEL,
    PROJECT_ROOT,
    RANDOM_STATE,
    STYLES,
    ZERO_SHOT_CATEGORY_PROMPTS,
    ZERO_SHOT_STYLE_PROMPTS,
)

truststore.inject_into_ssl()

try:
    import faiss  # type: ignore

    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False


class HSVColorDescriptor:
    """Baseline visual clássico: histograma HSV (32+16+16 bins) + grade espacial 2x2 (96-d)."""

    def __init__(self) -> None:
        self.dim = 96

    def encode_image(self, img: Image.Image) -> np.ndarray:
        rgb = img.convert("RGB")
        w, h = rgb.size
        # Foca na região central 70% para reduzir influência do fundo de estúdio
        crop = rgb.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85))).resize((96, 96))
        hsv_arr = np.asarray(crop.convert("HSV"), dtype=np.float32)

        h_ch = hsv_arr[:, :, 0]
        s_ch = hsv_arr[:, :, 1]
        v_ch = hsv_arr[:, :, 2]

        h_hist, _ = np.histogram(h_ch, bins=32, range=(0, 256))
        s_hist, _ = np.histogram(s_ch, bins=16, range=(0, 256))
        v_hist, _ = np.histogram(v_ch, bins=16, range=(0, 256))

        # Grade espacial 2x2 (média e desvio HSV por quadrante = 4 * 6 = 24 + 8 bins extras = 32)
        quad_feats: list[float] = []
        half = 48
        for r0 in (0, half):
            for c0 in (0, half):
                patch = hsv_arr[r0 : r0 + half, c0 : c0 + half]
                quad_feats.extend(patch.mean(axis=(0, 1)).tolist())
                quad_feats.extend(patch.std(axis=(0, 1)).tolist())

        # Momentos globais RGB normalizados (8 valores para completar 96-d)
        rgb_arr = np.asarray(crop, dtype=np.float32) / 255.0
        rgb_stats = list(rgb_arr.mean(axis=(0, 1))) + list(rgb_arr.std(axis=(0, 1)))
        aspect_pad = [float(rgb_arr.mean()), float(rgb_arr.std())]

        vec = np.concatenate(
            [
                h_hist.astype(np.float32) / max(1.0, float(h_hist.sum())),
                s_hist.astype(np.float32) / max(1.0, float(s_hist.sum())),
                v_hist.astype(np.float32) / max(1.0, float(v_hist.sum())),
                np.asarray(quad_feats, dtype=np.float32) / 255.0,
                np.asarray(rgb_stats + aspect_pad, dtype=np.float32),
            ]
        ).astype(np.float32)

        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        return np.vstack([self.encode_image(im) for im in images]).astype(np.float32)


class FashionCLIPEmbedder:
    """Extrator multimodal Fashion-CLIP (ViT-B/32) com auto-detecção CUDA/CPU e zero-shot."""

    def __init__(
        self,
        model_name: str = PRIMARY_CLIP_MODEL,
        fallback_model: str = FALLBACK_CLIP_MODEL,
    ) -> None:
        self.requested_model = model_name
        self.fallback_model = fallback_model
        self.model_name = model_name
        self.device = "cpu"
        self._model = None
        self._processor = None
        self._cat_text_embs: dict[str, np.ndarray] | None = None
        self._style_text_embs: dict[str, np.ndarray] | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        for candidate in (self.requested_model, self.fallback_model):
            try:
                self._processor = CLIPProcessor.from_pretrained(candidate)
                self._model = CLIPModel.from_pretrained(candidate).to(self.device)
                self._model.eval()
                self.model_name = candidate
                return
            except Exception:
                continue
        raise RuntimeError(
            f"Não foi possível carregar {self.requested_model} nem {self.fallback_model}."
        )

    def encode_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Codifica lista de imagens PIL em vetores L2-normalizados float32 (N, 512)."""
        self._ensure_loaded()
        import torch

        assert self._model is not None and self._processor is not None
        out_batches: list[np.ndarray] = []

        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch_imgs = [im.convert("RGB") for im in images[i : i + batch_size]]
                inputs = self._processor(images=batch_imgs, return_tensors="pt").to(self.device)
                feats = self._model.get_image_features(**inputs)
                if hasattr(feats, "pooler_output"):
                    feats = feats.pooler_output
                elif not isinstance(feats, torch.Tensor):
                    feats = feats[0]
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                out_batches.append(feats.detach().cpu().numpy().astype(np.float32))

        return np.vstack(out_batches)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Codifica prompts textuais em vetores L2-normalizados float32 no mesmo espaço CLIP."""
        self._ensure_loaded()
        import torch

        assert self._model is not None and self._processor is not None
        with torch.no_grad():
            inputs = self._processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
            feats = self._model.get_text_features(**inputs)
            if hasattr(feats, "pooler_output"):
                feats = feats.pooler_output
            elif not isinstance(feats, torch.Tensor):
                feats = feats[0]
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return feats.detach().cpu().numpy().astype(np.float32)

    def _ensure_zero_shot_anchors(self) -> None:
        if self._cat_text_embs is None:
            self._cat_text_embs = {}
            for cat in CATEGORIES:
                embs = self.encode_texts(ZERO_SHOT_CATEGORY_PROMPTS[cat])
                mean_e = embs.mean(axis=0)
                mean_e = mean_e / max(float(np.linalg.norm(mean_e)), 1e-12)
                self._cat_text_embs[cat] = mean_e.astype(np.float32)

        if self._style_text_embs is None:
            prompts = [ZERO_SHOT_STYLE_PROMPTS[st] for st in STYLES]
            embs = self.encode_texts(prompts)
            self._style_text_embs = {st: embs[i] for i, st in enumerate(STYLES)}

    def predict_zero_shot_from_vec(self, img_vec: np.ndarray) -> dict[str, Any]:
        """Classifica categoria e estilo zero-shot diretamente do embedding CLIP da imagem."""
        self._ensure_zero_shot_anchors()
        assert self._cat_text_embs is not None and self._style_text_embs is not None
        v = np.asarray(img_vec, dtype=np.float32).reshape(-1)

        cat_logits = np.array([float(np.dot(v, self._cat_text_embs[c])) * 22.0 for c in CATEGORIES])
        cat_logits -= cat_logits.max()
        cat_probs = np.exp(cat_logits) / np.exp(cat_logits).sum()
        cat_scores = {c: round(float(p), 4) for c, p in zip(CATEGORIES, cat_probs)}
        best_cat = CATEGORIES[int(np.argmax(cat_probs))]

        st_logits = np.array([float(np.dot(v, self._style_text_embs[s])) * 20.0 for s in STYLES])
        st_logits -= st_logits.max()
        st_probs = np.exp(st_logits) / np.exp(st_logits).sum()
        style_scores = {s: round(float(p), 4) for s, p in zip(STYLES, st_probs)}
        best_style = STYLES[int(np.argmax(st_probs))]

        return {
            "categoria_detectada": best_cat,
            "categoria_confianca": round(float(cat_probs.max()), 4),
            "categoria_scores": cat_scores,
            "estilo_detectado": best_style,
            "estilo_confianca": round(float(st_probs.max()), 4),
            "estilo_scores": style_scores,
        }


def _select_balanced_demo_indices(df: pd.DataFrame, max_items: int = DEMO_CLOUD_MAX_ITEMS) -> np.ndarray:
    """Seleciona amostra balanceada entre todas as lojas e categorias para o pacote leve cloud."""
    if len(df) <= max_items:
        return np.arange(len(df), dtype=np.int64)

    rng = np.random.default_rng(RANDOM_STATE)
    chosen: list[int] = []
    groups = list(df.groupby(["loja", "categoria"]).indices.items())
    # Cota proporcional com piso mínimo por grupo (loja, categoria) para garantir variedade no cloud
    base_share = max(1, max_items // max(1, len(groups)))
    for _, idx_arr in sorted(groups, key=lambda x: x[0]):
        arr = np.asarray(idx_arr, dtype=np.int64)
        take = min(len(arr), base_share)
        chosen.extend(rng.choice(arr, size=take, replace=False).tolist())

    chosen_set = set(chosen)
    if len(chosen) < max_items:
        rem = [i for i in range(len(df)) if i not in chosen_set]
        extra = rng.choice(rem, size=min(len(rem), max_items - len(chosen)), replace=False).tolist()
        chosen.extend(extra)

    return np.sort(np.asarray(chosen[:max_items], dtype=np.int64))


def build_catalog_embeddings(
    catalog_parquet: Path = CATALOG_PARQUET,
    index_dir: Path = INDEX_DIR,
    demo_npz_path: Path = DEMO_EMBEDDINGS_NPZ,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Extrai embeddings Fashion-CLIP + HSV para todo o catálogo e gera FAISS + pacote cloud f16."""
    t0 = time.perf_counter()
    df = pd.read_parquet(catalog_parquet)
    images: list[Image.Image] = []
    valid_rows: list[int] = []

    for idx, row in df.iterrows():
        thumb_path = PROJECT_ROOT / str(row["thumb_relpath"])
        if thumb_path.exists():
            try:
                images.append(Image.open(thumb_path).convert("RGB"))
                valid_rows.append(int(idx))
            except Exception:
                pass

    if len(valid_rows) != len(df):
        df = df.iloc[valid_rows].reset_index(drop=True)
        df.to_parquet(catalog_parquet, index=False, compression="snappy")

    hsv_desc = HSVColorDescriptor()
    hsv_vecs = hsv_desc.encode_images(images)

    clip_emb = FashionCLIPEmbedder()
    clip_vecs = clip_emb.encode_images(images, batch_size=batch_size)

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(FULL_EMBEDDINGS_NPY, clip_vecs.astype(np.float32))
    np.save(FULL_HSV_NPY, hsv_vecs.astype(np.float32))

    if _FAISS_AVAILABLE:
        idx_faiss = faiss.IndexFlatIP(int(clip_vecs.shape[1]))
        idx_faiss.add(np.ascontiguousarray(clip_vecs, dtype=np.float32))
        faiss.write_index(idx_faiss, str(FULL_FAISS_INDEX))

    # Exporta pacote leve balanceado em float16 (< 1 MB) para boot rápido no Streamlit Cloud
    demo_idx = _select_balanced_demo_indices(df, max_items=DEMO_CLOUD_MAX_ITEMS)
    demo_ids = df.iloc[demo_idx]["item_id"].astype(str).to_numpy()
    demo_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        demo_npz_path,
        item_ids=demo_ids,
        clip_f16=clip_vecs[demo_idx].astype(np.float16),
        hsv_f16=hsv_vecs[demo_idx].astype(np.float16),
    )

    meta = {
        "modelo_clip": clip_emb.model_name,
        "device": clip_emb.device,
        "total_itens_indexados": int(len(df)),
        "dim_clip": int(clip_vecs.shape[1]),
        "dim_hsv": int(hsv_vecs.shape[1]),
        "faiss_enabled": _FAISS_AVAILABLE,
        "demo_cloud_itens": int(len(demo_idx)),
        "demo_npz_kb": round(demo_npz_path.stat().st_size / 1024.0, 2),
        "duracao_segundos": round(time.perf_counter() - t0, 2),
    }
    INDEX_META_JSON.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    m = build_catalog_embeddings()
    print(
        f"Indexação concluída ({m['modelo_clip']} em {m['device']}): "
        f"{m['total_itens_indexados']:,} itens em {m['duracao_segundos']}s | "
        f"Pacote cloud f16: {m['demo_cloud_itens']} itens ({m['demo_npz_kb']} KB)"
    )
