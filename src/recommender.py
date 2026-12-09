"""Motor Multimodal de Consultoria de Estilo V3: Scorer Neural Polyvore, Trava Multi-Peça e Negative Prompting.

Evoluções V2.1 + V3 integradas:
1. **Scorer Neural Siamês de Compatibilidade (Polyvore Outfits):** carrega pesos compactos
   (`data/processed/polyvore_compat_scorer.npz`, ~75 KB em NumPy puro) treinados em looks reais
   curados por humanos para distinguir *compatibilidade real* de *mera similaridade visual*;
2. **Trava de Peças & Re-Harmonização Multi-Âncora (`locked_pieces`):** permite travar 1, 2 ou 3
   caixas do Manequim em 4 Caixas (ex.: sua foto + uma calça escolhida ou 2ª foto enviada) e
   re-harmonizar apenas as caixas destravadas contra TODAS as peças travadas simultaneamente;
3. **Prompt Ensemble + Negative Prompting nas 5 Ocasiões:** pontua `sim_pos - 0.35 * sim_neg`
   para evitar vazamento de estilos incompatíveis (ex.: tênis de corrida em Esporte Fino);
4. **Diversidade Multi-Acervo no MMR:** reduz viés de domínio (fundo de estúdio HF vs fotos
   editoriais BR) incentivando equilíbrio natural entre vitrines brasileiras e acervo aberto.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.color_mask import compute_center_skin_ratio
from src.compatibility_model import PolyvoreCompatibilityScorer
from src.config import (
    CATALOG_CLOUD_PARQUET,
    CATALOG_FULL_PARQUET,
    CATALOG_PARQUET,
    CATEGORIES,
    CATEGORY_LABELS_PT,
    DEMO_EMBEDDINGS_NPZ,
    FULL_EMBEDDINGS_NPY,
    FULL_FAISS_INDEX,
    FULL_HSV_NPY,
    FULL_ITEM_IDS_NPY,
    OCCASION_LABELS_PT,
    POLYVORE_SCORER_NPZ,
    PROJECT_ROOT,
    STYLE_LABELS_PT,
)

try:
    import faiss  # type: ignore

    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False

NEUTRAL_COLORS: frozenset[str] = frozenset(
    {"preto", "branco", "cinza", "bege_nude", "marrom_caramelo", "azul_marinho"}
)

ANALOGOUS_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"azul_marinho", "azul_claro"}),
        frozenset({"azul_claro", "verde"}),
        frozenset({"bege_nude", "marrom_caramelo"}),
        frozenset({"marrom_caramelo", "amarelo_mostarda"}),
        frozenset({"vermelho_vinho", "rosa"}),
        frozenset({"rosa", "roxo_lilas"}),
        frozenset({"bege_nude", "amarelo_mostarda"}),
    }
)

COMPLEMENTARY_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"azul_marinho", "marrom_caramelo"}),
        frozenset({"azul_marinho", "bege_nude"}),
        frozenset({"azul_claro", "bege_nude"}),
        frozenset({"verde", "bege_nude"}),
        frozenset({"verde", "marrom_caramelo"}),
        frozenset({"vermelho_vinho", "azul_marinho"}),
        frozenset({"rosa", "azul_claro"}),
        frozenset({"roxo_lilas", "cinza"}),
        frozenset({"azul_claro", "amarelo_mostarda"}),
    }
)

HIGH_CLASH_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"vermelho_vinho", "verde"}),
        frozenset({"amarelo_mostarda", "roxo_lilas"}),
        frozenset({"rosa", "amarelo_mostarda"}),
        frozenset({"rosa", "verde"}),
    }
)

STYLE_AFFINITY: dict[str, dict[str, float]] = {
    "basico_casual": {
        "basico_casual": 1.00, "smart_casual": 0.90, "minimalista_tech": 0.90,
        "esportivo": 0.80, "estampado_resort": 0.72, "alfaiataria_social": 0.65,
    },
    "smart_casual": {
        "basico_casual": 0.90, "smart_casual": 1.00, "minimalista_tech": 0.94,
        "esportivo": 0.62, "estampado_resort": 0.75, "alfaiataria_social": 0.88,
    },
    "minimalista_tech": {
        "basico_casual": 0.90, "smart_casual": 0.94, "minimalista_tech": 1.00,
        "esportivo": 0.78, "estampado_resort": 0.58, "alfaiataria_social": 0.84,
    },
    "esportivo": {
        "basico_casual": 0.80, "smart_casual": 0.62, "minimalista_tech": 0.78,
        "esportivo": 1.00, "estampado_resort": 0.45, "alfaiataria_social": 0.35,
    },
    "estampado_resort": {
        "basico_casual": 0.76, "smart_casual": 0.78, "minimalista_tech": 0.68,
        "esportivo": 0.42, "estampado_resort": 0.96, "alfaiataria_social": 0.74,
    },
    "alfaiataria_social": {
        "basico_casual": 0.68, "smart_casual": 0.88, "minimalista_tech": 0.84,
        "esportivo": 0.35, "estampado_resort": 0.72, "alfaiataria_social": 1.00,
    },
}

OCCASION_STYLE_PRIOR: dict[str, dict[str, float]] = {
    "casual_dia": {
        "basico_casual": 1.00, "smart_casual": 0.92, "minimalista_tech": 0.88,
        "esportivo": 0.75, "estampado_resort": 0.78, "alfaiataria_social": 0.62,
    },
    "trabalho_esporte_fino": {
        "alfaiataria_social": 1.00, "smart_casual": 0.96, "minimalista_tech": 0.90,
        "basico_casual": 0.72, "estampado_resort": 0.60, "esportivo": 0.28,
    },
    "esportivo_academia": {
        "esportivo": 1.00, "minimalista_tech": 0.84, "basico_casual": 0.82,
        "smart_casual": 0.44, "estampado_resort": 0.38, "alfaiataria_social": 0.20,
    },
    "noite_urbano": {
        "minimalista_tech": 0.96, "smart_casual": 0.95, "alfaiataria_social": 0.94,
        "basico_casual": 0.76, "estampado_resort": 0.66, "esportivo": 0.40,
    },
    "verao_resort": {
        "estampado_resort": 1.00, "basico_casual": 0.92, "smart_casual": 0.80,
        "minimalista_tech": 0.74, "esportivo": 0.64, "alfaiataria_social": 0.54,
    },
}


def color_harmony_score(color_a: str, color_b: str) -> tuple[float, str]:
    """Retorna (score [0, 1], rótulo oficial de harmonia cromática) entre duas cores."""
    ca = str(color_a or "preto").strip().lower()
    cb = str(color_b or "preto").strip().lower()
    if ca == cb:
        return (0.94, "Monocromática") if ca in NEUTRAL_COLORS else (0.84, "Monocromática")
    pair = frozenset({ca, cb})
    if ca in NEUTRAL_COLORS and cb in NEUTRAL_COLORS:
        return 0.95, "Neutra Versátil"
    if ca in NEUTRAL_COLORS or cb in NEUTRAL_COLORS:
        return 0.91, "Neutra Versátil"
    if pair in ANALOGOUS_PAIRS:
        return 0.89, "Análoga"
    if pair in COMPLEMENTARY_PAIRS:
        return 0.86, "Complementar"
    if pair in HIGH_CLASH_PAIRS:
        return 0.44, "Complementar"
    return 0.72, "Complementar"


def style_compatibility_score(style_a: str, style_b: str) -> float:
    row = STYLE_AFFINITY.get(style_a)
    if row is None:
        return 0.75
    return float(row.get(style_b, 0.70))


def occasion_prior_score(occasion_key: str, item_style: str, item_occasion_base: str = "") -> float:
    base_prior = OCCASION_STYLE_PRIOR.get(occasion_key, {}).get(item_style, 0.72)
    if item_occasion_base and item_occasion_base == occasion_key:
        base_prior = min(1.0, base_prior + 0.08)
    return float(base_prior)


def diagnose_price(neighbor_prices: list[float] | np.ndarray, query_price: float | None = None) -> dict[str, Any]:
    """Calcula Mediana/IQR dos vizinhos (mantido para compatibilidade retroativa)."""
    arr = np.asarray(neighbor_prices, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) == 0:
        return {
            "n_vizinhos": 0, "mediana_brl": 0.0, "q1_brl": 0.0, "q3_brl": 0.0,
            "iqr_brl": 0.0, "min_brl": 0.0, "max_brl": 0.0,
            "classificacao": "Sem referência", "desvio_pct_mediana": None,
        }
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    low_bound = min(float(q1), float(med) * 0.90)
    high_bound = max(float(q3), float(med) * 1.10)
    classif = "Referência calculada"
    desvio = None
    if query_price is not None and query_price > 0:
        desvio = round(((float(query_price) - float(med)) / max(float(med), 1e-6)) * 100.0, 1)
        if query_price < low_bound:
            classif = "Abaixo da média (Boa oferta)"
        elif query_price > high_bound:
            classif = "Acima da média"
        else:
            classif = "Preço justo"
    return {
        "n_vizinhos": int(len(arr)), "mediana_brl": round(float(med), 2),
        "q1_brl": round(float(q1), 2), "q3_brl": round(float(q3), 2),
        "iqr_brl": round(float(q3 - q1), 2), "min_brl": round(float(arr.min()), 2),
        "max_brl": round(float(arr.max()), 2), "classificacao": classif,
        "desvio_pct_mediana": desvio,
    }


def _compatible_genders(target_gender: str) -> set[str]:
    g = str(target_gender or "unissex").strip().lower()
    if g == "masculino":
        return {"masculino", "unissex"}
    if g == "feminino":
        return {"feminino", "unissex"}
    return {"masculino", "feminino", "unissex"}


def build_look_explanation(
    query_category: str,
    query_color: str,
    query_style: str,
    occasion: str,
    look_principal: dict[str, dict[str, Any]],
    text_adjustment: str = "",
    locked_slots: list[str] | None = None,
    used_neural_scorer: bool = False,
) -> str:
    """Gera justificativa clara em português ('Por que este look funciona?') para as 4 caixas."""
    occ_lbl = OCCASION_LABELS_PT.get(occasion, occasion)
    cat_lbl = CATEGORY_LABELS_PT.get(query_category, query_category).lower()
    cor_lbl = str(query_color or "neutra").replace("_", " ")
    style_lbl = STYLE_LABELS_PT.get(query_style, query_style)

    harmonies = [str(it.get("harmony_label") or "Neutra Versátil") for it in look_principal.values()]
    dom_harmony = max(set(harmonies), key=harmonies.count) if harmonies else "Neutra Versátil"

    comp_colors = [str(it.get("cor_dominante") or "").replace("_", " ") for it in look_principal.values()]
    comp_colors_uniq = list(dict.fromkeys([c for c in comp_colors if c]))
    paleta_txt = ", ".join(comp_colors_uniq[:3]) if comp_colors_uniq else "tons neutros"

    if locked_slots and len(locked_slots) > 1:
        locked_names = ", ".join(CATEGORY_LABELS_PT.get(s, s).lower() for s in locked_slots)
        parts = [
            f"As {len(locked_slots)} peças travadas ({locked_names}) guiaram a re-harmonização para a ocasião {occ_lbl}.",
            f"As caixas restantes fecham uma paleta {dom_harmony.lower()} ({paleta_txt}) com equilíbrio visual.",
        ]
    else:
        parts = [
            f"A peça-âncora ({cat_lbl} em {cor_lbl}, perfil {style_lbl}) foi harmonizada para a ocasião {occ_lbl}.",
            f"As 3 caixas complementares constroem paleta {dom_harmony.lower()} ({paleta_txt}), equilibrando contraste e estilo.",
        ]

    if text_adjustment.strip():
        parts.append(
            f"O ajuste multimodal (\"{text_adjustment.strip()}\") reorientou o Fashion-CLIP ao seu pedido."
        )
    elif used_neural_scorer:
        parts.append(
            "O ranqueamento combina o Scorer Neural Polyvore, Prompt Ensemble com Negative Prompting e diversidade MMR."
        )
    else:
        parts.append("A seleção aplica diversidade MMR com 3 opções distintas por caixa.")
    return " ".join(parts)


class FashionVisualRecommender:
    """Motor unificado V3 de Consultoria de Estilo, Compatibilidade Neural Polyvore e Trava Multi-Peça."""

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        clip_embeddings: np.ndarray,
        hsv_descriptors: np.ndarray | None = None,
        faiss_index: Any = None,
        source_mode: str = "full_local",
        compatibility_scorer: PolyvoreCompatibilityScorer | None = None,
    ) -> None:
        self.df = catalog_df.reset_index(drop=True).copy()
        if "ocasiao_base" not in self.df.columns:
            self.df["ocasiao_base"] = "casual_dia"
        if "fonte_dados" not in self.df.columns:
            self.df["fonte_dados"] = "webscraping_br"
        if "img_b64" not in self.df.columns:
            self.df["img_b64"] = ""
        if "display_eligible" not in self.df.columns:
            self.df["display_eligible"] = True
        if "quality_score" not in self.df.columns:
            self.df["quality_score"] = 0.85

        self.clip_embs = self._l2_normalize(np.asarray(clip_embeddings, dtype=np.float32))
        self.hsv_embs = (
            self._l2_normalize(np.asarray(hsv_descriptors, dtype=np.float32))
            if hsv_descriptors is not None
            else None
        )
        self.source_mode = source_mode
        self._id_to_pos = {str(iid): i for i, iid in enumerate(self.df["item_id"])}
        # Arrays pré-extraídos para busca O(1) sem overhead de pandas .iloc no loop MMR (50x mais rápido)
        self._cats_arr = self.df["categoria"].astype(str).to_numpy()
        self._subs_arr = self.df["subcategoria"].astype(str).to_numpy()
        self._cols_arr = self.df["cor_dominante"].astype(str).to_numpy()
        self._stores_arr = self.df["loja"].astype(str).to_numpy()
        self._srcs_arr = self.df["fonte_dados"].astype(str).to_numpy()
        self._styles_arr = self.df["estilo"].astype(str).to_numpy()
        self._occs_arr = self.df["ocasiao_base"].astype(str).to_numpy()
        self._genders_arr = self.df["genero_alvo"].astype(str).to_numpy()
        self._elig_arr = self.df["display_eligible"].astype(bool).to_numpy()
        self._thumbs_arr = self.df["thumb_relpath"].astype(str).to_numpy() if "thumb_relpath" in self.df.columns else np.full(len(self.df), "")
        self._acc_skin_cache: dict[int, float] = {}
        self._clean_acc_arr = ~self.df["titulo"].astype(str).str.lower().str.contains(
            r"\b(?:camisetas?|blusas?|camisas?|vestidos?|calcas?|calças?|shorts?|bermudas?|saias?|jaquetas?|casacos?|moletom|"
            r"cordinha|estojo|limpa\s*lente|palmilha|cadarco|cadarço|meias?|socks|shoelace|case\s+para)\b",
            regex=True,
        ).to_numpy()

        # Carrega Scorer Neural Polyvore automaticamente se a dimensão for compatível (512-d)
        if compatibility_scorer is not None:
            self.compat_scorer = compatibility_scorer
        elif int(self.clip_embs.shape[1]) == 512:
            self.compat_scorer = PolyvoreCompatibilityScorer.load(POLYVORE_SCORER_NPZ)
        else:
            self.compat_scorer = None

        if faiss_index is not None:
            self._faiss = faiss_index
        elif _FAISS_AVAILABLE:
            idx = faiss.IndexFlatIP(int(self.clip_embs.shape[1]))
            idx.add(np.ascontiguousarray(self.clip_embs, dtype=np.float32))
            self._faiss = idx
        else:
            self._faiss = None

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return (mat / norms).astype(np.float32)

    def get_item_embedding(self, item_id: str) -> np.ndarray | None:
        pos = self._id_to_pos.get(str(item_id))
        return self.clip_embs[pos] if pos is not None else None

    def _get_accessory_skin_ratio(self, global_i: int) -> float:
        """Retorna fração de pele central (YCbCr) da miniatura local em cache O(1) para priorizar packshots."""
        if global_i in self._acc_skin_cache:
            return self._acc_skin_cache[global_i]
        rel = str(self._thumbs_arr[global_i] or "").strip()
        ratio = 0.0
        if rel:
            tp = PROJECT_ROOT / rel
            if tp.exists():
                try:
                    ratio = compute_center_skin_ratio(Image.open(tp))
                except Exception:
                    ratio = 0.0
        self._acc_skin_cache[global_i] = ratio
        return ratio

    @classmethod
    def load_from_disk(
        cls,
        catalog_parquet: Path | None = None,
        full_emb_path: Path = FULL_EMBEDDINGS_NPY,
        full_hsv_path: Path = FULL_HSV_NPY,
        full_faiss_path: Path = FULL_FAISS_INDEX,
        full_ids_path: Path = FULL_ITEM_IDS_NPY,
        cloud_parquet_path: Path = CATALOG_CLOUD_PARQUET,
        demo_npz_path: Path = DEMO_EMBEDDINGS_NPZ,
    ) -> "FashionVisualRecommender":
        """Carrega índice completo local (~7.026 peças) ou pacote leve Cloud (1.000 peças, < 1,8 MB)."""
        local_cat = catalog_parquet or (CATALOG_FULL_PARQUET if CATALOG_FULL_PARQUET.exists() else CATALOG_PARQUET)
        if local_cat.exists() and full_emb_path.exists():
            full_df = pd.read_parquet(local_cat)
            clip_arr = np.load(full_emb_path).astype(np.float32)
            hsv_arr = np.load(full_hsv_path).astype(np.float32) if full_hsv_path.exists() else None

            if full_ids_path.exists():
                emb_ids = [str(x) for x in np.load(full_ids_path, allow_pickle=False).tolist()]
                if len(emb_ids) == len(clip_arr):
                    id_to_row = {iid: idx for idx, iid in enumerate(emb_ids)}
                    mask_in = full_df["item_id"].astype(str).isin(id_to_row)
                    aligned_df = full_df[mask_in].reset_index(drop=True)
                    order = [id_to_row[str(iid)] for iid in aligned_df["item_id"].astype(str)]
                    clip_aligned = clip_arr[order]
                    hsv_aligned = hsv_arr[order] if hsv_arr is not None else None
                    f_idx = (
                        faiss.read_index(str(full_faiss_path))
                        if (_FAISS_AVAILABLE and full_faiss_path.exists() and len(order) == len(emb_ids))
                        else None
                    )
                    mode_lbl = "full_local_expanded" if len(aligned_df) > 2500 else "full_local"
                    return cls(aligned_df, clip_aligned, hsv_aligned, faiss_index=f_idx, source_mode=mode_lbl)
            elif len(clip_arr) == len(full_df):
                f_idx = faiss.read_index(str(full_faiss_path)) if (_FAISS_AVAILABLE and full_faiss_path.exists()) else None
                return cls(full_df, clip_arr, hsv_arr, faiss_index=f_idx, source_mode="full_local")

        if demo_npz_path.exists():
            npz = np.load(demo_npz_path, allow_pickle=False)
            demo_ids = [str(x) for x in npz["item_ids"].tolist()]
            src_pq = cloud_parquet_path if cloud_parquet_path.exists() else CATALOG_PARQUET
            cloud_df = pd.read_parquet(src_pq)
            id_set = set(demo_ids)
            sub = cloud_df[cloud_df["item_id"].astype(str).isin(id_set)].copy()
            sub = sub.set_index("item_id").loc[[i for i in demo_ids if i in set(sub["item_id"])]].reset_index()
            keep_pos = [pos for pos, iid in enumerate(demo_ids) if iid in set(sub["item_id"])]
            clip_arr = npz["clip_f16"][keep_pos].astype(np.float32)
            hsv_arr = npz["hsv_f16"][keep_pos].astype(np.float32) if "hsv_f16" in npz else None
            return cls(sub, clip_arr, hsv_arr, faiss_index=None, source_mode="cloud_demo_f16")

        raise FileNotFoundError("Nenhum índice de embeddings encontrado. Execute 'python -m src.embeddings' primeiro.")

    def search_similar(
        self,
        query_clip_vec: np.ndarray | None = None,
        query_hsv_vec: np.ndarray | None = None,
        query_color: str | None = None,
        query_category: str | None = None,
        top_k: int = 5,
        mode: str = "clip",
        exclude_item_id: str | None = None,
        query_price: float | None = None,
        category_filter: str | None = None,
        gender_filter: str | None = None,
        only_display_eligible: bool = True,
    ) -> dict[str, Any]:
        """Recupera Top-K variações visualmente mais similares (suporta vetor composto Foto + Texto)."""
        n = len(self.df)
        if mode == "hsv":
            if query_hsv_vec is None or self.hsv_embs is None:
                raise ValueError("Modo 'hsv' requer query_hsv_vec e hsv_descriptors indexados.")
            q_h = np.asarray(query_hsv_vec, dtype=np.float32).reshape(-1)
            q_h = q_h / max(float(np.linalg.norm(q_h)), 1e-12)
            scores = (self.hsv_embs @ q_h).astype(np.float64)
        else:
            if query_clip_vec is None:
                raise ValueError(f"Modo '{mode}' requer query_clip_vec.")
            q_c = np.asarray(query_clip_vec, dtype=np.float32).reshape(-1)
            q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-12)
            scores = (self.clip_embs @ q_c).astype(np.float64)

            if mode == "hybrid":
                if query_hsv_vec is not None and self.hsv_embs is not None:
                    q_h = np.asarray(query_hsv_vec, dtype=np.float32).reshape(-1)
                    q_h = q_h / max(float(np.linalg.norm(q_h)), 1e-12)
                    hsv_s = (self.hsv_embs @ q_h).astype(np.float64)
                else:
                    hsv_s = scores
                col_bonus = (
                    (self.df["cor_dominante"].to_numpy() == query_color).astype(np.float64)
                    if query_color
                    else np.zeros(n, dtype=np.float64)
                )
                cat_bonus = (
                    (self.df["categoria"].to_numpy() == query_category).astype(np.float64)
                    if query_category
                    else np.zeros(n, dtype=np.float64)
                )
                scores = 0.80 * scores + 0.08 * hsv_s + 0.06 * col_bonus + 0.06 * cat_bonus

        mask = np.ones(n, dtype=bool)
        if only_display_eligible:
            elig_mask = self.df["display_eligible"].astype(bool).to_numpy()
            if elig_mask.any():
                mask &= elig_mask
        if exclude_item_id and exclude_item_id in self._id_to_pos:
            mask[self._id_to_pos[exclude_item_id]] = False
        if category_filter and category_filter != "Todas":
            mask &= self.df["categoria"].to_numpy() == category_filter
        if gender_filter and gender_filter not in {"Todos", "unissex"}:
            allowed_g = _compatible_genders(gender_filter)
            mask &= self.df["genero_alvo"].isin(allowed_g).to_numpy()

        valid_idx = np.flatnonzero(mask)
        if len(valid_idx) == 0:
            return {"mode": mode, "items": [], "price_diagnosis": diagnose_price([], query_price)}

        order = valid_idx[np.argsort(-scores[valid_idx])][:top_k]
        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(order, start=1):
            row = self.df.iloc[int(idx)].to_dict()
            row["rank"] = rank
            row["similarity_score"] = round(float(scores[int(idx)]), 4)
            results.append(row)

        diag_prices = self.df.iloc[order]["preco_brl"].to_numpy(dtype=np.float64)
        return {
            "mode": mode,
            "items": results,
            "price_diagnosis": diagnose_price(diag_prices, query_price=query_price),
        }

    def complete_the_look(
        self,
        query_clip_vec: np.ndarray,
        query_category: str,
        query_style: str = "smart_casual",
        query_color: str = "preto",
        query_gender: str = "unissex",
        occasion: str = "casual_dia",
        occasion_vec: np.ndarray | None = None,
        occasion_neg_vec: np.ndarray | None = None,
        composed_query_vec: np.ndarray | None = None,
        text_adjustment: str = "",
        locked_pieces: dict[str, dict[str, Any]] | None = None,
        n_alternatives: int = 5,
        lambda_mmr: float = 0.58,
        exclude_item_id: str | None = None,
        exclude_item_ids: set[str] | list[str] | None = None,
        use_neural_scorer: bool = True,
        only_display_eligible: bool = True,
    ) -> dict[str, Any]:
        """Monta/Re-harmoniza o Manequim em 4 Caixas com 5 opções diversas (MMR multi-atributo) e paginação."""
        active_vec = composed_query_vec if composed_query_vec is not None else query_clip_vec
        q_c = np.asarray(active_vec, dtype=np.float32).reshape(-1)
        q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-12)

        # Consolida TODAS as peças travadas (peça principal + eventuais caixas travadas pelo usuário)
        anchor_vecs_list: list[np.ndarray] = [q_c]
        anchor_colors: list[str] = [str(query_color or "preto")]
        anchor_styles: list[str] = [str(query_style or "smart_casual")]
        locked_slots: set[str] = {query_category}
        excluded_ids: set[str] = set()
        if exclude_item_id:
            excluded_ids.add(str(exclude_item_id))
        if exclude_item_ids:
            excluded_ids.update(str(x) for x in exclude_item_ids)

        used_sources: set[str] = set()
        if exclude_item_id and exclude_item_id in self._id_to_pos:
            used_sources.add(str(self.df.iloc[self._id_to_pos[exclude_item_id]]["fonte_dados"]))

        if locked_pieces:
            for slot_k, l_info in locked_pieces.items():
                if slot_k not in CATEGORIES or slot_k == query_category:
                    continue
                locked_slots.add(slot_k)
                l_vec = l_info.get("clip_vec")
                if l_vec is None and l_info.get("item_id"):
                    l_vec = self.get_item_embedding(str(l_info["item_id"]))
                if l_vec is not None:
                    v_l = np.asarray(l_vec, dtype=np.float32).reshape(-1)
                    v_l = v_l / max(float(np.linalg.norm(v_l)), 1e-12)
                    anchor_vecs_list.append(v_l)
                if l_info.get("cor_dominante"):
                    anchor_colors.append(str(l_info["cor_dominante"]))
                if l_info.get("estilo"):
                    anchor_styles.append(str(l_info["estilo"]))
                if l_info.get("item_id"):
                    excluded_ids.add(str(l_info["item_id"]))
                if l_info.get("fonte_dados"):
                    used_sources.add(str(l_info["fonte_dados"]))

        anchor_mat = np.vstack(anchor_vecs_list).astype(np.float32)  # (K, D)
        mean_anchor = anchor_mat.mean(axis=0)
        mean_anchor = mean_anchor / max(float(np.linalg.norm(mean_anchor)), 1e-12)

        all_clip_sim = (self.clip_embs @ mean_anchor).astype(np.float64)
        c_min, c_max = float(all_clip_sim.min()), float(all_clip_sim.max())
        clip_norm = (all_clip_sim - c_min) / max(c_max - c_min, 1e-6)

        # Prompt Ensemble + Negative Prompting na ocasião selecionada
        if occasion_vec is not None:
            o_pos = np.asarray(occasion_vec, dtype=np.float32).reshape(-1)
            o_pos = o_pos / max(float(np.linalg.norm(o_pos)), 1e-12)
            raw_occ = (self.clip_embs @ o_pos).astype(np.float64)
            if occasion_neg_vec is not None:
                o_neg = np.asarray(occasion_neg_vec, dtype=np.float32).reshape(-1)
                o_neg = o_neg / max(float(np.linalg.norm(o_neg)), 1e-12)
                raw_occ = raw_occ - 0.35 * (self.clip_embs @ o_neg).astype(np.float64)
            o_min, o_max = float(raw_occ.min()), float(raw_occ.max())
            occ_clip_norm = (raw_occ - o_min) / max(o_max - o_min, 1e-6)
        else:
            occ_clip_norm = None

        neural_active = bool(use_neural_scorer and self.compat_scorer is not None and anchor_mat.shape[1] == 512)
        allowed_genders = _compatible_genders(query_gender)
        comp_categories = [c for c in CATEGORIES if c not in locked_slots]

        look_principal: dict[str, dict[str, Any]] = {}
        alternativas: dict[str, list[dict[str, Any]]] = {}

        # Mantém peças travadas extras já registradas em look_principal caso o chamador precise delas
        picked_sources_in_look: set[str] = set(used_sources)
        picked_stores_in_look: set[str] = set()

        for cat in comp_categories:
            mask = (self._cats_arr == cat) & np.isin(self._genders_arr, list(allowed_genders))
            if only_display_eligible:
                mask &= self._elig_arr
            if cat == "acessorio":
                if (mask & self._clean_acc_arr).sum() >= n_alternatives:
                    mask &= self._clean_acc_arr
            for eid in excluded_ids:
                if eid in self._id_to_pos:
                    mask[self._id_to_pos[eid]] = False

            cand_idx = np.flatnonzero(mask)
            if len(cand_idx) < n_alternatives:
                mask = (self._cats_arr == cat) & np.isin(self._genders_arr, list(allowed_genders))
                if only_display_eligible:
                    mask &= self._elig_arr
                if exclude_item_id and exclude_item_id in self._id_to_pos:
                    mask[self._id_to_pos[exclude_item_id]] = False
                cand_idx = np.flatnonzero(mask)
            if len(cand_idx) == 0:
                mask = self._cats_arr == cat
                if only_display_eligible:
                    mask &= self._elig_arr
                if exclude_item_id and exclude_item_id in self._id_to_pos:
                    mask[self._id_to_pos[exclude_item_id]] = False
                cand_idx = np.flatnonzero(mask)
            if len(cand_idx) == 0:
                alternativas[cat] = []
                continue

            # Pré-filtro balanceado entre fontes (garante presença rica de 18 marcas BR + HF 900x1200!)
            if len(cand_idx) > 280:
                quick_s = clip_norm[cand_idx] + (0.60 * occ_clip_norm[cand_idx] if occ_clip_norm is not None else 0.0)
                src_arr = self._srcs_arr[cand_idx]
                br_local = np.flatnonzero(src_arr == "webscraping_br")
                hf_local = np.flatnonzero(src_arr != "webscraping_br")
                keep_local: list[int] = []
                if len(br_local) > 0 and len(hf_local) > 0:
                    keep_local.extend(br_local[np.argsort(-quick_s[br_local])[:140]].tolist())
                    keep_local.extend(hf_local[np.argsort(-quick_s[hf_local])[:140]].tolist())
                else:
                    keep_local = np.argsort(-quick_s)[:280].tolist()
                cand_idx = cand_idx[np.asarray(keep_local, dtype=np.int64)]

            # Compatibilidade neural Polyvore vetorizada (< 0,5 ms para 280 candidatos!)
            if neural_active and self.compat_scorer is not None:
                nn_probs = self.compat_scorer.score_candidates_against_anchors(
                    anchor_mat, self.clip_embs[cand_idx]
                )
            else:
                nn_probs = None

            rel_scores = np.zeros(len(cand_idx), dtype=np.float64)
            harmony_labels: list[str] = []
            harmony_vals: list[float] = []
            style_vals: list[float] = []
            occ_vals: list[float] = []
            polyvore_vals: list[float] = []

            for i_pos, global_i in enumerate(cand_idx):
                gi = int(global_i)
                cand_col = self._cols_arr[gi]
                cand_st = self._styles_arr[gi]

                h_pairs = [color_harmony_score(ac, cand_col) for ac in anchor_colors]
                h_score = float(np.mean([p[0] for p in h_pairs]))
                h_lbl = h_pairs[0][1]

                st_score = float(np.mean([style_compatibility_score(ast, cand_st) for ast in anchor_styles]))
                o_prior = occasion_prior_score(occasion, cand_st, self._occs_arr[gi])
                if occ_clip_norm is not None:
                    o_score = 0.68 * float(occ_clip_norm[gi]) + 0.32 * o_prior
                else:
                    o_score = o_prior

                cand_src = self._srcs_arr[gi]
                cand_store = self._stores_arr[gi]
                cross_domain_bonus = 0.035 if (picked_sources_in_look and cand_src not in picked_sources_in_look) else 0.0
                new_store_bonus = 0.015 if (picked_stores_in_look and cand_store not in picked_stores_in_look) else 0.0

                # Higiene visual em Acessório: rebaixa close-ups de rosto/torso (skin_ratio > 0.38), priorizando packshots
                acc_skin_pen = 0.0
                if cat == "acessorio":
                    sk_ratio = self._get_accessory_skin_ratio(gi)
                    if sk_ratio > 0.38:
                        acc_skin_pen = 0.35

                if nn_probs is not None:
                    pv_s = float(nn_probs[i_pos])
                    rel = (
                        0.26 * pv_s
                        + 0.18 * float(clip_norm[gi])
                        + 0.24 * o_score
                        + 0.20 * h_score
                        + 0.12 * st_score
                        + cross_domain_bonus
                        + new_store_bonus
                        - acc_skin_pen
                    )
                else:
                    pv_s = float(clip_norm[gi])
                    rel = (
                        0.38 * float(clip_norm[gi])
                        + 0.24 * o_score
                        + 0.16 * st_score
                        + 0.22 * h_score
                        + cross_domain_bonus
                        + new_store_bonus
                        - acc_skin_pen
                    )

                rel_scores[i_pos] = max(0.0, min(1.0, rel))
                harmony_labels.append(h_lbl)
                harmony_vals.append(h_score)
                style_vals.append(st_score)
                occ_vals.append(o_score)
                polyvore_vals.append(pv_s)

            # Seleção MMR multi-atributo O(1): força subcategorias, cores, lojas e fontes distintas!
            pool_order = np.argsort(-rel_scores)[: min(90, len(cand_idx))]
            selected_local: list[int] = []
            selected_global: list[int] = []

            for _ in range(min(n_alternatives, len(pool_order))):
                best_mmr = -1e9
                best_loc = -1
                for loc_i in pool_order:
                    li = int(loc_i)
                    if li in selected_local:
                        continue
                    g_i = int(cand_idx[li])
                    if not selected_global:
                        mmr_val = float(rel_scores[li])
                    else:
                        sims_to_sel = self.clip_embs[selected_global] @ self.clip_embs[g_i]
                        cur_sub = self._subs_arr[g_i]
                        cur_col = self._cols_arr[g_i]
                        cur_store = self._stores_arr[g_i]
                        cur_src = self._srcs_arr[g_i]

                        sub_repeats = sum(1 for sg in selected_global if self._subs_arr[sg] == cur_sub)
                        col_repeats = sum(1 for sg in selected_global if self._cols_arr[sg] == cur_col)
                        store_repeats = sum(1 for sg in selected_global if self._stores_arr[sg] == cur_store)
                        all_same_src = all(self._srcs_arr[sg] == cur_src for sg in selected_global)

                        diversity_pen = (
                            0.11 * min(sub_repeats, 2)
                            + 0.07 * min(col_repeats, 2)
                            + 0.06 * min(store_repeats, 2)
                            + (0.05 if all_same_src else 0.0)
                        )
                        mmr_val = (
                            lambda_mmr * float(rel_scores[li])
                            - (1.0 - lambda_mmr) * float(np.max(sims_to_sel))
                            - diversity_pen
                        )
                    if mmr_val > best_mmr:
                        best_mmr = mmr_val
                        best_loc = li

                if best_loc >= 0:
                    selected_local.append(best_loc)
                    selected_global.append(int(cand_idx[best_loc]))

            slot_items: list[dict[str, Any]] = []
            for rank_alt, loc_i in enumerate(selected_local, start=1):
                g_i = int(cand_idx[loc_i])
                rec = self.df.iloc[g_i].to_dict()
                rec["rank_alternativa"] = rank_alt
                rec["compatibility_score"] = round(float(rel_scores[loc_i]), 4)
                rec["polyvore_neural_score"] = round(float(polyvore_vals[loc_i]), 4)
                rec["harmony_score"] = round(float(harmony_vals[loc_i]), 4)
                rec["harmony_label"] = harmony_labels[loc_i]
                rec["style_score"] = round(float(style_vals[loc_i]), 4)
                rec["occasion_score"] = round(float(occ_vals[loc_i]), 4)
                slot_items.append(rec)

            alternativas[cat] = slot_items
            if slot_items:
                look_principal[cat] = slot_items[0]
                picked_sources_in_look.add(str(slot_items[0].get("fonte_dados") or ""))
                picked_stores_in_look.add(str(slot_items[0].get("loja") or ""))

        mean_harmony = round(
            float(np.mean([it["harmony_score"] for it in look_principal.values()])) if look_principal else 0.0, 4
        )
        mean_style = round(
            float(np.mean([it["style_score"] for it in look_principal.values()])) if look_principal else 0.0, 4
        )
        mean_occ = round(
            float(np.mean([it["occasion_score"] for it in look_principal.values()])) if look_principal else 0.0, 4
        )
        mean_pv = round(
            float(np.mean([it["polyvore_neural_score"] for it in look_principal.values()])) if look_principal else 0.0, 4
        )

        paleta_hex = [
            str(it.get("hex_dominante") or "")
            for it in look_principal.values()
            if str(it.get("hex_dominante") or "").startswith("#")
        ]
        explanation = build_look_explanation(
            query_category=query_category,
            query_color=query_color,
            query_style=query_style,
            occasion=occasion,
            look_principal=look_principal,
            text_adjustment=text_adjustment,
            locked_slots=sorted(locked_slots),
            used_neural_scorer=neural_active,
        )

        # Métricas de variedade intra-caixa (quantas subcategorias, cores e marcas distintas aparecem nas 5 opções)
        sub_div_list = [len({str(it["subcategoria"]) for it in lst}) for lst in alternativas.values() if lst]
        col_div_list = [len({str(it["cor_dominante"]) for it in lst}) for lst in alternativas.values() if lst]
        store_div_list = [len({str(it["loja"]) for it in lst}) for lst in alternativas.values() if lst]

        return {
            "query_category": query_category,
            "query_style": query_style,
            "query_color": query_color,
            "query_gender": query_gender,
            "occasion": occasion,
            "occasion_label": OCCASION_LABELS_PT.get(occasion, occasion),
            "text_adjustment": text_adjustment,
            "locked_slots": sorted(locked_slots),
            "used_neural_scorer": neural_active,
            "look_principal": look_principal,
            "alternativas_por_categoria": alternativas,
            "paleta_complementos_hex": list(dict.fromkeys(paleta_hex)),
            "harmonia_cromatica_media": mean_harmony,
            "coerencia_estilo_media": mean_style,
            "coerencia_ocasiao_media": mean_occ,
            "compatibilidade_polyvore_media": mean_pv,
            "media_subcategorias_distintas_por_caixa": round(float(np.mean(sub_div_list)), 2) if sub_div_list else 0.0,
            "media_cores_distintas_por_caixa": round(float(np.mean(col_div_list)), 2) if col_div_list else 0.0,
            "media_marcas_distintas_por_caixa": round(float(np.mean(store_div_list)), 2) if store_div_list else 0.0,
            "explicacao_look": explanation,
        }
