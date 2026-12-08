"""Motor Multimodal de Consultoria de Estilo V2: Manequim em 4 Caixas, Ocasiões e Foto + Texto.

Implementa:
1. ``complete_the_look``: monta o Manequim Visual em 4 Caixas (Parte Superior, Parte Inferior,
   Calçado e Acessório) combinando:
   - Afinidade visual/semântica Fashion-CLIP (incluindo vetor composto Foto + Ajuste em Texto);
   - Alinhamento com a **Ocasião** selecionada (5 ocasiões zero-shot);
   - Coerência de gênero (Masculino, Feminino, Unissex);
   - Harmonia cromática (Neutra Versátil, Monocromática, Análoga, Complementar);
   - Diversidade MMR com 3 opções independentes por caixa + explicação "Por que este look funciona?".
2. ``search_similar``: busca vetorial FAISS (CLIP / Foto+Texto / HSV / Híbrido) para variações
   visuais da peça e avaliação offline rigorosa.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
        "basico_casual": 1.00,
        "smart_casual": 0.90,
        "minimalista_tech": 0.90,
        "esportivo": 0.80,
        "estampado_resort": 0.72,
        "alfaiataria_social": 0.65,
    },
    "smart_casual": {
        "basico_casual": 0.90,
        "smart_casual": 1.00,
        "minimalista_tech": 0.94,
        "esportivo": 0.62,
        "estampado_resort": 0.75,
        "alfaiataria_social": 0.88,
    },
    "minimalista_tech": {
        "basico_casual": 0.90,
        "smart_casual": 0.94,
        "minimalista_tech": 1.00,
        "esportivo": 0.78,
        "estampado_resort": 0.58,
        "alfaiataria_social": 0.84,
    },
    "esportivo": {
        "basico_casual": 0.80,
        "smart_casual": 0.62,
        "minimalista_tech": 0.78,
        "esportivo": 1.00,
        "estampado_resort": 0.45,
        "alfaiataria_social": 0.35,
    },
    "estampado_resort": {
        "basico_casual": 0.76,
        "smart_casual": 0.78,
        "minimalista_tech": 0.68,
        "esportivo": 0.42,
        "estampado_resort": 0.96,
        "alfaiataria_social": 0.74,
    },
    "alfaiataria_social": {
        "basico_casual": 0.68,
        "smart_casual": 0.88,
        "minimalista_tech": 0.84,
        "esportivo": 0.35,
        "estampado_resort": 0.72,
        "alfaiataria_social": 1.00,
    },
}

OCCASION_STYLE_PRIOR: dict[str, dict[str, float]] = {
    "casual_dia": {
        "basico_casual": 1.00,
        "smart_casual": 0.92,
        "minimalista_tech": 0.88,
        "esportivo": 0.75,
        "estampado_resort": 0.78,
        "alfaiataria_social": 0.62,
    },
    "trabalho_esporte_fino": {
        "alfaiataria_social": 1.00,
        "smart_casual": 0.96,
        "minimalista_tech": 0.90,
        "basico_casual": 0.72,
        "estampado_resort": 0.60,
        "esportivo": 0.32,
    },
    "esportivo_academia": {
        "esportivo": 1.00,
        "minimalista_tech": 0.84,
        "basico_casual": 0.82,
        "smart_casual": 0.48,
        "estampado_resort": 0.42,
        "alfaiataria_social": 0.25,
    },
    "noite_urbano": {
        "minimalista_tech": 0.96,
        "smart_casual": 0.95,
        "alfaiataria_social": 0.94,
        "basico_casual": 0.76,
        "estampado_resort": 0.66,
        "esportivo": 0.45,
    },
    "verao_resort": {
        "estampado_resort": 1.00,
        "basico_casual": 0.92,
        "smart_casual": 0.80,
        "minimalista_tech": 0.74,
        "esportivo": 0.68,
        "alfaiataria_social": 0.58,
    },
}


def color_harmony_score(color_a: str, color_b: str) -> tuple[float, str]:
    """Retorna (score [0, 1], rótulo oficial V2 de harmonia cromática) entre duas cores."""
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
    """Compatibilidade de estilo entre peça de entrada e candidata complementar."""
    row = STYLE_AFFINITY.get(style_a)
    if row is None:
        return 0.75
    return float(row.get(style_b, 0.70))


def occasion_prior_score(occasion_key: str, item_style: str, item_occasion_base: str = "") -> float:
    """Alinhamento estrutural entre a ocasião alvo e o perfil da peça."""
    base_prior = OCCASION_STYLE_PRIOR.get(occasion_key, {}).get(item_style, 0.72)
    if item_occasion_base and item_occasion_base == occasion_key:
        base_prior = min(1.0, base_prior + 0.08)
    return float(base_prior)


def diagnose_price(neighbor_prices: list[float] | np.ndarray, query_price: float | None = None) -> dict[str, Any]:
    """Calcula Mediana/IQR dos vizinhos (mantido para compatibilidade retroativa do módulo)."""
    arr = np.asarray(neighbor_prices, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) == 0:
        return {
            "n_vizinhos": 0,
            "mediana_brl": 0.0,
            "q1_brl": 0.0,
            "q3_brl": 0.0,
            "iqr_brl": 0.0,
            "min_brl": 0.0,
            "max_brl": 0.0,
            "classificacao": "Sem referência",
            "desvio_pct_mediana": None,
        }
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    iqr = float(q3 - q1)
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
        "n_vizinhos": int(len(arr)),
        "mediana_brl": round(float(med), 2),
        "q1_brl": round(float(q1), 2),
        "q3_brl": round(float(q3), 2),
        "iqr_brl": round(iqr, 2),
        "min_brl": round(float(arr.min()), 2),
        "max_brl": round(float(arr.max()), 2),
        "classificacao": classif,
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
) -> str:
    """Gera justificativa clara em português ('Por que este look funciona?') baseada nas 4 caixas."""
    occ_lbl = OCCASION_LABELS_PT.get(occasion, occasion)
    cat_lbl = CATEGORY_LABELS_PT.get(query_category, query_category).lower()
    cor_lbl = str(query_color or "neutra").replace("_", " ")
    style_lbl = STYLE_LABELS_PT.get(query_style, query_style)

    harmonies = [str(it.get("harmony_label") or "Neutra Versátil") for it in look_principal.values()]
    dom_harmony = max(set(harmonies), key=harmonies.count) if harmonies else "Neutra Versátil"

    comp_colors = [str(it.get("cor_dominante") or "").replace("_", " ") for it in look_principal.values()]
    comp_colors_uniq = list(dict.fromkeys([c for c in comp_colors if c]))
    paleta_txt = ", ".join(comp_colors_uniq[:3]) if comp_colors_uniq else "tons neutros"

    parts = [
        f"A peça-âncora ({cat_lbl} em tom {cor_lbl}, perfil {style_lbl}) foi harmonizada para a ocasião {occ_lbl}.",
        f"As 3 caixas complementares constroem uma paleta {dom_harmony.lower()} ({paleta_txt}), equilibrando contraste visual e coerência estética dos pés à cabeça.",
    ]
    if text_adjustment.strip():
        parts.append(
            f"O ajuste multimodal (\"{text_adjustment.strip()}\") reorientou o Fashion-CLIP para silhuetas alinhadas ao pedido."
        )
    else:
        parts.append(
            "A seleção aplica diversidade MMR com 3 opções distintas por caixa."
        )
    return " ".join(parts)


class FashionVisualRecommender:
    """Motor unificado V2 de Consultoria de Estilo Visual, Manequim em 4 Caixas e Busca Foto+Texto."""

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        clip_embeddings: np.ndarray,
        hsv_descriptors: np.ndarray | None = None,
        faiss_index: Any = None,
        source_mode: str = "full_local",
    ) -> None:
        self.df = catalog_df.reset_index(drop=True).copy()
        if "ocasiao_base" not in self.df.columns:
            self.df["ocasiao_base"] = "casual_dia"
        if "fonte_dados" not in self.df.columns:
            self.df["fonte_dados"] = "webscraping_br"
        if "img_b64" not in self.df.columns:
            self.df["img_b64"] = ""

        self.clip_embs = self._l2_normalize(np.asarray(clip_embeddings, dtype=np.float32))
        self.hsv_embs = (
            self._l2_normalize(np.asarray(hsv_descriptors, dtype=np.float32))
            if hsv_descriptors is not None
            else None
        )
        self.source_mode = source_mode
        self._id_to_pos = {str(iid): i for i, iid in enumerate(self.df["item_id"])}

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
        """Carrega índice completo local (~7.000 peças) ou pacote leve Cloud (1.000 peças, < 1,8 MB)."""
        # 1. Tenta modo local completo (~7.000 peças em catalogo_completo.parquet ou arquivo explícito)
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

        # 2. Fallback automático para Cloud (Streamlit Community Cloud / Hugging Face Spaces)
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

        raise FileNotFoundError(
            "Nenhum índice de embeddings encontrado. Execute 'python -m src.embeddings' primeiro."
        )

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
        composed_query_vec: np.ndarray | None = None,
        text_adjustment: str = "",
        n_alternatives: int = 3,
        lambda_mmr: float = 0.72,
        exclude_item_id: str | None = None,
    ) -> dict[str, Any]:
        """Monta Look Completo em 4 Caixas com ocasião zero-shot, Foto+Texto, cor, gênero e MMR."""
        active_vec = composed_query_vec if composed_query_vec is not None else query_clip_vec
        q_c = np.asarray(active_vec, dtype=np.float32).reshape(-1)
        q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-12)

        all_clip_sim = (self.clip_embs @ q_c).astype(np.float64)
        c_min, c_max = float(all_clip_sim.min()), float(all_clip_sim.max())
        clip_norm = (all_clip_sim - c_min) / max(c_max - c_min, 1e-6)

        # Afinidade zero-shot de ocasião no espaço Fashion-CLIP (quando occasion_vec é fornecido)
        if occasion_vec is not None:
            o_v = np.asarray(occasion_vec, dtype=np.float32).reshape(-1)
            o_v = o_v / max(float(np.linalg.norm(o_v)), 1e-12)
            raw_occ = (self.clip_embs @ o_v).astype(np.float64)
            o_min, o_max = float(raw_occ.min()), float(raw_occ.max())
            occ_clip_norm = (raw_occ - o_min) / max(o_max - o_min, 1e-6)
        else:
            occ_clip_norm = None

        allowed_genders = _compatible_genders(query_gender)
        comp_categories = [c for c in CATEGORIES if c != query_category]

        look_principal: dict[str, dict[str, Any]] = {}
        alternativas: dict[str, list[dict[str, Any]]] = {}

        for cat in comp_categories:
            mask = (self.df["categoria"].to_numpy() == cat) & (
                self.df["genero_alvo"].isin(allowed_genders).to_numpy()
            )
            # Higiene semântica para a caixa Acessório: evita peças de vestuário com palavra ambígua no título (ex.: 'Blusa Lenço')
            if cat == "acessorio":
                low_titles = self.df["titulo"].astype(str).str.lower()
                non_garment = ~low_titles.str.contains(
                    r"\b(?:camiseta|blusa|camisa|vestido|calca|calça|short|bermuda|saia|jaqueta|casaco|moletom)\b",
                    regex=True,
                )
                if (mask & non_garment.to_numpy()).sum() >= n_alternatives:
                    mask &= non_garment.to_numpy()
            if exclude_item_id and exclude_item_id in self._id_to_pos:
                mask[self._id_to_pos[exclude_item_id]] = False

            cand_idx = np.flatnonzero(mask)
            if len(cand_idx) == 0:
                mask = self.df["categoria"].to_numpy() == cat
                if exclude_item_id and exclude_item_id in self._id_to_pos:
                    mask[self._id_to_pos[exclude_item_id]] = False
                cand_idx = np.flatnonzero(mask)
            if len(cand_idx) == 0:
                alternativas[cat] = []
                continue

            # Pré-filtro rápido dos top-180 candidatos por afinidade visual + ocasião para manter baixa latência em 7k itens
            if len(cand_idx) > 180:
                quick_s = clip_norm[cand_idx] + (0.55 * occ_clip_norm[cand_idx] if occ_clip_norm is not None else 0.0)
                top_local = np.argsort(-quick_s)[:180]
                cand_idx = cand_idx[top_local]

            rel_scores = np.zeros(len(cand_idx), dtype=np.float64)
            harmony_labels: list[str] = []
            harmony_vals: list[float] = []
            style_vals: list[float] = []
            occ_vals: list[float] = []

            for i_pos, global_i in enumerate(cand_idx):
                row = self.df.iloc[int(global_i)]
                h_score, h_lbl = color_harmony_score(query_color, str(row["cor_dominante"]))
                st_score = style_compatibility_score(query_style, str(row["estilo"]))
                o_prior = occasion_prior_score(
                    occasion,
                    str(row["estilo"]),
                    str(row.get("ocasiao_base") or ""),
                )
                if occ_clip_norm is not None:
                    o_score = 0.65 * float(occ_clip_norm[int(global_i)]) + 0.35 * o_prior
                else:
                    o_score = o_prior

                rel = (
                    0.38 * float(clip_norm[int(global_i)])
                    + 0.24 * o_score
                    + 0.16 * st_score
                    + 0.22 * h_score
                )
                rel_scores[i_pos] = rel
                harmony_labels.append(h_lbl)
                harmony_vals.append(h_score)
                style_vals.append(st_score)
                occ_vals.append(o_score)

            # Seleção MMR garantindo 3 opções visualmente distintas por caixa do manequim
            pool_order = np.argsort(-rel_scores)[: min(45, len(cand_idx))]
            selected_local: list[int] = []
            selected_global: list[int] = []

            for _ in range(min(n_alternatives, len(pool_order))):
                best_mmr = -1e9
                best_loc = -1
                for loc_i in pool_order:
                    if int(loc_i) in selected_local:
                        continue
                    g_i = int(cand_idx[int(loc_i)])
                    if not selected_global:
                        mmr_val = float(rel_scores[int(loc_i)])
                    else:
                        sims_to_sel = self.clip_embs[selected_global] @ self.clip_embs[g_i]
                        same_sub_pen = 0.06 if any(
                            self.df.iloc[sg]["subcategoria"] == self.df.iloc[g_i]["subcategoria"]
                            and self.df.iloc[sg]["cor_dominante"] == self.df.iloc[g_i]["cor_dominante"]
                            for sg in selected_global
                        ) else 0.0
                        mmr_val = (
                            lambda_mmr * float(rel_scores[int(loc_i)])
                            - (1.0 - lambda_mmr) * float(np.max(sims_to_sel))
                            - same_sub_pen
                        )
                    if mmr_val > best_mmr:
                        best_mmr = mmr_val
                        best_loc = int(loc_i)

                if best_loc >= 0:
                    selected_local.append(best_loc)
                    selected_global.append(int(cand_idx[best_loc]))

            slot_items: list[dict[str, Any]] = []
            for rank_alt, loc_i in enumerate(selected_local, start=1):
                g_i = int(cand_idx[loc_i])
                rec = self.df.iloc[g_i].to_dict()
                rec["rank_alternativa"] = rank_alt
                rec["compatibility_score"] = round(float(rel_scores[loc_i]), 4)
                rec["harmony_score"] = round(float(harmony_vals[loc_i]), 4)
                rec["harmony_label"] = harmony_labels[loc_i]
                rec["style_score"] = round(float(style_vals[loc_i]), 4)
                rec["occasion_score"] = round(float(occ_vals[loc_i]), 4)
                slot_items.append(rec)

            alternativas[cat] = slot_items
            if slot_items:
                look_principal[cat] = slot_items[0]

        mean_harmony = round(
            float(np.mean([it["harmony_score"] for it in look_principal.values()])) if look_principal else 0.0,
            4,
        )
        mean_style = round(
            float(np.mean([it["style_score"] for it in look_principal.values()])) if look_principal else 0.0,
            4,
        )
        mean_occ = round(
            float(np.mean([it["occasion_score"] for it in look_principal.values()])) if look_principal else 0.0,
            4,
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
        )

        return {
            "query_category": query_category,
            "query_style": query_style,
            "query_color": query_color,
            "query_gender": query_gender,
            "occasion": occasion,
            "occasion_label": OCCASION_LABELS_PT.get(occasion, occasion),
            "text_adjustment": text_adjustment,
            "look_principal": look_principal,
            "alternativas_por_categoria": alternativas,
            "paleta_complementos_hex": list(dict.fromkeys(paleta_hex)),
            "harmonia_cromatica_media": mean_harmony,
            "coerencia_estilo_media": mean_style,
            "coerencia_ocasiao_media": mean_occ,
            "explicacao_look": explanation,
        }
