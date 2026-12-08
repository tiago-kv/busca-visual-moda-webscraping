"""Motores de Recomendação Multimodal: Similaridade + Preço Justo e Complete o Look.

Implementa:
1. ``search_similar``: busca vetorial FAISS (CLIP / HSV / Híbrido) + diagnóstico de preço
   via Mediana e IQR da vizinhança visual (*Abaixo da média*, *Preço justo*, *Acima da média*);
2. ``complete_the_look``: recomendação complementar entre categorias combinando afinidade
   Fashion-CLIP, compatibilidade de estilo, coerência de gênero, harmonia cromática,
   diversidade MMR e teto opcional de orçamento (R$), retornando Look Principal + até 3 alternativas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CATALOG_PARQUET,
    CATEGORIES,
    DEMO_EMBEDDINGS_NPZ,
    FULL_EMBEDDINGS_NPY,
    FULL_FAISS_INDEX,
    FULL_HSV_NPY,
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

SOFT_COMPLEMENT_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"azul_marinho", "marrom_caramelo"}),
        frozenset({"azul_marinho", "bege_nude"}),
        frozenset({"azul_claro", "bege_nude"}),
        frozenset({"verde", "bege_nude"}),
        frozenset({"verde", "marrom_caramelo"}),
        frozenset({"vermelho_vinho", "azul_marinho"}),
        frozenset({"rosa", "azul_claro"}),
        frozenset({"roxo_lilas", "cinza"}),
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
        "alfaiataria_social": 0.85,
    },
    "minimalista_tech": {
        "basico_casual": 0.90,
        "smart_casual": 0.94,
        "minimalista_tech": 1.00,
        "esportivo": 0.78,
        "estampado_resort": 0.58,
        "alfaiataria_social": 0.82,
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
        "alfaiataria_social": 0.78,
    },
    "alfaiataria_social": {
        "basico_casual": 0.68,
        "smart_casual": 0.88,
        "minimalista_tech": 0.84,
        "esportivo": 0.35,
        "estampado_resort": 0.74,
        "alfaiataria_social": 1.00,
    },
}


def color_harmony_score(color_a: str, color_b: str) -> tuple[float, str]:
    """Retorna (score [0, 1], rótulo de harmonia cromática) entre duas cores de moda."""
    ca = str(color_a or "preto").strip().lower()
    cb = str(color_b or "preto").strip().lower()
    if ca == cb:
        return (0.93, "Tom sobre Tom") if ca in NEUTRAL_COLORS else (0.78, "Monocromático")
    pair = frozenset({ca, cb})
    if ca in NEUTRAL_COLORS and cb in NEUTRAL_COLORS:
        return 0.95, "Base Neutra Elegante"
    if ca in NEUTRAL_COLORS or cb in NEUTRAL_COLORS:
        return 0.90, "Neutro + Ponto de Cor"
    if pair in ANALOGOUS_PAIRS:
        return 0.88, "Harmonia Análoga"
    if pair in SOFT_COMPLEMENT_PAIRS:
        return 0.85, "Contraste Equilibrado"
    if pair in HIGH_CLASH_PAIRS:
        return 0.42, "Alto Contraste"
    return 0.68, "Combinação Livre"


def style_compatibility_score(style_a: str, style_b: str) -> float:
    """Compatibilidade de estilo/ocasião entre peça de entrada e candidata complementar."""
    row = STYLE_AFFINITY.get(style_a)
    if row is None:
        return 0.75
    return float(row.get(style_b, 0.70))


def diagnose_price(neighbor_prices: list[float] | np.ndarray, query_price: float | None = None) -> dict[str, Any]:
    """Calcula faixa de preço justa (Mediana e IQR) dos vizinhos visuais e classifica a oferta."""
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
    # Margem mínima de 10% quando os vizinhos tiverem preços idênticos (IQR=0)
    low_bound = min(float(q1), float(med) * 0.90)
    high_bound = max(float(q3), float(med) * 1.10)

    classif = "Referência de mercado calculada"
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


class FashionVisualRecommender:
    """Motor unificado de Similaridade Visual, Preço Justo e Complete o Look."""

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        clip_embeddings: np.ndarray,
        hsv_descriptors: np.ndarray | None = None,
        faiss_index: Any = None,
        source_mode: str = "full_local",
    ) -> None:
        self.df = catalog_df.reset_index(drop=True).copy()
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
        catalog_parquet: Path = CATALOG_PARQUET,
        full_emb_path: Path = FULL_EMBEDDINGS_NPY,
        full_hsv_path: Path = FULL_HSV_NPY,
        full_faiss_path: Path = FULL_FAISS_INDEX,
        demo_npz_path: Path = DEMO_EMBEDDINGS_NPZ,
    ) -> "FashionVisualRecommender":
        """Carrega índice completo local se existir; caso contrário usa amostra leve cloud (<1 MB)."""
        full_df = pd.read_parquet(catalog_parquet)

        if full_emb_path.exists():
            clip_arr = np.load(full_emb_path).astype(np.float32)
            if len(clip_arr) == len(full_df):
                hsv_arr = np.load(full_hsv_path).astype(np.float32) if full_hsv_path.exists() else None
                f_idx = faiss.read_index(str(full_faiss_path)) if (_FAISS_AVAILABLE and full_faiss_path.exists()) else None
                return cls(full_df, clip_arr, hsv_arr, faiss_index=f_idx, source_mode="full_local")

        if demo_npz_path.exists():
            npz = np.load(demo_npz_path, allow_pickle=False)
            demo_ids = [str(x) for x in npz["item_ids"].tolist()]
            id_set = set(demo_ids)
            sub = full_df[full_df["item_id"].isin(id_set)].set_index("item_id").loc[demo_ids].reset_index()
            clip_arr = npz["clip_f16"].astype(np.float32)
            hsv_arr = npz["hsv_f16"].astype(np.float32) if "hsv_f16" in npz else None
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
    ) -> dict[str, Any]:
        """Recupera Top-K itens mais similares e calcula diagnóstico de preço (Mediana/IQR)."""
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
                # Combina semântica multimodal CLIP + histograma HSV + bônus leve de cor/categoria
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

        valid_idx = np.flatnonzero(mask)
        if len(valid_idx) == 0:
            return {"items": [], "price_diagnosis": diagnose_price([], query_price)}

        order = valid_idx[np.argsort(-scores[valid_idx])][:top_k]
        results: list[dict[str, Any]] = []
        neighbor_prices: list[float] = []

        for rank, idx in enumerate(order, start=1):
            row = self.df.iloc[int(idx)].to_dict()
            row["rank"] = rank
            row["similarity_score"] = round(float(scores[int(idx)]), 4)
            results.append(row)
            neighbor_prices.append(float(row["preco_brl"]))

        # Para diagnóstico de preço mais robusto, usa até 10 vizinhos mais próximos da mesma categoria
        diag_k = min(10, len(valid_idx))
        diag_order = valid_idx[np.argsort(-scores[valid_idx])][:diag_k]
        diag_prices = self.df.iloc[diag_order]["preco_brl"].to_numpy(dtype=np.float64)
        price_diag = diagnose_price(diag_prices, query_price=query_price)

        return {
            "mode": mode,
            "items": results,
            "price_diagnosis": price_diag,
        }

    def complete_the_look(
        self,
        query_clip_vec: np.ndarray,
        query_category: str,
        query_style: str = "smart_casual",
        query_color: str = "preto",
        query_gender: str = "unissex",
        max_budget_brl: float | None = None,
        n_alternatives: int = 3,
        lambda_mmr: float = 0.72,
        exclude_item_id: str | None = None,
    ) -> dict[str, Any]:
        """Monta Look Completo nas 3 categorias complementares com gênero, estilo, cor, MMR e orçamento."""
        q_c = np.asarray(query_clip_vec, dtype=np.float32).reshape(-1)
        q_c = q_c / max(float(np.linalg.norm(q_c)), 1e-12)
        all_clip_sim = (self.clip_embs @ q_c).astype(np.float64)

        # Normaliza afinidade CLIP em [0, 1] dentro do catálogo para combinar com cor e estilo
        c_min, c_max = float(all_clip_sim.min()), float(all_clip_sim.max())
        clip_norm = (all_clip_sim - c_min) / max(c_max - c_min, 1e-6)

        allowed_genders = _compatible_genders(query_gender)
        comp_categories = [c for c in CATEGORIES if c != query_category]

        # Se orçamento foi especificado, aloca teto orientativo proporcional por categoria complementar
        budget_shares = {"superior": 0.34, "inferior": 0.34, "calcado": 0.42, "acessorio": 0.25}
        total_share = sum(budget_shares[c] for c in comp_categories)

        look_principal: dict[str, dict[str, Any]] = {}
        alternativas: dict[str, list[dict[str, Any]]] = {}

        for cat in comp_categories:
            mask = (self.df["categoria"].to_numpy() == cat) & (
                self.df["genero_alvo"].isin(allowed_genders).to_numpy()
            )
            if exclude_item_id and exclude_item_id in self._id_to_pos:
                mask[self._id_to_pos[exclude_item_id]] = False

            cand_idx = np.flatnonzero(mask)
            if len(cand_idx) == 0:
                # Fallback relaxando gênero caso categoria não tenha itens naquele gênero
                mask = self.df["categoria"].to_numpy() == cat
                cand_idx = np.flatnonzero(mask)
            if len(cand_idx) == 0:
                alternativas[cat] = []
                continue

            # Aplica filtro de orçamento suave por slot quando max_budget_brl é informado
            if max_budget_brl is not None and max_budget_brl > 0:
                slot_cap = max_budget_brl * (budget_shares[cat] / max(total_share, 1e-6)) * 1.25
                within = cand_idx[self.df.iloc[cand_idx]["preco_brl"].to_numpy() <= slot_cap]
                if len(within) >= n_alternatives:
                    cand_idx = within

            # Score composto: afinidade visual CLIP + compatibilidade de estilo + harmonia de cores
            rel_scores = np.zeros(len(cand_idx), dtype=np.float64)
            harmony_labels: list[str] = []
            harmony_vals: list[float] = []
            style_vals: list[float] = []

            for i_pos, global_i in enumerate(cand_idx):
                row = self.df.iloc[int(global_i)]
                h_score, h_lbl = color_harmony_score(query_color, str(row["cor_dominante"]))
                st_score = style_compatibility_score(query_style, str(row["estilo"]))
                rel = 0.42 * float(clip_norm[int(global_i)]) + 0.33 * st_score + 0.25 * h_score
                rel_scores[i_pos] = rel
                harmony_labels.append(h_lbl)
                harmony_vals.append(h_score)
                style_vals.append(st_score)

            # Seleção MMR (Maximal Marginal Relevance) para garantir diversidade entre as 3 alternativas
            pool_order = np.argsort(-rel_scores)[: min(40, len(cand_idx))]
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
                        # Penalidade leve se repetir a mesma loja ou subcategoria para diversificar o lookbook
                        same_store_pen = 0.08 if any(
                            self.df.iloc[sg]["loja"] == self.df.iloc[g_i]["loja"] for sg in selected_global
                        ) else 0.0
                        mmr_val = (
                            lambda_mmr * float(rel_scores[int(loc_i)])
                            - (1.0 - lambda_mmr) * float(np.max(sims_to_sel))
                            - same_store_pen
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
                slot_items.append(rec)

            alternativas[cat] = slot_items
            if slot_items:
                look_principal[cat] = slot_items[0]

        # Se orçamento máximo for estrito e a soma do look principal ultrapassar, tenta trocar por alternativa mais em conta
        if max_budget_brl is not None and max_budget_brl > 0 and look_principal:
            total_cur = sum(float(it["preco_brl"]) for it in look_principal.values())
            if total_cur > max_budget_brl:
                for cat in sorted(look_principal.keys(), key=lambda c: float(look_principal[c]["preco_brl"]), reverse=True):
                    cheapest = min(alternativas[cat], key=lambda x: float(x["preco_brl"]))
                    look_principal[cat] = cheapest
                    total_cur = sum(float(it["preco_brl"]) for it in look_principal.values())
                    if total_cur <= max_budget_brl:
                        break

        total_look_brl = round(sum(float(it["preco_brl"]) for it in look_principal.values()), 2)
        mean_harmony = round(
            float(np.mean([it["harmony_score"] for it in look_principal.values()])) if look_principal else 0.0,
            4,
        )
        mean_style = round(
            float(np.mean([it["style_score"] for it in look_principal.values()])) if look_principal else 0.0,
            4,
        )

        return {
            "query_category": query_category,
            "query_style": query_style,
            "query_color": query_color,
            "query_gender": query_gender,
            "look_principal": look_principal,
            "alternativas_por_categoria": alternativas,
            "preco_total_complemento_brl": total_look_brl,
            "dentro_orcamento": (max_budget_brl is None) or (total_look_brl <= max_budget_brl),
            "harmonia_cromatica_media": mean_harmony,
            "coerencia_estilo_media": mean_style,
        }
