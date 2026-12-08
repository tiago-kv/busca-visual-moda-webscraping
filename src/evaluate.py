"""Benchmark offline rigoroso do motor multimodal (Retrieval, Zero-Shot, Preço e Look).

Responde às 3 perguntas de negócio/produto:
1. HSV Baseline vs Fashion-CLIP Visual vs Híbrido sob augmentations realistas de foto de celular
   (Recall@1, Recall@5, MRR@5, NDCG@5 + Category Precision@5);
2. Cold Start & Complete o Look: acurácia zero-shot de categoria (matriz 4x4) + coerência
   cromática, de estilo, de gênero e diversidade multi-loja dos looks gerados;
3. Inteligência de Preço Visual: erro percentual mediano (MdAPE), correlação de Spearman e
   cobertura do IQR da vizinhança visual vs mediana global da categoria.

Uso:
    python -m src.evaluate
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from scipy.stats import spearmanr

from src.config import (
    CATALOG_PARQUET,
    CATEGORIES,
    EVAL_METRICS_JSON,
    PROJECT_ROOT,
    RANDOM_STATE,
)
from src.embeddings import FashionCLIPEmbedder, HSVColorDescriptor
from src.recommender import FashionVisualRecommender
from src.scrape_catalog import extract_color_palette


def simulate_phone_photo(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Aplica augmentations realistas simulando foto tirada com celular em ambiente real."""
    rgb = img.convert("RGB")
    w, h = rgb.size

    # 1. Recorte aleatório (76% a 88%) simulando enquadramento imperfeito
    crop_frac = float(rng.uniform(0.76, 0.88))
    nw, nh = max(32, int(w * crop_frac)), max(32, int(h * crop_frac))
    left = int(rng.integers(0, max(1, w - nw + 1)))
    top = int(rng.integers(0, max(1, h - nh + 1)))
    aug = rgb.crop((left, top, left + nw, top + nh))

    # 2. Rotação leve (-12° a +12°) com preenchimento neutro
    angle = float(rng.uniform(-12.0, 12.0))
    aug = aug.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(242, 242, 242))

    # 3. Variação de iluminação, contraste e saturação
    aug = ImageEnhance.Brightness(aug).enhance(float(rng.uniform(0.80, 1.22)))
    aug = ImageEnhance.Contrast(aug).enhance(float(rng.uniform(0.82, 1.20)))
    aug = ImageEnhance.Color(aug).enhance(float(rng.uniform(0.82, 1.22)))

    # 4. Leve desfoque de câmera de celular
    if float(rng.random()) < 0.65:
        aug = aug.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 0.9))))

    return aug.resize((224, 224), Image.Resampling.LANCZOS)


def _rank_metrics_single(returned_ids: list[str], target_id: str, k: int = 5) -> dict[str, float]:
    top = returned_ids[:k]
    r1 = 1.0 if (len(top) >= 1 and top[0] == target_id) else 0.0
    rk = 1.0 if target_id in top else 0.0
    mrr = 0.0
    ndcg = 0.0
    for pos, iid in enumerate(top, start=1):
        if iid == target_id:
            mrr = 1.0 / pos
            ndcg = 1.0 / math.log2(pos + 1.0)
            break
    return {"recall_at_1": r1, "recall_at_5": rk, "mrr_at_5": mrr, "ndcg_at_5": ndcg}


def run_visual_evaluation(
    n_eval_retrieval: int = 160,
    n_eval_price: int = 300,
    n_eval_looks: int = 120,
    out_json: Path = EVAL_METRICS_JSON,
) -> dict[str, Any]:
    """Executa benchmark completo e salva reports/visual_eval_metrics.json."""
    rng = np.random.default_rng(RANDOM_STATE)
    rec = FashionVisualRecommender.load_from_disk(CATALOG_PARQUET)
    df = rec.df
    clip_emb = FashionCLIPEmbedder()
    hsv_desc = HSVColorDescriptor()

    # Seleciona amostra estratificada por categoria com miniaturas locais válidas
    valid_mask = [bool((PROJECT_ROOT / str(p)).exists()) for p in df["thumb_relpath"]]
    valid_df = df[valid_mask].copy()

    per_cat = max(10, n_eval_retrieval // len(CATEGORIES))
    eval_indices: list[int] = []
    for cat in CATEGORIES:
        c_idx = valid_df[valid_df["categoria"] == cat].index.to_numpy()
        if len(c_idx) > 0:
            take = min(len(c_idx), per_cat)
            eval_indices.extend(rng.choice(c_idx, size=take, replace=False).tolist())
    eval_indices = sorted(set(eval_indices))

    # Gera fotos augmentadas simulando celular e extrai embeddings + zero-shot em lote
    aug_imgs: list[Image.Image] = []
    aug_colors: list[str] = []
    for idx in eval_indices:
        orig_img = Image.open(PROJECT_ROOT / str(df.iloc[idx]["thumb_relpath"])).convert("RGB")
        aug = simulate_phone_photo(orig_img, rng)
        aug_imgs.append(aug)
        cor, _, _ = extract_color_palette(aug)
        aug_colors.append(cor)

    aug_clip_vecs = clip_emb.encode_images(aug_imgs, batch_size=32)
    aug_hsv_vecs = hsv_desc.encode_images(aug_imgs)

    # 1. Benchmark de Retrieval sob Foto de Celular (HSV vs CLIP vs Híbrido) + Zero-Shot
    modes = ("hsv", "clip", "hybrid")
    mode_accum: dict[str, list[dict[str, float]]] = {m: [] for m in modes}
    cat_prec_accum: dict[str, list[float]] = {m: [] for m in modes}
    zs_true: list[str] = []
    zs_pred: list[str] = []
    error_examples: list[dict[str, Any]] = []
    win_examples: list[dict[str, Any]] = []

    for pos, idx in enumerate(eval_indices):
        row = df.iloc[idx]
        target_id = str(row["item_id"])
        true_cat = str(row["categoria"])
        q_clip = aug_clip_vecs[pos]
        q_hsv = aug_hsv_vecs[pos]
        q_col = aug_colors[pos]

        zs = clip_emb.predict_zero_shot_from_vec(q_clip)
        pred_cat = zs["categoria_detectada"]
        zs_true.append(true_cat)
        zs_pred.append(pred_cat)

        per_mode_top1: dict[str, str] = {}
        for mode in modes:
            res = rec.search_similar(
                query_clip_vec=q_clip,
                query_hsv_vec=q_hsv,
                query_color=q_col,
                query_category=pred_cat,
                top_k=5,
                mode=mode,
                exclude_item_id=None,
            )
            ret_ids = [it["item_id"] for it in res["items"]]
            m = _rank_metrics_single(ret_ids, target_id, k=5)
            mode_accum[mode].append(m)
            per_mode_top1[mode] = ret_ids[0] if ret_ids else ""

            # Consistência de categoria nos vizinhos excluindo o próprio item
            res_ex = rec.search_similar(
                query_clip_vec=q_clip,
                query_hsv_vec=q_hsv,
                query_color=q_col,
                query_category=pred_cat,
                top_k=5,
                mode=mode,
                exclude_item_id=target_id,
            )
            c_hits = [1.0 if it["categoria"] == true_cat else 0.0 for it in res_ex["items"]]
            cat_prec_accum[mode].append(float(np.mean(c_hits)) if c_hits else 0.0)

        # Registra casos ilustrativos para análise visual de acertos e erros (Figura 06)
        if per_mode_top1["clip"] == target_id and per_mode_top1["hsv"] != target_id and len(win_examples) < 6:
            win_examples.append(
                {
                    "query_item_id": target_id,
                    "categoria": true_cat,
                    "hsv_top1_id": per_mode_top1["hsv"],
                    "clip_top1_id": per_mode_top1["clip"],
                }
            )
        if per_mode_top1["clip"] != target_id and len(error_examples) < 6:
            error_examples.append(
                {
                    "query_item_id": target_id,
                    "categoria": true_cat,
                    "hsv_top1_id": per_mode_top1["hsv"],
                    "clip_top1_id": per_mode_top1["clip"],
                }
            )

    retrieval_summary = []
    for mode in modes:
        lst = mode_accum[mode]
        retrieval_summary.append(
            {
                "modo": mode,
                "recall_at_1": round(float(np.mean([x["recall_at_1"] for x in lst])), 4),
                "recall_at_5": round(float(np.mean([x["recall_at_5"] for x in lst])), 4),
                "mrr_at_5": round(float(np.mean([x["mrr_at_5"] for x in lst])), 4),
                "ndcg_at_5": round(float(np.mean([x["ndcg_at_5"] for x in lst])), 4),
                "category_precision_at_5": round(float(np.mean(cat_prec_accum[mode])), 4),
            }
        )

    # Matriz de confusão Zero-Shot Fashion-CLIP (4x4)
    cm = {t: {p: 0 for p in CATEGORIES} for t in CATEGORIES}
    for t, p in zip(zs_true, zs_pred):
        cm[t][p] += 1
    zs_acc = sum(1 for t, p in zip(zs_true, zs_pred) if t == p) / max(1, len(zs_true))

    # 2. Avaliação de Inteligência de Preço Visual (Leave-One-Out em n_eval_price itens)
    price_indices = rng.choice(len(df), size=min(n_eval_price, len(df)), replace=False)
    global_cat_med = df.groupby("categoria")["preco_brl"].median().to_dict()

    actual_prices: list[float] = []
    pred_visual_prices: list[float] = []
    pred_baseline_prices: list[float] = []
    iqr_hits: list[int] = []
    price_records: list[dict[str, Any]] = []

    for idx in price_indices:
        row = df.iloc[int(idx)]
        iid = str(row["item_id"])
        cat = str(row["categoria"])
        p_real = float(row["preco_brl"])

        res = rec.search_similar(
            query_clip_vec=rec.clip_embs[int(idx)],
            top_k=10,
            mode="clip",
            exclude_item_id=iid,
            query_price=p_real,
            category_filter=cat,
        )
        diag = res["price_diagnosis"]
        if diag["n_vizinhos"] < 3:
            continue

        p_vis = float(diag["mediana_brl"])
        p_base = float(global_cat_med.get(cat, p_vis))
        actual_prices.append(p_real)
        pred_visual_prices.append(p_vis)
        pred_baseline_prices.append(p_base)
        in_iqr = 1 if (diag["q1_brl"] <= p_real <= diag["q3_brl"]) else 0
        iqr_hits.append(in_iqr)
        price_records.append(
            {
                "categoria": cat,
                "loja": str(row["loja"]),
                "preco_real": p_real,
                "mediana_visual": p_vis,
                "mediana_global_cat": p_base,
                "ape_visual_pct": abs(p_real - p_vis) / max(p_real, 1.0) * 100.0,
                "ape_baseline_pct": abs(p_real - p_base) / max(p_real, 1.0) * 100.0,
                "classificacao": diag["classificacao"],
            }
        )

    pr_df = pd.DataFrame(price_records)
    per_cat_price = []
    for cat in CATEGORIES:
        sub = pr_df[pr_df["categoria"] == cat]
        if len(sub):
            per_cat_price.append(
                {
                    "categoria": cat,
                    "n": int(len(sub)),
                    "mdape_visual_pct": round(float(sub["ape_visual_pct"].median()), 2),
                    "mdape_baseline_cat_pct": round(float(sub["ape_baseline_pct"].median()), 2),
                }
            )

    price_eval = {
        "n_avaliados": int(len(pr_df)),
        "mdape_visual_clip_pct": round(float(pr_df["ape_visual_pct"].median()), 2),
        "mdape_baseline_categoria_pct": round(float(pr_df["ape_baseline_pct"].median()), 2),
        "spearman_r_visual": round(float(spearmanr(actual_prices, pred_visual_prices).statistic), 4),
        "spearman_r_baseline": round(float(spearmanr(actual_prices, pred_baseline_prices).statistic), 4),
        "cobertura_iqr_pct": round(float(np.mean(iqr_hits)) * 100.0, 2),
        "por_categoria": per_cat_price,
        "amostra_pontos": pr_df[["categoria", "preco_real", "mediana_visual"]].head(180).round(2).to_dict(orient="records"),
    }

    # 3. Avaliação de Coerência do Motor "Complete o Look"
    look_indices = rng.choice(len(df), size=min(n_eval_looks, len(df)), replace=False)
    harmonies: list[float] = []
    styles_coh: list[float] = []
    gender_ok: list[float] = []
    multi_store: list[float] = []
    slot_fill: list[float] = []
    total_prices: list[float] = []

    for idx in look_indices:
        row = df.iloc[int(idx)]
        q_cat = str(row["categoria"])
        q_gen = str(row["genero_alvo"])
        look = rec.complete_the_look(
            query_clip_vec=rec.clip_embs[int(idx)],
            query_category=q_cat,
            query_style=str(row["estilo"]),
            query_color=str(row["cor_dominante"]),
            query_gender=q_gen,
            exclude_item_id=str(row["item_id"]),
        )
        lp = look["look_principal"]
        slot_fill.append(len(lp) / 3.0)
        harmonies.append(look["harmonia_cromatica_media"])
        styles_coh.append(look["coerencia_estilo_media"])
        total_prices.append(look["preco_total_complemento_brl"])

        # Verifica coerência de gênero em todos os itens recomendados
        allowed = {"masculino", "unissex"} if q_gen == "masculino" else ({"feminino", "unissex"} if q_gen == "feminino" else {"masculino", "feminino", "unissex"})
        g_match = all(it["genero_alvo"] in allowed for it in lp.values()) if lp else False
        gender_ok.append(1.0 if g_match else 0.0)

        stores_used = {str(row["loja"])} | {str(it["loja"]) for it in lp.values()}
        multi_store.append(1.0 if len(stores_used) >= 2 else 0.0)

    look_eval = {
        "n_looks_avaliados": int(len(look_indices)),
        "preenchimento_3_slots_pct": round(float(np.mean(slot_fill)) * 100.0, 2),
        "coerencia_genero_pct": round(float(np.mean(gender_ok)) * 100.0, 2),
        "harmonia_cromatica_media": round(float(np.mean(harmonies)), 4),
        "coerencia_estilo_media": round(float(np.mean(styles_coh)), 4),
        "diversidade_multi_loja_pct": round(float(np.mean(multi_store)) * 100.0, 2),
        "preco_mediano_complemento_brl": round(float(np.median(total_prices)), 2),
    }

    payload = {
        "protocolo": {
            "n_queries_augmentadas_celular": int(len(eval_indices)),
            "n_itens_catalogo": int(len(df)),
            "source_mode": rec.source_mode,
        },
        "retrieval_benchmark": retrieval_summary,
        "zero_shot_categoria": {
            "acuracia_geral": round(float(zs_acc), 4),
            "matriz_confusao": cm,
        },
        "price_intelligence": price_eval,
        "complete_the_look_coherence": look_eval,
        "casos_visuais": {
            "clip_venceu_hsv": win_examples,
            "erros_clip_top1": error_examples,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_visual_evaluation()
    print("=== RETRIEVAL BENCHMARK (AUGMENTATIONS FOTO DE CELULAR) ===")
    for r in res["retrieval_benchmark"]:
        print(r)
    print(f"\nZero-Shot Categoria Acurácia: {res['zero_shot_categoria']['acuracia_geral']*100:.1f}%")
    print(
        f"Preço Visual MdAPE: {res['price_intelligence']['mdape_visual_clip_pct']:.1f}% "
        f"(vs Baseline Categoria {res['price_intelligence']['mdape_baseline_categoria_pct']:.1f}%) | "
        f"Spearman r={res['price_intelligence']['spearman_r_visual']}"
    )
    print("Complete o Look:", res["complete_the_look_coherence"])
    print(f"\nSalvo em: {EVAL_METRICS_JSON.relative_to(PROJECT_ROOT).as_posix()}")
