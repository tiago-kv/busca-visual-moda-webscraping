"""Benchmark offline V3 do Consultor de Estilo Visual (7.026 peças + Polyvore Neural Scorer).

Avalia 5 eixos objetivos:
1. Retrieval sob Augmentations de Foto de Celular (HSV vs Fashion-CLIP vs Híbrido);
2. Zero-Shot Multi-Crop (destacando evolução em 'acessorio' + impacto do recorte em 'inferior');
3. Busca Multimodal Composta (Foto + Texto em PT);
4. Qualidade do Manequim Visual em 4 Caixas V3 (150 looks nas 5 ocasiões com Polyvore Neural,
   Prompt Ensemble + Negative Prompting, MMR Multi-Acervo e Re-Harmonização com 2 Peças Travadas);
5. Integração dos resultados do benchmark supervisionado Polyvore Outfits (AUC-ROC / FITB).

Uso:
    python -m src.evaluate
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from src.color_mask import extract_garment_color_palette
from src.config import (
    CATEGORIES,
    EVAL_METRICS_JSON,
    OCCASIONS,
    POLYVORE_META_JSON,
    PROJECT_ROOT,
    RANDOM_STATE,
)
from src.embeddings import FashionCLIPEmbedder, HSVColorDescriptor
from src.lookbook_card import crop_image_margins
from src.recommender import FashionVisualRecommender


def simulate_phone_photo(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Aplica augmentations realistas simulando foto tirada com celular em ambiente real."""
    rgb = img.convert("RGB")
    w, h = rgb.size

    crop_frac = float(rng.uniform(0.76, 0.88))
    nw, nh = max(32, int(w * crop_frac)), max(32, int(h * crop_frac))
    left = int(rng.integers(0, max(1, w - nw + 1)))
    top = int(rng.integers(0, max(1, h - nh + 1)))
    aug = rgb.crop((left, top, left + nw, top + nh))

    angle = float(rng.uniform(-12.0, 12.0))
    aug = aug.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(242, 242, 242))

    aug = ImageEnhance.Brightness(aug).enhance(float(rng.uniform(0.80, 1.22)))
    aug = ImageEnhance.Contrast(aug).enhance(float(rng.uniform(0.82, 1.20)))
    aug = ImageEnhance.Color(aug).enhance(float(rng.uniform(0.82, 1.22)))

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
    n_eval_retrieval: int = 200,
    n_eval_crop: int = 80,
    n_eval_composed: int = 60,
    n_eval_looks: int = 150,
    out_json: Path = EVAL_METRICS_JSON,
) -> dict[str, Any]:
    """Executa benchmark offline V3 completo e salva reports/visual_eval_metrics.json."""
    rng = np.random.default_rng(RANDOM_STATE)
    rec = FashionVisualRecommender.load_from_disk()
    df = rec.df
    clip_emb = FashionCLIPEmbedder()
    hsv_desc = HSVColorDescriptor()

    valid_mask = [bool((PROJECT_ROOT / str(p)).exists()) for p in df["thumb_relpath"]]
    valid_df = df[valid_mask].copy()

    # 1. Benchmark de Retrieval sob Foto de Celular + Zero-Shot Multi-Crop (n = 200)
    per_cat = max(12, n_eval_retrieval // len(CATEGORIES))
    eval_indices: list[int] = []
    for cat in CATEGORIES:
        c_idx = valid_df[valid_df["categoria"] == cat].index.to_numpy()
        if len(c_idx) > 0:
            take = min(len(c_idx), per_cat)
            eval_indices.extend(rng.choice(c_idx, size=take, replace=False).tolist())
    eval_indices = sorted(set(eval_indices))

    aug_imgs: list[Image.Image] = []
    aug_zoom_imgs: list[Image.Image] = []
    aug_colors: list[str] = []
    for idx in eval_indices:
        orig_img = Image.open(PROJECT_ROOT / str(df.iloc[idx]["thumb_relpath"])).convert("RGB")
        aug = simulate_phone_photo(orig_img, rng)
        aug_imgs.append(aug)
        w, h = aug.size
        aug_zoom_imgs.append(aug.crop((int(w * 0.16), int(h * 0.16), int(w * 0.84), int(h * 0.84))))
        cor, _, _ = extract_garment_color_palette(aug)
        aug_colors.append(cor)

    aug_clip_vecs = clip_emb.encode_images(aug_imgs, batch_size=64)
    aug_zoom_vecs = clip_emb.encode_images(aug_zoom_imgs, batch_size=64)
    aug_hsv_vecs = hsv_desc.encode_images(aug_imgs)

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

        # Multi-crop center-zoom zero-shot (V3)
        fused_zs = 0.65 * q_clip + 0.35 * aug_zoom_vecs[pos]
        fused_zs = fused_zs / max(float(np.linalg.norm(fused_zs)), 1e-12)
        zs = clip_emb.predict_zero_shot_from_vec(fused_zs)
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
            mode_accum[mode].append(_rank_metrics_single(ret_ids, target_id, k=5))
            per_mode_top1[mode] = ret_ids[0] if ret_ids else ""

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

        if per_mode_top1["clip"] == target_id and per_mode_top1["hsv"] != target_id and len(win_examples) < 6:
            win_examples.append(
                {"query_item_id": target_id, "categoria": true_cat, "hsv_top1_id": per_mode_top1["hsv"], "clip_top1_id": per_mode_top1["clip"]}
            )
        if per_mode_top1["clip"] != target_id and len(error_examples) < 6:
            error_examples.append(
                {"query_item_id": target_id, "categoria": true_cat, "hsv_top1_id": per_mode_top1["hsv"], "clip_top1_id": per_mode_top1["clip"]}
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

    cm = {t: {p: 0 for p in CATEGORIES} for t in CATEGORIES}
    for t, p in zip(zs_true, zs_pred):
        cm[t][p] += 1
    zs_acc = sum(1 for t, p in zip(zs_true, zs_pred) if t == p) / max(1, len(zs_true))

    # 2. Impacto do Recorte Focado em 'inferior' (n = 80)
    br_inf = valid_df[(valid_df["categoria"] == "inferior") & (valid_df["fonte_dados"] == "webscraping_br")]
    if len(br_inf) < 20:
        br_inf = valid_df[valid_df["categoria"] == "inferior"]
    crop_sample_idx = rng.choice(br_inf.index.to_numpy(), size=min(n_eval_crop, len(br_inf)), replace=False)

    raw_inf_imgs = [Image.open(PROJECT_ROOT / str(df.iloc[int(i)]["thumb_relpath"])).convert("RGB") for i in crop_sample_idx]
    cropped_inf_imgs = [crop_image_margins(im, top_pct=34.0, bottom_pct=4.0, left_pct=12.0, right_pct=12.0) for im in raw_inf_imgs]
    raw_inf_vecs = clip_emb.encode_images(raw_inf_imgs, batch_size=64)
    crop_inf_vecs = clip_emb.encode_images(cropped_inf_imgs, batch_size=64)

    raw_inf_hits = [1.0 if clip_emb.predict_zero_shot_from_vec(v)["categoria_detectada"] == "inferior" else 0.0 for v in raw_inf_vecs]
    crop_inf_hits = [1.0 if clip_emb.predict_zero_shot_from_vec(v)["categoria_detectada"] == "inferior" else 0.0 for v in crop_inf_vecs]
    crop_impact = {
        "n_avaliados_inferior_br": int(len(crop_sample_idx)),
        "acuracia_sem_recorte_pct": round(float(np.mean(raw_inf_hits)) * 100.0, 2),
        "acuracia_com_recorte_focado_pct": round(float(np.mean(crop_inf_hits)) * 100.0, 2),
        "ganho_pp": round((float(np.mean(crop_inf_hits)) - float(np.mean(raw_inf_hits))) * 100.0, 2),
    }

    # 3. Busca Multimodal Composta (Foto + Texto PT)
    directives = [
        ("versão mais social", "trabalho_esporte_fino"),
        ("tons escuros e neutros", "noite_urbano"),
        ("pegada esportiva academia", "esportivo_academia"),
        ("leve para verão praia", "verao_resort"),
    ]
    comp_sample_idx = rng.choice(len(df), size=min(n_eval_composed, len(df)), replace=False)
    comp_results: list[dict[str, Any]] = []
    for directive_pt, target_occ in directives:
        target_occ_vec = clip_emb.get_occasion_embedding(target_occ)
        base_aligns, comp_aligns = [], []
        for idx in comp_sample_idx:
            row = df.iloc[int(idx)]
            iid = str(row["item_id"])
            true_cat = str(row["categoria"])
            v_img = rec.clip_embs[int(idx)]
            v_comp, _ = clip_emb.compose_image_text_embedding(v_img, directive_pt, alpha=0.65)
            rb = rec.search_similar(query_clip_vec=v_img, top_k=5, mode="clip", exclude_item_id=iid, category_filter=true_cat)
            rc = rec.search_similar(query_clip_vec=v_comp, top_k=5, mode="clip", exclude_item_id=iid, category_filter=true_cat)
            bp = [rec._id_to_pos[it["item_id"]] for it in rb["items"]]
            cp = [rec._id_to_pos[it["item_id"]] for it in rc["items"]]
            if bp and cp:
                base_aligns.append(float(np.mean(rec.clip_embs[bp] @ target_occ_vec)))
                comp_aligns.append(float(np.mean(rec.clip_embs[cp] @ target_occ_vec)))
        b_mean = float(np.mean(base_aligns)) if base_aligns else 0.0
        c_mean = float(np.mean(comp_aligns)) if comp_aligns else 0.0
        comp_results.append(
            {
                "ajuste_texto_pt": directive_pt,
                "ocasiao_alvo": target_occ,
                "alinhamento_so_foto": round(b_mean, 4),
                "alinhamento_foto_mais_texto": round(c_mean, 4),
                "ganho_relativo_pct": round(((c_mean - b_mean) / max(abs(b_mean), 1e-6)) * 100.0, 2),
            }
        )
    composed_eval = {
        "n_queries_por_diretiva": int(len(comp_sample_idx)),
        "alpha_padrao": 0.65,
        "ganho_medio_alinhamento_pct": round(float(np.mean([x["ganho_relativo_pct"] for x in comp_results])), 2),
        "por_diretiva": comp_results,
    }

    # 4. Qualidade do Manequim em 4 Caixas V3 (Polyvore Neural + Prompt Ensemble + Negative Prompt + MMR Multi-Acervo)
    look_indices = rng.choice(len(df), size=min(n_eval_looks, len(df)), replace=False)
    occ_pos_vecs = {occ: clip_emb.get_occasion_embedding(occ) for occ in OCCASIONS}
    occ_neg_vecs = {occ: clip_emb.get_occasion_negative_embedding(occ) for occ in OCCASIONS}

    slot_fill, gender_ok, harmonies, styles_coh, occ_coh, pv_coh, multi_source, cross_br_hf = [], [], [], [], [], [], [], []
    sub_divs, col_divs, store_divs = [], [], []
    per_occ_stats: dict[str, list[float]] = {occ: [] for occ in OCCASIONS}

    for k_i, idx in enumerate(look_indices):
        row = df.iloc[int(idx)]
        q_cat = str(row["categoria"])
        q_gen = str(row["genero_alvo"])
        occ_key = OCCASIONS[k_i % len(OCCASIONS)]

        look = rec.complete_the_look(
            query_clip_vec=rec.clip_embs[int(idx)],
            query_category=q_cat,
            query_style=str(row["estilo"]),
            query_color=str(row["cor_dominante"]),
            query_gender=q_gen,
            occasion=occ_key,
            occasion_vec=occ_pos_vecs[occ_key],
            occasion_neg_vec=occ_neg_vecs[occ_key],
            n_alternatives=5,
            exclude_item_id=str(row["item_id"]),
        )
        lp = look["look_principal"]
        slot_fill.append(1.0 if len(lp) == 3 else len(lp) / 3.0)
        harmonies.append(look["harmonia_cromatica_media"])
        styles_coh.append(look["coerencia_estilo_media"])
        occ_coh.append(look["coerencia_ocasiao_media"])
        pv_coh.append(look["compatibilidade_polyvore_media"])
        sub_divs.append(look["media_subcategorias_distintas_por_caixa"])
        col_divs.append(look["media_cores_distintas_por_caixa"])
        store_divs.append(look["media_marcas_distintas_por_caixa"])
        per_occ_stats[occ_key].append(look["coerencia_ocasiao_media"])

        allowed = (
            {"masculino", "unissex"}
            if q_gen == "masculino"
            else ({"feminino", "unissex"} if q_gen == "feminino" else {"masculino", "feminino", "unissex"})
        )
        gender_ok.append(1.0 if (lp and all(it["genero_alvo"] in allowed for it in lp.values())) else 0.0)

        stores_used = {str(row["loja"])} | {str(it["loja"]) for it in lp.values()}
        multi_source.append(1.0 if len(stores_used) >= 2 else 0.0)
        fontes_used = {str(row["fonte_dados"])} | {str(it["fonte_dados"]) for it in lp.values()}
        cross_br_hf.append(1.0 if len(fontes_used) >= 2 else 0.0)

    mannequin_eval = {
        "n_looks_avaliados": int(len(look_indices)),
        "used_neural_polyvore_scorer": bool(rec.compat_scorer is not None),
        "preenchimento_4_caixas_pct": round(float(np.mean(slot_fill)) * 100.0, 2),
        "coerencia_genero_pct": round(float(np.mean(gender_ok)) * 100.0, 2),
        "harmonia_cromatica_media": round(float(np.mean(harmonies)), 4),
        "coerencia_estilo_media": round(float(np.mean(styles_coh)), 4),
        "coerencia_ocasiao_media": round(float(np.mean(occ_coh)), 4),
        "compatibilidade_polyvore_media": round(float(np.mean(pv_coh)), 4),
        "diversidade_multi_acervo_pct": round(float(np.mean(multi_source)) * 100.0, 2),
        "combinacao_br_mais_hf_pct": round(float(np.mean(cross_br_hf)) * 100.0, 2),
        "opcoes_por_caixa": 5,
        "media_subcategorias_distintas_nas_5_opcoes": round(float(np.mean(sub_divs)), 2),
        "media_cores_distintas_nas_5_opcoes": round(float(np.mean(col_divs)), 2),
        "media_marcas_distintas_nas_5_opcoes": round(float(np.mean(store_divs)), 2),
        "coerencia_por_ocasiao": {
            occ: round(float(np.mean(vals)), 4) for occ, vals in per_occ_stats.items() if vals
        },
    }

    polyvore_bench = (
        json.loads(POLYVORE_META_JSON.read_text(encoding="utf-8"))
        if POLYVORE_META_JSON.exists()
        else None
    )

    payload = {
        "versao": "V4_Vitrine_100pct_HD_Polyvore_Neural",
        "protocolo": {
            "n_queries_augmentadas_celular": int(len(eval_indices)),
            "n_itens_catalogo": int(len(df)),
            "pecas_webscraping_br": int((df["fonte_dados"] == "webscraping_br").sum()),
            "total_marcas_br": int(df[df["fonte_dados"] == "webscraping_br"]["loja"].nunique()),
            "pecas_hf_fashion_hd": int(df["fonte_dados"].astype(str).str.startswith("hf_fashion").sum()),
            "taxa_display_eligible_hd_pct": round(float(df["display_eligible"].astype(bool).mean()) * 100.0, 2) if "display_eligible" in df.columns else 100.0,
            "resolucao_mediana_largura_px": int(df["orig_width"].median()) if "orig_width" in df.columns else 800,
            "source_mode": rec.source_mode,
        },
        "retrieval_benchmark": retrieval_summary,
        "zero_shot_categoria": {
            "acuracia_geral": round(float(zs_acc), 4),
            "matriz_confusao": cm,
        },
        "impacto_recorte_inferior": crop_impact,
        "busca_composta_foto_texto": composed_eval,
        "manequim_4_caixas_qualidade": mannequin_eval,
        "polyvore_compatibility_benchmark": polyvore_bench,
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
    print("=== V3 RETRIEVAL BENCHMARK (7.026 PEÇAS) ===")
    for r in res["retrieval_benchmark"]:
        print(r)
    print(f"\nZero-Shot Multi-Crop Acurácia Geral: {res['zero_shot_categoria']['acuracia_geral']*100:.1f}%")
    print("Matriz Zero-Shot:", res["zero_shot_categoria"]["matriz_confusao"])
    print("Impacto do Recorte 'inferior':", res["impacto_recorte_inferior"])
    print("Manequim 4 Caixas V3:", res["manequim_4_caixas_qualidade"])
    print(f"\nSalvo em: {EVAL_METRICS_JSON.relative_to(PROJECT_ROOT).as_posix()}")
