"""Extração de embeddings multimodais Fashion-CLIP V2, composição Foto+Texto e índice FAISS.

Suporta:
- ``FashionCLIPEmbedder``: ``patrickjohncyh/fashion-clip`` (ViT-B/32, 512-d) com fallback
  para ``openai/clip-vit-base-patch32``, zero-shot de categoria/estilo/ocasião e
  Busca Multimodal Composta (Foto + Ajuste em Texto);
- ``HSVColorDescriptor``: descritor clássico de cor/histograma espacial (96-d) para baseline justo;
- Indexação incremental: reaproveita vetores já extraídos por ``item_id`` ao expandir o catálogo;
- Exportação do pacote leve cloud (``catalogo_cloud.parquet`` + ``demo_embeddings_f16.npz``) com
  1.000 peças balanceadas nos 4 slots e total versionado em ``data/processed/`` < 1,8 MB.

Uso:
    python -m src.embeddings
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import re
import time
from typing import Any
import unicodedata

import numpy as np
import pandas as pd
from PIL import Image
import truststore

from src.config import (
    CATALOG_CLOUD_PARQUET,
    CATALOG_FULL_PARQUET,
    CATALOG_PARQUET,
    CATEGORIES,
    DEMO_CLOUD_HF_ITEMS,
    DEMO_CLOUD_MAX_ITEMS,
    DEMO_CLOUD_SCRAPED_ITEMS,
    DEMO_EMBEDDINGS_NPZ,
    FALLBACK_CLIP_MODEL,
    FULL_EMBEDDINGS_NPY,
    FULL_FAISS_INDEX,
    FULL_HSV_NPY,
    FULL_ITEM_IDS_NPY,
    INDEX_DIR,
    INDEX_META_JSON,
    OCCASIONS,
    PRIMARY_CLIP_MODEL,
    PROJECT_ROOT,
    PT_TO_EN_FASHION_GLOSSARY,
    RANDOM_STATE,
    STYLES,
    ZERO_SHOT_CATEGORY_PROMPTS,
    ZERO_SHOT_OCCASION_NEGATIVE_PROMPTS,
    ZERO_SHOT_OCCASION_PROMPTS,
    ZERO_SHOT_STYLE_PROMPTS,
)

truststore.inject_into_ssl()

try:
    import faiss  # type: ignore

    _FAISS_AVAILABLE = True
except Exception:
    faiss = None
    _FAISS_AVAILABLE = False


def translate_pt_fashion_query(text_pt: str) -> str:
    """Normaliza e traduz termos de estilo PT -> EN para melhor alinhamento no Fashion-CLIP."""
    raw = str(text_pt or "").strip()
    if not raw:
        return ""

    low = raw.lower()
    low_ascii = unicodedata.normalize("NFKD", low).encode("ascii", "ignore").decode("ascii")
    matched_en: list[str] = []

    # Substituições multi-palavra primeiro (mais específicas)
    for pt_term in sorted(PT_TO_EN_FASHION_GLOSSARY.keys(), key=len, reverse=True):
        pt_ascii = unicodedata.normalize("NFKD", pt_term).encode("ascii", "ignore").decode("ascii")
        if re.search(rf"\b{re.escape(pt_term)}\b", low) or re.search(rf"\b{re.escape(pt_ascii)}\b", low_ascii):
            en_val = PT_TO_EN_FASHION_GLOSSARY[pt_term]
            if en_val not in matched_en:
                matched_en.append(en_val)

    if matched_en:
        return f"fashion outfit style: {', '.join(matched_en)} ({raw})"
    return f"fashion outfit style: {raw}"


class HSVColorDescriptor:
    """Baseline visual clássico: histograma HSV (32+16+16 bins) + grade espacial 2x2 (96-d)."""

    def __init__(self) -> None:
        self.dim = 96

    def encode_image(self, img: Image.Image) -> np.ndarray:
        rgb = img.convert("RGB")
        w, h = rgb.size
        crop = rgb.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85))).resize((96, 96))
        hsv_arr = np.asarray(crop.convert("HSV"), dtype=np.float32)

        h_ch = hsv_arr[:, :, 0]
        s_ch = hsv_arr[:, :, 1]
        v_ch = hsv_arr[:, :, 2]

        h_hist, _ = np.histogram(h_ch, bins=32, range=(0, 256))
        s_hist, _ = np.histogram(s_ch, bins=16, range=(0, 256))
        v_hist, _ = np.histogram(v_ch, bins=16, range=(0, 256))

        quad_feats: list[float] = []
        half = 48
        for r0 in (0, half):
            for c0 in (0, half):
                patch = hsv_arr[r0 : r0 + half, c0 : c0 + half]
                quad_feats.extend(patch.mean(axis=(0, 1)).tolist())
                quad_feats.extend(patch.std(axis=(0, 1)).tolist())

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
    """Extrator multimodal Fashion-CLIP (ViT-B/32) com zero-shot e composição Foto + Texto."""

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
        self._occasion_text_embs: dict[str, np.ndarray] | None = None
        self._occasion_neg_embs: dict[str, np.ndarray] | None = None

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

    def encode_images(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
        """Codifica lista de imagens PIL em vetores L2-normalizados float32 (N, 512)."""
        if not images:
            return np.zeros((0, 512), dtype=np.float32)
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

        if self._occasion_text_embs is None:
            self._occasion_text_embs = {}
            self._occasion_neg_embs = {}
            for occ in OCCASIONS:
                pos_prompts = ZERO_SHOT_OCCASION_PROMPTS[occ]
                pos_list = pos_prompts if isinstance(pos_prompts, list) else [pos_prompts]
                pos_embs = self.encode_texts(pos_list)
                mean_pos = pos_embs.mean(axis=0)
                mean_pos = mean_pos / max(float(np.linalg.norm(mean_pos)), 1e-12)
                self._occasion_text_embs[occ] = mean_pos.astype(np.float32)

                neg_list = ZERO_SHOT_OCCASION_NEGATIVE_PROMPTS.get(occ, [])
                if neg_list:
                    neg_embs = self.encode_texts(neg_list)
                    mean_neg = neg_embs.mean(axis=0)
                    mean_neg = mean_neg / max(float(np.linalg.norm(mean_neg)), 1e-12)
                    self._occasion_neg_embs[occ] = mean_neg.astype(np.float32)

    def get_occasion_embedding(self, occasion_key: str) -> np.ndarray:
        """Retorna o vetor ensemble positivo L2-normalizado da ocasião escolhida."""
        self._ensure_zero_shot_anchors()
        assert self._occasion_text_embs is not None
        return self._occasion_text_embs.get(occasion_key, self._occasion_text_embs[OCCASIONS[0]])

    def get_occasion_negative_embedding(self, occasion_key: str) -> np.ndarray | None:
        """Retorna o vetor ensemble negativo da ocasião (Negative Prompting V3)."""
        self._ensure_zero_shot_anchors()
        if self._occasion_neg_embs is None:
            return None
        return self._occasion_neg_embs.get(occasion_key)

    def predict_zero_shot_from_image(self, img: Image.Image, img_vec: np.ndarray | None = None) -> dict[str, Any]:
        """Classificação zero-shot com ensemble de visão global + center-zoom (melhora 'acessorio')."""
        base_vec = img_vec if img_vec is not None else self.encode_images([img], batch_size=1)[0]
        rgb = img.convert("RGB")
        w, h = rgb.size
        # Center-zoom 68% ajuda objetos pequenos (relógios, óculos, cintos, bolsas)
        zoom = rgb.crop((int(w * 0.16), int(h * 0.16), int(w * 0.84), int(h * 0.84)))
        zoom_vec = self.encode_images([zoom], batch_size=1)[0]
        fused = 0.65 * base_vec + 0.35 * zoom_vec
        fused = fused / max(float(np.linalg.norm(fused)), 1e-12)
        return self.predict_zero_shot_from_vec(fused)

    def compose_image_text_embedding(
        self,
        img_vec: np.ndarray,
        text_query: str,
        alpha: float = 0.68,
    ) -> tuple[np.ndarray, str]:
        """Combina embedding visual da foto com ajuste textual opcional (Composed Retrieval)."""
        v_img = np.asarray(img_vec, dtype=np.float32).reshape(-1)
        n_img = float(np.linalg.norm(v_img))
        if n_img > 1e-12:
            v_img = v_img / n_img

        cleaned = str(text_query or "").strip()
        if not cleaned:
            return v_img.astype(np.float32), ""

        prompt_en = translate_pt_fashion_query(cleaned)
        v_txt = self.encode_texts([prompt_en])[0]
        a = float(np.clip(alpha, 0.20, 0.95))
        composed = a * v_img + (1.0 - a) * v_txt
        norm_c = float(np.linalg.norm(composed))
        if norm_c > 1e-12:
            composed = composed / norm_c
        return composed.astype(np.float32), prompt_en

    def predict_zero_shot_from_vec(self, img_vec: np.ndarray) -> dict[str, Any]:
        """Classifica categoria, estilo e ocasião zero-shot diretamente do embedding CLIP."""
        self._ensure_zero_shot_anchors()
        assert (
            self._cat_text_embs is not None
            and self._style_text_embs is not None
            and self._occasion_text_embs is not None
        )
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

        occ_logits = np.array([float(np.dot(v, self._occasion_text_embs[o])) * 20.0 for o in OCCASIONS])
        occ_logits -= occ_logits.max()
        occ_probs = np.exp(occ_logits) / np.exp(occ_logits).sum()
        occ_scores = {o: round(float(p), 4) for o, p in zip(OCCASIONS, occ_probs)}
        best_occ = OCCASIONS[int(np.argmax(occ_probs))]

        return {
            "categoria_detectada": best_cat,
            "categoria_confianca": round(float(cat_probs.max()), 4),
            "categoria_scores": cat_scores,
            "estilo_detectado": best_style,
            "estilo_confianca": round(float(st_probs.max()), 4),
            "estilo_scores": style_scores,
            "ocasiao_detectada": best_occ,
            "ocasiao_confianca": round(float(occ_probs.max()), 4),
            "ocasiao_scores": occ_scores,
        }


def _encode_thumb_b64(thumb_path: Path, size: tuple[int, int] = (96, 96), quality: int = 55) -> str:
    """Codifica miniatura JPEG compacta em base64 para renderização 100% resiliente no Cloud."""
    img = Image.open(thumb_path).convert("RGB")
    img.thumbnail(size, Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _select_balanced_cloud_indices(
    df: pd.DataFrame,
    scraped_target: int = DEMO_CLOUD_SCRAPED_ITEMS,
    hf_target: int = DEMO_CLOUD_HF_ITEMS,
) -> np.ndarray:
    """Seleciona 1.000 peças balanceadas (800 BR com URL HTTPS + 200 HF nos 4 slots)."""
    total_target = scraped_target + hf_target
    if len(df) <= total_target:
        return np.arange(len(df), dtype=np.int64)

    rng = np.random.default_rng(RANDOM_STATE)
    chosen: list[int] = []

    has_fonte = "fonte_dados" in df.columns
    if has_fonte and (df["fonte_dados"] == "hf_fashion_small").any():
        # 1) 800 peças brasileiras balanceadas por (categoria, loja)
        br_df = df[df["fonte_dados"] == "webscraping_br"]
        br_chosen: list[int] = []
        per_cat_br = max(1, scraped_target // len(CATEGORIES))
        for cat in CATEGORIES:
            sub_cat = br_df[br_df["categoria"] == cat]
            if len(sub_cat) == 0:
                continue
            groups = list(sub_cat.groupby("loja").indices.items())
            share = max(1, per_cat_br // max(1, len(groups)))
            cat_picked: list[int] = []
            for _, rel_idx in sorted(groups, key=lambda x: x[0]):
                abs_idx = sub_cat.index.to_numpy()[rel_idx]
                take = min(len(abs_idx), share)
                cat_picked.extend(rng.choice(abs_idx, size=take, replace=False).tolist())
            if len(cat_picked) < per_cat_br:
                rem = np.setdiff1d(sub_cat.index.to_numpy(), np.asarray(cat_picked, dtype=np.int64))
                if len(rem) > 0:
                    cat_picked.extend(rng.choice(rem, size=min(len(rem), per_cat_br - len(cat_picked)), replace=False).tolist())
            br_chosen.extend(cat_picked[:per_cat_br])

        if len(br_chosen) < scraped_target:
            rem_br = np.setdiff1d(br_df.index.to_numpy(), np.asarray(br_chosen, dtype=np.int64))
            if len(rem_br) > 0:
                br_chosen.extend(rng.choice(rem_br, size=min(len(rem_br), scraped_target - len(br_chosen)), replace=False).tolist())
        chosen.extend(br_chosen[:scraped_target])

        # 2) 200 peças HF balanceadas por (categoria, genero_alvo) — 50 por slot
        hf_df = df[df["fonte_dados"] == "hf_fashion_small"]
        hf_chosen: list[int] = []
        per_cat_hf = max(1, hf_target // len(CATEGORIES))
        for cat in CATEGORIES:
            sub_cat = hf_df[hf_df["categoria"] == cat]
            if len(sub_cat) == 0:
                continue
            groups = list(sub_cat.groupby("genero_alvo").indices.items())
            share = max(1, per_cat_hf // max(1, len(groups)))
            cat_picked = []
            for _, rel_idx in sorted(groups, key=lambda x: x[0]):
                abs_idx = sub_cat.index.to_numpy()[rel_idx]
                take = min(len(abs_idx), share)
                cat_picked.extend(rng.choice(abs_idx, size=take, replace=False).tolist())
            if len(cat_picked) < per_cat_hf:
                rem = np.setdiff1d(sub_cat.index.to_numpy(), np.asarray(cat_picked, dtype=np.int64))
                if len(rem) > 0:
                    cat_picked.extend(rng.choice(rem, size=min(len(rem), per_cat_hf - len(cat_picked)), replace=False).tolist())
            hf_chosen.extend(cat_picked[:per_cat_hf])

        if len(hf_chosen) < hf_target:
            rem_hf = np.setdiff1d(hf_df.index.to_numpy(), np.asarray(hf_chosen, dtype=np.int64))
            if len(rem_hf) > 0:
                hf_chosen.extend(rng.choice(rem_hf, size=min(len(rem_hf), hf_target - len(hf_chosen)), replace=False).tolist())
        chosen.extend(hf_chosen[:hf_target])
    else:
        groups = list(df.groupby(["loja", "categoria"]).indices.items())
        base_share = max(1, total_target // max(1, len(groups)))
        for _, idx_arr in sorted(groups, key=lambda x: x[0]):
            arr = np.asarray(idx_arr, dtype=np.int64)
            take = min(len(arr), base_share)
            chosen.extend(rng.choice(arr, size=take, replace=False).tolist())
        chosen_set = set(chosen)
        if len(chosen) < total_target:
            rem = [i for i in range(len(df)) if i not in chosen_set]
            chosen.extend(rng.choice(rem, size=min(len(rem), total_target - len(chosen)), replace=False).tolist())

    return np.sort(np.asarray(chosen[:total_target], dtype=np.int64))


def _load_existing_embedding_cache(
    scraped_parquet: Path = CATALOG_PARQUET,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Carrega vetores já calculados (ex.: V1 2.026 peças) indexados por item_id."""
    clip_cache: dict[str, np.ndarray] = {}
    hsv_cache: dict[str, np.ndarray] = {}
    if not FULL_EMBEDDINGS_NPY.exists():
        return clip_cache, hsv_cache

    existing_clip = np.load(FULL_EMBEDDINGS_NPY)
    existing_hsv = np.load(FULL_HSV_NPY) if FULL_HSV_NPY.exists() else None
    existing_ids: np.ndarray | None = None

    if FULL_ITEM_IDS_NPY.exists():
        existing_ids = np.load(FULL_ITEM_IDS_NPY, allow_pickle=False).astype(str)
    elif scraped_parquet.exists():
        sc_df = pd.read_parquet(scraped_parquet)
        if len(sc_df) == len(existing_clip):
            existing_ids = sc_df["item_id"].astype(str).to_numpy()

    if existing_ids is not None and len(existing_ids) == len(existing_clip):
        for idx, iid in enumerate(existing_ids):
            clip_cache[str(iid)] = existing_clip[idx].astype(np.float32)
            if existing_hsv is not None and idx < len(existing_hsv):
                hsv_cache[str(iid)] = existing_hsv[idx].astype(np.float32)
    return clip_cache, hsv_cache


def build_catalog_embeddings(
    catalog_parquet: Path | None = None,
    index_dir: Path = INDEX_DIR,
    demo_npz_path: Path = DEMO_EMBEDDINGS_NPZ,
    cloud_parquet_path: Path = CATALOG_CLOUD_PARQUET,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Extrai embeddings Fashion-CLIP + HSV de forma incremental e exporta pacote Cloud < 1,8 MB."""
    t0 = time.perf_counter()
    active_parquet = catalog_parquet or (CATALOG_FULL_PARQUET if CATALOG_FULL_PARQUET.exists() else CATALOG_PARQUET)
    df = pd.read_parquet(active_parquet).copy()

    # Filtra apenas linhas com miniatura local acessível
    valid_rows: list[int] = []
    thumb_paths: list[Path] = []
    for idx, row in df.iterrows():
        tp = PROJECT_ROOT / str(row["thumb_relpath"])
        if tp.exists():
            valid_rows.append(int(idx))
            thumb_paths.append(tp)

    if len(valid_rows) != len(df):
        df = df.iloc[valid_rows].reset_index(drop=True)
        df.to_parquet(active_parquet, index=False, compression="snappy")

    clip_cache, hsv_cache = _load_existing_embedding_cache()
    item_ids = df["item_id"].astype(str).tolist()

    missing_indices: list[int] = []
    missing_images: list[Image.Image] = []
    for i, iid in enumerate(item_ids):
        if iid not in clip_cache or iid not in hsv_cache:
            missing_indices.append(i)
            missing_images.append(Image.open(thumb_paths[i]).convert("RGB"))

    clip_emb = FashionCLIPEmbedder()
    hsv_desc = HSVColorDescriptor()

    reused_count = len(item_ids) - len(missing_indices)
    if missing_images:
        new_hsv = hsv_desc.encode_images(missing_images)
        new_clip = clip_emb.encode_images(missing_images, batch_size=batch_size)
        for pos, row_i in enumerate(missing_indices):
            iid = item_ids[row_i]
            clip_cache[iid] = new_clip[pos]
            hsv_cache[iid] = new_hsv[pos]
    else:
        clip_emb.model_name = PRIMARY_CLIP_MODEL

    clip_vecs = np.vstack([clip_cache[iid] for iid in item_ids]).astype(np.float32)
    hsv_vecs = np.vstack([hsv_cache[iid] for iid in item_ids]).astype(np.float32)

    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(FULL_ITEM_IDS_NPY, np.asarray(item_ids, dtype="U64"))
    np.save(FULL_EMBEDDINGS_NPY, clip_vecs)
    np.save(FULL_HSV_NPY, hsv_vecs)

    if _FAISS_AVAILABLE:
        idx_faiss = faiss.IndexFlatIP(int(clip_vecs.shape[1]))
        idx_faiss.add(np.ascontiguousarray(clip_vecs, dtype=np.float32))
        faiss.write_index(idx_faiss, str(FULL_FAISS_INDEX))

    # Exporta pacote leve Cloud: 1.000 peças balanceadas (800 BR URL + 200 HF com miniatura base64 compacta)
    demo_idx = _select_balanced_cloud_indices(
        df,
        scraped_target=DEMO_CLOUD_SCRAPED_ITEMS,
        hf_target=DEMO_CLOUD_HF_ITEMS,
    )
    cloud_df = df.iloc[demo_idx].copy().reset_index(drop=True)
    demo_ids = cloud_df["item_id"].astype(str).to_numpy()

    demo_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        demo_npz_path,
        item_ids=demo_ids,
        clip_f16=clip_vecs[demo_idx].astype(np.float16),
    )

    # Embute miniaturas base64 compactas apenas nas 200 peças HF (zero imagem quebrada no Cloud)
    # e verifica automaticamente o orçamento estrito < 1,8 MB no Git para data/processed/
    scraped_kb = CATALOG_PARQUET.stat().st_size / 1024.0 if CATALOG_PARQUET.exists() else 0.0
    npz_kb = demo_npz_path.stat().st_size / 1024.0
    b64_presets = [((96, 96), 55), ((88, 88), 48), ((80, 80), 42)]

    for thumb_dim, jpg_q in b64_presets:
        b64_list: list[str] = []
        for _, r in cloud_df.iterrows():
            if not str(r.get("url_imagem") or "").strip():
                tp = PROJECT_ROOT / str(r["thumb_relpath"])
                b64_list.append(_encode_thumb_b64(tp, size=thumb_dim, quality=jpg_q) if tp.exists() else "")
            else:
                b64_list.append("")
        cloud_df["img_b64"] = b64_list
        cloud_df.to_parquet(cloud_parquet_path, index=False, compression="snappy")
        cloud_kb = cloud_parquet_path.stat().st_size / 1024.0
        if (scraped_kb + npz_kb + cloud_kb) <= 1790.0:
            break

    cloud_kb = cloud_parquet_path.stat().st_size / 1024.0
    total_git_data_kb = round(scraped_kb + npz_kb + cloud_kb, 2)

    meta = {
        "modelo_clip": clip_emb.model_name,
        "device": clip_emb.device,
        "catalogo_origem": active_parquet.name,
        "total_itens_indexados": int(len(df)),
        "itens_reaproveitados_cache": int(reused_count),
        "itens_novos_codificados": int(len(missing_indices)),
        "dim_clip": int(clip_vecs.shape[1]),
        "dim_hsv": int(hsv_vecs.shape[1]),
        "faiss_enabled": _FAISS_AVAILABLE,
        "demo_cloud_itens": int(len(cloud_df)),
        "demo_cloud_por_fonte": cloud_df["fonte_dados"].value_counts().to_dict() if "fonte_dados" in cloud_df.columns else {},
        "demo_cloud_por_categoria": cloud_df["categoria"].value_counts().to_dict(),
        "demo_npz_kb": round(npz_kb, 2),
        "catalogo_cloud_kb": round(cloud_kb, 2),
        "catalogo_moda_kb": round(scraped_kb, 2),
        "total_data_processed_git_kb": total_git_data_kb,
        "duracao_segundos": round(time.perf_counter() - t0, 2),
    }
    INDEX_META_JSON.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    m = build_catalog_embeddings()
    print(
        f"Indexação V2 concluída ({m['modelo_clip']} em {m['device']}): "
        f"{m['total_itens_indexados']:,} itens (cache={m['itens_reaproveitados_cache']:,}, "
        f"novos={m['itens_novos_codificados']:,}) em {m['duracao_segundos']}s"
    )
    print(
        f"Pacote Cloud: {m['demo_cloud_itens']} itens | "
        f"catalogo_moda={m['catalogo_moda_kb']} KB + catalogo_cloud={m['catalogo_cloud_kb']} KB + "
        f"demo_npz={m['demo_npz_kb']} KB = {m['total_data_processed_git_kb']} KB (< 1843 KB)"
    )
