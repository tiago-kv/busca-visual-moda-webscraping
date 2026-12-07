"""Configurações centrais, taxonomia de moda e caminhos 100% portáteis via pathlib."""

from __future__ import annotations

import os
from pathlib import Path

# Raiz do repositório resolvida dinamicamente (zero caminhos absolutos locais)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
THUMBS_DIR = RAW_DATA_DIR / "thumbs"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = PROCESSED_DATA_DIR / "index"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Artefatos principais
CATALOG_PARQUET = PROCESSED_DATA_DIR / "catalogo_moda.parquet"
DEMO_EMBEDDINGS_NPZ = PROCESSED_DATA_DIR / "demo_embeddings_f16.npz"
FULL_EMBEDDINGS_NPY = INDEX_DIR / "clip_embeddings_full.npy"
FULL_HSV_NPY = INDEX_DIR / "hsv_descriptors_full.npy"
FULL_FAISS_INDEX = INDEX_DIR / "catalog_clip.faiss"
INDEX_META_JSON = INDEX_DIR / "index_meta.json"

SCRAPING_META_JSON = REPORTS_DIR / "scraping_metadata.json"
EVAL_METRICS_JSON = REPORTS_DIR / "visual_eval_metrics.json"

# Modelos multimodais (Fashion-CLIP especializado em moda + fallback OpenAI CLIP)
PRIMARY_CLIP_MODEL = os.getenv("FASHION_CLIP_MODEL", "patrickjohncyh/fashion-clip")
FALLBACK_CLIP_MODEL = "openai/clip-vit-base-patch32"

# Taxonomia principal do catálogo e prompts zero-shot (em inglês para máximo acerto no Fashion-CLIP)
CATEGORIES: tuple[str, ...] = ("superior", "inferior", "calcado", "acessorio")

CATEGORY_LABELS_PT: dict[str, str] = {
    "superior": "Parte Superior",
    "inferior": "Parte Inferior",
    "calcado": "Calçado",
    "acessorio": "Acessório",
}

ZERO_SHOT_CATEGORY_PROMPTS: dict[str, list[str]] = {
    "superior": [
        "a studio photo of a t-shirt, shirt, blouse, polo, sweater, hoodie, blazer or jacket",
        "upper body fashion garment top wear clothing",
    ],
    "inferior": [
        "a studio photo of pants, jeans, trousers, shorts, bermuda or skirt",
        "lower body fashion garment bottoms trousers",
    ],
    "calcado": [
        "a studio photo of sneakers, shoes, boots, loafers, sandals or footwear",
        "fashion footwear pair of shoes",
    ],
    "acessorio": [
        "a studio photo of sunglasses, eyeglasses, bag, backpack, belt, cap, hat or fashion accessory",
        "fashion accessory eyewear bag belt cap",
    ],
}

STYLES: tuple[str, ...] = (
    "basico_casual",
    "smart_casual",
    "minimalista_tech",
    "esportivo",
    "estampado_resort",
    "alfaiataria_social",
)

STYLE_LABELS_PT: dict[str, str] = {
    "basico_casual": "Básico / Casual",
    "smart_casual": "Smart Casual / Urbano",
    "minimalista_tech": "Minimalista / Techwear",
    "esportivo": "Esportivo / Performance",
    "estampado_resort": "Estampado / Resort",
    "alfaiataria_social": "Alfaiataria / Social",
}

ZERO_SHOT_STYLE_PROMPTS: dict[str, str] = {
    "basico_casual": "casual everyday basic cotton fashion clothing",
    "smart_casual": "smart casual urban contemporary menswear or womenswear fashion",
    "minimalista_tech": "clean minimalist solid monochrome modern techwear fashion",
    "esportivo": "athletic sporty running gym activewear sneakers fashion",
    "estampado_resort": "colorful printed tropical resort bohemian feminine fashion",
    "alfaiataria_social": "tailored elegant formal blazer dressy chic fashion",
}

# Dimensão padrão de miniaturas locais e tamanho do pacote leve para cloud (< 1,5 MB no Git)
THUMB_SIZE: tuple[int, int] = (224, 224)
DEMO_CLOUD_MAX_ITEMS = 800
RANDOM_STATE = 42
