"""Configurações centrais V2, taxonomia de estilo/ocasiões e caminhos 100% portáteis."""

from __future__ import annotations

import os
from pathlib import Path

# Raiz do repositório resolvida dinamicamente (zero caminhos absolutos locais)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
THUMBS_DIR = RAW_DATA_DIR / "thumbs"
HF_RAW_DIR = RAW_DATA_DIR / "hf_fashion"
POLYVORE_RAW_DIR = RAW_DATA_DIR / "polyvore"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = PROCESSED_DATA_DIR / "index"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Artefatos tabulares e vetoriais
CATALOG_PARQUET = PROCESSED_DATA_DIR / "catalogo_moda.parquet"          # 2.026 peças V1 (versionado, ~392 KB, p/ 01_eda)
CATALOG_BR_HD_PARQUET = PROCESSED_DATA_DIR / "catalogo_br_hd.parquet"   # ~5.000 peças 18 vitrines BR HD (local, ignorado)
CATALOG_FULL_PARQUET = PROCESSED_DATA_DIR / "catalogo_completo.parquet"  # ~6.500 peças 100% HD unificadas (local, ignorado)
CATALOG_CLOUD_PARQUET = PROCESSED_DATA_DIR / "catalogo_cloud.parquet"    # 1.000 peças 100% HD 18 marcas BR (versionado)
DEMO_EMBEDDINGS_NPZ = PROCESSED_DATA_DIR / "demo_embeddings_f16.npz"     # Embeddings f16 das 1.000 peças HD (versionado)
POLYVORE_SCORER_NPZ = PROCESSED_DATA_DIR / "polyvore_compat_scorer.npz"  # Scorer Neural Polyvore V3 (< 90 KB, versionado)
POLYVORE_META_JSON = REPORTS_DIR / "polyvore_compatibility_metrics.json"
POLYVORE_TAR_URL = "https://github.com/xthan/polyvore-dataset/raw/master/polyvore.tar.gz"

FULL_ITEM_IDS_NPY = INDEX_DIR / "full_item_ids.npy"
FULL_EMBEDDINGS_NPY = INDEX_DIR / "clip_embeddings_full.npy"
FULL_HSV_NPY = INDEX_DIR / "hsv_descriptors_full.npy"
FULL_FAISS_INDEX = INDEX_DIR / "catalog_clip.faiss"
INDEX_META_JSON = INDEX_DIR / "index_meta.json"

SCRAPING_META_JSON = REPORTS_DIR / "scraping_metadata.json"
EXPAND_META_JSON = REPORTS_DIR / "expansion_metadata.json"
EVAL_METRICS_JSON = REPORTS_DIR / "visual_eval_metrics.json"

# Dataset aberto HD complementar no Hugging Face (900x1200 px, sem autenticação — substitui 60x80 na vitrine)
HF_FASHION_HD_SHARD0_URL = (
    "https://huggingface.co/datasets/benitomartin/fashion-product-images-small-900x1200/resolve/main/data/train-00000-of-00014.parquet"
)
HF_FASHION_HD_PARQUET_API = (
    "https://huggingface.co/api/datasets/benitomartin/fashion-product-images-small-900x1200/parquet"
)
HF_FASHION_PARQUET_URLS: tuple[str, ...] = (
    "https://huggingface.co/datasets/ashraq/fashion-product-images-small/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "https://huggingface.co/datasets/ashraq/fashion-product-images-small/resolve/refs%2Fconvert%2Fparquet/default/train/0001.parquet",
)

# Modelos multimodais (Fashion-CLIP especializado em moda + fallback OpenAI CLIP)
PRIMARY_CLIP_MODEL = os.getenv("FASHION_CLIP_MODEL", "patrickjohncyh/fashion-clip")
FALLBACK_CLIP_MODEL = "openai/clip-vit-base-patch32"

# 4 Caixas Estruturadas do Manequim Visual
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
        "mens or womens top shirt blouse knitwear outerwear",
    ],
    "inferior": [
        "a studio photo of pants, jeans, trousers, shorts, bermuda or skirt",
        "lower body fashion garment bottoms trousers",
        "denim jeans chino trousers shorts mini or midi skirt",
    ],
    "calcado": [
        "a studio photo of sneakers, shoes, boots, loafers, sandals or footwear",
        "fashion footwear pair of shoes",
        "leather shoes athletic sneakers heels flat sandals boots",
    ],
    "acessorio": [
        "a close-up studio photo of sunglasses or eyeglasses eyewear frame",
        "a close-up studio photo of a wristwatch analog or digital watch",
        "a studio photo of a leather handbag, tote bag, clutch, wallet or backpack",
        "a studio photo of a leather belt, baseball cap, beanie, scarf or fashion jewelry",
        "small fashion accessory item not a shirt or pants",
    ],
}

# 6 Estilos base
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

# 5 Ocasiões Zero-Shot do Consultor de Estilo V2
OCCASIONS: tuple[str, ...] = (
    "casual_dia",
    "trabalho_esporte_fino",
    "esportivo_academia",
    "noite_urbano",
    "verao_resort",
)

OCCASION_LABELS_PT: dict[str, str] = {
    "casual_dia": "Casual / Dia a Dia",
    "trabalho_esporte_fino": "Trabalho / Esporte Fino",
    "esportivo_academia": "Esportivo / Academia",
    "noite_urbano": "Noite / Urbano",
    "verao_resort": "Verão / Resort",
}

# Prompt Ensembles Positivos (4 prompts por ocasião) + Negative Prompting (V3)
ZERO_SHOT_OCCASION_PROMPTS: dict[str, list[str]] = {
    "casual_dia": [
        "everyday relaxed casual daytime outfit cotton t-shirt jeans sneakers",
        "comfortable weekend streetwear casual clothing denim and canvas shoes",
        "laid-back daily fashion hoodie polo chino shorts casual backpack",
        "effortless daily urban casual style versatile basic apparel",
    ],
    "trabalho_esporte_fino": [
        "office business smart casual tailored button-down shirt blazer chino trousers",
        "polished corporate workwear formal dress pants leather loafers oxford shoes",
        "professional elegant tailored suit blazer dress watch leather belt",
        "sophisticated smart casual office attire crisp shirt structured handbag",
    ],
    "esportivo_academia": [
        "athletic gym workout running sportswear activewear moisture-wicking",
        "fitness training performance running sneakers track pants sports shorts",
        "sporty athletic apparel jersey gym t-shirt sports cap duffel backpack",
        "high-performance workout gear athletic footwear running shoes",
    ],
    "noite_urbano": [
        "stylish evening night out urban chic dark monochrome jacket boots",
        "sleek contemporary nightlife outfit black tailored look leather clutch",
        "modern cocktail party urban fashion dark tones metallic watch sunglasses",
        "edgy night-out streetwear leather jacket dark denim sleek footwear",
    ],
    "verao_resort": [
        "summer beach resort vacation lightweight linen floral printed outfit",
        "tropical warm weather fashion airy shorts sundress flat sandals",
        "sunny holiday resort wear straw tote bag sunglasses bright pastel colors",
        "breezy coastal summer style lightweight cotton linen sandals eyewear",
    ],
}

ZERO_SHOT_OCCASION_NEGATIVE_PROMPTS: dict[str, list[str]] = {
    "casual_dia": [
        "black tie tuxedo formal evening gown ball dress",
        "heavy gym weight training compression sportswear",
    ],
    "trabalho_esporte_fino": [
        "gym workout running sneakers track pants athletic shorts sportswear",
        "beach flip flops swimsuit tropical floral beachwear distressed ripped",
    ],
    "esportivo_academia": [
        "formal tailored business blazer suit tie leather oxford dress shoes",
        "cocktail party evening dress high heels clutch jewelry",
    ],
    "noite_urbano": [
        "gym athletic running shoes neon workout activewear sports jersey",
        "beach flip flops tropical beach shorts casual gym backpack",
    ],
    "verao_resort": [
        "heavy winter wool coat thick puffer jacket dark formal suit boots",
        "heavy gym weight training dark winter hoodie",
    ],
}

# Tradução leve de termos PT -> EN para Busca Multimodal Composta no Fashion-CLIP
PT_TO_EN_FASHION_GLOSSARY: dict[str, str] = {
    "social": "formal tailored business",
    "esporte fino": "smart casual tailored",
    "trabalho": "office business smart casual",
    "casual": "casual everyday relaxed",
    "esportivo": "sporty athletic running",
    "academia": "gym activewear athletic",
    "streetwear": "urban streetwear edgy modern",
    "urbano": "urban contemporary sleek",
    "noite": "evening night out chic",
    "verao": "summer lightweight resort",
    "verão": "summer lightweight resort",
    "praia": "beach resort tropical",
    "minimalista": "minimalist clean monochrome",
    "estampado": "printed floral colorful pattern",
    "escuro": "dark black charcoal navy",
    "escuros": "dark black charcoal navy",
    "claro": "light white beige pastel",
    "claros": "light white beige pastel",
    "neutro": "neutral black white beige gray",
    "neutros": "neutral black white beige gray",
    "preto": "black",
    "preta": "black",
    "branco": "white",
    "branca": "white",
    "azul marinho": "navy blue",
    "azul": "blue",
    "bege": "beige cream neutral",
    "marrom": "brown tan leather",
    "verde": "green olive",
    "vermelho": "red burgundy",
    "cinza": "gray charcoal",
    "couro": "leather",
    "linho": "linen",
    "jeans": "denim jeans",
    "alfaiataria": "tailored formal",
}

# Parâmetros de miniaturas HD, Visual Quality Gate e pacote cloud (< 1,8 MB no Git)
THUMB_SIZE: tuple[int, int] = (384, 384)
MIN_DISPLAY_RESOLUTION = 360
DEMO_CLOUD_MAX_ITEMS = 1000
DEMO_CLOUD_SCRAPED_ITEMS = 1000
DEMO_CLOUD_HF_ITEMS = 0
RANDOM_STATE = 42
