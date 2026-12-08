"""Testes automatizados do motor multimodal de moda (imagens e catálogo sintéticos, sem rede).

Valida:
1. Portabilidade estrita (pathlib, zero C:\\Users ou segredos hardcoded em src/);
2. Parser HTML BeautifulSoup4, inferência de categoria/gênero/estilo e extração de cor dominante;
3. Descritor clássico HSV (96-d normalizado L2);
4. Motor de Similaridade (HSV / CLIP / Híbrido) e Diagnóstico de Preço Justo (Mediana e IQR);
5. Motor Complementar "Complete o Look" (coerência de gênero, complementaridade estrita de categorias,
   harmonia de cores, teto de orçamento e diversidade MMR);
6. Importação headless segura de ``src/app.py``.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
from PIL import Image

from src.config import CATEGORIES, PROJECT_ROOT
from src.embeddings import HSVColorDescriptor
from src.recommender import (
    FashionVisualRecommender,
    color_harmony_score,
    diagnose_price,
)
from src.scrape_catalog import (
    clean_html_bs4,
    extract_color_palette,
    infer_category_and_subcategory,
)


def _make_synthetic_fashion_setup() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Cria catálogo sintético multi-loja e embeddings normalizados L2 sem baixar modelos CLIP."""
    rng = np.random.default_rng(42)
    records = [
        # Superior
        ("s1", "Hering", "Camiseta Basica Preta Masculina", "superior", "camiseta", "masculino", "basico_casual", "preto", 89.9),
        ("s2", "Insider", "Tech T-Shirt Preta Minimal", "superior", "camiseta", "unissex", "minimalista_tech", "preto", 169.0),
        ("s3", "Reserva", "Camisa Linho Azul Marinho", "superior", "camisa", "masculino", "smart_casual", "azul_marinho", 429.0),
        ("s4", "FARM Rio", "Blusa Estampada Floral Feminina", "superior", "blusa", "feminino", "estampado_resort", "vermelho_vinho", 359.0),
        # Inferior
        ("i1", "Reserva", "Calca Chino Bege Masculina", "inferior", "calca", "masculino", "smart_casual", "bege_nude", 459.0),
        ("i2", "Hering", "Calca Jeans Azul Masculina", "inferior", "calca", "masculino", "basico_casual", "azul_marinho", 229.0),
        ("i3", "Minimal Club", "Bermuda Minimal Preta", "inferior", "bermuda", "masculino", "minimalista_tech", "preto", 299.0),
        ("i4", "FARM Rio", "Saia Midi Branca Feminina", "inferior", "saia", "feminino", "estampado_resort", "branco", 389.0),
        # Calçado
        ("c1", "Yuool", "Tenis Minimalista Branco Unissex", "calcado", "tenis", "unissex", "minimalista_tech", "branco", 499.0),
        ("c2", "Olympikus", "Tenis Running Preto Esportivo", "calcado", "tenis", "unissex", "esportivo", "preto", 299.0),
        ("c3", "Reserva", "Sapato Casual Caramelo Masculino", "calcado", "sapato", "masculino", "smart_casual", "marrom_caramelo", 599.0),
        ("c4", "FARM Rio", "Sandalia Rasteira Bege Feminina", "calcado", "sandalia", "feminino", "estampado_resort", "bege_nude", 349.0),
        # Acessório
        ("a1", "Zerezes", "Oculos de Sol Preto Unissex", "acessorio", "oculos", "unissex", "smart_casual", "preto", 680.0),
        ("a2", "Reserva", "Cinto Couro Marrom Masculino", "acessorio", "cinto", "masculino", "smart_casual", "marrom_caramelo", 199.0),
        ("a3", "Olympikus", "Mochila Esportiva Cinza Unissex", "acessorio", "mochila", "unissex", "esportivo", "cinza", 179.0),
        ("a4", "FARM Rio", "Bolsa Tiracolo Bege Feminina", "acessorio", "bolsa", "feminino", "estampado_resort", "bege_nude", 329.0),
    ]
    df = pd.DataFrame(
        records,
        columns=[
            "item_id", "loja", "titulo", "categoria", "subcategoria",
            "genero_alvo", "estilo", "cor_dominante", "preco_brl",
        ],
    )
    df["hex_dominante"] = "#1e293b"
    df["paleta_hex"] = "#1e293b,#ffffff,#94a3b8"
    df["url_produto"] = "https://example.com/" + df["item_id"]
    df["url_imagem"] = "https://example.com/img/" + df["item_id"] + ".jpg"
    df["thumb_relpath"] = ""

    # Vetores sintéticos agrupados por categoria para testar recuperação
    cat_centers = {c: rng.normal(0, 1, 64).astype(np.float32) for c in CATEGORIES}
    clip_embs = np.vstack(
        [cat_centers[row["categoria"]] + rng.normal(0, 0.15, 64).astype(np.float32) for _, row in df.iterrows()]
    )
    hsv_embs = rng.uniform(0.1, 1.0, size=(len(df), 96)).astype(np.float32)
    return df, clip_embs, hsv_embs


def test_portability_no_hardcoded_local_paths() -> None:
    """Garante zero caminhos locais absolutos ou tokens hardcoded em src/."""
    src_dir = PROJECT_ROOT / "src"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 6
    forbidden = ("C:\\Users", "C:/Users", "/Users/", "ghp_", "hf_")
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Padrão proibido '{token}' encontrado em {py_file.name}"


def test_scraper_bs4_parser_and_color_extraction() -> None:
    """Valida parser HTML BeautifulSoup4, taxonomia de categorias e extração de cor."""
    cleaned = clean_html_bs4("<div><p>Camiseta <b>100% algodão</b></p><script>bad()</script></div>")
    assert cleaned == "Camiseta 100% algodão"

    assert infer_category_and_subcategory("Tênis Running Olympikus Corre")[0] == "calcado"
    assert infer_category_and_subcategory("Calça Jeans Slim Masculina")[0] == "inferior"
    assert infer_category_and_subcategory("Óculos de Sol Acetato Zerezes")[0] == "acessorio"
    assert infer_category_and_subcategory("Camiseta Tech T-Shirt Insider")[0] == "superior"

    # Imagem vermelha sólida no centro com borda branca -> deve detectar vermelho_vinho
    img = Image.new("RGB", (120, 120), (255, 255, 255))
    for x in range(30, 90):
        for y in range(30, 90):
            img.putpixel((x, y), (180, 25, 30))
    cor, hx, pal = extract_color_palette(img)
    assert cor == "vermelho_vinho"
    assert hx.startswith("#") and len(pal) >= 1

    hsv_vec = HSVColorDescriptor().encode_image(img)
    assert hsv_vec.shape == (96,)
    assert np.isclose(np.linalg.norm(hsv_vec), 1.0, atol=1e-4)


def test_similarity_search_and_price_diagnosis() -> None:
    """Valida busca de similaridade e classificação de oferta via Mediana/IQR."""
    df, clip_embs, hsv_embs = _make_synthetic_fashion_setup()
    rec = FashionVisualRecommender(df, clip_embs, hsv_embs)

    # Query = s1 (superior) -> deve retornar outras peças da categoria 'superior'
    res = rec.search_similar(
        query_clip_vec=rec.clip_embs[0],
        query_hsv_vec=rec.hsv_embs[0],
        query_color="preto",
        query_category="superior",
        top_k=3,
        mode="hybrid",
        exclude_item_id="s1",
        query_price=90.0,
    )
    assert len(res["items"]) == 3
    assert all(it["item_id"] != "s1" for it in res["items"])
    assert res["items"][0]["categoria"] == "superior"

    # Diagnóstico de preço direto: [100, 200, 220, 240, 300] -> Q1=200, Med=220, Q3=240
    assert "Abaixo" in diagnose_price([100, 200, 220, 240, 300], query_price=120.0)["classificacao"]
    assert "Preço justo" in diagnose_price([100, 200, 220, 240, 300], query_price=225.0)["classificacao"]
    assert "Acima" in diagnose_price([100, 200, 220, 240, 300], query_price=450.0)["classificacao"]


def test_complete_the_look_gender_complementarity_and_budget() -> None:
    """Valida Complete o Look: 3 categorias complementares, gênero coerente, harmonia e orçamento."""
    df, clip_embs, hsv_embs = _make_synthetic_fashion_setup()
    rec = FashionVisualRecommender(df, clip_embs, hsv_embs)

    look = rec.complete_the_look(
        query_clip_vec=rec.clip_embs[0],
        query_category="superior",
        query_style="smart_casual",
        query_color="preto",
        query_gender="masculino",
        max_budget_brl=1200.0,
        n_alternatives=3,
        exclude_item_id="s1",
    )
    lp = look["look_principal"]
    assert set(lp.keys()) == {"inferior", "calcado", "acessorio"}
    # Nenhum item exclusivamente feminino deve entrar no look masculino
    assert all(it["genero_alvo"] in {"masculino", "unissex"} for it in lp.values())
    assert look["preco_total_complemento_brl"] <= 1200.0
    assert look["harmonia_cromatica_media"] >= 0.80
    assert color_harmony_score("preto", "branco")[0] >= 0.90


def test_streamlit_app_headless_import() -> None:
    """Valida importação limpa do src/app.py sem iniciar servidor."""
    app_mod = importlib.import_module("src.app")
    assert hasattr(app_mod, "render_app")
    assert hasattr(app_mod, "load_visual_engine")
