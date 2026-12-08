"""Testes automatizados V2 do Consultor de Estilo Visual (sintéticos, sem rede).

Valida:
1. Portabilidade estrita (pathlib, zero C:\\Users ou segredos/tokens hardcoded em src/);
2. Parser HTML BeautifulSoup4, taxonomia webscraping BR e mapeamento Hugging Face -> 4 Caixas;
3. Descritor clássico HSV (96-d L2), tradutor PT->EN e composição Foto + Texto;
4. Recorte interativo de margens (crop) e geração do Card PNG 4 Caixas via Pillow;
5. Motor Consultor de Estilo V2: 5 ocasiões, gênero coerente, 4 rótulos de harmonia cromática,
   diversidade MMR com 3 opções por caixa e explicação "Por que este look funciona?";
6. Importação headless segura de ``src/app.py``.
"""

from __future__ import annotations

import importlib
from io import BytesIO
import re

import numpy as np
import pandas as pd
from PIL import Image

from src.config import CATEGORIES, OCCASIONS, PROJECT_ROOT
from src.embeddings import HSVColorDescriptor, translate_pt_fashion_query
from src.expand_catalog import map_hf_row_to_taxonomy
from src.lookbook_card import crop_image_margins, render_mannequin_card_png
from src.recommender import (
    FashionVisualRecommender,
    color_harmony_score,
)
from src.scrape_catalog import (
    clean_html_bs4,
    extract_color_palette,
    infer_category_and_subcategory,
)


def _make_synthetic_fashion_setup() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Cria catálogo unificado sintético (BR + HF) e vetores L2 sem baixar pesos CLIP."""
    rng = np.random.default_rng(42)
    records = [
        # Superior
        ("s1", "webscraping_br", "Hering", "Camiseta Basica Preta Masculina", "superior", "camiseta", "masculino", "basico_casual", "casual_dia", "preto", 89.9),
        ("s2", "webscraping_br", "Insider", "Tech T-Shirt Preta Minimal", "superior", "camiseta", "unissex", "minimalista_tech", "noite_urbano", "preto", 169.0),
        ("s3", "hf_fashion_small", "Acervo Editorial (HF)", "Navy Linen Tailored Shirt", "superior", "shirts", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "azul_marinho", 0.0),
        ("s4", "webscraping_br", "FARM Rio", "Blusa Estampada Floral Feminina", "superior", "blusa", "feminino", "estampado_resort", "verao_resort", "vermelho_vinho", 359.0),
        # Inferior
        ("i1", "webscraping_br", "Reserva", "Calca Chino Bege Masculina", "inferior", "calca", "masculino", "smart_casual", "trabalho_esporte_fino", "bege_nude", 459.0),
        ("i2", "webscraping_br", "Hering", "Calca Jeans Azul Masculina", "inferior", "calca", "masculino", "basico_casual", "casual_dia", "azul_marinho", 229.0),
        ("i3", "hf_fashion_small", "Acervo Editorial (HF)", "Black Slim Track Pants", "inferior", "track_pants", "masculino", "esportivo", "esportivo_academia", "preto", 0.0),
        ("i4", "webscraping_br", "FARM Rio", "Saia Midi Branca Feminina", "inferior", "saia", "feminino", "estampado_resort", "verao_resort", "branco", 389.0),
        # Calçado
        ("c1", "webscraping_br", "Yuool", "Tenis Minimalista Branco Unissex", "calcado", "tenis", "unissex", "minimalista_tech", "casual_dia", "branco", 499.0),
        ("c2", "webscraping_br", "Olympikus", "Tenis Running Preto Esportivo", "calcado", "tenis", "unissex", "esportivo", "esportivo_academia", "preto", 299.0),
        ("c3", "hf_fashion_small", "Acervo Editorial (HF)", "Brown Leather Derby Shoes", "calcado", "formal_shoes", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "marrom_caramelo", 0.0),
        ("c4", "webscraping_br", "FARM Rio", "Sandalia Rasteira Bege Feminina", "calcado", "sandalia", "feminino", "estampado_resort", "verao_resort", "bege_nude", 349.0),
        # Acessório
        ("a1", "webscraping_br", "Zerezes", "Oculos de Sol Preto Unissex", "acessorio", "oculos", "unissex", "smart_casual", "noite_urbano", "preto", 680.0),
        ("a2", "hf_fashion_small", "Acervo Editorial (HF)", "Classic Brown Leather Belt", "acessorio", "belts", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "marrom_caramelo", 0.0),
        ("a3", "webscraping_br", "Olympikus", "Mochila Esportiva Cinza Unissex", "acessorio", "mochila", "unissex", "esportivo", "esportivo_academia", "cinza", 179.0),
        ("a4", "webscraping_br", "FARM Rio", "Bolsa Tiracolo Bege Feminina", "acessorio", "bolsa", "feminino", "estampado_resort", "verao_resort", "bege_nude", 329.0),
    ]
    df = pd.DataFrame(
        records,
        columns=[
            "item_id", "fonte_dados", "loja", "titulo", "categoria", "subcategoria",
            "genero_alvo", "estilo", "ocasiao_base", "cor_dominante", "preco_brl",
        ],
    )
    df["hex_dominante"] = "#1e293b"
    df["paleta_hex"] = "#1e293b,#ffffff,#94a3b8"
    df["url_produto"] = "https://example.com/" + df["item_id"]
    df["url_imagem"] = ""
    df["thumb_relpath"] = ""
    df["img_b64"] = ""

    cat_centers = {c: rng.normal(0, 1, 64).astype(np.float32) for c in CATEGORIES}
    clip_embs = np.vstack(
        [cat_centers[row["categoria"]] + rng.normal(0, 0.15, 64).astype(np.float32) for _, row in df.iterrows()]
    )
    hsv_embs = rng.uniform(0.1, 1.0, size=(len(df), 96)).astype(np.float32)
    return df, clip_embs, hsv_embs


def test_portability_no_hardcoded_local_paths_or_secrets() -> None:
    """Garante zero caminhos locais absolutos ou tokens secretos hardcoded em src/."""
    src_dir = PROJECT_ROOT / "src"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 8
    forbidden_substrings = ("C:\\Users", "C:/Users", "/Users/", "ghp_", "sk-proj-")
    hf_secret_re = re.compile(r"hf_[A-Za-z0-9]{20,}")
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden_substrings:
            assert token not in text, f"Padrão proibido '{token}' encontrado em {py_file.name}"
        assert not hf_secret_re.search(text), f"Possível token HF encontrado em {py_file.name}"


def test_scraper_hf_taxonomy_and_color_extraction() -> None:
    """Valida parser HTML BS4, taxonomia BR + Hugging Face e extração de cor + HSV."""
    cleaned = clean_html_bs4("<div><p>Camiseta <b>100% algodão</b></p><script>bad()</script></div>")
    assert cleaned == "Camiseta 100% algodão"

    assert infer_category_and_subcategory("Tênis Running Olympikus Corre")[0] == "calcado"
    assert infer_category_and_subcategory("Calça Jeans Slim Masculina")[0] == "inferior"
    assert infer_category_and_subcategory("Óculos de Sol Acetato Zerezes")[0] == "acessorio"
    assert infer_category_and_subcategory("Camiseta Tech T-Shirt Insider")[0] == "superior"

    # Mapeamento Hugging Face -> 4 caixas + gênero + estilo + ocasião
    cat, sub, gen, est, oca = map_hf_row_to_taxonomy("Apparel", "Bottomwear", "Trousers", "Men", "Formal")
    assert (cat, sub, gen, est, oca) == ("inferior", "trousers", "masculino", "alfaiataria_social", "trabalho_esporte_fino")
    assert map_hf_row_to_taxonomy("Footwear", "Shoes", "Sports Shoes", "Women", "Sports")[0] == "calcado"
    assert map_hf_row_to_taxonomy("Accessories", "Watches", "Watches", "Unisex", "Casual")[0] == "acessorio"
    assert map_hf_row_to_taxonomy("Personal Care", "Fragrance", "Perfume", "Men", "Casual")[0] is None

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


def test_pt_fashion_query_translation_and_crop_and_png_card() -> None:
    """Valida tradução PT->EN, recorte de margens e renderização do Card PNG 4 Caixas."""
    en_q = translate_pt_fashion_query("versão mais social tons escuros")
    assert "formal" in en_q.lower() and "dark" in en_q.lower()
    assert translate_pt_fashion_query("") == ""

    raw = Image.new("RGB", (200, 300), (40, 80, 120))
    cropped = crop_image_margins(raw, top_pct=30, bottom_pct=10, left_pct=10, right_pct=10)
    assert cropped.size == (160, 180)

    # Renderização completa do Card PNG 4 Caixas via Pillow
    slots_imgs = {c: Image.new("RGB", (160, 160), (200, 190, 180)) for c in CATEGORIES}
    slots_meta = {
        c: {
            "titulo": f"Peça Teste {c}",
            "loja": "Acervo Curado",
            "cor_dominante": "preto",
            "hex_dominante": "#1E242B",
            "harmony_label": "Neutra Versátil",
            "compatibility_score": 0.91,
        }
        for c in CATEGORIES
    }
    png_bytes = render_mannequin_card_png(
        slots_images=slots_imgs,
        slots_meta=slots_meta,
        user_slot="superior",
        occasion_label="Trabalho / Esporte Fino",
        gender_label="Masculino",
        palette_hex=["#1E242B", "#D8C9B6", "#3E4A59"],
        explanation_text="Look equilibrado para escritório com harmonia neutra versátil.",
        text_adjustment="versão mais social",
    )
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    opened = Image.open(BytesIO(png_bytes))
    assert opened.size == (1000, 1360)


def test_personal_stylist_mannequin_4_boxes_and_composed_search() -> None:
    """Valida Manequim em 4 Caixas (ocasiões, gênero, 4 harmonias, 3 opções MMR e explicação)."""
    df, clip_embs, hsv_embs = _make_synthetic_fashion_setup()
    rec = FashionVisualRecommender(df, clip_embs, hsv_embs)

    # Testa busca de variações visuais com filtro de categoria
    sim = rec.search_similar(
        query_clip_vec=rec.clip_embs[0],
        top_k=3,
        mode="clip",
        exclude_item_id="s1",
        category_filter="superior",
    )
    assert len(sim["items"]) == 3
    assert all(it["categoria"] == "superior" and it["item_id"] != "s1" for it in sim["items"])

    # Testa Manequim Completo para todas as 5 ocasiões oficiais
    rng = np.random.default_rng(7)
    for occ in OCCASIONS:
        occ_vec = rng.normal(0, 1, 64).astype(np.float32)
        look = rec.complete_the_look(
            query_clip_vec=rec.clip_embs[0],
            query_category="superior",
            query_style="smart_casual",
            query_color="preto",
            query_gender="masculino",
            occasion=occ,
            occasion_vec=occ_vec,
            composed_query_vec=rec.clip_embs[0],
            text_adjustment="versão mais social",
            n_alternatives=3,
            exclude_item_id="s1",
        )
        lp = look["look_principal"]
        assert set(lp.keys()) == {"inferior", "calcado", "acessorio"}
        assert all(it["genero_alvo"] in {"masculino", "unissex"} for it in lp.values())
        assert all(len(look["alternativas_por_categoria"][c]) >= 2 for c in ("inferior", "calcado", "acessorio"))
        assert look["harmonia_cromatica_media"] >= 0.80
        assert "versão mais social" in look["explicacao_look"]

    valid_labels = {"Neutra Versátil", "Monocromática", "Análoga", "Complementar"}
    for ca, cb in [("preto", "branco"), ("preto", "preto"), ("azul_marinho", "azul_claro"), ("verde", "bege_nude")]:
        score, lbl = color_harmony_score(ca, cb)
        assert 0.0 <= score <= 1.0
        assert lbl in valid_labels


def test_streamlit_app_headless_import() -> None:
    """Valida importação limpa do src/app.py V2 sem iniciar servidor."""
    app_mod = importlib.import_module("src.app")
    assert hasattr(app_mod, "main")
    assert hasattr(app_mod, "load_recommender")
    assert hasattr(app_mod, "load_clip_embedder")
