"""Testes automatizados V3 do Consultor de Estilo Visual (sintéticos, sem rede).

Valida:
1. Portabilidade estrita (pathlib, zero C:\\Users ou segredos/tokens hardcoded em src/);
2. Parser HTML BS4, taxonomia BR + HF, extração de cor com máscara de fundo/pele YCbCr e isolamento;
3. Descritor HSV (96-d), tradutor PT->EN, recorte de margens e geração do Card PNG 4 Caixas;
4. PolyvoreCompatibilityScorer em NumPy puro (simetria matemática score(a,b) == score(b,a) e [0,1]);
5. Motor V3: 5 ocasiões + Negative Prompting, trava multi-peça (`locked_pieces`), MMR multi-acervo e explicação;
6. Importação headless segura de ``src/app.py``.
"""

from __future__ import annotations

import importlib
from io import BytesIO
import re

import numpy as np
import pandas as pd
from PIL import Image

from src.color_mask import compute_center_skin_ratio, extract_garment_color_palette, isolate_garment_on_white
from src.compatibility_model import PolyvoreCompatibilityScorer
from src.config import CATEGORIES, OCCASIONS, PROJECT_ROOT
from src.embeddings import HSVColorDescriptor, translate_pt_fashion_query
from src.expand_catalog import map_hf_row_to_taxonomy
from src.image_quality import assess_image_quality, auto_trim_editorial
from src.lookbook_card import crop_image_margins, crop_lower_body_focus, render_mannequin_card_png
from src.recommender import FashionVisualRecommender, color_harmony_score
from src.scrape_catalog import clean_html_bs4, infer_category_and_subcategory


def _make_synthetic_fashion_setup(dim: int = 64) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    records = [
        ("s1", "webscraping_br", "Hering", "Camiseta Basica Preta Masculina", "superior", "camiseta", "masculino", "basico_casual", "casual_dia", "preto", 89.9),
        ("s2", "webscraping_br", "Insider", "Tech T-Shirt Preta Minimal", "superior", "camiseta", "unissex", "minimalista_tech", "noite_urbano", "preto", 169.0),
        ("s3", "hf_fashion_small", "Acervo Editorial (HF)", "Navy Linen Tailored Shirt", "superior", "shirts", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "azul_marinho", 0.0),
        ("s4", "webscraping_br", "FARM Rio", "Blusa Estampada Floral Feminina", "superior", "blusa", "feminino", "estampado_resort", "verao_resort", "vermelho_vinho", 359.0),
        ("i1", "webscraping_br", "Reserva", "Calca Chino Bege Masculina", "inferior", "calca", "masculino", "smart_casual", "trabalho_esporte_fino", "bege_nude", 459.0),
        ("i2", "webscraping_br", "Hering", "Calca Jeans Azul Masculina", "inferior", "calca", "masculino", "basico_casual", "casual_dia", "azul_marinho", 229.0),
        ("i3", "hf_fashion_small", "Acervo Editorial (HF)", "Black Slim Track Pants", "inferior", "track_pants", "masculino", "esportivo", "esportivo_academia", "preto", 0.0),
        ("i4", "webscraping_br", "FARM Rio", "Saia Midi Branca Feminina", "inferior", "saia", "feminino", "estampado_resort", "verao_resort", "branco", 389.0),
        ("c1", "webscraping_br", "Yuool", "Tenis Minimalista Branco Unissex", "calcado", "tenis", "unissex", "minimalista_tech", "casual_dia", "branco", 499.0),
        ("c2", "webscraping_br", "Olympikus", "Tenis Running Preto Esportivo", "calcado", "tenis", "unissex", "esportivo", "esportivo_academia", "preto", 299.0),
        ("c3", "hf_fashion_small", "Acervo Editorial (HF)", "Brown Leather Derby Shoes", "calcado", "formal_shoes", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "marrom_caramelo", 0.0),
        ("c4", "webscraping_br", "FARM Rio", "Sandalia Rasteira Bege Feminina", "calcado", "sandalia", "feminino", "estampado_resort", "verao_resort", "bege_nude", 349.0),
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

    cat_centers = {c: rng.normal(0, 1, dim).astype(np.float32) for c in CATEGORIES}
    clip_embs = np.vstack(
        [cat_centers[row["categoria"]] + rng.normal(0, 0.15, dim).astype(np.float32) for _, row in df.iterrows()]
    )
    hsv_embs = rng.uniform(0.1, 1.0, size=(len(df), 96)).astype(np.float32)
    return df, clip_embs, hsv_embs


def test_portability_no_hardcoded_local_paths_or_secrets() -> None:
    """Garante zero caminhos locais absolutos ou tokens secretos hardcoded em src/."""
    src_dir = PROJECT_ROOT / "src"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 10
    forbidden_substrings = ("C:\\Users", "C:/Users", "/Users/", "ghp_", "sk-proj-")
    hf_secret_re = re.compile(r"hf_[A-Za-z0-9]{20,}")
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden_substrings:
            assert token not in text, f"Padrão proibido '{token}' encontrado em {py_file.name}"
        assert not hf_secret_re.search(text), f"Possível token HF encontrado em {py_file.name}"


def test_color_mask_ignores_studio_background_and_skin_and_isolates() -> None:
    """Valida que a máscara YCbCr+fundo ignora fundo branco e pele, detectando a cor real da roupa."""
    # Fundo branco 120x120 com faixa de pele + peça preta no centro (deve detectar 'preto', não 'branco')
    img = Image.new("RGB", (120, 120), (250, 250, 250))
    for x in range(42, 78):
        for y in range(15, 35):
            img.putpixel((x, y), (218, 168, 138))  # Tom de pele
        for y in range(36, 98):
            img.putpixel((x, y), (22, 24, 28))     # Calça/blusa preta
    cor, hx, pal = extract_garment_color_palette(img)
    assert cor == "preto"
    assert hx.startswith("#") and len(pal) >= 1

    isolated = isolate_garment_on_white(img)
    assert isolated.size[0] >= 32 and isolated.size[1] >= 32

    # Valida também BS4, taxonomia BR + HF e HSV
    assert clean_html_bs4("<div><p>Camiseta <b>100% algodão</b></p><script>x()</script></div>") == "Camiseta 100% algodão"
    assert infer_category_and_subcategory("Tênis Running Olympikus")[0] == "calcado"
    assert map_hf_row_to_taxonomy("Apparel", "Bottomwear", "Trousers", "Men", "Formal")[:3] == ("inferior", "trousers", "masculino")
    hsv_vec = HSVColorDescriptor().encode_image(img)
    assert hsv_vec.shape == (96,) and np.isclose(np.linalg.norm(hsv_vec), 1.0, atol=1e-4)


def test_polyvore_scorer_symmetry_and_png_card_and_translation() -> None:
    """Valida simetria do Scorer Neural Polyvore em NumPy, tradução PT->EN e Card PNG 4 Caixas."""
    rng = np.random.default_rng(11)
    weights = {
        "proj_w": rng.normal(0, 0.1, (512, 64)).astype(np.float16),
        "proj_b": np.zeros(64, dtype=np.float16),
        "ln_g": np.ones(64, dtype=np.float16),
        "ln_b": np.zeros(64, dtype=np.float16),
        "fc1_w": rng.normal(0, 0.1, (192, 32)).astype(np.float16),
        "fc1_b": np.zeros(32, dtype=np.float16),
        "fc2_w": rng.normal(0, 0.1, (32, 1)).astype(np.float16),
        "fc2_b": np.zeros(1, dtype=np.float16),
    }
    scorer = PolyvoreCompatibilityScorer(weights)
    va = rng.normal(0, 1, (4, 512)).astype(np.float32)
    vb = rng.normal(0, 1, (4, 512)).astype(np.float32)
    p_ab = scorer.score_pairs(va, vb)
    p_ba = scorer.score_pairs(vb, va)
    assert np.allclose(p_ab, p_ba, atol=1e-5)
    assert np.all((p_ab >= 0.0) & (p_ab <= 1.0))

    en_q = translate_pt_fashion_query("versão mais social tons escuros")
    assert "formal" in en_q.lower() and "dark" in en_q.lower()
    assert crop_image_margins(Image.new("RGB", (200, 300)), 30, 10, 10, 10).size == (160, 180)

    slots_imgs = {c: Image.new("RGB", (160, 160), (200, 190, 180)) for c in CATEGORIES}
    slots_meta = {
        c: {"titulo": f"Peça {c}", "loja": "Acervo", "cor_dominante": "preto", "hex_dominante": "#1E242B", "harmony_label": "Neutra Versátil", "compatibility_score": 0.9}
        for c in CATEGORIES
    }
    png_bytes = render_mannequin_card_png(
        slots_imgs, slots_meta, "superior", "Trabalho / Esporte Fino", "Masculino", ["#1E242B"], "Explicação de teste."
    )
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert Image.open(BytesIO(png_bytes)).size == (1000, 1360)


def test_mannequin_v3_multi_lock_and_negative_prompting() -> None:
    """Valida trava multi-peça (2 caixas travadas -> completa só as 2 destravadas), Negative Prompting e 5 ocasiões."""
    df, clip_embs, hsv_embs = _make_synthetic_fashion_setup(dim=64)
    rec = FashionVisualRecommender(df, clip_embs, hsv_embs, compatibility_scorer=None)

    rng = np.random.default_rng(7)
    for occ in OCCASIONS:
        occ_pos = rng.normal(0, 1, 64).astype(np.float32)
        occ_neg = rng.normal(0, 1, 64).astype(np.float32)
        # Trava 2 caixas: 'superior' (query) + 'calcado' (item c1) -> deve preencher apenas 'inferior' e 'acessorio'
        locked = {
            "calcado": {
                "item_id": "c1",
                "cor_dominante": "branco",
                "estilo": "minimalista_tech",
                "fonte_dados": "webscraping_br",
            }
        }
        look = rec.complete_the_look(
            query_clip_vec=rec.clip_embs[0],
            query_category="superior",
            query_style="smart_casual",
            query_color="preto",
            query_gender="masculino",
            occasion=occ,
            occasion_vec=occ_pos,
            occasion_neg_vec=occ_neg,
            locked_pieces=locked,
            text_adjustment="versão mais social",
            n_alternatives=3,
            exclude_item_id="s1",
        )
        assert set(look["look_principal"].keys()) == {"inferior", "acessorio"}
        assert set(look["locked_slots"]) == {"superior", "calcado"}
        assert all(it["genero_alvo"] in {"masculino", "unissex"} for it in look["look_principal"].values())
        assert "travadas" in look["explicacao_look"].lower()

    assert color_harmony_score("preto", "branco")[1] == "Neutra Versátil"


def test_visual_quality_gate_auto_trim_and_display_eligible_filter() -> None:
    """Valida Visual Quality Gate (rejeita 60x80, aprova HD), Auto-Trim editorial e filtro display_eligible."""
    # 1. Selo 60x80 borrado deve ser BLOQUEADO (display_eligible=False)
    tiny_img = Image.new("RGB", (60, 80), (245, 245, 245))
    q_tiny = assess_image_quality(tiny_img, orig_w=60, orig_h=80)
    assert q_tiny["display_eligible"] is False

    # 2. Foto HD 900x1200 nítida com peça contrastada no centro deve ser APROVADA (display_eligible=True)
    hd_img = Image.new("RGB", (900, 1200), (250, 250, 250))
    arr = np.asarray(hd_img, dtype=np.uint8).copy()
    arr[240:960, 220:680] = (30, 45, 70)
    # Adiciona textura/costura realista para nitidez Laplaciano
    arr[260:940:12, 240:660] = (55, 75, 110)
    hd_img = Image.fromarray(arr, mode="RGB")
    q_hd = assess_image_quality(hd_img, orig_w=900, orig_h=1200)
    assert q_hd["display_eligible"] is True
    assert q_hd["quality_score"] >= 0.70

    # 3. Auto-Trim deve remover excesso de bordas brancas
    trimmed = auto_trim_editorial(hd_img, pad_pct=0.05)
    assert trimmed.size[0] < hd_img.size[0] and trimmed.size[1] < hd_img.size[1]

    # 4. Motor deve filtrar estritamente display_eligible=True (nunca recomendar itens bloqueados)
    df, clip_embs, hsv_embs = _make_synthetic_fashion_setup(dim=64)
    df["display_eligible"] = True
    df.loc[df["item_id"] == "i1", "display_eligible"] = False
    rec = FashionVisualRecommender(df, clip_embs, hsv_embs, compatibility_scorer=None)
    look = rec.complete_the_look(
        query_clip_vec=rec.clip_embs[0],
        query_category="superior",
        query_gender="masculino",
        exclude_item_id="s1",
        only_display_eligible=True,
    )
    inf_ids = [it["item_id"] for it in look["alternativas_por_categoria"]["inferior"]]
    assert "i1" not in inf_ids


def test_diversity_mmr_5_options_pagination_and_accessory_hygiene() -> None:
    """Valida 5 opções diversas por caixa (MMR multi-atributo), paginação sem repetição e higiene de Acessório."""
    rng = np.random.default_rng(99)
    rows = [
        ("q_sup", "webscraping_br", "Aramis", "Camisa Social Branca", "superior", "camisa", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "branco", 299.0),
        # 6 calçados variados (subcategorias, cores e marcas distintas)
        ("sh1", "webscraping_br", "Democrata", "Sapato Social Preto", "calcado", "sapato", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "preto", 399.0),
        ("sh2", "webscraping_br", "Reserva", "Mocassim Couro Marrom", "calcado", "mocassim", "masculino", "smart_casual", "trabalho_esporte_fino", "marrom_caramelo", 499.0),
        ("sh3", "webscraping_br", "Yuool", "Tenis Minimalista Branco", "calcado", "tenis", "unissex", "minimalista_tech", "casual_dia", "branco", 499.0),
        ("sh4", "hf_fashion_hd", "Acervo Editorial HD (HF)", "Chelsea Leather Boot", "calcado", "bota", "masculino", "smart_casual", "noite_urbano", "cinza", 0.0),
        ("sh5", "webscraping_br", "Osklen", "Slip On Azul Marinho", "calcado", "slip_on", "unissex", "minimalista_tech", "casual_dia", "azul_marinho", 599.0),
        ("sh6", "webscraping_br", "Olympikus", "Tenis Running Preto", "calcado", "tenis", "unissex", "esportivo", "esportivo_academia", "preto", 299.0),
        # Acessórios incluindo micro-ruído 'Cordinha Para Oculos' (deve ser filtrado!)
        ("ac1", "webscraping_br", "Chilli Beans", "Cordinha Para Oculos Preta", "acessorio", "oculos", "unissex", "smart_casual", "casual_dia", "preto", 49.0),
        ("ac2", "webscraping_br", "Zerezes", "Oculos de Sol Preto", "acessorio", "oculos", "unissex", "smart_casual", "casual_dia", "preto", 599.0),
        ("ac3", "webscraping_br", "Aramis", "Cinto Couro Marrom", "acessorio", "cinto", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "marrom_caramelo", 199.0),
        ("ac4", "hf_fashion_hd", "Acervo Editorial HD (HF)", "Classic Silver Watch", "acessorio", "watches", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "cinza", 0.0),
        ("ac5", "webscraping_br", "Osklen", "Mochila Couro Preta", "acessorio", "mochila", "unissex", "minimalista_tech", "trabalho_esporte_fino", "preto", 699.0),
        ("ac6", "webscraping_br", "Democrata", "Carteira Couro Caramelo", "acessorio", "carteira", "masculino", "smart_casual", "trabalho_esporte_fino", "marrom_caramelo", 149.0),
        ("in1", "webscraping_br", "Aramis", "Calca Chino Bege", "inferior", "calca", "masculino", "alfaiataria_social", "trabalho_esporte_fino", "bege_nude", 399.0),
    ]
    df = pd.DataFrame(
        rows,
        columns=["item_id", "fonte_dados", "loja", "titulo", "categoria", "subcategoria", "genero_alvo", "estilo", "ocasiao_base", "cor_dominante", "preco_brl"],
    )
    df["hex_dominante"] = "#1e293b"
    df["paleta_hex"] = "#1e293b"
    df["url_produto"] = ""
    df["url_imagem"] = ""
    df["thumb_relpath"] = ""
    df["img_b64"] = ""
    df["display_eligible"] = True

    embs = rng.normal(0, 1, (len(df), 64)).astype(np.float32)
    rec = FashionVisualRecommender(df, embs, compatibility_scorer=None)

    look_1 = rec.complete_the_look(
        query_clip_vec=rec.clip_embs[0],
        query_category="superior",
        query_gender="masculino",
        n_alternatives=5,
        lambda_mmr=0.58,
        exclude_item_id="q_sup",
    )
    shoes_1 = look_1["alternativas_por_categoria"]["calcado"]
    assert len(shoes_1) == 5
    # Deve trazer >= 4 subcategorias distintas e >= 4 marcas distintas nas 5 opções!
    assert len({s["subcategoria"] for s in shoes_1}) >= 4
    assert len({s["loja"] for s in shoes_1}) >= 4

    # Micro-ruído 'Cordinha Para Oculos' não deve entrar quando há 5 acessórios genuínos
    acc_ids = [a["item_id"] for a in look_1["alternativas_por_categoria"]["acessorio"]]
    assert "ac1" not in acc_ids

    # Paginação ("Ver outras opções"): excluindo sh1..sh5 deve trazer sh6 no topo!
    look_2 = rec.complete_the_look(
        query_clip_vec=rec.clip_embs[0],
        query_category="superior",
        query_gender="masculino",
        n_alternatives=1,
        exclude_item_id="q_sup",
        exclude_item_ids={s["item_id"] for s in shoes_1},
    )
    assert look_2["alternativas_por_categoria"]["calcado"][0]["item_id"] == "sh6"


def test_v42_studio_gray_color_mask_skin_ratio_and_lower_body_crop() -> None:
    """Valida filtro de fundo cinza-claro de estúdio, detector de close-up em Acessório e recorte Parte Inferior."""
    # 1. Peça preta pequena em fundo cinza-claro de estúdio (S<22, V>210) deve ser detectada como 'preto'
    studio_img = Image.new("RGB", (120, 120), (226, 228, 230))
    for x in range(44, 76):
        for y in range(44, 76):
            studio_img.putpixel((x, y), (20, 22, 25))
    cor, _, _ = extract_garment_color_palette(studio_img)
    assert cor == "preto"

    # 2. Close-up de rosto/pele central -> skin_ratio > 0.38; packshot escuro -> skin_ratio < 0.05
    face_img = Image.new("RGB", (120, 120), (218, 168, 138))
    assert compute_center_skin_ratio(face_img) > 0.38
    assert compute_center_skin_ratio(studio_img) < 0.05

    # 3. Recorte inteligente de Parte Inferior em foto vertical (h/w > 1.35 -> 42% a 98% da altura)
    tall = Image.new("RGB", (400, 800), (200, 200, 200))
    cropped_inf = crop_lower_body_focus(tall, min_aspect=1.35)
    assert cropped_inf.size == (400, int(round(800 * 0.98)) - int(round(800 * 0.42)))
    square = Image.new("RGB", (400, 400), (200, 200, 200))
    assert crop_lower_body_focus(square, min_aspect=1.35).size == (400, 400)

    # 4. Nenhuma referência residual a 'V3' nos títulos de UI em src/app.py
    app_src = (PROJECT_ROOT / "src" / "app.py").read_text(encoding="utf-8")
    assert "Visual V3" not in app_src and "Offline V3" not in app_src and "Arquitetura V3" not in app_src


def test_streamlit_app_headless_import() -> None:
    """Valida importação limpa do src/app.py V3 sem iniciar servidor."""
    app_mod = importlib.import_module("src.app")
    assert hasattr(app_mod, "main")
    assert hasattr(app_mod, "load_recommender")
    assert hasattr(app_mod, "load_clip_embedder")
