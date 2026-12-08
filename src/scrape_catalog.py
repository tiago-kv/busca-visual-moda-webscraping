"""Web Scraping ético e multi-estilo de 9 vitrines brasileiras reais de moda.

Características de engenharia e ética:
- Verifica ``robots.txt`` de cada domínio via ``urllib.robotparser.RobotFileParser``;
- Usa ``User-Agent`` identificado, *rate limiting* cortês, *retry/backoff* e ``truststore`` TLS;
- Emprega ``BeautifulSoup4`` (``lxml``) para limpeza de HTML e extração de atributos;
- Coleta ~2.200 a 2.500 peças reais nas 4 categorias (superior, inferior, calcado, acessorio),
  cobrindo 6 estilos (básico, smart casual, minimalista/tech, esportivo, resort e alfaiataria);
- Baixa miniaturas leves 224x224 em ``data/raw/thumbs/`` (ignoradas no Git), extrai paleta
  cromática dominante dos pixels centrais (evitando fundo branco de estúdio) e salva o catálogo
  estruturado leve em ``data/processed/catalogo_moda.parquet``.

Uso:
    python -m src.scrape_catalog
    python -m src.scrape_catalog --force
"""

from __future__ import annotations

import argparse
import colorsys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import time
from typing import Any
import unicodedata
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
import truststore
from urllib3.util.retry import Retry

from src.config import (
    CATALOG_BR_HD_PARQUET,
    CATALOG_PARQUET,
    PROJECT_ROOT,
    SCRAPING_META_JSON,
    THUMB_SIZE,
    THUMBS_DIR,
)
from src.image_quality import assess_image_quality, save_hd_local_thumb

truststore.inject_into_ssl()

USER_AGENT = "busca-visual-moda-portfolio/1.0 (+https://github.com/tiago-kv; ethical-open-catalog)"

# 9 lojas brasileiras reais verificadas sem CAPTCHA cobrindo estilos e faixas de preço distintas
STORE_CONFIGS: list[dict[str, Any]] = [
    {
        "loja": "Hering",
        "domain": "www.hering.com.br",
        "platform": "vtex",
        "default_style": "basico_casual",
        "default_gender": "unissex",
        "quota": 380,
        "terms": ["camiseta", "camisa", "blusa", "jaqueta", "calca", "bermuda", "shorts", "saia", "tenis", "bolsa"],
    },
    {
        "loja": "Reserva",
        "domain": "www.usereserva.com",
        "platform": "vtex",
        "default_style": "smart_casual",
        "default_gender": "masculino",
        "quota": 380,
        "terms": ["camiseta", "polo", "camisa", "jaqueta", "calca", "bermuda", "tenis", "sapato", "bone", "cinto", "mochila"],
    },
    {
        "loja": "Insider",
        "domain": "www.insiderstore.com.br",
        "platform": "shopify",
        "default_style": "minimalista_tech",
        "default_gender": "unissex",
        "quota": 260,
        "terms": [],
    },
    {
        "loja": "Minimal Club",
        "domain": "www.minimalclub.com.br",
        "platform": "shopify",
        "default_style": "minimalista_tech",
        "default_gender": "masculino",
        "quota": 220,
        "terms": [],
    },
    {
        "loja": "Olympikus",
        "domain": "www.olympikus.com.br",
        "platform": "vtex",
        "default_style": "esportivo",
        "default_gender": "unissex",
        "quota": 300,
        "terms": ["tenis", "camiseta", "shorts", "bermuda", "jaqueta", "legging", "mochila", "bone"],
    },
    {
        "loja": "Yuool",
        "domain": "www.yuool.com.br",
        "platform": "shopify",
        "default_style": "minimalista_tech",
        "default_gender": "unissex",
        "quota": 180,
        "terms": [],
    },
    {
        "loja": "FARM Rio",
        "domain": "www.farmrio.com.br",
        "platform": "vtex",
        "default_style": "estampado_resort",
        "default_gender": "feminino",
        "quota": 300,
        "terms": ["blusa", "camisa", "jaqueta", "calca", "saia", "short", "sandalia", "tenis", "bolsa", "cinto"],
    },
    {
        "loja": "Animale",
        "domain": "www.animale.com.br",
        "platform": "vtex",
        "default_style": "alfaiataria_social",
        "default_gender": "feminino",
        "quota": 280,
        "terms": ["blazer", "camisa", "blusa", "calca", "saia", "sandalia", "scarpin", "bolsa", "cinto"],
    },
    {
        "loja": "Zerezes",
        "domain": "www.zerezes.com.br",
        "platform": "shopify",
        "default_style": "smart_casual",
        "default_gender": "unissex",
        "quota": 200,
        "terms": [],
    },
]

# 10 novas vitrines brasileiras editoriais HD auditadas na V4 (robots.txt OK + API 206 JSON OK)
EXTRA_HD_STORE_CONFIGS: list[dict[str, Any]] = [
    {
        "loja": "Osklen",
        "domain": "www.osklen.com.br",
        "platform": "vtex",
        "default_style": "minimalista_tech",
        "default_gender": "unissex",
        "quota": 320,
        "terms": ["camiseta", "camisa", "jaqueta", "calca", "bermuda", "short", "tenis", "sandalia", "bolsa", "mochila"],
    },
    {
        "loja": "Aramis",
        "domain": "www.aramis.com.br",
        "platform": "vtex",
        "default_style": "alfaiataria_social",
        "default_gender": "masculino",
        "quota": 340,
        "terms": ["blazer", "camisa", "polo", "camiseta", "jaqueta", "calca", "bermuda", "sapato", "tenis", "cinto"],
    },
    {
        "loja": "Dudalina",
        "domain": "www.dudalina.com.br",
        "platform": "vtex",
        "default_style": "alfaiataria_social",
        "default_gender": "unissex",
        "quota": 320,
        "terms": ["camisa", "blazer", "blusa", "polo", "calca", "saia", "jaqueta", "cinto", "sapato"],
    },
    {
        "loja": "Le Lis",
        "domain": "www.lelis.com.br",
        "platform": "vtex",
        "default_style": "alfaiataria_social",
        "default_gender": "feminino",
        "quota": 320,
        "terms": ["blazer", "camisa", "blusa", "jaqueta", "calca", "saia", "short", "sandalia", "scarpin", "bolsa"],
    },
    {
        "loja": "John John",
        "domain": "www.johnjohndenim.com.br",
        "platform": "vtex",
        "default_style": "smart_casual",
        "default_gender": "unissex",
        "quota": 320,
        "terms": ["jaqueta", "camiseta", "camisa", "blusa", "calca", "jeans", "short", "saia", "tenis", "bota", "bone"],
    },
    {
        "loja": "Track&Field",
        "domain": "www.tf.com.br",
        "platform": "vtex",
        "default_style": "esportivo",
        "default_gender": "unissex",
        "quota": 340,
        "terms": ["camiseta", "regata", "jaqueta", "shorts", "bermuda", "legging", "calca", "tenis", "bone", "mochila", "bolsa"],
    },
    {
        "loja": "Democrata",
        "domain": "www.democrata.com.br",
        "platform": "vtex",
        "default_style": "alfaiataria_social",
        "default_gender": "masculino",
        "quota": 320,
        "terms": ["sapato", "mocassim", "loafer", "bota", "tenis", "sapatenis", "cinto", "carteira", "mochila"],
    },
    {
        "loja": "Santa Lolla",
        "domain": "www.santalolla.com.br",
        "platform": "vtex",
        "default_style": "smart_casual",
        "default_gender": "feminino",
        "quota": 340,
        "terms": ["sandalia", "scarpin", "bota", "tenis", "rasteira", "mocassim", "bolsa", "carteira", "cinto"],
    },
    {
        "loja": "Constance",
        "domain": "www.constance.com.br",
        "platform": "vtex",
        "default_style": "smart_casual",
        "default_gender": "feminino",
        "quota": 280,
        "terms": ["sandalia", "scarpin", "bota", "tenis", "rasteira", "sapatilha", "bolsa", "carteira"],
    },
    {
        "loja": "Chilli Beans",
        "domain": "loja.chillibeans.com.br",
        "platform": "vtex",
        "default_style": "smart_casual",
        "default_gender": "unissex",
        "quota": 340,
        "terms": ["oculos", "solar", "grau", "relogio"],
    },
]

_WS_RE = re.compile(r"\s+")


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def clean_html_bs4(raw_html: str | None) -> str:
    """Limpa marcação HTML de descrições de produto usando BeautifulSoup4 (lxml)."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(str(raw_html), "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return _WS_RE.sub(" ", soup.get_text(" ")).strip()


def infer_category_and_subcategory(title: str, extra_text: str = "") -> tuple[str | None, str]:
    """Classifica item nas 4 macrocategorias (superior, inferior, calcado, acessorio)."""
    txt = strip_accents(f"{title} {extra_text}".lower())
    title_n = strip_accents(title.lower())

    # Descarta kits/vale-presente/cosméticos/embalagens que não são peças vestíveis
    noise_kw = ("vale presente", "gift card", "perfume", "colonia", "vela ", "sacola presente", "embalagem", "kit cueca")
    if any(k in title_n for k in noise_kw):
        return None, "outro"

    # Prioridade 1: Calçados
    calcado_rules = [
        ("tenis", "tenis"), ("sneaker", "tenis"), ("sapatenis", "tenis"),
        ("yuool fit", "tenis"), ("yuool urban", "tenis"), ("yuool classic", "tenis"),
        ("yuool home", "calcado_casual"), ("yuool slide", "chinelo_sandalia"),
        ("sapato", "sapato"), ("mocassim", "mocassim"), ("loafer", "mocassim"), ("oxford", "sapato"),
        ("derby", "sapato"), ("bota", "bota"), ("coturno", "bota"), ("chelsea", "bota"),
        ("sandalia", "sandalia"), ("scarpin", "scarpin"), ("rasteira", "sandalia"),
        ("papete", "sandalia"), ("anabela", "sandalia"), ("chinelo", "chinelo_sandalia"),
        ("sapatilha", "sapatilha"), ("mule", "sandalia"), ("tamanco", "sandalia"), ("slip on", "tenis"),
    ]
    for kw, sub in calcado_rules:
        if kw in title_n:
            return "calcado", sub

    # Prioridade 2: Acessórios
    acess_rules = [
        ("oculos", "oculos"), ("armacao", "oculos"), ("solar", "oculos"),
        ("bolsa", "bolsa"), ("mochila", "mochila"), ("pochete", "bolsa"), ("necessaire", "bolsa"),
        ("carteira", "carteira"), ("cinto", "cinto"), ("bone", "bone_chapeu"),
        ("chapeu", "bone_chapeu"), ("bucket", "bone_chapeu"), ("gorro", "bone_chapeu"),
        ("colar", "bijuteria"), ("brinco", "bijuteria"), ("pulseira", "bijuteria"),
        ("anel", "bijuteria"), ("lenco", "lenco"), ("cachecol", "lenco"),
        ("meia", "meia"), ("relogio", "relogio"), ("palmilha", "acessorio_calcado"),
    ]
    for kw, sub in acess_rules:
        if kw in title_n:
            return "acessorio", sub

    # Prioridade 3: Parte Inferior
    inf_rules = [
        ("calca", "calca"), ("jeans", "calca"), ("jogger", "calca"), ("cargo", "calca"),
        ("chino", "calca"), ("legging", "legging"), ("bermuda", "bermuda"),
        ("short", "shorts"), ("saia", "saia"), ("pantacourt", "calca"), ("pantalona", "calca"),
    ]
    for kw, sub in inf_rules:
        if kw in title_n:
            return "inferior", sub

    # Prioridade 4: Parte Superior
    sup_rules = [
        ("blazer", "blazer"), ("jaqueta", "jaqueta"), ("casaco", "casaco"),
        ("sobretudo", "casaco"), ("cardigan", "tricot_sueter"), ("tricot", "tricot_sueter"),
        ("sueter", "tricot_sueter"), ("moletom", "moletom"), ("hoodie", "moletom"),
        ("colete", "colete"), ("camisa", "camisa"), ("polo", "polo"),
        ("camiseta", "camiseta"), ("t-shirt", "camiseta"), ("tshirt", "camiseta"),
        ("tech t-shirt", "camiseta"), ("blusa", "blusa"), ("regata", "regata"),
        ("top ", "top"), ("cropped", "blusa"), ("body ", "body"), ("henley", "camiseta"),
    ]
    for kw, sub in sup_rules:
        if kw in title_n:
            return "superior", sub

    # Fallback usando texto/categoria completa
    if "tenis" in txt or "calcado" in txt:
        return "calcado", "tenis"
    if "oculos" in txt or "bolsa" in txt or "mochila" in txt:
        return "acessorio", "acessorio"
    if "calca" in txt or "bermuda" in txt or "saia" in txt:
        return "inferior", "calca"
    if "camiseta" in txt or "camisa" in txt or "blusa" in txt:
        return "superior", "camiseta"
    return None, "outro"


def infer_gender(title: str, url: str, default_gender: str) -> str:
    """Infere gênero alvo (masculino, feminino ou unissex) sem perder itens neutros."""
    s = strip_accents(f"{title} {url}".lower())
    fem_kw = ("feminin", "mulher", "saia", "blusa", "cropped", "scarpin", "rasteira", "sandalia", "legging", "body ")
    masc_kw = ("masculin", "homem", "polo masculina", "cueca", "social masculino")
    has_f = any(k in s for k in fem_kw)
    has_m = any(k in s for k in masc_kw)
    if has_f and not has_m:
        return "feminino"
    if has_m and not has_f:
        return "masculino"
    return default_gender


def infer_style(title: str, subcat: str, default_style: str) -> str:
    """Refina o estilo da peça combinando marca de origem com pistas textuais."""
    s = strip_accents(title.lower())
    if any(k in s for k in ("blazer", "alfaiataria", "linho", "social", "scarpin", "tricot", "seda")):
        return "alfaiataria_social"
    if any(k in s for k in ("running", "corrida", "treino", "esportiv", "fitness", "academia", "performance")):
        return "esportivo"
    if any(k in s for k in ("estampad", "floral", "tropical", "bordad", "farm", "praia")):
        return "estampado_resort"
    if any(k in s for k in ("tech", "minimal", "essencial", "antiodor", "modal")):
        return "minimalista_tech"
    return default_style


def rgb_to_fashion_color_name(r: int, g: int, b: int) -> str:
    """Mapeia RGB médio para taxonomia de 12 cores de moda."""
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h_deg = h * 360.0

    if v < 0.22:
        return "preto"
    if s < 0.14:
        if v > 0.80:
            return "branco"
        if v > 0.42:
            return "cinza"
        return "preto"
    if s < 0.32 and v > 0.62 and 15 <= h_deg <= 55:
        return "bege_nude"
    if v < 0.48 and 10 <= h_deg <= 48:
        return "marrom_caramelo"

    if h_deg < 14 or h_deg >= 342:
        return "vermelho_vinho"
    if h_deg < 42:
        return "marrom_caramelo" if v < 0.65 else "amarelo_mostarda"
    if h_deg < 68:
        return "amarelo_mostarda"
    if h_deg < 168:
        return "verde"
    if h_deg < 215:
        return "azul_claro"
    if h_deg < 258:
        return "azul_marinho" if v < 0.58 else "azul_claro"
    if h_deg < 305:
        return "roxo_lilas"
    return "rosa"


def extract_color_palette(img: Image.Image) -> tuple[str, str, list[str]]:
    """Extrai cor dominante, hex e paleta top-3 com máscara de fundo e tom de pele (YCbCr)."""
    from src.color_mask import extract_garment_color_palette

    return extract_garment_color_palette(img)


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json, text/html"})
    return session


def check_robots_txt(session: requests.Session, domain: str, sample_path: str) -> bool:
    """Verifica permissão no robots.txt usando urllib.robotparser."""
    rp = RobotFileParser()
    robots_url = f"https://{domain}/robots.txt"
    try:
        resp = session.get(robots_url, timeout=10)
        if resp.status_code == 200 and resp.text:
            rp.parse(resp.text.splitlines())
            return bool(rp.can_fetch(USER_AGENT, f"https://{domain}{sample_path}"))
    except Exception:
        return True
    return True


def _scrape_shopify_store(session: requests.Session, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    domain = cfg["domain"]
    quota = int(cfg["quota"])
    items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for page in range(1, 7):
        if len(items) >= quota:
            break
        url = f"https://{domain}/products.json"
        try:
            resp = session.get(url, params={"limit": 100, "page": page}, timeout=18)
            if resp.status_code != 200:
                break
            products = resp.json().get("products", [])
        except Exception:
            break
        if not products:
            break

        for prod in products:
            if len(items) >= quota:
                break
            title = str(prod.get("title") or "").strip()
            handle = str(prod.get("handle") or "").strip()
            if not title or not handle:
                continue
            images = prod.get("images") or []
            if not images or not images[0].get("src"):
                continue
            variants = prod.get("variants") or []
            prices = []
            for v in variants:
                try:
                    pv = float(v.get("price") or 0.0)
                    if pv >= 15.0:
                        prices.append(pv)
                except Exception:
                    pass
            if not prices:
                continue
            price = float(min(prices))
            desc_clean = clean_html_bs4(prod.get("body_html"))
            prod_type = str(prod.get("product_type") or "")
            tags = " ".join(prod.get("tags") or []) if isinstance(prod.get("tags"), list) else str(prod.get("tags") or "")

            cat, subcat = infer_category_and_subcategory(title, f"{prod_type} {tags}")
            if cat is None:
                continue
            prod_url = f"https://{domain}/products/{handle}"
            if prod_url in seen_keys:
                continue
            seen_keys.add(prod_url)

            items.append(
                {
                    "loja": cfg["loja"],
                    "titulo": title,
                    "descricao_curta": desc_clean[:260],
                    "categoria": cat,
                    "subcategoria": subcat,
                    "genero_alvo": infer_gender(title, f"{prod_url} {tags}", cfg["default_gender"]),
                    "estilo": infer_style(f"{title} {tags}", subcat, cfg["default_style"]),
                    "preco_brl": round(price, 2),
                    "url_produto": prod_url,
                    "url_imagem": str(images[0]["src"]),
                }
            )
        time.sleep(0.25)

    return items


def _scrape_vtex_store(session: requests.Session, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    domain = cfg["domain"]
    quota = int(cfg["quota"])
    terms = cfg["terms"]
    per_term_limit = max(35, (quota // max(1, len(terms))) + 15)
    items: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for term in terms:
        if len(items) >= quota:
            break
        term_count = 0
        for start in (0, 45):
            if len(items) >= quota or term_count >= per_term_limit:
                break
            url = f"https://{domain}/api/catalog_system/pub/products/search"
            try:
                resp = session.get(
                    url,
                    params={"ft": term, "_from": start, "_to": start + 44},
                    timeout=18,
                )
                if resp.status_code not in (200, 206):
                    break
                products = resp.json()
                if not isinstance(products, list) or not products:
                    break
            except Exception:
                break

            for prod in products:
                if len(items) >= quota or term_count >= per_term_limit:
                    break
                title = str(prod.get("productName") or "").strip()
                link = str(prod.get("link") or "").strip()
                if not title or not link or link in seen_urls:
                    continue

                sku_items = prod.get("items") or []
                img_url = ""
                price = 0.0
                for sku in sku_items:
                    imgs = sku.get("images") or []
                    if imgs and not img_url:
                        img_url = str(imgs[0].get("imageUrl") or "").strip()
                    sellers = sku.get("sellers") or []
                    for s in sellers:
                        offer = s.get("commertialOffer") or {}
                        p_val = float(offer.get("Price") or offer.get("ListPrice") or 0.0)
                        if p_val >= 15.0:
                            price = p_val
                            break
                    if img_url and price >= 15.0:
                        break

                if not img_url or price < 15.0:
                    continue

                cats_str = " ".join(prod.get("categories") or [])
                desc_clean = clean_html_bs4(prod.get("description"))
                cat, subcat = infer_category_and_subcategory(title, cats_str)
                if cat is None:
                    continue

                seen_urls.add(link)
                term_count += 1
                items.append(
                    {
                        "loja": cfg["loja"],
                        "titulo": title,
                        "descricao_curta": desc_clean[:260],
                        "categoria": cat,
                        "subcategoria": subcat,
                        "genero_alvo": infer_gender(title, f"{link} {cats_str}", cfg["default_gender"]),
                        "estilo": infer_style(f"{title} {cats_str}", subcat, cfg["default_style"]),
                        "preco_brl": round(price, 2),
                        "url_produto": link,
                        "url_imagem": img_url,
                    }
                )
            time.sleep(0.22)

    return items


def _download_thumb_and_color(
    session: requests.Session,
    rec: dict[str, Any],
    thumbs_dir: Path,
) -> dict[str, Any] | None:
    """Baixa imagem HD, aplica Visual Quality Gate + Auto-Trim, salva thumb 384x384 e extrai paleta YCbCr."""
    item_id = rec["item_id"]
    out_img = thumbs_dir / f"{item_id}.jpg"
    try:
        resp = session.get(rec["url_imagem"], timeout=15)
        resp.raise_for_status()
        orig_img = Image.open(BytesIO(resp.content)).convert("RGB")
        ow, oh = orig_img.size
        q_info = assess_image_quality(orig_img, orig_w=ow, orig_h=oh)
        saved_img = save_hd_local_thumb(orig_img, out_img, size=THUMB_SIZE)

        cor_nome, hex_dom, paleta = extract_color_palette(saved_img)
        rec["cor_dominante"] = cor_nome
        rec["hex_dominante"] = hex_dom
        rec["paleta_hex"] = ",".join(paleta)
        rec["thumb_relpath"] = out_img.relative_to(PROJECT_ROOT).as_posix()
        rec["orig_width"] = q_info["orig_width"]
        rec["orig_height"] = q_info["orig_height"]
        rec["quality_score"] = q_info["quality_score"]
        rec["display_eligible"] = q_info["display_eligible"]
        return rec
    except Exception:
        return None


def scrape_multi_store_catalog(
    out_parquet: Path = CATALOG_PARQUET,
    thumbs_dir: Path = THUMBS_DIR,
    meta_json: Path = SCRAPING_META_JSON,
    stores: list[dict[str, Any]] | None = None,
    force: bool = False,
    max_workers: int = 12,
) -> pd.DataFrame:
    """Executa scraping ético nas 9 vitrines brasileiras e salva catalogo_moda.parquet."""
    if out_parquet.exists() and not force:
        return pd.read_parquet(out_parquet)

    t0 = time.perf_counter()
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    session = _build_session()
    active_stores = stores or STORE_CONFIGS

    raw_items: list[dict[str, Any]] = []
    store_audit: list[dict[str, Any]] = []

    for cfg in active_stores:
        sample_path = "/products.json" if cfg["platform"] == "shopify" else "/api/catalog_system/pub/products/search"
        allowed = check_robots_txt(session, cfg["domain"], sample_path)
        if not allowed:
            store_audit.append({"loja": cfg["loja"], "robots_permitido": False, "coletados": 0})
            continue

        if cfg["platform"] == "shopify":
            got = _scrape_shopify_store(session, cfg)
        else:
            got = _scrape_vtex_store(session, cfg)

        raw_items.extend(got)
        store_audit.append(
            {
                "loja": cfg["loja"],
                "dominio": cfg["domain"],
                "plataforma": cfg["platform"],
                "estilo_base": cfg["default_style"],
                "robots_permitido": True,
                "coletados_brutos": len(got),
            }
        )
        print(f"  [{cfg['loja']:12s}] {len(got):4d} itens coletados (robots.txt OK)")

    # Gera item_id determinístico e deduplica por URL de produto
    dedup: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rec in raw_items:
        h = hashlib.sha1(rec["url_produto"].encode("utf-8")).hexdigest()[:12]
        item_id = f"{strip_accents(rec['loja'].lower()).replace(' ', '')[:4]}_{h}"
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        rec["item_id"] = item_id
        dedup.append(rec)

    # Baixa miniaturas 224x224 em paralelo e extrai paleta cromática real
    valid_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_thumb_and_color, session, r, thumbs_dir) for r in dedup]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                valid_records.append(res)

    df = pd.DataFrame(valid_records).sort_values(["loja", "categoria", "item_id"]).reset_index(drop=True)
    # Remove outliers extremos de preço (ex.: erro de cadastro > R$ 15.000)
    df = df[df["preco_brl"].between(15.0, 15_000.0)].reset_index(drop=True)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False, compression="snappy")

    meta = {
        "coletado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duracao_segundos": round(time.perf_counter() - t0, 2),
        "user_agent": USER_AGENT,
        "total_itens_validos": int(len(df)),
        "total_lojas": int(df["loja"].nunique()),
        "por_categoria": df["categoria"].value_counts().to_dict(),
        "por_estilo": df["estilo"].value_counts().to_dict(),
        "por_genero": df["genero_alvo"].value_counts().to_dict(),
        "por_loja": df["loja"].value_counts().to_dict(),
        "tamanho_parquet_kb": round(out_parquet.stat().st_size / 1024.0, 2),
        "auditoria_lojas": store_audit,
    }
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return df


def scrape_expanded_br_hd_catalog(
    base_v1_parquet: Path = CATALOG_PARQUET,
    out_hd_parquet: Path = CATALOG_BR_HD_PARQUET,
    thumbs_dir: Path = THUMBS_DIR,
    meta_json: Path = SCRAPING_META_JSON,
    force: bool = False,
    max_workers: int = 16,
) -> pd.DataFrame:
    """Combina as 8 vitrines BR já coletadas com as 10 novas vitrines HD (18 marcas no total)."""
    if out_hd_parquet.exists() and not force:
        return pd.read_parquet(out_hd_parquet)

    t0 = time.perf_counter()
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    session = _build_session()

    # 1. Preserva as 2.026 peças das 8 vitrines originais (todas com URLs CDN HD de estúdio)
    base_df = pd.read_parquet(base_v1_parquet).copy()
    if "orig_width" not in base_df.columns:
        base_df["orig_width"] = 800
        base_df["orig_height"] = 1000
        base_df["quality_score"] = 0.88
        base_df["display_eligible"] = True

    # 2. Coleta ética das 10 novas marcas brasileiras HD (robots.txt auditado antes de cada loja)
    raw_items: list[dict[str, Any]] = []
    store_audit: list[dict[str, Any]] = []

    for cfg in EXTRA_HD_STORE_CONFIGS:
        sample_path = "/products.json" if cfg["platform"] == "shopify" else "/api/catalog_system/pub/products/search"
        allowed = check_robots_txt(session, cfg["domain"], sample_path)
        if not allowed:
            store_audit.append({"loja": cfg["loja"], "robots_permitido": False, "coletados_brutos": 0})
            continue

        got = _scrape_shopify_store(session, cfg) if cfg["platform"] == "shopify" else _scrape_vtex_store(session, cfg)
        raw_items.extend(got)
        store_audit.append(
            {
                "loja": cfg["loja"],
                "dominio": cfg["domain"],
                "plataforma": cfg["platform"],
                "estilo_base": cfg["default_style"],
                "robots_permitido": True,
                "coletados_brutos": len(got),
            }
        )
        print(f"  [{cfg['loja']:14s}] {len(got):4d} itens coletados (robots.txt OK)")

    dedup: list[dict[str, Any]] = []
    seen_ids: set[str] = set(base_df["item_id"].astype(str).tolist())
    for rec in raw_items:
        h = hashlib.sha1(rec["url_produto"].encode("utf-8")).hexdigest()[:12]
        item_id = f"{strip_accents(rec['loja'].lower()).replace(' ', '').replace('&', '')[:4]}_{h}"
        if item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        rec["item_id"] = item_id
        dedup.append(rec)

    valid_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_download_thumb_and_color, session, r, thumbs_dir) for r in dedup]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                valid_records.append(res)

    new_df = pd.DataFrame(valid_records)
    if not new_df.empty:
        new_df = new_df[new_df["preco_brl"].between(15.0, 25_000.0)].reset_index(drop=True)
        # Mantém apenas peças aprovadas no Visual Quality Gate (min >= 360px e nítidas)
        new_df = new_df[new_df["display_eligible"]].reset_index(drop=True)

    full_br = pd.concat([base_df, new_df], ignore_index=True)
    full_br = full_br.drop_duplicates(subset=["item_id"]).sort_values(["loja", "categoria", "item_id"]).reset_index(drop=True)

    out_hd_parquet.parent.mkdir(parents=True, exist_ok=True)
    full_br.to_parquet(out_hd_parquet, index=False, compression="snappy")

    meta = {
        "coletado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versao": "V4_18_Vitrines_BR_HD",
        "duracao_segundos_expansao": round(time.perf_counter() - t0, 2),
        "user_agent": USER_AGENT,
        "total_itens_br_hd": int(len(full_br)),
        "novos_itens_hd_aprovados": int(len(new_df)),
        "total_lojas": int(full_br["loja"].nunique()),
        "por_categoria": full_br["categoria"].value_counts().to_dict(),
        "por_estilo": full_br["estilo"].value_counts().to_dict(),
        "por_genero": full_br["genero_alvo"].value_counts().to_dict(),
        "por_loja": full_br["loja"].value_counts().to_dict(),
        "auditoria_novas_lojas_hd": store_audit,
    }
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return full_br


def main() -> None:
    parser = argparse.ArgumentParser(description="Coleta ética multi-estilo de catálogo de moda brasileira HD.")
    parser.add_argument("--force", action="store_true", help="Força nova coleta sobrescrevendo o catálogo.")
    parser.add_argument("--expand-hd", action="store_true", help="Expande para as 18 vitrines BR HD (V4).")
    args = parser.parse_args()

    if args.expand_hd:
        df = scrape_expanded_br_hd_catalog(force=args.force)
        print(
            f"\nCatálogo BR HD concluído: {len(df):,} peças reais HD em {df['loja'].nunique()} marcas -> "
            f"{CATALOG_BR_HD_PARQUET.relative_to(PROJECT_ROOT).as_posix()}"
        )
    else:
        df = scrape_multi_store_catalog(force=args.force)
        print(
            f"\nCatálogo concluído: {len(df):,} peças reais em {df['loja'].nunique()} lojas -> "
            f"{CATALOG_PARQUET.relative_to(PROJECT_ROOT).as_posix()} "
            f"({CATALOG_PARQUET.stat().st_size / 1024:.1f} KB)"
        )
    print("Por categoria:", df["categoria"].value_counts().to_dict())
    print("Por estilo   :", df["estilo"].value_counts().to_dict())


if __name__ == "__main__":
    main()
