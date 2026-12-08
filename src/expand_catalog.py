"""Expansão do catálogo visual com o dataset aberto Hugging Face fashion-product-images-small.

Preserva integralmente as 2.026 peças reais coletadas via web scraping brasileiro
(``data/processed/catalogo_moda.parquet``) e incorpora uma amostra balanceada de ~5.000 peças
do dataset aberto ``ashraq/fashion-product-images-small`` (via Parquet público do Hugging Face),
gerando o catálogo unificado ``data/processed/catalogo_completo.parquet`` (~7.000 peças).

Uso:
    python -m src.expand_catalog
    python -m src.expand_catalog --target-hf 5000 --force
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
import truststore
from urllib3.util.retry import Retry

from src.config import (
    CATALOG_FULL_PARQUET,
    CATALOG_PARQUET,
    EXPAND_META_JSON,
    HF_FASHION_PARQUET_URLS,
    HF_RAW_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    THUMB_SIZE,
    THUMBS_DIR,
)
from src.scrape_catalog import extract_color_palette

truststore.inject_into_ssl()

# Mapeamento limpo das subcategorias/tipos do HF para os 4 slots do Manequim Visual
_HF_SUPERIOR_SUBS = {"Topwear"}
_HF_SUPERIOR_ARTICLES = {
    "Tshirts", "Shirts", "Tops", "Sweatshirts", "Jackets", "Sweaters",
    "Blazers", "Coats", "Tunics", "Shrug", "Waistcoat", "Kurtas", "Kurtis",
}
_HF_INFERIOR_SUBS = {"Bottomwear"}
_HF_INFERIOR_ARTICLES = {
    "Jeans", "Trousers", "Shorts", "Track Pants", "Skirts", "Capris",
    "Leggings", "Jeggings", "Salwar", "Churidar",
}
_HF_CALCADO_MASTERS = {"Footwear"}
_HF_ACESSORIO_SUBS = {
    "Watches", "Bags", "Eyewear", "Belts", "Headwear", "Wallets",
    "Jewellery", "Scarves", "Ties", "Mufflers", "Stoles",
}
_HF_EXCLUDED_SUBS = {
    "Innerwear", "Loungewear and Nightwear", "Socks", "Apparel Set",
    "Dress", "Saree", "Nails", "Makeup", "Lips", "Fragrance", "Skin Care",
    "Skin", "Eyes", "Bath and Body", "Hair", "Free Gifts", "Vouchers",
}

# Cotas balanceadas para atingir ~5.000 peças de alta qualidade visual nos 4 slots
DEFAULT_HF_QUOTAS: dict[str, int] = {
    "superior": 1500,
    "inferior": 1250,
    "calcado": 1250,
    "acessorio": 1000,
}

# Mapeamento de usage (HF) -> estilo + ocasião principal
_USAGE_TO_STYLE: dict[str, str] = {
    "Casual": "basico_casual",
    "Sports": "esportivo",
    "Formal": "alfaiataria_social",
    "Smart Casual": "smart_casual",
    "Party": "alfaiataria_social",
    "Ethnic": "estampado_resort",
    "Travel": "minimalista_tech",
}

_STYLE_TO_OCCASION: dict[str, str] = {
    "basico_casual": "casual_dia",
    "smart_casual": "trabalho_esporte_fino",
    "minimalista_tech": "noite_urbano",
    "esportivo": "esportivo_academia",
    "estampado_resort": "verao_resort",
    "alfaiataria_social": "trabalho_esporte_fino",
}

_USAGE_TO_OCCASION: dict[str, str] = {
    "Casual": "casual_dia",
    "Sports": "esportivo_academia",
    "Formal": "trabalho_esporte_fino",
    "Smart Casual": "trabalho_esporte_fino",
    "Party": "noite_urbano",
    "Ethnic": "verao_resort",
    "Travel": "casual_dia",
}


def map_hf_row_to_taxonomy(
    master_cat: str,
    sub_cat: str,
    article_type: str,
    gender_raw: str,
    usage_raw: str,
) -> tuple[str | None, str, str, str, str]:
    """Mapeia metadados do HF para (categoria, subcategoria, genero_alvo, estilo, ocasiao)."""
    mc = str(master_cat or "").strip()
    sc = str(sub_cat or "").strip()
    at = str(article_type or "").strip()

    if sc in _HF_EXCLUDED_SUBS or mc not in {"Apparel", "Footwear", "Accessories"}:
        return None, "", "", "", ""

    categoria: str | None = None
    if mc in _HF_CALCADO_MASTERS:
        categoria = "calcado"
    elif sc in _HF_SUPERIOR_SUBS and at in _HF_SUPERIOR_ARTICLES:
        categoria = "superior"
    elif sc in _HF_INFERIOR_SUBS and at in _HF_INFERIOR_ARTICLES:
        categoria = "inferior"
    elif sc in _HF_ACESSORIO_SUBS:
        categoria = "acessorio"

    if categoria is None:
        return None, "", "", "", ""

    g_low = str(gender_raw or "").strip().lower()
    if g_low in {"men", "boys"}:
        genero = "masculino"
    elif g_low in {"women", "girls"}:
        genero = "feminino"
    else:
        genero = "unissex"

    usage = str(usage_raw or "Casual").strip()
    estilo = _USAGE_TO_STYLE.get(usage, "basico_casual")
    ocasiao = _USAGE_TO_OCCASION.get(usage, "casual_dia")
    subcat = at.lower().replace(" ", "_")
    return categoria, subcat, genero, estilo, ocasiao


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=0.8, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "busca-visual-moda-v2/1.0"})
    return session


def _download_hf_parquet(url: str, dst: Path, force: bool = False) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not force and dst.stat().st_size > 10_000_000:
        return dst
    session = _build_session()
    with session.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with dst.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 18):
                if chunk:
                    f.write(chunk)
    return dst


def _extract_image_bytes(img_cell: Any) -> bytes | None:
    if isinstance(img_cell, dict):
        b = img_cell.get("bytes")
        return bytes(b) if b else None
    if isinstance(img_cell, (bytes, bytearray)):
        return bytes(img_cell)
    return None


def expand_catalog_with_hf(
    scraped_parquet: Path = CATALOG_PARQUET,
    out_full_parquet: Path = CATALOG_FULL_PARQUET,
    thumbs_dir: Path = THUMBS_DIR,
    hf_raw_dir: Path = HF_RAW_DIR,
    meta_json: Path = EXPAND_META_JSON,
    quotas: dict[str, int] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Unifica o catálogo raspado brasileiro (2.026 peças) com ~5.000 peças balanceadas do HF."""
    if out_full_parquet.exists() and not force:
        return pd.read_parquet(out_full_parquet)

    t0 = time.perf_counter()
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    active_quotas = quotas or DEFAULT_HF_QUOTAS
    rng = np.random.default_rng(RANDOM_STATE)

    # 1. Carrega e padroniza o catálogo real raspado nas 8 vitrines brasileiras
    scraped_df = pd.read_parquet(scraped_parquet).copy()
    scraped_df["fonte_dados"] = "webscraping_br"
    scraped_df["ocasiao_base"] = scraped_df["estilo"].map(lambda s: _STYLE_TO_OCCASION.get(str(s), "casual_dia"))
    scraped_df["img_b64"] = ""
    if "descricao_curta" not in scraped_df.columns:
        scraped_df["descricao_curta"] = ""

    # 2. Baixa Parquet 0000 do Hugging Face (22.036 itens — mais que suficiente para 5.000 balanceados)
    pq_path = _download_hf_parquet(HF_FASHION_PARQUET_URLS[0], hf_raw_dir / "hf_fashion_0000.parquet", force=False)

    # Lê primeiro apenas colunas de metadados (super rápido, pouca RAM) para fazer amostragem estratificada!
    meta_cols = ["id", "gender", "masterCategory", "subCategory", "articleType", "baseColour", "usage", "productDisplayName"]
    meta_tbl = pq.read_table(pq_path, columns=meta_cols).to_pandas()

    mapped_rows: list[dict[str, Any]] = []
    for row_idx, r in enumerate(meta_tbl.itertuples(index=False)):
        cat, subcat, gen, est, oca = map_hf_row_to_taxonomy(
            r.masterCategory, r.subCategory, r.articleType, r.gender, r.usage
        )
        if cat is None or not str(r.productDisplayName or "").strip():
            continue
        mapped_rows.append(
            {
                "row_idx": row_idx,
                "hf_id": int(r.id),
                "titulo": str(r.productDisplayName).strip(),
                "categoria": cat,
                "subcategoria": subcat,
                "genero_alvo": gen,
                "estilo": est,
                "ocasiao_base": oca,
                "usage_hf": str(r.usage or "Casual"),
            }
        )

    cand_df = pd.DataFrame(mapped_rows)

    # Amostragem estratificada por (categoria, genero_alvo) respeitando as cotas por slot
    selected_parts: list[pd.DataFrame] = []
    for cat, q_cat in active_quotas.items():
        sub_c = cand_df[cand_df["categoria"] == cat]
        if len(sub_c) <= q_cat:
            selected_parts.append(sub_c)
            continue

        # Balanceia entre gêneros disponíveis na categoria
        gen_groups = list(sub_c.groupby("genero_alvo"))
        per_g = max(1, q_cat // len(gen_groups))
        chosen_idx: list[int] = []
        for _, gdf in gen_groups:
            take = min(len(gdf), per_g)
            chosen_idx.extend(rng.choice(gdf.index.to_numpy(), size=take, replace=False).tolist())

        # Completa cota com o restante da categoria
        if len(chosen_idx) < q_cat:
            rem = sub_c.index.difference(chosen_idx).to_numpy()
            if len(rem) > 0:
                extra = rng.choice(rem, size=min(len(rem), q_cat - len(chosen_idx)), replace=False).tolist()
                chosen_idx.extend(extra)
        selected_parts.append(sub_c.loc[chosen_idx[:q_cat]])

    sel_df = pd.concat(selected_parts, ignore_index=True).sort_values("row_idx").reset_index(drop=True)
    needed_rows = set(sel_df["row_idx"].tolist())
    meta_by_row = {int(r["row_idx"]): r for r in sel_df.to_dict(orient="records")}

    # 3. Extrai apenas as ~5.000 imagens selecionadas por batch (baixo consumo de RAM) e salva thumbs 224x224
    pf = pq.ParquetFile(pq_path)
    hf_records: list[dict[str, Any]] = []
    global_row = 0

    for rg_idx in range(pf.num_row_groups):
        rg_meta = pf.metadata.row_group(rg_idx)
        rg_end = global_row + rg_meta.num_rows
        if not any(global_row <= r_i < rg_end for r_i in needed_rows):
            global_row = rg_end
            continue

        img_col = pf.read_row_group(rg_idx, columns=["image"]).column("image").to_pylist()
        for local_i, img_cell in enumerate(img_col):
            cur_r = global_row + local_i
            if cur_r not in meta_by_row:
                continue
            m = meta_by_row[cur_r]
            item_id = f"hf_{m['hf_id']}"
            thumb_path = thumbs_dir / f"{item_id}.jpg"
            try:
                if thumb_path.exists():
                    img = Image.open(thumb_path).convert("RGB")
                else:
                    raw_bytes = _extract_image_bytes(img_cell)
                    if not raw_bytes:
                        continue
                    img = Image.open(BytesIO(raw_bytes)).convert("RGB")
                    img.thumbnail(THUMB_SIZE, Image.Resampling.LANCZOS)
                    canvas = Image.new("RGB", THUMB_SIZE, (248, 248, 248))
                    ox = (THUMB_SIZE[0] - img.size[0]) // 2
                    oy = (THUMB_SIZE[1] - img.size[1]) // 2
                    canvas.paste(img, (ox, oy))
                    canvas.save(thumb_path, format="JPEG", quality=85, optimize=True)
                    img = canvas

                cor_nome, hex_dom, paleta = extract_color_palette(img)
                hf_records.append(
                    {
                        "item_id": item_id,
                        "fonte_dados": "hf_fashion_small",
                        "loja": "Acervo Editorial (HF)",
                        "titulo": m["titulo"],
                        "descricao_curta": f"{m['subcategoria'].replace('_', ' ').title()} • {m['usage_hf']}",
                        "categoria": m["categoria"],
                        "subcategoria": m["subcategoria"],
                        "genero_alvo": m["genero_alvo"],
                        "estilo": m["estilo"],
                        "ocasiao_base": m["ocasiao_base"],
                        "preco_brl": 0.0,
                        "url_produto": "",
                        "url_imagem": "",
                        "cor_dominante": cor_nome,
                        "hex_dominante": hex_dom,
                        "paleta_hex": ",".join(paleta),
                        "thumb_relpath": thumb_path.relative_to(PROJECT_ROOT).as_posix(),
                        "img_b64": "",
                    }
                )
            except Exception:
                continue
        global_row = rg_end

    hf_df = pd.DataFrame(hf_records)

    # 4. Unifica esquema canônico (~7.000 peças)
    unified_cols = [
        "item_id", "fonte_dados", "loja", "titulo", "descricao_curta",
        "categoria", "subcategoria", "genero_alvo", "estilo", "ocasiao_base",
        "preco_brl", "url_produto", "url_imagem", "cor_dominante", "hex_dominante",
        "paleta_hex", "thumb_relpath", "img_b64",
    ]
    full_df = pd.concat([scraped_df[unified_cols], hf_df[unified_cols]], ignore_index=True)
    full_df = full_df.drop_duplicates(subset=["item_id"]).reset_index(drop=True)

    out_full_parquet.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(out_full_parquet, index=False, compression="snappy")

    meta = {
        "gerado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duracao_segundos": round(time.perf_counter() - t0, 2),
        "dataset_externo": "ashraq/fashion-product-images-small (Hugging Face Parquet)",
        "total_pecas_unificado": int(len(full_df)),
        "pecas_webscraping_br": int((full_df["fonte_dados"] == "webscraping_br").sum()),
        "pecas_hf_fashion": int((full_df["fonte_dados"] == "hf_fashion_small").sum()),
        "por_categoria": full_df["categoria"].value_counts().to_dict(),
        "por_genero": full_df["genero_alvo"].value_counts().to_dict(),
        "por_ocasiao_base": full_df["ocasiao_base"].value_counts().to_dict(),
        "tamanho_completo_kb": round(out_full_parquet.stat().st_size / 1024.0, 2),
    }
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return full_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Expande catálogo com ~5.000 peças do Hugging Face.")
    parser.add_argument("--force", action="store_true", help="Força reconstrução de catalogo_completo.parquet.")
    args = parser.parse_args()

    df = expand_catalog_with_hf(force=args.force)
    print(
        f"Catálogo unificado concluído: {len(df):,} peças "
        f"(BR={int((df['fonte_dados']=='webscraping_br').sum()):,} | "
        f"HF={int((df['fonte_dados']=='hf_fashion_small').sum()):,})"
    )
    print("Por categoria:", df["categoria"].value_counts().to_dict())
    print("Por gênero   :", df["genero_alvo"].value_counts().to_dict())


if __name__ == "__main__":
    main()
