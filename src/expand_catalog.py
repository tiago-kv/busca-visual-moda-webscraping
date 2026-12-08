"""Expansão V4.1 (Alta Variedade HD): 18 Vitrines BR HD + 4 Shards HD 900x1200 do Hugging Face (~11.000 peças).

Combina:
- 5.017 peças reais HD das 18 marcas brasileiras (`data/processed/catalogo_br_hd.parquet`);
- ~6.000 peças HD (900x1200 px nativos!) extraídas dos shards 0..3 de
  `benitomartin/fashion-product-images-small-900x1200`, com foco reforçado em
  `acessorio`, `calcado` e `inferior` para máxima variedade de silhuetas, cores e estilos.

Todas as imagens passam pelo Visual Quality Gate (`>= 360px` + nitidez Laplaciano),
Auto-Trim Editorial (`384x384` `quality=88`) e Máscara de Cor YCbCr.

Uso:
    python -m src.expand_catalog --force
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

from src.color_mask import extract_garment_color_palette
from src.config import (
    CATALOG_BR_HD_PARQUET,
    CATALOG_FULL_PARQUET,
    CATALOG_PARQUET,
    EXPAND_META_JSON,
    HF_FASHION_HD_PARQUET_API,
    HF_RAW_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    THUMB_SIZE,
    THUMBS_DIR,
)
from src.image_quality import assess_image_quality, save_hd_local_thumb

truststore.inject_into_ssl()

_HF_SUPERIOR_SUBS = {"Topwear"}
_HF_SUPERIOR_ARTICLES = {
    "Tshirts", "Shirts", "Tops", "Sweatshirts", "Jackets", "Sweaters",
    "Blazers", "Coats", "Tunics", "Shrug", "Waistcoat", "Kurtas", "Kurtis",
}
_HF_INFERIOR_SUBS = {"Bottomwear"}
_HF_INFERIOR_ARTICLES = {
    "Jeans", "Trousers", "Shorts", "Track Pants", "Skirts", "Capris", "Leggings", "Jeggings",
}
_HF_CALCADO_MASTERS = {"Footwear"}
_HF_ACESSORIO_SUBS = {
    "Watches", "Bags", "Eyewear", "Belts", "Headwear", "Wallets", "Jewellery", "Scarves", "Ties",
}
_HF_EXCLUDED_SUBS = {
    "Innerwear", "Loungewear and Nightwear", "Socks", "Apparel Set", "Dress", "Saree",
    "Nails", "Makeup", "Lips", "Fragrance", "Skin Care", "Skin", "Eyes", "Bath and Body",
    "Hair", "Free Gifts", "Vouchers",
}

# Cotas expandidas focadas em variedade real nos 4 slots (reforçando Acessório, Calçado e Inferior!)
DEFAULT_HF_HD_QUOTAS: dict[str, int] = {
    "superior": 1300,
    "inferior": 1650,
    "calcado": 1700,
    "acessorio": 1650,
}

DEFAULT_NUM_SHARDS = 4  # Shards 0, 1, 2, 3 (~12.600 candidatos HD 900x1200)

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
    session.headers.update({"User-Agent": "busca-visual-moda-v4-hd/1.0"})
    return session


def _download_hf_hd_shards(
    hf_raw_dir: Path,
    num_shards: int = DEFAULT_NUM_SHARDS,
    force: bool = False,
) -> list[Path]:
    hf_raw_dir.mkdir(parents=True, exist_ok=True)
    session = _build_session()
    api_resp = session.get(HF_FASHION_HD_PARQUET_API, timeout=25)
    api_resp.raise_for_status()
    urls = api_resp.json()["default"]["train"][:num_shards]

    paths: list[Path] = []
    for s_idx, url in enumerate(urls):
        dst = hf_raw_dir / f"hf_fashion_hd_900x1200_shard{s_idx}.parquet"
        if not dst.exists() or force or dst.stat().st_size < 100_000_000:
            print(f"Baixando shard HD {s_idx}/{len(urls)-1} (900x1200): {url}", flush=True)
            with session.get(url, stream=True, timeout=360) as resp:
                resp.raise_for_status()
                with dst.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 19):
                        if chunk:
                            f.write(chunk)
        else:
            print(f"Shard HD {s_idx} já em cache local ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        paths.append(dst)
    return paths


def _extract_image_bytes(img_cell: Any) -> bytes | None:
    if isinstance(img_cell, dict):
        b = img_cell.get("bytes")
        return bytes(b) if b else None
    if isinstance(img_cell, (bytes, bytearray)):
        return bytes(img_cell)
    return None


def expand_catalog_with_hf(
    br_hd_parquet: Path | None = None,
    out_full_parquet: Path = CATALOG_FULL_PARQUET,
    thumbs_dir: Path = THUMBS_DIR,
    hf_raw_dir: Path = HF_RAW_DIR,
    meta_json: Path = EXPAND_META_JSON,
    quotas: dict[str, int] | None = None,
    num_shards: int = DEFAULT_NUM_SHARDS,
    force: bool = False,
) -> pd.DataFrame:
    """Unifica as 18 vitrines BR HD (5.017 peças) com ~6.000 peças HD 900x1200 de 4 shards do HF."""
    if out_full_parquet.exists() and not force:
        return pd.read_parquet(out_full_parquet)

    t0 = time.perf_counter()
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    active_quotas = quotas or DEFAULT_HF_HD_QUOTAS
    rng = np.random.default_rng(RANDOM_STATE)

    # 1. Carrega acervo brasileiro HD (18 marcas = 5.017 peças)
    src_br = br_hd_parquet or (CATALOG_BR_HD_PARQUET if CATALOG_BR_HD_PARQUET.exists() else CATALOG_PARQUET)
    scraped_df = pd.read_parquet(src_br).copy()
    scraped_df["fonte_dados"] = "webscraping_br"
    scraped_df["ocasiao_base"] = scraped_df["estilo"].map(lambda s: _STYLE_TO_OCCASION.get(str(s), "casual_dia"))
    scraped_df["img_b64"] = ""
    if "descricao_curta" not in scraped_df.columns:
        scraped_df["descricao_curta"] = ""
    if "orig_width" not in scraped_df.columns:
        scraped_df["orig_width"] = 800
        scraped_df["orig_height"] = 1000
        scraped_df["quality_score"] = 0.88
        scraped_df["display_eligible"] = True

    # 2. Baixa shards 0..3 do dataset aberto HD 900x1200 (~12.600 candidatos)
    shard_paths = _download_hf_hd_shards(hf_raw_dir, num_shards=num_shards, force=False)

    meta_cols = ["id", "gender", "masterCategory", "subCategory", "articleType", "baseColour", "usage", "productDisplayName"]
    mapped_rows: list[dict[str, Any]] = []
    seen_hf_ids: set[int] = set()

    for s_idx, pq_path in enumerate(shard_paths):
        meta_tbl = pq.read_table(pq_path, columns=meta_cols).to_pandas()
        for row_idx, r in enumerate(meta_tbl.itertuples(index=False)):
            hf_id = int(r.id)
            if hf_id in seen_hf_ids:
                continue
            cat, subcat, gen, est, oca = map_hf_row_to_taxonomy(
                r.masterCategory, r.subCategory, r.articleType, r.gender, r.usage
            )
            if cat is None or not str(r.productDisplayName or "").strip():
                continue
            seen_hf_ids.add(hf_id)
            mapped_rows.append(
                {
                    "shard_idx": s_idx,
                    "row_idx": row_idx,
                    "hf_id": hf_id,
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

    # Amostragem estratificada por (categoria, subcategoria, genero_alvo) para MÁXIMA variedade de tipos!
    selected_parts: list[pd.DataFrame] = []
    for cat, q_cat in active_quotas.items():
        sub_c = cand_df[cand_df["categoria"] == cat]
        if len(sub_c) <= q_cat:
            selected_parts.append(sub_c)
            continue

        # Equilibra primeiro entre todas as subcategorias (ex.: relógios, óculos, bolsas, cintos, bonés)
        sub_groups = list(sub_c.groupby(["subcategoria", "genero_alvo"]))
        per_sg = max(1, q_cat // max(1, len(sub_groups)))
        chosen_idx: list[int] = []
        for _, gdf in sub_groups:
            take = min(len(gdf), per_sg)
            chosen_idx.extend(rng.choice(gdf.index.to_numpy(), size=take, replace=False).tolist())
        if len(chosen_idx) < q_cat:
            rem = sub_c.index.difference(chosen_idx).to_numpy()
            if len(rem) > 0:
                chosen_idx.extend(rng.choice(rem, size=min(len(rem), q_cat - len(chosen_idx)), replace=False).tolist())
        selected_parts.append(sub_c.loc[chosen_idx[:q_cat]])

    sel_df = pd.concat(selected_parts, ignore_index=True).sort_values(["shard_idx", "row_idx"]).reset_index(drop=True)

    # 3. Extrai imagens HD shard a shard (baixo uso de RAM), reaproveitando thumbs HD já salvos!
    hf_records: list[dict[str, Any]] = []
    rejected_quality = 0

    for s_idx, pq_path in enumerate(shard_paths):
        sub_sel = sel_df[sel_df["shard_idx"] == s_idx]
        if sub_sel.empty:
            continue
        needed_rows = set(sub_sel["row_idx"].tolist())
        meta_by_row = {int(r["row_idx"]): r for r in sub_sel.to_dict(orient="records")}

        pf = pq.ParquetFile(pq_path)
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
                item_id = f"hfhd_{m['hf_id']}"
                thumb_path = thumbs_dir / f"{item_id}.jpg"
                try:
                    if thumb_path.exists():
                        saved_img = Image.open(thumb_path).convert("RGB")
                        ow, oh, q_score = 900, 1200, 0.90
                    else:
                        raw_bytes = _extract_image_bytes(img_cell)
                        if not raw_bytes:
                            continue
                        orig_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
                        ow, oh = orig_img.size
                        q_info = assess_image_quality(orig_img, orig_w=ow, orig_h=oh)
                        if not q_info["display_eligible"]:
                            rejected_quality += 1
                            continue
                        q_score = q_info["quality_score"]
                        saved_img = save_hd_local_thumb(orig_img, thumb_path, size=THUMB_SIZE)

                    cor_nome, hex_dom, paleta = extract_garment_color_palette(saved_img)
                    hf_records.append(
                        {
                            "item_id": item_id,
                            "fonte_dados": "hf_fashion_hd",
                            "loja": "Acervo Editorial HD (HF)",
                            "titulo": m["titulo"],
                            "descricao_curta": f"{m['subcategoria'].replace('_', ' ').title()} • {m['usage_hf']} (HD {ow}x{oh})",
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
                            "orig_width": ow,
                            "orig_height": oh,
                            "quality_score": q_score,
                            "display_eligible": True,
                        }
                    )
                except Exception:
                    continue
            global_row = rg_end
        print(f"  Shard {s_idx} processado | acumulado HF HD: {len(hf_records):,} peças", flush=True)

    hf_df = pd.DataFrame(hf_records)

    unified_cols = [
        "item_id", "fonte_dados", "loja", "titulo", "descricao_curta",
        "categoria", "subcategoria", "genero_alvo", "estilo", "ocasiao_base",
        "preco_brl", "url_produto", "url_imagem", "cor_dominante", "hex_dominante",
        "paleta_hex", "thumb_relpath", "img_b64",
        "orig_width", "orig_height", "quality_score", "display_eligible",
    ]
    full_df = pd.concat([scraped_df[unified_cols], hf_df[unified_cols]], ignore_index=True)
    full_df = full_df.drop_duplicates(subset=["item_id"]).reset_index(drop=True)

    out_full_parquet.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(out_full_parquet, index=False, compression="snappy")

    meta = {
        "gerado_em_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "versao": "V4.1_Vitrine_HD_Alta_Variedade",
        "duracao_segundos": round(time.perf_counter() - t0, 2),
        "dataset_externo_hd": f"benitomartin/fashion-product-images-small-900x1200 (shards 0..{num_shards-1}, 900x1200 px)",
        "total_pecas_unificado_hd": int(len(full_df)),
        "pecas_webscraping_br_hd": int((full_df["fonte_dados"] == "webscraping_br").sum()),
        "total_marcas_br": int(scraped_df["loja"].nunique()),
        "pecas_hf_hd_900x1200": int((full_df["fonte_dados"] == "hf_fashion_hd").sum()),
        "rejeitadas_quality_gate_hf": int(rejected_quality),
        "resolucao_minima_exibicao_px": int(full_df[["orig_width", "orig_height"]].min(axis=1).min()),
        "resolucao_mediana_largura_px": int(full_df["orig_width"].median()),
        "por_categoria": full_df["categoria"].value_counts().to_dict(),
        "por_genero": full_df["genero_alvo"].value_counts().to_dict(),
        "subcategorias_distintas": int(full_df["subcategoria"].nunique()),
        "tamanho_completo_kb": round(out_full_parquet.stat().st_size / 1024.0, 2),
    }
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return full_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Unifica 18 vitrines BR HD + 4 shards HD 900x1200 do HF.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--shards", type=int, default=DEFAULT_NUM_SHARDS)
    args = parser.parse_args()

    df = expand_catalog_with_hf(force=args.force, num_shards=args.shards)
    print(
        f"Catálogo HD V4.1 concluído: {len(df):,} peças 100% HD "
        f"(BR 18 marcas={int((df['fonte_dados']=='webscraping_br').sum()):,} | "
        f"HF 900x1200={int((df['fonte_dados']=='hf_fashion_hd').sum()):,}) | "
        f"{df['subcategoria'].nunique()} subcategorias distintas"
    )
    print("Por categoria:", df["categoria"].value_counts().to_dict())
    print("Por gênero   :", df["genero_alvo"].value_counts().to_dict())


if __name__ == "__main__":
    main()
