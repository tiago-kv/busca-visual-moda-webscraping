"""Extração avançada de cor dominante com máscara de fundo e pele (YCbCr) + isolamento de peça.

Resolve o erro clássico de vitrines de moda onde fundos claros de estúdio ou pele exposta
de modelos contaminam a cor detectada da peça (ex.: calça preta em fundo branco detectada
como 'branco'). 100% NumPy/Pillow em CPU (< 2 ms por imagem).
"""

from __future__ import annotations

import colorsys
from typing import Any

import numpy as np
from PIL import Image


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def _classify_color_name(r: float, g: float, b: float) -> str:
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    h_deg = h * 360.0
    if v < 0.22:
        return "preto"
    if s < 0.14:
        if v > 0.80:
            return "branco"
        if v < 0.36:
            return "preto"
        return "cinza"
    if 18 <= h_deg <= 48 and s < 0.45 and v > 0.52:
        return "bege_nude"
    if 12 <= h_deg <= 44 and v <= 0.58:
        return "marrom_caramelo"
    if h_deg < 15 or h_deg >= 340:
        return "vermelho_vinho" if v < 0.65 else ("rosa" if s < 0.55 else "vermelho_vinho")
    if 15 <= h_deg < 44:
        return "marrom_caramelo" if v < 0.60 else "amarelo_mostarda"
    if 44 <= h_deg < 72:
        return "amarelo_mostarda"
    if 72 <= h_deg < 168:
        return "verde"
    if 168 <= h_deg < 212:
        return "azul_claro" if v > 0.55 else "azul_marinho"
    if 212 <= h_deg < 262:
        return "azul_marinho" if v < 0.52 else "azul_claro"
    if 262 <= h_deg < 305:
        return "roxo_lilas"
    return "rosa"


def compute_garment_foreground_mask(
    img: Image.Image,
    size: tuple[int, int] = (96, 96),
    bg_threshold: float = 34.0,
    exclude_skin: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna ``(rgb_arr (H,W,3), fg_mask (H,W) bool)`` isolando pixels da roupa sem fundo nem pele."""
    rgb = img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape

    # 1. Estima cor do fundo usando faixa de borda (4 lados)
    border_pixels = np.concatenate(
        [
            arr[:4, :, :].reshape(-1, 3),
            arr[-4:, :, :].reshape(-1, 3),
            arr[:, :4, :].reshape(-1, 3),
            arr[:, -4:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border_pixels, axis=0)
    bg_std = float(np.mean(np.std(border_pixels, axis=0)))
    bg_is_light = bool(np.mean(bg_rgb) > 205.0)

    # Distância euclidiana ao fundo estimado
    dist_bg = np.linalg.norm(arr - bg_rgb[None, None, :], axis=-1)
    # Limiar adaptativo: fundos de estúdio uniformes permitem limiar mais preciso
    thr = bg_threshold if bg_std < 35.0 else bg_threshold * 0.78
    fg_mask = dist_bg > thr

    # Filtro explícito de fundo branco/cinza-claro de estúdio (R,G,B > 230 ou S < 22 & V > 210)
    hsv_arr = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    near_white = (arr[:, :, 0] > 230.0) & (arr[:, :, 1] > 230.0) & (arr[:, :, 2] > 230.0)
    low_sat_bright = (hsv_arr[:, :, 1] < 22.0) & (hsv_arr[:, :, 2] > 210.0)
    studio_bg = near_white | low_sat_bright
    fg_no_studio = fg_mask & (~studio_bg)
    if fg_no_studio.sum() >= 30:
        fg_mask = fg_no_studio
    elif bg_is_light:
        fg_no_white = fg_mask & (~near_white)
        if fg_no_white.sum() >= 25:
            fg_mask = fg_no_white

    # Dá prioridade à região central (80%) se houver pixels suficientes
    central = np.zeros((h, w), dtype=bool)
    central[int(h * 0.08) : int(h * 0.92), int(w * 0.10) : int(w * 0.90)] = True
    fg_central = fg_mask & central
    if fg_central.sum() >= int(0.06 * h * w):
        fg_mask = fg_central

    # 2. Máscara de tom de pele humana no espaço YCbCr (Chai & Ngan clássico)
    if exclude_skin and fg_mask.sum() > 40:
        r_c, g_c, b_c = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        y_ch = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
        cb_ch = 128.0 - 0.168736 * r_c - 0.331264 * g_c + 0.5 * b_c
        cr_ch = 128.0 + 0.5 * r_c - 0.418688 * g_c - 0.081312 * b_c
        skin_mask = (y_ch > 65.0) & (cb_ch >= 77.0) & (cb_ch <= 127.0) & (cr_ch >= 133.0) & (cr_ch <= 173.0)
        no_skin = fg_mask & (~skin_mask)
        # Só aplica remoção de pele se restar massa significativa da peça (evita apagar peças bege/caramelo puras)
        if no_skin.sum() >= max(40, int(0.18 * fg_mask.sum())):
            fg_mask = no_skin

    # Fallback seguro para peças totalmente brancas/off-white em fundo branco
    if fg_mask.sum() < 25:
        fg_mask = central.copy()

    return arr, fg_mask


def compute_center_skin_ratio(img: Image.Image, size: tuple[int, int] = (96, 96)) -> float:
    """Calcula a fração de pixels de pele (YCbCr) na região central (60%) — detecta close-up de rosto/torso."""
    rgb = img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    crop = arr[int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.80)]
    r_c, g_c, b_c = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]

    # Ignora pixels de fundo branco/cinza-claro de estúdio ao calcular a proporção de pele sobre o sujeito
    hsv_crop = np.asarray(rgb.convert("HSV"), dtype=np.float32)[
        int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.80)
    ]
    studio_bg = ((r_c > 230.0) & (g_c > 230.0) & (b_c > 230.0)) | (
        (hsv_crop[:, :, 1] < 22.0) & (hsv_crop[:, :, 2] > 210.0)
    )

    y_ch = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    cb_ch = 128.0 - 0.168736 * r_c - 0.331264 * g_c + 0.5 * b_c
    cr_ch = 128.0 + 0.5 * r_c - 0.418688 * g_c - 0.081312 * b_c
    skin_mask = (y_ch > 65.0) & (cb_ch >= 77.0) & (cb_ch <= 127.0) & (cr_ch >= 133.0) & (cr_ch <= 173.0) & (~studio_bg)
    return float(np.mean(skin_mask))


def extract_garment_color_palette(img: Image.Image) -> tuple[str, str, list[str]]:
    """Extrai (cor_dominante, hex_dominante, top3_hex) usando máscara de peça sem fundo nem pele."""
    arr, fg_mask = compute_garment_foreground_mask(img, size=(96, 96), exclude_skin=True)
    pixels = arr[fg_mask]
    if len(pixels) == 0:
        pixels = arr.reshape(-1, 3)

    # Quantização de 4 bits por canal (16x16x16 bins) para clusterização rápida e determinística
    q = (pixels // 16).astype(np.int32)
    keys = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)

    top_hexes: list[str] = []
    dom_rgb: tuple[int, int, int] = (40, 40, 40)

    for rank_i, idx in enumerate(order[:12]):
        bin_k = int(uniq[idx])
        bin_pixels = pixels[keys == bin_k]
        mean_rgb = bin_pixels.mean(axis=0)
        rgb_t = (int(round(mean_rgb[0])), int(round(mean_rgb[1])), int(round(mean_rgb[2])))
        hx = _rgb_to_hex(rgb_t)
        if rank_i == 0:
            dom_rgb = rgb_t
        if hx not in top_hexes:
            # Evita repetir tons quase idênticos na paleta de 3 cores
            if all(
                abs(int(hx[1:3], 16) - int(prev[1:3], 16))
                + abs(int(hx[3:5], 16) - int(prev[3:5], 16))
                + abs(int(hx[5:7], 16) - int(prev[5:7], 16))
                > 42
                for prev in top_hexes
            ):
                top_hexes.append(hx)
        if len(top_hexes) >= 3:
            break

    if not top_hexes:
        top_hexes = [_rgb_to_hex(dom_rgb)]

    cor_nome = _classify_color_name(dom_rgb[0], dom_rgb[1], dom_rgb[2])
    return cor_nome, top_hexes[0], top_hexes


def isolate_garment_on_white(img: Image.Image) -> Image.Image:
    """Remove fundo de estúdio/borda e recorta suavemente ao redor da peça em canvas branco limpo."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    _, mask_small = compute_garment_foreground_mask(rgb, size=(128, 128), bg_threshold=30.0, exclude_skin=False)

    # Redimensiona máscara para tamanho original e aplica suavização leve
    mask_pil = Image.fromarray((mask_small.astype(np.uint8) * 255), mode="L").resize(
        (orig_w, orig_h), Image.Resampling.BILINEAR
    )
    mask_arr = np.asarray(mask_pil, dtype=np.float32) / 255.0
    if float(mask_arr.mean()) < 0.05:
        return rgb

    orig_arr = np.asarray(rgb, dtype=np.float32)
    white = np.full_like(orig_arr, 248.0)
    blended = orig_arr * mask_arr[:, :, None] + white * (1.0 - mask_arr[:, :, None])
    out = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

    # Recorta margem morta ao redor da bounding box detectada (com folga de 8%)
    ys, xs = np.where(mask_arr > 0.35)
    if len(xs) > 20 and len(ys) > 20:
        pad_x = max(6, int(orig_w * 0.08))
        pad_y = max(6, int(orig_h * 0.08))
        x0 = max(0, int(xs.min()) - pad_x)
        y0 = max(0, int(ys.min()) - pad_y)
        x1 = min(orig_w, int(xs.max()) + pad_x)
        y1 = min(orig_h, int(ys.max()) + pad_y)
        if (x1 - x0) >= 32 and (y1 - y0) >= 32:
            out = out.crop((x0, y0, x1, y1))
    return out


def refresh_catalog_colors() -> dict[str, Any]:
    """Recalcula cor_dominante, hex_dominante e paleta_hex com máscara de fundo/pele nos parquets."""
    import pandas as pd
    from src.config import (
        CATALOG_BR_HD_PARQUET,
        CATALOG_CLOUD_PARQUET,
        CATALOG_FULL_PARQUET,
        CATALOG_PARQUET,
        PROJECT_ROOT,
    )

    updated_map: dict[str, tuple[str, str, str]] = {}
    changed_count = 0
    white_before = 0
    white_after = 0

    if CATALOG_FULL_PARQUET.exists():
        df_full = pd.read_parquet(CATALOG_FULL_PARQUET)
        white_before = int((df_full["cor_dominante"] == "branco").sum())
        new_cor, new_hex, new_pal = [], [], []
        for row in df_full.itertuples(index=False):
            tp = PROJECT_ROOT / str(row.thumb_relpath)
            if tp.exists():
                cor, hx, pal = extract_garment_color_palette(Image.open(tp))
                pal_s = ",".join(pal)
            else:
                cor, hx, pal_s = str(row.cor_dominante), str(row.hex_dominante), str(row.paleta_hex)
            if cor != str(row.cor_dominante):
                changed_count += 1
            new_cor.append(cor)
            new_hex.append(hx)
            new_pal.append(pal_s)
            updated_map[str(row.item_id)] = (cor, hx, pal_s)

        df_full["cor_dominante"] = new_cor
        df_full["hex_dominante"] = new_hex
        df_full["paleta_hex"] = new_pal
        white_after = int((df_full["cor_dominante"] == "branco").sum())
        df_full.to_parquet(CATALOG_FULL_PARQUET, index=False, compression="snappy")

    for pq_path in (CATALOG_PARQUET, CATALOG_BR_HD_PARQUET, CATALOG_CLOUD_PARQUET):
        if pq_path.exists() and updated_map:
            sub_df = pd.read_parquet(pq_path)
            sub_df["cor_dominante"] = [updated_map.get(str(i), (c, h, p))[0] for i, c, h, p in zip(sub_df["item_id"], sub_df["cor_dominante"], sub_df["hex_dominante"], sub_df["paleta_hex"])]
            sub_df["hex_dominante"] = [updated_map.get(str(i), (c, h, p))[1] for i, c, h, p in zip(sub_df["item_id"], sub_df["cor_dominante"], sub_df["hex_dominante"], sub_df["paleta_hex"])]
            sub_df["paleta_hex"] = [updated_map.get(str(i), (c, h, p))[2] for i, c, h, p in zip(sub_df["item_id"], sub_df["cor_dominante"], sub_df["hex_dominante"], sub_df["paleta_hex"])]
            sub_df.to_parquet(pq_path, index=False, compression="snappy")

    return {
        "total_processado": len(updated_map),
        "cores_corrigidas": changed_count,
        "branco_antes": white_before,
        "branco_depois": white_after,
    }


if __name__ == "__main__":
    stats = refresh_catalog_colors()
    print("Recálculo de cores com máscara de fundo/pele concluído:", stats)
