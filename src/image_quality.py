"""Visual Quality Gate & Auto-Trim Editorial para Vitrine 100% HD (V4).

Garante que nenhuma imagem minúscula (ex.: 60x80 px), borrada ou com excesso de fundo
vazio apareça como recomendação na tela do usuário:
- ``assess_image_quality``: avalia resolução nativa (>= 360 px), nitidez (variância do
  Laplaciano) e preenchimento da peça (*foreground coverage*), retornando ``display_eligible``;
- ``auto_trim_editorial``: recorta bordas brancas/cinza-claro excessivas ao redor da peça
  com margem elegante de 5%, fazendo cada item preencher sua caixa no Manequim 4 Caixas.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from src.config import MIN_DISPLAY_RESOLUTION


def _laplacian_sharpness(img: Image.Image) -> float:
    """Calcula proxy rápido de nitidez via variância do Laplaciano 3x3 em escala de cinza."""
    gray = img.convert("L").resize((192, 192), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    # Laplaciano discreto 4-vizinhos vetorizado em NumPy (zero OpenCV necessário)
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _foreground_coverage(img: Image.Image) -> float:
    """Estima fração da imagem ocupada pela peça (excluindo fundo uniforme de borda)."""
    small = img.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    border = np.concatenate(
        [
            arr[:4, :, :].reshape(-1, 3),
            arr[-4:, :, :].reshape(-1, 3),
            arr[:, :4, :].reshape(-1, 3),
            arr[:, -4:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=-1)
    return float(np.mean(dist > 22.0))


def assess_image_quality(
    img: Image.Image,
    orig_w: int | None = None,
    orig_h: int | None = None,
    min_res: int = MIN_DISPLAY_RESOLUTION,
    min_sharpness: float = 22.0,
) -> dict[str, Any]:
    """Avalia se a foto tem qualidade editorial HD para ser exibida na vitrine ao usuário."""
    rgb = img.convert("RGB")
    w = int(orig_w) if orig_w is not None else int(rgb.size[0])
    h = int(orig_h) if orig_h is not None else int(rgb.size[1])
    min_side = min(w, h)
    sharp = _laplacian_sharpness(rgb)
    cov = _foreground_coverage(rgb)

    res_ok = min_side >= min_res
    sharp_ok = sharp >= min_sharpness
    cov_ok = 0.04 <= cov <= 0.995

    res_score = min(1.0, min_side / 800.0)
    sharp_score = min(1.0, sharp / 350.0)
    cov_score = 1.0 if (0.14 <= cov <= 0.92) else (0.75 if cov_ok else 0.25)
    q_score = round(0.45 * res_score + 0.35 * sharp_score + 0.20 * cov_score, 4)

    return {
        "orig_width": w,
        "orig_height": h,
        "sharpness": round(sharp, 2),
        "fg_coverage": round(cov, 4),
        "quality_score": q_score,
        "display_eligible": bool(res_ok and sharp_ok and cov_ok),
    }


def auto_trim_editorial(
    img: Image.Image,
    pad_pct: float = 0.06,
    bg_tolerance: float = 24.0,
) -> Image.Image:
    """Remove bordas brancas/neutras mortas ao redor da peça preservando enquadramento editorial."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < 48 or h < 48:
        return rgb

    small = rgb.resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    border = np.concatenate(
        [
            arr[:4, :, :].reshape(-1, 3),
            arr[-4:, :, :].reshape(-1, 3),
            arr[:, :4, :].reshape(-1, 3),
            arr[:, -4:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_std = float(np.mean(np.std(border, axis=0)))
    # Só aplica auto-trim quando o fundo das bordas for relativamente uniforme (estúdio/catálogo)
    if bg_std > 42.0:
        return rgb

    bg = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg[None, None, :], axis=-1)
    fg = dist > bg_tolerance
    ys, xs = np.where(fg)
    if len(xs) < 60 or len(ys) < 60:
        return rgb

    # Mapeia bounding box de 128x128 de volta para a resolução original HD
    x0_s, x1_s = int(xs.min()), int(xs.max())
    y0_s, y1_s = int(ys.min()), int(ys.max())
    bw_frac = (x1_s - x0_s + 1) / 128.0
    bh_frac = (y1_s - y0_s + 1) / 128.0

    # Se a peça já ocupa > 88% da largura e altura, não precisa cortar
    if bw_frac > 0.88 and bh_frac > 0.88:
        return rgb

    x0 = int(round((x0_s / 128.0) * w))
    x1 = int(round(((x1_s + 1) / 128.0) * w))
    y0 = int(round((y0_s / 128.0) * h))
    y1 = int(round(((y1_s + 1) / 128.0) * h))

    pad_x = max(6, int(round((x1 - x0) * pad_pct)))
    pad_y = max(6, int(round((y1 - y0) * pad_pct)))
    cx0 = max(0, x0 - pad_x)
    cy0 = max(0, y0 - pad_y)
    cx1 = min(w, x1 + pad_x)
    cy1 = min(h, y1 + pad_y)

    if (cx1 - cx0) < int(w * 0.20) or (cy1 - cy0) < int(h * 0.20):
        return rgb
    return rgb.crop((cx0, cy0, cx1, cy1))


def save_hd_local_thumb(img: Image.Image, dst_path: Any, size: tuple[int, int] = (384, 384)) -> Image.Image:
    """Aplica auto-trim editorial e salva miniatura local nítida (384x384, JPEG quality=88)."""
    trimmed = auto_trim_editorial(img, pad_pct=0.05)
    # Leve preservação de nitidez após resize
    copy_im = trimmed.copy()
    copy_im.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (249, 249, 247))
    ox = (size[0] - copy_im.size[0]) // 2
    oy = (size[1] - copy_im.size[1]) // 2
    canvas.paste(copy_im, (ox, oy))
    canvas = canvas.filter(ImageFilter.UnsharpMask(radius=0.8, percent=45, threshold=3))
    canvas.save(dst_path, format="JPEG", quality=88, optimize=True)
    return canvas
