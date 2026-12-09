"""Utilitários visuais V2: recorte interativo, carregamento resiliente de imagens e Card PNG 4 Caixas.

Gera o card visual exportável (PNG via Pillow) estruturado no formato de Manequim em 4 Caixas:
- Caixa 1 (Topo — largura total):   1. PARTE SUPERIOR
- Caixa 2 (Meio — largura total):   2. PARTE INFERIOR
- Caixa 3 (Base esquerda):          3. CALÇADO
- Caixa 4 (Base direita):           4. ACESSÓRIO
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import textwrap
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests
import truststore

from src.config import CATEGORY_LABELS_PT, PROJECT_ROOT
from src.image_quality import auto_trim_editorial

truststore.inject_into_ssl()


def crop_image_margins(
    img: Image.Image,
    top_pct: float = 0.0,
    bottom_pct: float = 0.0,
    left_pct: float = 0.0,
    right_pct: float = 0.0,
) -> Image.Image:
    """Recorta margens percentuais (0 a 45%) da imagem enviada para isolar a peça-alvo."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    t = max(0.0, min(45.0, float(top_pct))) / 100.0
    b = max(0.0, min(45.0, float(bottom_pct))) / 100.0
    l_p = max(0.0, min(45.0, float(left_pct))) / 100.0
    r_p = max(0.0, min(45.0, float(right_pct))) / 100.0

    # Evita recorte degenerado (< 15% da imagem)
    if t + b > 0.85:
        scale = 0.85 / (t + b)
        t *= scale
        b *= scale
    if l_p + r_p > 0.85:
        scale = 0.85 / (l_p + r_p)
        l_p *= scale
        r_p *= scale

    x0 = int(round(w * l_p))
    y0 = int(round(h * t))
    x1 = max(x0 + 16, int(round(w * (1.0 - r_p))))
    y1 = max(y0 + 16, int(round(h * (1.0 - b))))
    x1 = min(w, x1)
    y1 = min(h, y1)
    return rgb.crop((x0, y0, x1, y1))


def make_placeholder_image(label: str, bg_hex: str = "#ECEAE4", size: tuple[int, int] = (224, 224)) -> Image.Image:
    """Cria imagem placeholder limpa caso uma URL externa esteja temporariamente indisponível."""
    img = Image.new("RGB", size, bg_hex)
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, size[0] - 9, size[1] - 9), outline="#C9C4B8", width=2)
    font = _load_font(15, bold=True)
    wrapped = "\n".join(textwrap.wrap(str(label or "Peça"), width=16)[:3])
    draw.multiline_text((size[0] // 2, size[1] // 2), wrapped, fill="#55524B", font=font, anchor="mm", align="center")
    return img


def load_item_pil(
    row: dict[str, Any],
    project_root: Path = PROJECT_ROOT,
    allow_network: bool = True,
    timeout: float = 6.0,
    prefer_hd_url: bool = False,
) -> Image.Image:
    """Carrega imagem PIL em alta definição (URL HD ou thumb local 384px -> base64 -> placeholder)."""
    url = str(row.get("url_imagem") or "").strip()
    if prefer_hd_url and allow_network and url.startswith("http"):
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "busca-visual-moda-v4-hd/1.0"})
            if resp.status_code == 200 and resp.content:
                return Image.open(BytesIO(resp.content)).convert("RGB")
        except Exception:
            pass

    # 1. Miniatura local em data/raw/thumbs/ (384x384 HD na V4)
    rel = str(row.get("thumb_relpath") or "").strip()
    if rel:
        local_p = project_root / rel
        if local_p.exists():
            try:
                im = Image.open(local_p).convert("RGB")
                # Se for miniatura antiga 224x224 e houver URL HD disponível com rede ativa, usa HD!
                if min(im.size) < 320 and allow_network and url.startswith("http"):
                    try:
                        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "busca-visual-moda-v4-hd/1.0"})
                        if resp.status_code == 200 and resp.content:
                            return Image.open(BytesIO(resp.content)).convert("RGB")
                    except Exception:
                        pass
                return im
            except Exception:
                pass

    # 2. Miniatura JPEG base64 se presente
    b64_str = str(row.get("img_b64") or "").strip()
    if b64_str:
        try:
            raw = base64.b64decode(b64_str)
            return Image.open(BytesIO(raw)).convert("RGB")
        except Exception:
            pass

    # 3. URL pública HTTPS HD
    if allow_network and url.startswith("http"):
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "busca-visual-moda-v4-hd/1.0"})
            if resp.status_code == 200 and resp.content:
                return Image.open(BytesIO(resp.content)).convert("RGB")
        except Exception:
            pass

    return make_placeholder_image(str(row.get("titulo") or row.get("categoria") or "Peça"))


def get_streamlit_image_source(row: dict[str, Any], project_root: Path = PROJECT_ROOT) -> Image.Image | str:
    """Prioriza imagem HD (URL CDN pública -> miniatura local HD 384px -> base64 -> placeholder)."""
    # 1. URL pública HTTPS em alta definição (18 marcas BR editoriais — renderização cristalina!)
    url = str(row.get("url_imagem") or "").strip()
    if url.startswith("http"):
        return url

    # 2. Miniatura local HD 384x384 (dataset aberto HF 900x1200 com Auto-Trim)
    rel = str(row.get("thumb_relpath") or "").strip()
    if rel:
        local_p = project_root / rel
        if local_p.exists():
            try:
                return Image.open(local_p).convert("RGB")
            except Exception:
                pass

    # 3. Fallback base64 se presente
    b64_str = str(row.get("img_b64") or "").strip()
    if b64_str:
        try:
            return Image.open(BytesIO(base64.b64decode(b64_str))).convert("RGB")
        except Exception:
            pass

    return make_placeholder_image(str(row.get("titulo") or "Peça"))


def crop_lower_body_focus(img: Image.Image, min_aspect: float = 1.35) -> Image.Image:
    """Recorta metade inferior (42% a 98% da altura) em fotos verticais de corpo inteiro (calça/saia)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w <= 0 or (h / float(w)) <= min_aspect:
        return rgb
    y0 = int(round(h * 0.42))
    y1 = min(h, max(y0 + 32, int(round(h * 0.98))))
    return rgb.crop((0, y0, w, y1))


def get_mannequin_slot_image(
    row: dict[str, Any],
    slot_key: str,
    project_root: Path = PROJECT_ROOT,
    allow_network: bool = True,
) -> Image.Image | str:
    """Retorna imagem otimizada para cada caixa do manequim (foca metade inferior em corpo inteiro BR)."""
    if slot_key == "inferior" and str(row.get("fonte_dados") or "") == "webscraping_br":
        orig_w = float(row.get("orig_width") or 0)
        orig_h = float(row.get("orig_height") or 0)
        is_tall_meta = orig_w > 0 and (orig_h / orig_w) > 1.35
        im = load_item_pil(row, project_root=project_root, allow_network=allow_network, prefer_hd_url=is_tall_meta)
        w, h = im.size
        if w > 0 and (h / float(w)) > 1.35:
            return crop_lower_body_focus(im, min_aspect=1.35)
        return im
    return get_streamlit_image_source(row, project_root=project_root)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _fit_contain(img: Image.Image, box_w: int, box_h: int, bg: tuple[int, int, int] = (250, 249, 246)) -> Image.Image:
    # Aplica auto-trim editorial antes de ajustar na caixa para a peça preencher o card com elegância
    rgb = auto_trim_editorial(img.convert("RGB"), pad_pct=0.05)
    contained = ImageOps.contain(rgb, (box_w, box_h), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (box_w, box_h), bg)
    ox = (box_w - contained.size[0]) // 2
    oy = (box_h - contained.size[1]) // 2
    canvas.paste(contained, (ox, oy))
    return canvas


def _draw_slot_box(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    slot_num: int,
    slot_key: str,
    img: Image.Image | None,
    meta: dict[str, Any],
    is_user_piece: bool,
) -> None:
    x0, y0, x1, y1 = rect
    w = x1 - x0
    h = y1 - y0

    border_col = "#B5653B" if is_user_piece else "#D9D4CA"
    border_w = 4 if is_user_piece else 2
    draw.rounded_rectangle(rect, radius=18, fill="#FFFFFF", outline=border_col, width=border_w)

    f_hdr = _load_font(17, bold=True)
    f_badge = _load_font(13, bold=True)
    f_title = _load_font(15, bold=True)
    f_sub = _load_font(13, bold=False)

    # Cabeçalho da caixa
    slot_lbl = f"{slot_num}. {CATEGORY_LABELS_PT.get(slot_key, slot_key).upper()}"
    draw.text((x0 + 18, y0 + 14), slot_lbl, fill="#1E242B", font=f_hdr)

    badge_txt = "SUA PEÇA" if is_user_piece else str(meta.get("harmony_label") or "Recomendada")
    badge_bg = "#B5653B" if is_user_piece else "#2F5D50"
    bw = min(w - 220, max(108, len(badge_txt) * 9 + 24))
    bx0 = x1 - bw - 16
    draw.rounded_rectangle((bx0, y0 + 11, x1 - 16, y0 + 37), radius=12, fill=badge_bg)
    draw.text((bx0 + bw // 2, y0 + 24), badge_txt, fill="#FFFFFF", font=f_badge, anchor="mm")

    # Área de conteúdo: se caixa larga (> 520px), imagem à esquerda + texto à direita; se compacta, imagem em cima + texto embaixo
    if w >= 560:
        img_size = min(h - 68, 220)
        img_box = (x0 + 24, y0 + 50)
        pic = _fit_contain(img or make_placeholder_image(slot_lbl), img_size, img_size)
        canvas.paste(pic, img_box)
        draw.rectangle(
            (img_box[0], img_box[1], img_box[0] + img_size, img_box[1] + img_size),
            outline="#ECE8DF",
            width=1,
        )

        tx = img_box[0] + img_size + 24
        ty = y0 + 62
        title_lines = textwrap.wrap(str(meta.get("titulo") or "Peça do Look"), width=36)[:3]
        for line in title_lines:
            draw.text((tx, ty), line, fill="#1E242B", font=f_title)
            ty += 22

        ty += 8
        info_lines = [
            f"Acervo: {meta.get('loja', 'Acervo Curado')}",
            f"Cor dominante: {str(meta.get('cor_dominante', '-')).replace('_', ' ').title()}",
        ]
        if not is_user_piece and meta.get("compatibility_score") is not None:
            info_lines.append(f"Compatibilidade de estilo: {float(meta['compatibility_score']) * 100:.0f}%")
        elif is_user_piece:
            info_lines.append("Peça âncora enviada pelo usuário")

        for line in info_lines:
            draw.text((tx, ty), line, fill="#555C65", font=f_sub)
            ty += 20

        # Swatch da cor da peça
        hx = str(meta.get("hex_dominante") or "#333333")
        if hx.startswith("#") and len(hx) == 7:
            draw.rounded_rectangle((tx, ty + 8, tx + 26, ty + 34), radius=6, fill=hx, outline="#CCCCCC", width=1)
            draw.text((tx + 34, ty + 14), hx.upper(), fill="#555C65", font=f_sub)
    else:
        img_w = w - 40
        img_h = h - 142
        pic = _fit_contain(img or make_placeholder_image(slot_lbl), img_w, img_h)
        canvas.paste(pic, (x0 + 20, y0 + 48))
        draw.rectangle((x0 + 20, y0 + 48, x0 + 20 + img_w, y0 + 48 + img_h), outline="#ECE8DF", width=1)

        ty = y0 + 56 + img_h
        title_lines = textwrap.wrap(str(meta.get("titulo") or "Peça"), width=30)[:2]
        for line in title_lines:
            draw.text((x0 + 20, ty), line, fill="#1E242B", font=f_title)
            ty += 20
        sub_txt = f"{meta.get('loja', 'Acervo')}  |  {str(meta.get('cor_dominante', '-')).replace('_', ' ').title()}"
        draw.text((x0 + 20, ty + 4), sub_txt[:42], fill="#555C65", font=f_sub)


def render_mannequin_card_png(
    slots_images: dict[str, Image.Image],
    slots_meta: dict[str, dict[str, Any]],
    user_slot: str,
    occasion_label: str,
    gender_label: str,
    palette_hex: list[str],
    explanation_text: str,
    text_adjustment: str = "",
) -> bytes:
    """Renderiza o Card PNG oficial do Manequim em 4 Caixas (1000 x 1360 px) pronto para download."""
    W, H = 1000, 1360
    canvas = Image.new("RGB", (W, H), "#F6F4EF")
    draw = ImageDraw.Draw(canvas)

    # Cabeçalho editorial escuro
    draw.rectangle((0, 0, W, 138), fill="#1E242B")
    f_brand = _load_font(28, bold=True)
    f_sub = _load_font(16, bold=False)
    f_pill = _load_font(14, bold=True)

    draw.text((36, 26), "CONSULTOR DE ESTILO VISUAL  |  LOOK EM 4 CAIXAS", fill="#FFFFFF", font=f_brand)
    subtitle = f"Ocasião: {occasion_label}   •   Perfil: {gender_label}"
    if text_adjustment.strip():
        subtitle += f"   •   Ajuste: \"{text_adjustment.strip()[:34]}\""
    draw.text((36, 68), subtitle, fill="#D6D2C7", font=f_sub)

    # Paleta harmonizada no topo direito
    draw.text((36, 102), "Paleta harmonizada do look:", fill="#A9B0B8", font=f_pill)
    sx = 250
    for hx in palette_hex[:6]:
        if isinstance(hx, str) and hx.startswith("#") and len(hx) == 7:
            draw.rounded_rectangle((sx, 97, sx + 32, 123), radius=6, fill=hx, outline="#FFFFFF", width=2)
            sx += 40

    # Layout Estruturado de Manequim em 4 Caixas
    # Caixa 1 (Topo — largura total): Parte Superior
    _draw_slot_box(
        canvas,
        draw,
        rect=(36, 162, W - 36, 456),
        slot_num=1,
        slot_key="superior",
        img=slots_images.get("superior"),
        meta=slots_meta.get("superior", {}),
        is_user_piece=(user_slot == "superior"),
    )

    # Caixa 2 (Meio — largura total): Parte Inferior
    _draw_slot_box(
        canvas,
        draw,
        rect=(36, 476, W - 36, 770),
        slot_num=2,
        slot_key="inferior",
        img=slots_images.get("inferior"),
        meta=slots_meta.get("inferior", {}),
        is_user_piece=(user_slot == "inferior"),
    )

    # Caixas 3 & 4 (Base — 2 colunas lado a lado): Calçado + Acessório
    mid_x = W // 2
    _draw_slot_box(
        canvas,
        draw,
        rect=(36, 790, mid_x - 10, 1146),
        slot_num=3,
        slot_key="calcado",
        img=slots_images.get("calcado"),
        meta=slots_meta.get("calcado", {}),
        is_user_piece=(user_slot == "calcado"),
    )
    _draw_slot_box(
        canvas,
        draw,
        rect=(mid_x + 10, 790, W - 36, 1146),
        slot_num=4,
        slot_key="acessorio",
        img=slots_images.get("acessorio"),
        meta=slots_meta.get("acessorio", {}),
        is_user_piece=(user_slot == "acessorio"),
    )

    # Rodapé explicativo: "Por que este look funciona?"
    draw.rounded_rectangle((36, 1168, W - 36, 1344), radius=16, fill="#FFFFFF", outline="#D9D4CA", width=2)
    f_why_hdr = _load_font(17, bold=True)
    f_why_txt = _load_font(14, bold=False)
    draw.text((56, 1184), "POR QUE ESTE LOOK FUNCIONA?", fill="#2F5D50", font=f_why_hdr)
    wrapped_why = textwrap.wrap(str(explanation_text or ""), width=106)[:5]
    wy = 1212
    for line in wrapped_why:
        draw.text((56, wy), line, fill="#2A3139", font=f_why_txt)
        wy += 22

    out = BytesIO()
    canvas.save(out, format="PNG", optimize=True)
    return out.getvalue()
