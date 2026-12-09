"""Consultor de Estilo Visual V4.1 HD — Manequim em 4 Caixas, Scorer Neural Polyvore, Crop Arrastável e Trava Multi-Peça.

Aplicação interativa em Streamlit pronta para execução local (10.361 peças 100% HD) e deploy gratuito
no Streamlit Community Cloud / Hugging Face Spaces (1.000 peças 100% HD nas 18 marcas BR, < 1,8 MB):
- Upload de 1 ou 2 peças próprias (jpg/png/webp) ou exemplos em 1 clique;
- Recorte interativo arrastável com o mouse (`streamlit-cropper`) ou sliders de margem +
  toggle opcional "Isolar peça (remover fundo)" com máscara de fundo/pele YCbCr;
- Detecção zero-shot Fashion-CLIP com multi-crop center-zoom (melhora 'Acessório');
- 5 Ocasiões com Prompt Ensemble + Negative Prompting + Busca Composta (Foto + Texto);
- **Manequim Visual Estruturado em 4 Caixas** com **Trava de Peças (🔒)** e re-harmonização
  multi-âncora guiada pelo **Scorer Neural Polyvore**, troca individual `Opção 1 / 2 / 3`,
  explicação "Por que este look funciona?" e download do Card Visual PNG (Pillow).

Execução:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from typing import Any

import pandas as pd
from PIL import Image
import streamlit as st
import truststore

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

truststore.inject_into_ssl()

try:
    from streamlit_cropper import st_cropper  # type: ignore

    _CROPPER_AVAILABLE = True
except Exception:
    st_cropper = None
    _CROPPER_AVAILABLE = False

from src.color_mask import extract_garment_color_palette, isolate_garment_on_white  # noqa: E402
from src.config import (  # noqa: E402
    CATEGORIES,
    CATEGORY_LABELS_PT,
    EVAL_METRICS_JSON,
    OCCASIONS,
    OCCASION_LABELS_PT,
    POLYVORE_META_JSON,
    PROJECT_ROOT,
    STYLE_LABELS_PT,
)
from src.embeddings import FashionCLIPEmbedder  # noqa: E402
from src.lookbook_card import (  # noqa: E402
    crop_image_margins,
    get_mannequin_slot_image,
    get_streamlit_image_source,
    load_item_pil,
    render_mannequin_card_png,
)
from src.recommender import FashionVisualRecommender, build_look_explanation  # noqa: E402

st.set_page_config(
    page_title="Consultor de Estilo Visual V4.1 HD | Personal Stylist IA",
    page_icon="🧥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(120deg, #1E242B 0%, #2F4842 100%);
        padding: 1.35rem 1.65rem;
        border-radius: 14px;
        color: #F6F4EF;
        margin-bottom: 1.1rem;
    }
    .hero-box h1 { color: #FFFFFF; margin: 0 0 0.35rem 0; font-size: 1.72rem; }
    .hero-box p { color: #DCD8CE; margin: 0; font-size: 0.95rem; }
    .slot-badge-user {
        display: inline-block; background: #B5653B; color: #FFF;
        padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
    }
    .slot-badge-lock {
        display: inline-block; background: #3B5998; color: #FFF;
        padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
    }
    .slot-badge-rec {
        display: inline-block; background: #2F5D50; color: #FFF;
        padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700;
    }
    .why-box {
        background: #F4F7F5;
        border-left: 5px solid #2F5D50;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        color: #1E242B;
        margin-top: 0.75rem;
        margin-bottom: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Carregando acervo visual, índice FAISS e Scorer Neural Polyvore...")
def load_recommender() -> FashionVisualRecommender:
    return FashionVisualRecommender.load_from_disk()


@st.cache_resource(show_spinner="Carregando modelo multimodal Fashion-CLIP (ViT-B/32)...")
def load_clip_embedder() -> FashionCLIPEmbedder:
    emb = FashionCLIPEmbedder()
    emb._ensure_loaded()
    emb._ensure_zero_shot_anchors()
    return emb


def _render_palette_html(hex_colors: list[str]) -> str:
    chips = []
    for hx in hex_colors:
        if isinstance(hx, str) and hx.startswith("#"):
            chips.append(
                f"<span style='display:inline-flex;align-items:center;gap:6px;margin-right:10px;"
                f"background:#F6F4EF;padding:3px 9px;border-radius:999px;border:1px solid #DDD8CE;'>"
                f"<span style='display:inline-block;width:16px;height:16px;border-radius:4px;"
                f"background:{hx};border:1px solid #888;'></span>"
                f"<code style='font-size:0.78rem;color:#222;'>{hx.upper()}</code></span>"
            )
    return "".join(chips)


def _pick_demo_items(df: pd.DataFrame) -> list[dict[str, Any]]:
    specs = [
        ("Camiseta / Topo Casual", "superior", "masculino"),
        ("Blusa / Topo Feminino", "superior", "feminino"),
        ("Calça / Parte Inferior", "inferior", None),
        ("Tênis / Calçado", "calcado", None),
        ("Óculos / Relógio", "acessorio", None),
        ("Jaqueta / Social", "superior", None),
    ]
    picked: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for label, cat, gen in specs:
        sub = df[df["categoria"] == cat]
        if gen is not None:
            sub_g = sub[sub["genero_alvo"] == gen]
            if len(sub_g) > 0:
                sub = sub_g
        sub = sub[~sub["item_id"].isin(used_ids)]
        if len(sub) > 0:
            row = sub.iloc[min(len(sub) // 3, len(sub) - 1)].to_dict()
            row["_demo_label"] = label
            used_ids.add(str(row["item_id"]))
            picked.append(row)
    return picked


def _render_slot_card(
    slot_num: int,
    slot_key: str,
    pinned_type: str | None,
    pinned_img: Image.Image | None,
    pinned_meta: dict[str, Any] | None,
    alternatives: list[dict[str, Any]],
    wide_layout: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Renderiza uma das 4 caixas do Manequim Visual e retorna (item_ativo, usuario_quer_travar)."""
    slot_title = f"{slot_num}. {CATEGORY_LABELS_PT[slot_key].upper()}"
    with st.container(border=True):
        if pinned_type in {"user_primary", "user_secondary"} and pinned_meta is not None:
            lbl_badge = "SUA PEÇA" if pinned_type == "user_primary" else "2ª PEÇA SUA"
            st.markdown(
                f"**{slot_title}** &nbsp; <span class='slot-badge-user'>{lbl_badge}</span>",
                unsafe_allow_html=True,
            )
            if wide_layout:
                c_img, c_info = st.columns([1.0, 2.2], vertical_alignment="center")
                with c_img:
                    if pinned_img is not None:
                        st.image(pinned_img, width=210)
                with c_info:
                    st.markdown(f"#### {pinned_meta.get('titulo', 'Peça enviada por você')}")
                    st.markdown(
                        f"- **Cor real (sem fundo/pele):** `{str(pinned_meta.get('cor_dominante', '-')).replace('_', ' ').title()}`\n"
                        f"- **Estilo zero-shot:** `{STYLE_LABELS_PT.get(pinned_meta.get('estilo', ''), pinned_meta.get('estilo', '-'))}`\n"
                        f"- **Papel no look:** Peça-âncora fixada nesta caixa"
                    )
            else:
                if pinned_img is not None:
                    st.image(pinned_img, use_container_width=True)
                st.caption(
                    f"**{pinned_meta.get('titulo', 'Sua peça')}** • Cor: {str(pinned_meta.get('cor_dominante', '-')).replace('_', ' ').title()}"
                )
            return pinned_meta, False

        if pinned_type == "locked_catalog" and pinned_meta is not None:
            h_l, h_r = st.columns([1.8, 1.0], vertical_alignment="center")
            with h_l:
                st.markdown(
                    f"**{slot_title}** &nbsp; <span class='slot-badge-lock'>🔒 Travada</span>",
                    unsafe_allow_html=True,
                )
            with h_r:
                keep_lock = st.checkbox("Manter travada", value=True, key=f"keep_lock_{slot_key}")
            img_src = get_mannequin_slot_image(pinned_meta, slot_key, PROJECT_ROOT)
            cor_txt = str(pinned_meta.get("cor_dominante") or "-").replace("_", " ").title()
            if wide_layout:
                c_img, c_info = st.columns([1.0, 2.2], vertical_alignment="center")
                with c_img:
                    st.image(img_src, width=210)
                with c_info:
                    st.markdown(f"#### {pinned_meta['titulo']}")
                    st.markdown(
                        f"- **Acervo:** {pinned_meta.get('loja', 'Acervo Curado')} • **Cor:** `{cor_txt}`\n"
                        f"- **Status:** Usada como âncora extra para re-harmonizar as demais caixas"
                    )
            else:
                st.image(img_src, use_container_width=True)
                st.markdown(f"**{pinned_meta['titulo'][:56]}**")
                st.caption(f"{pinned_meta.get('loja', 'Acervo')} • Cor: {cor_txt}")
            return pinned_meta, keep_lock

        if not alternatives:
            st.markdown(f"**{slot_title}**")
            st.info("Nenhuma peça encontrada nesta caixa para os filtros atuais.")
            return {}, False

        opt_labels = [f"{i}" for i in range(1, len(alternatives) + 1)]
        opt_key = f"mannequin_opt_{slot_key}"
        if opt_key not in st.session_state or st.session_state[opt_key] not in opt_labels:
            st.session_state[opt_key] = opt_labels[0]

        if wide_layout:
            hdr_l, hdr_m, hdr_r = st.columns([1.25, 1.55, 0.75], vertical_alignment="center")
            with hdr_l:
                st.markdown(f"**{slot_title}**")
            with hdr_m:
                chosen_lbl = st.radio(
                    f"Trocar {slot_title}",
                    options=opt_labels,
                    format_func=lambda x: f"Op. {x}",
                    horizontal=True,
                    label_visibility="collapsed",
                    key=opt_key,
                )
            with hdr_r:
                want_lock = st.checkbox("🔒 Travar", value=False, key=f"lock_req_{slot_key}")
        else:
            # Caixas estreitas (Calçado / Acessório): seletor compacto de 1 linha + 🔒 compacto
            top_l, top_r = st.columns([2.2, 0.75], vertical_alignment="center")
            with top_l:
                st.markdown(f"**{slot_title}**")
            with top_r:
                want_lock = st.checkbox("🔒", value=False, key=f"lock_req_{slot_key}", help="Travar esta peça")

            if hasattr(st, "segmented_control"):
                picked = st.segmented_control(
                    f"Opções {slot_title}",
                    options=opt_labels,
                    selection_mode="single",
                    label_visibility="collapsed",
                    key=opt_key,
                )
                chosen_lbl = picked if picked in opt_labels else opt_labels[0]
            else:
                chosen_lbl = st.radio(
                    f"Trocar {slot_title}",
                    options=opt_labels,
                    horizontal=True,
                    label_visibility="collapsed",
                    key=opt_key,
                )

        chosen_idx = opt_labels.index(chosen_lbl)
        item = alternatives[chosen_idx]

        harmony_lbl = str(item.get("harmony_label") or "Neutra Versátil")
        compat_pct = float(item.get("compatibility_score", 0.0)) * 100.0
        pv_pct = float(item.get("polyvore_neural_score", 0.0)) * 100.0
        img_src = get_mannequin_slot_image(item, slot_key, PROJECT_ROOT)
        cor_txt = str(item.get("cor_dominante") or "-").replace("_", " ").title()
        st_txt = STYLE_LABELS_PT.get(str(item.get("estilo") or ""), str(item.get("estilo") or "-"))

        if wide_layout:
            c_img, c_info = st.columns([1.0, 2.2], vertical_alignment="center")
            with c_img:
                st.image(img_src, width=210)
            with c_info:
                st.markdown(
                    f"<span class='slot-badge-rec'>Harmonia: {harmony_lbl}</span> "
                    f"&nbsp; <span style='font-size:0.84rem;color:#CBD5E1;'>Look: <b>{compat_pct:.0f}%</b> | Polyvore IA: <b>{pv_pct:.0f}%</b></span>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"#### {item['titulo']}")
                st.markdown(
                    f"- **Acervo:** {item.get('loja', 'Acervo Curado')}  |  **Perfil:** `{str(item.get('genero_alvo', 'unissex')).title()}`\n"
                    f"- **Cor real:** `{cor_txt}`  |  **Estilo:** `{st_txt}`"
                )
        else:
            st.markdown(
                f"<span class='slot-badge-rec'>{harmony_lbl}</span> "
                f"<span style='font-size:0.80rem;color:#CBD5E1;'>• {compat_pct:.0f}%</span>",
                unsafe_allow_html=True,
            )
            st.image(img_src, use_container_width=True)
            st.markdown(f"**{item['titulo'][:56]}**")
            st.caption(f"{item.get('loja', 'Acervo')} • Cor: {cor_txt} • Polyvore: {pv_pct:.0f}%")

        return item, want_lock


def main() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>🧥 Consultor de Estilo Visual V4.1 HD — Personal Stylist Multimodal</h1>
            <p>Envie 1 ou 2 peças, use o <b>recorte arrastável</b> ou remoção de fundo, escolha a ocasião e monte o
            <b>Manequim em 4 Caixas 100% HD</b> guiado por <b>Fashion-CLIP + Scorer Neural Polyvore + Negative Prompting</b>,
            com 5 opções diversas por caixa, trava multi-peça e download do Card PNG.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rec = load_recommender()
    df = rec.df
    n_br = int((df["fonte_dados"] == "webscraping_br").sum()) if "fonte_dados" in df.columns else len(df)
    n_hf = int(df["fonte_dados"].astype(str).str.startswith("hf_fashion").sum()) if "fonte_dados" in df.columns else 0
    n_brands_br = int(df[df["fonte_dados"] == "webscraping_br"]["loja"].nunique()) if "fonte_dados" in df.columns else int(df["loja"].nunique())

    if "locked_catalog_slots" not in st.session_state:
        st.session_state["locked_catalog_slots"] = {}
    if "seen_option_ids" not in st.session_state:
        st.session_state["seen_option_ids"] = set()
    if "option_batch_num" not in st.session_state:
        st.session_state["option_batch_num"] = 1

    with st.sidebar:
        st.header("🎨 Direção de Estilo V4.1 HD")
        st.caption(
            f"**Vitrine 100% HD:** `{len(df):,}` peças (`{rec.source_mode}`)\n\n"
            f"• **{n_brands_br} marcas BR HD:** **{n_br:,}** peças\n"
            f"• **Acervo Editorial HD (900×1200):** **{n_hf:,}** peças\n"
            f"• **Visual Quality Gate:** Ativo (`≥ 360px` + Auto-Trim)\n"
            f"• **Scorer Neural Polyvore:** **{'Ativo ✅' if rec.compat_scorer is not None else 'Fallback'}**"
        )
        st.divider()

        occasion = st.selectbox(
            "Ocasião do Look (Prompt Ensemble + Neg)",
            options=list(OCCASIONS),
            format_func=lambda k: OCCASION_LABELS_PT[k],
            index=0,
        )

        target_gender = st.selectbox(
            "Perfil / Gênero do Look",
            options=["unissex", "masculino", "feminino"],
            format_func=lambda g: {"unissex": "Todos / Unissex", "masculino": "Masculino", "feminino": "Feminino"}[g],
            index=0,
        )

        diversity_mode = st.select_slider(
            "Variedade entre as 5 opções",
            options=["Foco no Estilo", "Equilibrada (MMR)", "Máxima Variedade"],
            value="Equilibrada (MMR)",
            help="Controla o quão diferentes em modelagem, cor e marca serão as Opções 1 a 5 de cada caixa.",
        )
        lambda_mmr_val = {"Foco no Estilo": 0.72, "Equilibrada (MMR)": 0.58, "Máxima Variedade": 0.45}[diversity_mode]

        text_adjustment = st.text_input(
            "✨ Ajuste em Texto (Foto + Texto)",
            value="",
            placeholder="Ex.: versão mais social, tons escuros e neutros, streetwear...",
        )

        alpha_img = st.slider(
            "Equilíbrio Foto vs Texto (α)",
            min_value=0.40,
            max_value=0.90,
            value=0.68,
            step=0.05,
            disabled=(not bool(text_adjustment.strip())),
        )

        manual_cat = st.selectbox(
            "Caixa da Sua Peça Principal",
            options=["Auto (Zero-Shot Multi-Crop)"] + list(CATEGORIES),
            format_func=lambda c: c if c.startswith("Auto") else CATEGORY_LABELS_PT[c],
        )

        st.divider()
        st.markdown("**Arquitetura V4.1 HD**")
        st.caption(
            "• Encoder: `patrickjohncyh/fashion-clip`\n"
            "• Compatibilidade: MLP Siamês (Polyvore Outfits)\n"
            "• Vitrine: Quality Gate `≥360px` + Auto-Trim HD\n"
            "• Cor: Máscara Estúdio + Pele YCbCr\n"
            "• MMR Multi-Atributo + Trava Multi-Peça"
        )

    tab_stylist, tab_eval = st.tabs(
        ["👗 Consultor de Estilo (Manequim 4 Caixas)", "📊 Benchmark Offline V4.1 & Polyvore"]
    )

    with tab_stylist:
        col_in, col_mannequin = st.columns([1.05, 1.95], gap="large")

        with col_in:
            st.subheader("1. Envie sua peça")
            uploaded = st.file_uploader(
                "Peça principal (`jpg`, `png`, `webp`)",
                type=["jpg", "jpeg", "png", "webp"],
            )

            st.caption("Ou teste em 1 clique com exemplos do acervo:")
            demos = _pick_demo_items(df)
            demo_cols = st.columns(2)
            for idx_d, d_item in enumerate(demos):
                with demo_cols[idx_d % 2]:
                    if st.button(d_item["_demo_label"], key=f"demo_v3_{idx_d}", use_container_width=True):
                        st.session_state["selected_demo_v3"] = d_item
                        st.session_state["locked_catalog_slots"] = {}
                        st.session_state["seen_option_ids"] = set()
                        st.session_state["option_batch_num"] = 1

            raw_img: Image.Image | None = None
            query_source_title = "Peça enviada por você"
            exclude_id: str | None = None

            if uploaded is not None:
                raw_img = Image.open(uploaded).convert("RGB")
                query_source_title = Path(uploaded.name).stem.replace("_", " ").replace("-", " ").title()
            else:
                if "selected_demo_v3" not in st.session_state and demos:
                    st.session_state["selected_demo_v3"] = demos[0]
                demo_cur = st.session_state.get("selected_demo_v3")
                if demo_cur is not None:
                    raw_img = load_item_pil(demo_cur, PROJECT_ROOT, allow_network=True)
                    query_source_title = str(demo_cur["titulo"])
                    exclude_id = str(demo_cur["item_id"])

            if raw_img is None:
                st.info("Envie uma imagem para montar seu Manequim em 4 Caixas.")
                st.stop()

            # Recorte interativo arrastável com o mouse (streamlit-cropper) OU sliders + Isolar fundo
            crop_mode_opts = ["Sem recorte", "Margens (Sliders)"]
            if _CROPPER_AVAILABLE:
                crop_mode_opts.insert(1, "Recorte arrastável (Mouse)")

            with st.expander("✂️ Recortar peça ou remover fundo", expanded=False):
                crop_mode = st.radio("Modo de recorte", options=crop_mode_opts, horizontal=True)
                remove_bg = st.toggle("✨ Isolar peça (remover fundo de estúdio)", value=False)

                if crop_mode == "Recorte arrastável (Mouse)" and st_cropper is not None:
                    st.caption("Arraste o retângulo laranja sobre a peça que deseja destacar:")
                    query_img = st_cropper(
                        raw_img,
                        realtime_update=True,
                        box_color="#B5653B",
                        aspect_ratio=None,
                    ).convert("RGB")
                elif crop_mode == "Margens (Sliders)":
                    c_t, c_b = st.columns(2)
                    top_crop = c_t.slider("Cortar topo (%)", 0, 45, 0, 2)
                    bot_crop = c_b.slider("Cortar base (%)", 0, 45, 0, 2)
                    c_l, c_r = st.columns(2)
                    left_crop = c_l.slider("Cortar esquerda (%)", 0, 40, 0, 2)
                    right_crop = c_r.slider("Cortar direita (%)", 0, 40, 0, 2)
                    query_img = crop_image_margins(raw_img, top_crop, bot_crop, left_crop, right_crop)
                else:
                    query_img = raw_img

                if remove_bg:
                    query_img = isolate_garment_on_white(query_img)

            st.image(query_img, caption="Imagem analisada (Fashion-CLIP + Máscara YCbCr)", width=240)

            # Upload opcional de 2ª peça já existente do usuário ("Já tenho camiseta + tênis!")
            with st.expander("➕ Já tem uma 2ª peça? Envie para combinar juntas", expanded=False):
                uploaded_2 = st.file_uploader(
                    "2ª peça opcional (`jpg`, `png`, `webp`)",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="second_piece_uploader",
                )
                second_cat_override = st.selectbox(
                    "Caixa da 2ª peça",
                    options=["Auto (Zero-Shot)"] + list(CATEGORIES),
                    format_func=lambda c: c if c.startswith("Auto") else CATEGORY_LABELS_PT[c],
                    key="second_piece_cat",
                )

            clip_emb = load_clip_embedder()
            with st.spinner("Harmonizando as 4 caixas (Fashion-CLIP + Polyvore Neural)..."):
                q_clip = clip_emb.encode_images([query_img], batch_size=1)[0]
                zs = clip_emb.predict_zero_shot_from_image(query_img, img_vec=q_clip)
                cor_dom, hex_dom, paleta_peca = extract_garment_color_palette(query_img)

                q_cat = zs["categoria_detectada"] if manual_cat.startswith("Auto") else manual_cat
                q_style = zs["estilo_detectado"]

                # Constrói mapa de peças travadas (2ª peça enviada + caixas travadas do catálogo)
                locked_pieces_input: dict[str, dict[str, Any]] = {}
                second_piece_slot: str | None = None
                second_piece_img: Image.Image | None = None
                second_piece_meta: dict[str, Any] | None = None

                if uploaded_2 is not None:
                    second_piece_img = Image.open(uploaded_2).convert("RGB")
                    v2 = clip_emb.encode_images([second_piece_img], batch_size=1)[0]
                    zs2 = clip_emb.predict_zero_shot_from_image(second_piece_img, img_vec=v2)
                    c2, h2, _ = extract_garment_color_palette(second_piece_img)
                    s2_cat = zs2["categoria_detectada"] if second_cat_override.startswith("Auto") else second_cat_override
                    if s2_cat != q_cat:
                        second_piece_slot = s2_cat
                        second_piece_meta = {
                            "titulo": Path(uploaded_2.name).stem.replace("_", " ").replace("-", " ").title(),
                            "loja": "Sua 2ª Peça",
                            "cor_dominante": c2,
                            "hex_dominante": h2,
                            "estilo": zs2["estilo_detectado"],
                            "clip_vec": v2,
                            "harmony_label": "2ª Peça Sua",
                        }
                        locked_pieces_input[s2_cat] = second_piece_meta

                # Adiciona caixas travadas do catálogo (quando não conflitam com as peças enviadas)
                for lk_slot, lk_item in st.session_state["locked_catalog_slots"].items():
                    if lk_slot != q_cat and lk_slot != second_piece_slot:
                        locked_pieces_input[lk_slot] = lk_item

                composed_vec, translated_prompt = clip_emb.compose_image_text_embedding(
                    q_clip, text_adjustment, alpha=alpha_img
                )
                occ_vec = clip_emb.get_occasion_embedding(occasion)
                occ_neg_vec = clip_emb.get_occasion_negative_embedding(occasion)

                look_res = rec.complete_the_look(
                    query_clip_vec=q_clip,
                    query_category=q_cat,
                    query_style=q_style,
                    query_color=cor_dom,
                    query_gender=target_gender,
                    occasion=occasion,
                    occasion_vec=occ_vec,
                    occasion_neg_vec=occ_neg_vec,
                    composed_query_vec=composed_vec,
                    text_adjustment=text_adjustment,
                    locked_pieces=locked_pieces_input,
                    n_alternatives=5,
                    lambda_mmr=lambda_mmr_val,
                    exclude_item_id=exclude_id,
                    exclude_item_ids=st.session_state["seen_option_ids"],
                )

            st.markdown("**Diagnóstico Visual (Multi-Crop + Máscara de Cor)**")
            m1, m2 = st.columns(2)
            m1.metric("Caixa Detectada", CATEGORY_LABELS_PT[q_cat], f"{zs['categoria_confianca']*100:.0f}% conf.")
            m2.metric("Estilo Base", STYLE_LABELS_PT[q_style].split("/")[0].strip(), f"{zs['estilo_confianca']*100:.0f}% conf.")
            st.markdown("**Paleta real extraída (sem fundo/pele):**")
            st.markdown(_render_palette_html(paleta_peca), unsafe_allow_html=True)
            if translated_prompt:
                st.caption(f"🔎 Vetor composto (α={alpha_img:.2f}): `{translated_prompt}`")

        with col_mannequin:
            st.subheader("2. Manequim Visual Estruturado (4 Caixas)")
            btn_c1, btn_c2, btn_c3 = st.columns([1.25, 1.25, 0.85], vertical_alignment="center")
            with btn_c1:
                if st.button(
                    f"🔄 Ver outras opções (Lote {st.session_state['option_batch_num']})",
                    use_container_width=True,
                    help="Carrega 5 novas opções inéditas por caixa destravada sem repetir as peças atuais.",
                ):
                    current_ids = {
                        str(it["item_id"])
                        for lst in look_res["alternativas_por_categoria"].values()
                        for it in lst
                    }
                    st.session_state["seen_option_ids"] = set(st.session_state["seen_option_ids"]) | current_ids
                    st.session_state["option_batch_num"] += 1
                    for sk in CATEGORIES:
                        st.session_state[f"mannequin_opt_{sk}"] = "1"
                    st.rerun()
            with btn_c2:
                if st.button(
                    "🎲 Novo Look Completo",
                    use_container_width=True,
                    help="Alterna automaticamente as opções escolhidas nas caixas destravadas mantendo as travadas intactas.",
                ):
                    for sk, slot_alts in look_res["alternativas_por_categoria"].items():
                        if sk in st.session_state["locked_catalog_slots"] or sk == q_cat or sk == second_piece_slot:
                            continue
                        if len(slot_alts) > 1:
                            opt_k = f"mannequin_opt_{sk}"
                            cur_v = str(st.session_state.get(opt_k, "1"))
                            choices = [str(i) for i in range(1, len(slot_alts) + 1) if str(i) != cur_v]
                            st.session_state[opt_k] = random.choice(choices) if choices else "1"
                    st.rerun()
            with btn_c3:
                if st.session_state["locked_catalog_slots"]:
                    if st.button("🔓 Destravar", use_container_width=True):
                        st.session_state["locked_catalog_slots"] = {}
                        st.rerun()
                elif st.session_state["option_batch_num"] > 1:
                    if st.button("↩️ 1º Lote", use_container_width=True):
                        st.session_state["seen_option_ids"] = set()
                        st.session_state["option_batch_num"] = 1
                        st.rerun()

            st.caption(
                f"Ocasião: **{OCCASION_LABELS_PT[occasion]}** • Escolha entre **5 opções diversas** (`Op. 1`–`Op. 5`) em cada caixa, clique em **🔄 Ver outras opções** para novos estilos ou marque **🔒 Travar**."
            )

            user_meta = {
                "titulo": query_source_title,
                "loja": "Sua Peça",
                "cor_dominante": cor_dom,
                "hex_dominante": hex_dom,
                "estilo": q_style,
                "harmony_label": "Sua Peça",
            }
            alts = look_res["alternativas_por_categoria"]

            active_slots_meta: dict[str, dict[str, Any]] = {}
            lock_intents: dict[str, tuple[bool, dict[str, Any]]] = {}

            def _slot_pin_info(sk: str) -> tuple[str | None, Image.Image | None, dict[str, Any] | None]:
                if sk == q_cat:
                    return "user_primary", query_img, user_meta
                if sk == second_piece_slot and second_piece_meta is not None:
                    return "user_secondary", second_piece_img, second_piece_meta
                if sk in st.session_state["locked_catalog_slots"]:
                    return "locked_catalog", None, st.session_state["locked_catalog_slots"][sk]
                return None, None, None

            # CAIXA 1 (Topo — largura total): Parte Superior
            p_t, p_i, p_m = _slot_pin_info("superior")
            active_slots_meta["superior"], lk_s = _render_slot_card(
                1, "superior", p_t, p_i, p_m, alts.get("superior", []), wide_layout=True
            )
            if p_t not in {"user_primary", "user_secondary"} and active_slots_meta["superior"]:
                lock_intents["superior"] = (lk_s, active_slots_meta["superior"])

            # CAIXA 2 (Meio — largura total): Parte Inferior
            p_t, p_i, p_m = _slot_pin_info("inferior")
            active_slots_meta["inferior"], lk_i = _render_slot_card(
                2, "inferior", p_t, p_i, p_m, alts.get("inferior", []), wide_layout=True
            )
            if p_t not in {"user_primary", "user_secondary"} and active_slots_meta["inferior"]:
                lock_intents["inferior"] = (lk_i, active_slots_meta["inferior"])

            # CAIXAS 3 & 4 (Base — 2 colunas lado a lado): Calçado + Acessório
            col_shoe, col_acc = st.columns(2, gap="medium")
            with col_shoe:
                p_t, p_i, p_m = _slot_pin_info("calcado")
                active_slots_meta["calcado"], lk_c = _render_slot_card(
                    3, "calcado", p_t, p_i, p_m, alts.get("calcado", []), wide_layout=False
                )
                if p_t not in {"user_primary", "user_secondary"} and active_slots_meta["calcado"]:
                    lock_intents["calcado"] = (lk_c, active_slots_meta["calcado"])
            with col_acc:
                p_t, p_i, p_m = _slot_pin_info("acessorio")
                active_slots_meta["acessorio"], lk_a = _render_slot_card(
                    4, "acessorio", p_t, p_i, p_m, alts.get("acessorio", []), wide_layout=False
                )
                if p_t not in {"user_primary", "user_secondary"} and active_slots_meta["acessorio"]:
                    lock_intents["acessorio"] = (lk_a, active_slots_meta["acessorio"])

            # Botão de ação explícito para aplicar travas e re-harmonizar as caixas destravadas!
            desired_locks = {sk: it for sk, (want, it) in lock_intents.items() if want}
            current_lock_ids = {k: str(v.get("item_id")) for k, v in st.session_state["locked_catalog_slots"].items()}
            desired_lock_ids = {k: str(v.get("item_id")) for k, v in desired_locks.items()}
            if desired_lock_ids != current_lock_ids:
                if st.button(
                    f"🔄 Re-harmonizar caixas destravadas ({len(desired_locks)} caixa(s) travada(s))",
                    type="secondary",
                    use_container_width=True,
                ):
                    st.session_state["locked_catalog_slots"] = desired_locks
                    st.rerun()

            chosen_comp_map = {k: v for k, v in active_slots_meta.items() if k != q_cat and v}
            live_explanation = build_look_explanation(
                query_category=q_cat,
                query_color=cor_dom,
                query_style=q_style,
                occasion=occasion,
                look_principal=chosen_comp_map,
                text_adjustment=text_adjustment,
                locked_slots=look_res["locked_slots"],
                used_neural_scorer=look_res["used_neural_scorer"],
            )
            full_palette_hex = list(
                dict.fromkeys(
                    [hex_dom]
                    + [
                        str(v.get("hex_dominante") or "")
                        for v in active_slots_meta.values()
                        if str(v.get("hex_dominante") or "").startswith("#")
                    ]
                )
            )

            st.markdown(
                f"""
                <div class="why-box">
                    <strong>✨ Por que este look funciona?</strong><br/>
                    {live_explanation}
                </div>
                """,
                unsafe_allow_html=True,
            )

            pal_col, dl_col = st.columns([1.8, 1.0], vertical_alignment="center")
            with pal_col:
                st.markdown("**Paleta harmonizada das 4 caixas:**")
                st.markdown(_render_palette_html(full_palette_hex), unsafe_allow_html=True)
            with dl_col:
                slots_pil: dict[str, Image.Image] = {}
                for sk in CATEGORIES:
                    if sk == q_cat:
                        slots_pil[sk] = query_img
                    elif sk == second_piece_slot and second_piece_img is not None:
                        slots_pil[sk] = second_piece_img
                    elif active_slots_meta.get(sk):
                        slots_pil[sk] = load_item_pil(
                            active_slots_meta[sk], PROJECT_ROOT, allow_network=True, prefer_hd_url=True
                        )
                gender_lbl = {"unissex": "Todos / Unissex", "masculino": "Masculino", "feminino": "Feminino"}[target_gender]
                png_bytes = render_mannequin_card_png(
                    slots_images=slots_pil,
                    slots_meta=active_slots_meta,
                    user_slot=q_cat,
                    occasion_label=OCCASION_LABELS_PT[occasion],
                    gender_label=gender_lbl,
                    palette_hex=full_palette_hex,
                    explanation_text=live_explanation,
                    text_adjustment=text_adjustment,
                )
                st.download_button(
                    label="📥 Baixar Card do Look (PNG)",
                    data=png_bytes,
                    file_name=f"look_4_caixas_{occasion}.png",
                    mime="image/png",
                    use_container_width=True,
                    type="primary",
                )

            with st.expander("🔍 Variações visuais da sua peça (Foto + Texto)", expanded=False):
                sim_res = rec.search_similar(
                    query_clip_vec=composed_vec,
                    top_k=4,
                    mode="clip",
                    exclude_item_id=exclude_id,
                    category_filter=q_cat,
                    gender_filter=target_gender,
                )
                sim_items = sim_res["items"]
                if sim_items:
                    scols = st.columns(len(sim_items))
                    for s_i, s_it in enumerate(sim_items):
                        with scols[s_i]:
                            st.image(get_streamlit_image_source(s_it, PROJECT_ROOT), use_container_width=True)
                            st.markdown(f"**{s_it['titulo'][:42]}**")
                            st.caption(f"{s_it.get('loja', 'Acervo')} • Afinidade: **{s_it['similarity_score']*100:.1f}%**")

    with tab_eval:
        st.subheader("📊 Benchmark Offline V4.1 HD (10.361 peças + Polyvore Neural Scorer)")
        if POLYVORE_META_JSON.exists():
            pv = json.loads(POLYVORE_META_JSON.read_text(encoding="utf-8"))
            st.markdown("**1. Compatibilidade Supervisionada — Polyvore Outfits (Split Oficial de Teste)**")
            pw = pv.get("teste_pairwise", {})
            fb = pv.get("teste_fill_in_the_blank_4_opcoes", {})
            p1, p2, p3, p4 = st.columns(4)
            p1.metric(
                "AUC-ROC Polyvore",
                f"{pw.get('neural_polyvore_v3', {}).get('auc_roc', 0)*100:.1f}%",
                f"+{pw.get('ganho_auc_pp', 0):.1f} p.p. vs Cosseno",
            )
            p2.metric(
                "Average Precision (AP)",
                f"{pw.get('neural_polyvore_v3', {}).get('average_precision', 0)*100:.1f}%",
                f"vs {pw.get('baseline_cosseno_clip', {}).get('average_precision', 0)*100:.1f}% Cosseno",
            )
            p3.metric(
                "Fill-in-the-Blank (4 opções)",
                f"{fb.get('neural_polyvore_v3_pct', 0):.1f}%",
                f"+{fb.get('ganho_fitb_pp', 0):.1f} p.p. vs Cosseno",
            )
            p4.metric("Pesos no Git (float16)", f"{pv.get('tamanho_pesos_kb', 0):.1f} KB", "Inferência NumPy < 0,5ms")

        if EVAL_METRICS_JSON.exists():
            metrics = json.loads(EVAL_METRICS_JSON.read_text(encoding="utf-8"))
            proto = metrics.get("protocolo", {})
            ret_df = pd.DataFrame(metrics.get("retrieval_benchmark", []))
            if not ret_df.empty:
                st.markdown(
                    f"**2. Retrieval sob Augmentations de Foto de Celular ({proto.get('n_itens_catalogo', len(df)):,} peças HD)**"
                )
                st.dataframe(ret_df, use_container_width=True, hide_index=True)

            c_a, c_b, c_c, c_d = st.columns(4)
            zs_acc = metrics.get("zero_shot_categoria", {}).get("acuracia_geral", 0.0)
            crop_m = metrics.get("impacto_recorte_inferior", {})
            mq_m = metrics.get("manequim_4_caixas_qualidade", {})

            c_a.metric("Zero-Shot Multi-Crop", f"{zs_acc*100:.1f}%")
            c_b.metric("Recorte em 'Inferior'", f"{crop_m.get('acuracia_com_recorte_focado_pct', 0):.1f}%", f"+{crop_m.get('ganho_pp', 0):.1f} p.p.")
            c_c.metric("Diversidade Multi-Marca", f"{mq_m.get('diversidade_multi_acervo_pct', 0):.1f}%", f"{mq_m.get('media_subcategorias_distintas_nas_5_opcoes', 0):.2f}/5 subcats")
            c_d.metric("Coerência Ocasião V4.1", f"{mq_m.get('coerencia_ocasiao_media', 0)*100:.1f}%", "Ensemble + Neg Prompt")


if __name__ == "__main__":
    main()
