"""Consultor de Estilo Visual V2 — Manequim em 4 Caixas, Ocasiões e Busca Foto + Texto.

Aplicação interativa em Streamlit pronta para execução local (~7.000 peças) e deploy
no Streamlit Community Cloud / Hugging Face Spaces (1.000 peças balanceadas < 1,8 MB):
- Upload de foto (jpg/png/webp) ou exemplos rápidos + recorte interativo de margens;
- Detecção zero-shot Fashion-CLIP (categoria, estilo, ocasião e paleta cromática);
- Seletor de Ocasião (5 ocasiões) + Busca Multimodal Composta (Foto + Texto opcional);
- **Manequim Visual Estruturado em 4 Caixas**:
    1. Parte Superior (Topo — largura total)
    2. Parte Inferior (Meio — largura total)
    3. Calçado (Base esquerda) | 4. Acessório (Base direita)
  com a foto do usuário fixada com selo "Sua Peça" e troca individual (Opção 1 / 2 / 3);
- Explicação "Por que este look funciona?" + download do Card Visual PNG (Pillow);
- Variações visuais da peça (Foto + Texto) recolhidas em expander secundário.

Execução:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from PIL import Image
import streamlit as st
import truststore

# Garante imports relativos de src.* tanto no local quanto no Streamlit Cloud
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

truststore.inject_into_ssl()

from src.config import (  # noqa: E402
    CATEGORIES,
    CATEGORY_LABELS_PT,
    EVAL_METRICS_JSON,
    OCCASIONS,
    OCCASION_LABELS_PT,
    PROJECT_ROOT,
    STYLE_LABELS_PT,
)
from src.embeddings import FashionCLIPEmbedder  # noqa: E402
from src.lookbook_card import (  # noqa: E402
    crop_image_margins,
    get_streamlit_image_source,
    load_item_pil,
    render_mannequin_card_png,
)
from src.recommender import FashionVisualRecommender, build_look_explanation  # noqa: E402
from src.scrape_catalog import extract_color_palette  # noqa: E402

st.set_page_config(
    page_title="Consultor de Estilo Visual | Personal Stylist IA",
    page_icon="🧥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo editorial limpo para o Manequim em 4 Caixas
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
    .hero-box h1 { color: #FFFFFF; margin: 0 0 0.35rem 0; font-size: 1.75rem; }
    .hero-box p { color: #DCD8CE; margin: 0; font-size: 0.96rem; }
    .slot-badge-user {
        display: inline-block; background: #B5653B; color: #FFF;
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


@st.cache_resource(show_spinner="Carregando acervo visual e índice FAISS...")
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
    """Seleciona 6 peças diversas de demonstração (cobrindo os 4 slots e estilos distintos)."""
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
    is_user_slot: bool,
    user_img: Image.Image,
    user_meta: dict[str, Any],
    alternatives: list[dict[str, Any]],
    wide_layout: bool = True,
) -> dict[str, Any]:
    """Renderiza uma das 4 caixas do Manequim Visual e retorna o item ativo escolhido."""
    slot_title = f"{slot_num}. {CATEGORY_LABELS_PT[slot_key].upper()}"
    with st.container(border=True):
        if is_user_slot:
            st.markdown(
                f"**{slot_title}** &nbsp; <span class='slot-badge-user'>★ Sua Peça</span>",
                unsafe_allow_html=True,
            )
            if wide_layout:
                c_img, c_info = st.columns([1.0, 2.2], vertical_alignment="center")
                with c_img:
                    st.image(user_img, width=210)
                with c_info:
                    st.markdown(f"#### {user_meta.get('titulo', 'Peça enviada por você')}")
                    st.markdown(
                        f"- **Cor dominante detectada:** `{str(user_meta.get('cor_dominante', '-')).replace('_', ' ').title()}`\n"
                        f"- **Estilo identificado (zero-shot):** `{STYLE_LABELS_PT.get(user_meta.get('estilo', ''), user_meta.get('estilo', '-'))}`\n"
                        f"- **Papel no look:** Peça-âncora fixada nesta caixa"
                    )
            else:
                st.image(user_img, use_container_width=True)
                st.caption(f"**{user_meta.get('titulo', 'Sua peça')}** • Cor: {str(user_meta.get('cor_dominante', '-')).replace('_', ' ').title()}")
            return user_meta

        # Caixa complementar: exibe seletor Opção 1 / 2 / 3 independente!
        if not alternatives:
            st.markdown(f"**{slot_title}**")
            st.info("Nenhuma peça encontrada nesta caixa para os filtros atuais.")
            return {}

        opt_labels = [f"Opção {i}" for i in range(1, len(alternatives) + 1)]
        hdr_l, hdr_r = st.columns([1.4, 1.3], vertical_alignment="center")
        with hdr_l:
            st.markdown(f"**{slot_title}**")
        with hdr_r:
            chosen_lbl = st.radio(
                f"Trocar {slot_title}",
                options=opt_labels,
                horizontal=True,
                label_visibility="collapsed",
                key=f"mannequin_opt_{slot_key}",
            )
        chosen_idx = opt_labels.index(chosen_lbl)
        item = alternatives[chosen_idx]

        harmony_lbl = str(item.get("harmony_label") or "Neutra Versátil")
        compat_pct = float(item.get("compatibility_score", 0.0)) * 100.0
        img_src = get_streamlit_image_source(item, PROJECT_ROOT)
        cor_txt = str(item.get("cor_dominante") or "-").replace("_", " ").title()
        st_txt = STYLE_LABELS_PT.get(str(item.get("estilo") or ""), str(item.get("estilo") or "-"))

        if wide_layout:
            c_img, c_info = st.columns([1.0, 2.2], vertical_alignment="center")
            with c_img:
                st.image(img_src, width=210)
            with c_info:
                st.markdown(
                    f"<span class='slot-badge-rec'>Harmonia: {harmony_lbl}</span> "
                    f"&nbsp; <span style='font-size:0.85rem;color:#4B5563;'>Compatibilidade: <b>{compat_pct:.0f}%</b></span>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"#### {item['titulo']}")
                st.markdown(
                    f"- **Acervo:** {item.get('loja', 'Acervo Curado')}  |  **Perfil:** `{str(item.get('genero_alvo', 'unissex')).title()}`\n"
                    f"- **Cor:** `{cor_txt}`  |  **Estilo:** `{st_txt}`"
                )
        else:
            st.markdown(
                f"<span class='slot-badge-rec'>{harmony_lbl}</span> "
                f"<span style='font-size:0.82rem;color:#4B5563;'>• {compat_pct:.0f}%</span>",
                unsafe_allow_html=True,
            )
            st.image(img_src, use_container_width=True)
            st.markdown(f"**{item['titulo'][:58]}**")
            st.caption(f"{item.get('loja', 'Acervo')} • Cor: {cor_txt} • {st_txt}")

        return item


def main() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>🧥 Consultor de Estilo Visual — Personal Stylist Multimodal</h1>
            <p>Envie a foto de uma peça (ou escolha um exemplo), ajuste o recorte se desejar, selecione a ocasião e visualize o
            <b>Manequim Completo em 4 Caixas</b> com harmonia cromática, explicação de estilo, ajuste Foto + Texto e Card PNG exportável.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rec = load_recommender()
    df = rec.df
    n_br = int((df["fonte_dados"] == "webscraping_br").sum()) if "fonte_dados" in df.columns else len(df)
    n_hf = int((df["fonte_dados"] == "hf_fashion_small").sum()) if "fonte_dados" in df.columns else 0

    with st.sidebar:
        st.header("🎨 Direção de Estilo")
        st.caption(
            f"**Acervo ativo:** `{len(df):,}` peças (`{rec.source_mode}`)\n\n"
            f"• Vitrines BR raspadas: **{n_br:,}**\n"
            f"• Acervo Editorial HF: **{n_hf:,}**"
        )
        st.divider()

        occasion = st.selectbox(
            "Ocasião do Look",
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

        text_adjustment = st.text_input(
            "✨ Ajuste em Texto (Foto + Texto)",
            value="",
            placeholder="Ex.: versão mais social, tons escuros e neutros, streetwear...",
            help="Combina o vetor visual da sua foto com este direcionamento no espaço Fashion-CLIP.",
        )

        alpha_img = st.slider(
            "Equilíbrio Foto vs Texto (α)",
            min_value=0.40,
            max_value=0.90,
            value=0.68,
            step=0.05,
            help="Quanto menor o α, maior a influência do texto sobre a foto enviada.",
            disabled=(not bool(text_adjustment.strip())),
        )

        manual_cat = st.selectbox(
            "Caixa da Sua Peça",
            options=["Auto (Zero-Shot Fashion-CLIP)"] + list(CATEGORIES),
            format_func=lambda c: c if c.startswith("Auto") else CATEGORY_LABELS_PT[c],
        )

        st.divider()
        st.markdown("**Arquitetura V2**")
        st.caption(
            "• Encoder: `patrickjohncyh/fashion-clip` (ViT-B/32)\n"
            "• Índice: FAISS `IndexFlatIP`\n"
            "• Diversidade: MMR + 4 Regras de Harmonia\n"
            "• Foco 100% em Estilo (sem anúncios ou preços)"
        )

    tab_stylist, tab_eval = st.tabs(
        ["👗 Consultor de Estilo (Manequim 4 Caixas)", "📊 Avaliação Offline & Qualidade"]
    )

    with tab_stylist:
        col_in, col_mannequin = st.columns([1.05, 1.95], gap="large")

        with col_in:
            st.subheader("1. Envie sua peça")
            uploaded = st.file_uploader(
                "Foto da peça (`jpg`, `png`, `webp`)",
                type=["jpg", "jpeg", "png", "webp"],
            )

            st.caption("Ou teste em 1 clique com exemplos do acervo:")
            demos = _pick_demo_items(df)
            demo_cols = st.columns(2)
            for idx_d, d_item in enumerate(demos):
                with demo_cols[idx_d % 2]:
                    if st.button(d_item["_demo_label"], key=f"demo_v2_{idx_d}", use_container_width=True):
                        st.session_state["selected_demo_v2"] = d_item

            raw_img: Image.Image | None = None
            query_source_title = "Peça enviada por você"
            exclude_id: str | None = None

            if uploaded is not None:
                raw_img = Image.open(uploaded).convert("RGB")
                query_source_title = Path(uploaded.name).stem.replace("_", " ").replace("-", " ").title()
            else:
                if "selected_demo_v2" not in st.session_state and demos:
                    st.session_state["selected_demo_v2"] = demos[0]
                demo_cur = st.session_state.get("selected_demo_v2")
                if demo_cur is not None:
                    raw_img = load_item_pil(demo_cur, PROJECT_ROOT, allow_network=True)
                    query_source_title = str(demo_cur["titulo"])
                    exclude_id = str(demo_cur["item_id"])

            if raw_img is None:
                st.info("Envie uma imagem para montar seu Manequim em 4 Caixas.")
                st.stop()

            # Recorte interativo de margens (melhora precisão em fotos de corpo inteiro!)
            with st.expander("✂️ Recortar foto (isolar peça de corpo inteiro)", expanded=False):
                st.caption("Em fotos de corpo inteiro, recorte topo/base para focar na calça, tênis ou blusa.")
                c_t, c_b = st.columns(2)
                top_crop = c_t.slider("Cortar topo (%)", 0, 45, 0, 2)
                bot_crop = c_b.slider("Cortar base (%)", 0, 45, 0, 2)
                c_l, c_r = st.columns(2)
                left_crop = c_l.slider("Cortar esquerda (%)", 0, 40, 0, 2)
                right_crop = c_r.slider("Cortar direita (%)", 0, 40, 0, 2)

            query_img = crop_image_margins(raw_img, top_crop, bot_crop, left_crop, right_crop)
            st.image(query_img, caption="Imagem analisada pelo Fashion-CLIP", use_container_width=True)

            # Extração multimodal: Fashion-CLIP + Zero-Shot + Paleta + Composição Foto+Texto
            clip_emb = load_clip_embedder()
            with st.spinner("Analisando estilo, paleta e harmonizando as 4 caixas..."):
                q_clip = clip_emb.encode_images([query_img], batch_size=1)[0]
                zs = clip_emb.predict_zero_shot_from_vec(q_clip)
                cor_dom, hex_dom, paleta_peca = extract_color_palette(query_img)

                q_cat = zs["categoria_detectada"] if manual_cat.startswith("Auto") else manual_cat
                q_style = zs["estilo_detectado"]

                composed_vec, translated_prompt = clip_emb.compose_image_text_embedding(
                    q_clip, text_adjustment, alpha=alpha_img
                )
                occ_vec = clip_emb.get_occasion_embedding(occasion)

                look_res = rec.complete_the_look(
                    query_clip_vec=q_clip,
                    query_category=q_cat,
                    query_style=q_style,
                    query_color=cor_dom,
                    query_gender=target_gender,
                    occasion=occasion,
                    occasion_vec=occ_vec,
                    composed_query_vec=composed_vec,
                    text_adjustment=text_adjustment,
                    n_alternatives=3,
                    exclude_item_id=exclude_id,
                )

            st.markdown("**Diagnóstico Visual da Sua Peça**")
            m1, m2 = st.columns(2)
            m1.metric("Caixa Detectada", CATEGORY_LABELS_PT[q_cat], f"{zs['categoria_confianca']*100:.0f}% conf.")
            m2.metric("Estilo Base", STYLE_LABELS_PT[q_style].split("/")[0].strip(), f"{zs['estilo_confianca']*100:.0f}% conf.")

            st.markdown("**Paleta extraída da peça:**")
            st.markdown(_render_palette_html(paleta_peca), unsafe_allow_html=True)
            if translated_prompt:
                st.caption(f"🔎 Vetor composto ativo (α={alpha_img:.2f}): `{translated_prompt}`")

        with col_mannequin:
            st.subheader("2. Manequim Visual Estruturado (4 Caixas)")
            st.caption(
                f"Ocasião: **{OCCASION_LABELS_PT[occasion]}** • Troque individualmente `Opção 1 / 2 / 3` em qualquer caixa mantendo o restante do look fixo."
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

            # CAIXA 1 (Topo — largura total): Parte Superior
            active_slots_meta["superior"] = _render_slot_card(
                slot_num=1,
                slot_key="superior",
                is_user_slot=(q_cat == "superior"),
                user_img=query_img,
                user_meta=user_meta,
                alternatives=alts.get("superior", []),
                wide_layout=True,
            )

            # CAIXA 2 (Meio — largura total): Parte Inferior
            active_slots_meta["inferior"] = _render_slot_card(
                slot_num=2,
                slot_key="inferior",
                is_user_slot=(q_cat == "inferior"),
                user_img=query_img,
                user_meta=user_meta,
                alternatives=alts.get("inferior", []),
                wide_layout=True,
            )

            # CAIXAS 3 & 4 (Base — 2 colunas lado a lado): Calçado + Acessório
            col_shoe, col_acc = st.columns(2, gap="medium")
            with col_shoe:
                active_slots_meta["calcado"] = _render_slot_card(
                    slot_num=3,
                    slot_key="calcado",
                    is_user_slot=(q_cat == "calcado"),
                    user_img=query_img,
                    user_meta=user_meta,
                    alternatives=alts.get("calcado", []),
                    wide_layout=False,
                )
            with col_acc:
                active_slots_meta["acessorio"] = _render_slot_card(
                    slot_num=4,
                    slot_key="acessorio",
                    is_user_slot=(q_cat == "acessorio"),
                    user_img=query_img,
                    user_meta=user_meta,
                    alternatives=alts.get("acessorio", []),
                    wide_layout=False,
                )

            # Atualiza explicação e paleta refletindo as opções atualmente escolhidas no manequim
            chosen_comp_map = {k: v for k, v in active_slots_meta.items() if k != q_cat and v}
            live_explanation = build_look_explanation(
                query_category=q_cat,
                query_color=cor_dom,
                query_style=q_style,
                occasion=occasion,
                look_principal=chosen_comp_map,
                text_adjustment=text_adjustment,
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
                # Gera Card PNG limpo do estado atual das 4 caixas sob demanda
                slots_pil: dict[str, Image.Image] = {}
                for sk in CATEGORIES:
                    if sk == q_cat:
                        slots_pil[sk] = query_img
                    elif active_slots_meta.get(sk):
                        slots_pil[sk] = load_item_pil(active_slots_meta[sk], PROJECT_ROOT, allow_network=True)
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

            # Seção secundária recolhida: Variações visuais da sua peça (sem foco em preços)
            with st.expander("🔍 Variações visuais da sua peça (Foto + Texto)", expanded=False):
                st.caption(
                    "Peças visualmente próximas à sua foto no espaço Fashion-CLIP "
                    + (f"(reorientadas por: *\"{text_adjustment}\"*)." if text_adjustment.strip() else "(mesma caixa da peça enviada).")
                )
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
                            st.caption(
                                f"{s_it.get('loja', 'Acervo')} • Afinidade: **{s_it['similarity_score']*100:.1f}%**"
                            )
                else:
                    st.info("Nenhuma variação encontrada para os filtros selecionados.")

    with tab_eval:
        st.subheader("📊 Benchmark Offline V2 (Retrieval, Recorte, Foto+Texto e Manequim 4 Caixas)")
        if EVAL_METRICS_JSON.exists():
            metrics = json.loads(EVAL_METRICS_JSON.read_text(encoding="utf-8"))
            proto = metrics.get("protocolo", {})
            st.caption(
                f"Acervo avaliado: **{proto.get('n_itens_catalogo', len(df)):,} peças** "
                f"(Vitrines BR: {proto.get('pecas_webscraping_br', '-')} | Acervo HF: {proto.get('pecas_hf_fashion', '-')}) • "
                f"Queries de celular: **{proto.get('n_queries_augmentadas_celular', '-')}**"
            )

            ret_df = pd.DataFrame(metrics.get("retrieval_benchmark", []))
            if not ret_df.empty:
                st.markdown("**1. Retrieval sob Augmentations de Foto de Celular (HSV vs Fashion-CLIP vs Híbrido)**")
                st.dataframe(ret_df, use_container_width=True, hide_index=True)

            c_a, c_b, c_c, c_d = st.columns(4)
            zs_acc = metrics.get("zero_shot_categoria", {}).get("acuracia_geral", 0.0)
            crop_m = metrics.get("impacto_recorte_inferior", {})
            comp_m = metrics.get("busca_composta_foto_texto", {})
            mq_m = metrics.get("manequim_4_caixas_qualidade", {})

            c_a.metric("Zero-Shot Categoria", f"{zs_acc*100:.1f}%")
            c_b.metric(
                "Recorte em 'Inferior'",
                f"{crop_m.get('acuracia_com_recorte_focado_pct', 0.0):.1f}%",
                f"+{crop_m.get('ganho_pp', 0.0):.1f} p.p.",
            )
            c_c.metric(
                "Ganho Foto + Texto",
                f"+{comp_m.get('ganho_medio_alinhamento_pct', 0.0):.1f}%",
                "alinhamento à ocasião",
            )
            c_d.metric(
                "Manequim 4 Caixas",
                f"{mq_m.get('preenchimento_4_caixas_pct', 0.0):.0f}% completo",
                f"Harmonia {mq_m.get('harmonia_cromatica_media', 0.0):.2f}",
            )

            if comp_m.get("por_diretiva"):
                st.markdown("**2. Alinhamento Semântico na Busca Multimodal Composta (Foto + Texto)**")
                st.dataframe(pd.DataFrame(comp_m["por_diretiva"]), use_container_width=True, hide_index=True)
        else:
            st.warning("Execute `python -m src.evaluate` para gerar as métricas offline V2.")


if __name__ == "__main__":
    main()
