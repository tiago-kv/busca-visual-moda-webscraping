"""Aplicação Interativa Streamlit — Busca Visual de Moda, Preço Justo e Complete o Look.

Pronta para deploy gratuito no Streamlit Community Cloud ou Hugging Face Spaces:
- Upload de qualquer foto (jpg/png/webp) ou seleção de 6 peças de demonstração com 1 clique;
- Detecção automática zero-shot (Fashion-CLIP) de categoria, estilo e paleta de cores (cold start);
- Motor 1: Top-5 peças visualmente similares com diagnóstico de preço (Mediana e IQR);
- Motor 2: Complete o Look inteligente com coerência de gênero, estilo, harmonia cromática,
  teto opcional de orçamento (R$) e até 3 alternativas clicáveis por categoria complementar;
- Carrega automaticamente o índice completo local (~2.026 peças) ou o pacote leve cloud
  ``demo_embeddings_f16.npz`` (~800 peças balanceadas nas 8 lojas, < 1 MB) em < 10s.

Uso local:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
from PIL import Image
import requests
import streamlit as st
import truststore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATALOG_PARQUET,
    CATEGORIES,
    CATEGORY_LABELS_PT,
    EVAL_METRICS_JSON,
    FIGURES_DIR,
    STYLE_LABELS_PT,
)
from src.embeddings import FashionCLIPEmbedder, HSVColorDescriptor
from src.recommender import FashionVisualRecommender
from src.scrape_catalog import extract_color_palette

truststore.inject_into_ssl()


@st.cache_resource(show_spinner="Carregando Fashion-CLIP e índice visual do catálogo...")
def load_visual_engine() -> tuple[FashionVisualRecommender, FashionCLIPEmbedder, HSVColorDescriptor]:
    """Inicializa uma única vez o recomendador (local completo ou demo cloud f16) e o Fashion-CLIP."""
    rec = FashionVisualRecommender.load_from_disk(CATALOG_PARQUET)
    clip_emb = FashionCLIPEmbedder()
    hsv_desc = HSVColorDescriptor()
    return rec, clip_emb, hsv_desc


def load_eval_metrics() -> dict[str, Any] | None:
    if not EVAL_METRICS_JSON.exists():
        return None
    try:
        return json.loads(EVAL_METRICS_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None


def _get_item_image_source(row: dict[str, Any]) -> str:
    """Usa miniatura local se existir (rápido), ou URL pública oficial da loja no cloud."""
    rel = str(row.get("thumb_relpath") or "")
    if rel:
        p = PROJECT_ROOT / rel
        if p.exists():
            return str(p)
    return str(row.get("url_imagem") or "")


def _load_pil_from_row(row: dict[str, Any]) -> Image.Image:
    rel = str(row.get("thumb_relpath") or "")
    if rel and (PROJECT_ROOT / rel).exists():
        return Image.open(PROJECT_ROOT / rel).convert("RGB")
    resp = requests.get(str(row["url_imagem"]), timeout=15)
    resp.raise_for_status()
    from io import BytesIO

    return Image.open(BytesIO(resp.content)).convert("RGB")


def _pick_demo_examples(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Seleciona 6 peças diversas (categorias, estilos e lojas distintas) para demo com 1 clique."""
    targets = [
        ("superior", "minimalista_tech"),
        ("superior", "estampado_resort"),
        ("superior", "smart_casual"),
        ("inferior", "basico_casual"),
        ("calcado", "esportivo"),
        ("acessorio", "smart_casual"),
    ]
    picked: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for cat, st_pref in targets:
        sub = df[(df["categoria"] == cat) & (df["estilo"] == st_pref) & (~df["item_id"].isin(used_ids))]
        if len(sub) == 0:
            sub = df[(df["categoria"] == cat) & (~df["item_id"].isin(used_ids))]
        if len(sub) > 0:
            row = sub.iloc[len(sub) // 2].to_dict()
            picked.append(row)
            used_ids.add(str(row["item_id"]))
    return picked


def render_app() -> None:
    """Renderiza a aplicação interativa Streamlit."""
    st.set_page_config(
        page_title="Busca Visual de Moda & Complete o Look (Fashion-CLIP)",
        page_icon="👗",
        layout="wide",
    )

    st.title("👗 Busca Visual de Moda, Preço Justo & Complete o Look")
    st.caption(
        "Motor multimodal com **Fashion-CLIP + FAISS** sobre catálogo real multi-estilo coletado eticamente em "
        "**8 lojas brasileiras** (Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club e Yuool)."
    )

    rec, clip_emb, hsv_desc = load_visual_engine()
    df = rec.df

    # -----------------------------------------------------------------------
    # Barra lateral: filtros do Lookbook, modo de busca e orçamento
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("Configurações da Recomendação")
        search_mode = st.selectbox(
            "Motor de Similaridade",
            options=["hybrid", "clip", "hsv"],
            index=0,
            format_func=lambda m: {
                "hybrid": "Híbrido (Fashion-CLIP + Cor/Categoria) ★",
                "clip": "Fashion-CLIP Visual Puro",
                "hsv": "Baseline Clássico (Histograma HSV)",
            }[m],
        )
        top_k = st.slider("Quantidade de Similares (Top-K)", min_value=3, max_value=8, value=5)

        st.divider()
        st.subheader("Filtros do Complete o Look")
        gender_opt = st.selectbox(
            "Coerência de Gênero",
            options=["auto", "masculino", "feminino", "unissex"],
            index=0,
            format_func=lambda g: {
                "auto": "Automático (pelo perfil da peça)",
                "masculino": "Masculino (+ Unissex)",
                "feminino": "Feminino (+ Unissex)",
                "unissex": "Livre / Todos os estilos",
            }[g],
        )
        use_budget = st.checkbox("Definir teto de orçamento do Look (R$)", value=False)
        max_budget = (
            float(st.slider("Orçamento máximo das peças complementares (R$)", 250, 3500, 1200, step=50))
            if use_budget
            else None
        )

        st.divider()
        offer_price = st.number_input(
            "Preço da oferta para diagnóstico (R$ — opcional)",
            min_value=0.0,
            max_value=15000.0,
            value=0.0,
            step=20.0,
            help="Informe o preço que você viu na loja/anúncio para saber se está barato, justo ou caro.",
        )

        st.divider()
        mode_badge = "Índice Completo Local" if rec.source_mode == "full_local" else "Pacote Cloud Demo (f16)"
        st.caption(f"Catálogo ativo: **{len(df):,} peças** ({df['loja'].nunique()} lojas)  \nModo: `{mode_badge}`")

    tab_lens, tab_eval = st.tabs(["📸 Busca Visual & Complete o Look", "📊 Avaliação Offline (Benchmark)"])

    with tab_lens:
        st.markdown("#### 1. Envie sua foto ou escolha uma peça de demonstração")
        col_up, col_demo = st.columns([1.2, 2.0])

        with col_up:
            uploaded = st.file_uploader(
                "Envie uma foto de roupa, calçado ou acessório",
                type=["jpg", "jpeg", "png", "webp"],
            )

        demos = _pick_demo_examples(df)
        if "selected_demo_idx" not in st.session_state:
            st.session_state["selected_demo_idx"] = 0

        with col_demo:
            st.caption("Ou clique em um dos exemplos reais do catálogo:")
            d_cols = st.columns(len(demos))
            for i, (dc, d_row) in enumerate(zip(d_cols, demos)):
                dc.image(_get_item_image_source(d_row), use_container_width=True)
                lbl = f"{CATEGORY_LABELS_PT[d_row['categoria']].split()[-1]} ({d_row['loja']})"
                if dc.button(lbl, key=f"demo_btn_{i}", use_container_width=True):
                    st.session_state["selected_demo_idx"] = i

        # Carrega imagem ativa (upload tem prioridade sobre demo)
        active_meta: dict[str, Any] | None = None
        if uploaded is not None:
            query_img = Image.open(uploaded).convert("RGB")
            exclude_id = None
            eff_price = offer_price if offer_price > 0 else None
        else:
            active_meta = demos[int(st.session_state["selected_demo_idx"]) % len(demos)]
            query_img = _load_pil_from_row(active_meta)
            exclude_id = str(active_meta["item_id"])
            eff_price = offer_price if offer_price > 0 else float(active_meta["preco_brl"])

        # Extração multimodal em tempo real (~0,2s em CPU)
        q_clip = clip_emb.encode_images([query_img], batch_size=1)[0]
        q_hsv = hsv_desc.encode_image(query_img)
        zs = clip_emb.predict_zero_shot_from_vec(q_clip)
        q_color, q_hex, q_palette = extract_color_palette(query_img)

        detected_cat = zs["categoria_detectada"]
        detected_style = zs["estilo_detectado"]
        eff_gender = (
            (str(active_meta["genero_alvo"]) if active_meta is not None else "unissex")
            if gender_opt == "auto"
            else gender_opt
        )

        # Executa Motor 1 (Similares + Preço) e Motor 2 (Complete o Look)
        sim_res = rec.search_similar(
            query_clip_vec=q_clip,
            query_hsv_vec=q_hsv,
            query_color=q_color,
            query_category=detected_cat,
            top_k=top_k,
            mode=search_mode,
            exclude_item_id=exclude_id,
            query_price=eff_price,
            category_filter=detected_cat,
        )
        look_res = rec.complete_the_look(
            query_clip_vec=q_clip,
            query_category=detected_cat,
            query_style=detected_style,
            query_color=q_color,
            query_gender=eff_gender,
            max_budget_brl=max_budget,
            n_alternatives=3,
            exclude_item_id=exclude_id,
        )

        st.divider()
        # -------------------------------------------------------------------
        # Painel de Análise da Peça + Diagnóstico de Preço Justo
        # -------------------------------------------------------------------
        c_img, c_info, c_price = st.columns([1.0, 1.3, 1.4])
        with c_img:
            st.image(query_img, caption="Peça analisada", width=230)
        with c_info:
            st.markdown("#### Análise Visual (Zero-Shot Fashion-CLIP)")
            st.write(f"**Categoria detectada:** {CATEGORY_LABELS_PT[detected_cat]} (`{zs['categoria_confianca']*100:.0f}%` confiança)")
            st.write(f"**Estilo predominante:** {STYLE_LABELS_PT[detected_style]}")
            st.write(f"**Cor dominante:** `{q_color.replace('_', ' ').title()}` (`{q_hex}`)")
            sw_html = "".join(
                f"<span style='display:inline-block;width:28px;height:28px;border-radius:6px;"
                f"background:{hx};border:1px solid #cbd5e1;margin-right:8px;' title='{hx}'></span>"
                for hx in q_palette
            )
            st.markdown(f"**Paleta extraída:**<br/>{sw_html}", unsafe_allow_html=True)
            if active_meta is not None:
                st.caption(f"Demo selecionada: {active_meta['titulo']} — {active_meta['loja']} (R$ {active_meta['preco_brl']:,.2f})")

        with c_price:
            diag = sim_res["price_diagnosis"]
            st.markdown("#### Diagnóstico de Preço Visual (Vizinhos CLIP)")
            m1, m2 = st.columns(2)
            m1.metric("Mediana de Mercado", f"R$ {diag['mediana_brl']:,.2f}")
            m2.metric("Faixa Justa (IQR)", f"R$ {diag['q1_brl']:,.0f} – R$ {diag['q3_brl']:,.0f}")
            cls_txt = diag["classificacao"]
            if "Abaixo" in cls_txt:
                st.success(f"🏷️ **{cls_txt}** (desvio: {diag['desvio_pct_mediana']:+.1f}% vs mediana)")
            elif "Acima" in cls_txt:
                st.warning(f"💸 **{cls_txt}** (desvio: {diag['desvio_pct_mediana']:+.1f}% vs mediana)")
            elif eff_price is not None:
                st.info(f"✅ **{cls_txt}** (desvio: {diag['desvio_pct_mediana']:+.1f}% vs mediana)")
            else:
                st.info("Informe um preço na barra lateral para classificar sua oferta.")

        # -------------------------------------------------------------------
        # Motor 1: Catálogo Visual de Peças Similares
        # -------------------------------------------------------------------
        st.markdown(f"### 🔍 Top-{top_k} Peças Visualmente Similares ({search_mode.upper()})")
        sim_items = sim_res["items"]
        if sim_items:
            s_cols = st.columns(len(sim_items))
            for sc, it in zip(s_cols, sim_items):
                sc.image(_get_item_image_source(it), use_container_width=True)
                sc.markdown(f"**{it['loja']}** — R$ {it['preco_brl']:,.2f}")
                sc.caption(f"{it['titulo'][:52]}  \nSim: `{it['similarity_score']:.3f}` • {it['cor_dominante'].replace('_', ' ')}")
                sc.markdown(f"[Ver na loja]({it['url_produto']})")

        st.divider()
        # -------------------------------------------------------------------
        # Motor 2: Catálogo Visual "Complete o Look" + 3 Alternativas Clicáveis
        # -------------------------------------------------------------------
        st.markdown("### ✨ Complete o Look — Recomendações Complementares")
        k1, k2, k3 = st.columns(3)
        k1.metric("Preço Total das Peças Complementares", f"R$ {look_res['preco_total_complemento_brl']:,.2f}")
        k2.metric("Harmonia Cromática Média", f"{look_res['harmonia_cromatica_media']*100:.0f}%")
        k3.metric("Coerência de Estilo Média", f"{look_res['coerencia_estilo_media']*100:.0f}%")

        if max_budget is not None and not look_res["dentro_orcamento"]:
            st.warning(f"O orçamento de R$ {max_budget:,.0f} é restrito para 3 peças; exibindo a combinação mais acessível disponível.")

        alts_map = look_res["alternativas_por_categoria"]
        comp_cats = [c for c in CATEGORIES if c != detected_cat and alts_map.get(c)]

        if comp_cats:
            l_cols = st.columns(len(comp_cats) + 1)
            # Slot 0: Peça base do usuário
            l_cols[0].markdown(f"**Peça Base ({CATEGORY_LABELS_PT[detected_cat]})**")
            l_cols[0].image(query_img, use_container_width=True)
            l_cols[0].caption(f"Estilo: {STYLE_LABELS_PT[detected_style]}  \nCor: {q_color.replace('_', ' ')}")

            chosen_total = 0.0
            for col_slot, cat in zip(l_cols[1:], comp_cats):
                slot_alts = alts_map[cat]
                col_slot.markdown(f"**{CATEGORY_LABELS_PT[cat]}**")
                alt_idx = col_slot.radio(
                    f"Opções de {CATEGORY_LABELS_PT[cat]}",
                    options=list(range(len(slot_alts))),
                    format_func=lambda idx, lst=slot_alts: f"#{idx+1} {lst[idx]['loja']} (R$ {lst[idx]['preco_brl']:,.0f})",
                    key=f"alt_{cat}_{detected_cat}",
                    horizontal=True,
                    label_visibility="collapsed",
                )
                chosen = slot_alts[int(alt_idx)]
                chosen_total += float(chosen["preco_brl"])
                col_slot.image(_get_item_image_source(chosen), use_container_width=True)
                col_slot.markdown(f"**{chosen['loja']}** — **R$ {chosen['preco_brl']:,.2f}**")
                col_slot.caption(
                    f"{chosen['titulo'][:54]}  \n"
                    f"🎨 {chosen['harmony_label']} (`{chosen['harmony_score']*100:.0f}%`) | "
                    f"Score: `{chosen['compatibility_score']:.2f}`"
                )
                col_slot.markdown(f"[Ver na loja]({chosen['url_produto']})")

            st.success(f"🛍️ **Total do Look Complementar Selecionado:** R$ {chosen_total:,.2f}")

    with tab_eval:
        st.markdown("### Avaliação Offline — Foto de Celular, Preço Visual e Coerência de Look")
        ev = load_eval_metrics()
        if not ev:
            st.info("Execute `python -m src.evaluate` para gerar `reports/visual_eval_metrics.json`.")
        else:
            st.markdown("#### 1. Benchmark de Recuperação Visual (HSV Baseline vs Fashion-CLIP vs Híbrido)")
            st.dataframe(pd.DataFrame(ev["retrieval_benchmark"]), use_container_width=True, hide_index=True)

            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Acurácia Zero-Shot Categoria", f"{ev['zero_shot_categoria']['acuracia_geral']*100:.1f}%")
            e2.metric("MdAPE Preço Visual (CLIP)", f"{ev['price_intelligence']['mdape_visual_clip_pct']:.1f}%")
            e3.metric("Coerência de Gênero (Looks)", f"{ev['complete_the_look_coherence']['coerencia_genero_pct']:.1f}%")
            e4.metric("Looks Multi-Loja", f"{ev['complete_the_look_coherence']['diversidade_multi_loja_pct']:.1f}%")

            f_cols = st.columns(2)
            fig4 = FIGURES_DIR / "04_eval_retrieval_hsv_vs_clip.png"
            fig7 = FIGURES_DIR / "07_lookbook_complete_o_look.png"
            if fig4.exists():
                f_cols[0].image(str(fig4), caption="HSV vs Fashion-CLIP sob foto de celular", use_container_width=True)
            if fig7.exists():
                f_cols[1].image(str(fig7), caption="Lookbooks reais gerados pelo motor complementar", use_container_width=True)


if __name__ == "__main__":
    render_app()
