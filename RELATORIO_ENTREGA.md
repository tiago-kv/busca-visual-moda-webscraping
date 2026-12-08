# Relatório Final de Entrega — Projeto 6 (V4): Consultor de Estilo Visual com Vitrine 100% HD

## 1. Resumo Executivo
A **Versão V4** do Projeto 6 (`busca-visual-moda-webscraping`) resolveu definitivamente o gargalo de qualidade fotográfica identificado na V3, separando o **Acervo de Treino** da **Vitrine de Exibição 100% HD (`display_eligible = True`)**. A troca dos selos `60×80 px` por **18 vitrines brasileiras editoriais HD (`5.017` peças)** somadas a **`1.332` peças HD (`900×1200 px`)** do Hugging Face (`6.349` peças totais), somada ao **Visual Quality Gate + Auto-Trim Editorial**, elevou tanto a percepção visual quanto as métricas do modelo Fashion-CLIP (**`Recall@1` de `75,5%` → `94,0%`**!).

---

## 2. Entregáveis Implementados e Validados (V4)

| Pilar | Módulos | Evidência Verificada |
|---|---|---|
| **Visual Quality Gate & Auto-Trim** | `src/image_quality.py` | Bloqueia imagens `< 360 px` ou borradas (variância do Laplaciano), recorta bordas brancas mortas (`auto_trim_editorial`) e gera miniaturas locais nítidas `384×384 px` (`quality=88`). |
| **18 Vitrines Brasileiras HD** | `src/scrape_catalog.py` | **5.017 peças reais HD** aprovadas (`robots.txt` auditado em 100% das lojas), adicionando **Osklen, Aramis, Dudalina, Le Lis, John John, Track&Field, Democrata, Santa Lolla, Constance e Chilli Beans** às 8 marcas originais. |
| **4 Shards HD `900×1200`** | `src/expand_catalog.py` | **5.344 peças HD (`900×1200 px`)** dos shards `0..3` de `benitomartin/fashion-product-images-small-900x1200`, totalizando **10.361 peças 100% HD** em **90 subcategorias** (`superior: 2.994`, `calcado: 2.897`, `acessorio: 2.390`, `inferior: 2.080`). |
| **5 Opções Diversas + Paginação** | `src/recommender.py`, `src/app.py` | **5 opções (`Op. 1`–`Op. 5`)** com **MMR multi-atributo O(1)** (`4,74/5` subcategorias, `4,50/5` cores e `3,86/5` marcas distintas por caixa), higiene fina em `Acessório`, seletor de variedade e botão **"🔄 Ver outras opções"**. |
| **Cloud 100% HD `< 1,8 MB`** | `src/embeddings.py`, `data/processed/` | `1.000` peças balanceadas nas **18 marcas BR** com URL HTTPS HD direta (zero base64 `96×96` borrado); total versionado em `data/processed/` = **`1.636 KB` (`1,60 MB`) < `1,8 MB`** já incluindo o Scorer Polyvore (`72 KB`). |
| **Renderização HD & Filtro `display_eligible`** | `src/recommender.py`, `src/lookbook_card.py`, `src/app.py` | Motor filtra `only_display_eligible=True`; Streamlit e Card PNG priorizam URL HD + `auto_trim_editorial`, preservando recorte arrastável (`streamlit-cropper`), trava multi-peça, Foto+Texto e Scorer Neural Polyvore. |
| **Benchmark, Notebooks & Testes** | `src/evaluate.py`, `notebooks/02_model.ipynb`, `tests/test_pipeline.py` | **6/6 testes PASS** (incluindo Quality Gate, Auto-Trim e filtro `display_eligible`), `02_model.ipynb` executado no kernel `visual-fashion-venv` e figuras HD `04`–`08` inspecionadas visualmente. |

---

## 3. Resultados Quantitativos Finais (V4.1 — `10.361` peças 100% HD)

1. **Retrieval sob Foto de Celular (`n = 200`):**
   - **Fashion-CLIP:** **`Recall@1 = 95,0%`**, **`Recall@5 = 98,5%`**, **`MRR@5 = 0,967`**, **`NDCG@5 = 0,971`**, **`Cat Prec@5 = 95,4%`**.
   - **Híbrido (CLIP + Máscara YCbCr):** `Recall@1 = 86,0%`, `Recall@5 = 94,0%`.
   - **Baseline HSV:** `Recall@1 = 23,5%`, `Recall@5 = 37,5%`.
2. **Zero-Shot Multi-Crop & Recorte Focado:**
   - **Acurácia Geral:** **`90,5%`** (`Calçado = 98%`, `Superior = 96%`, `Acessório = 92%`, `Inferior = 76%`).
   - **Recorte Focado em `inferior` (`n = 80`):** `65,0% → 87,5%` (**`+22,5 p.p.`**).
3. **Scorer Neural Polyvore Outfits (Split Oficial Disjunto `test_no_dup.json`):**
   - **ROC-AUC:** **`69,0%`** vs `58,6%` (**`+10,4 p.p.`**) | **FITB (4 opções, `n = 1.000`):** **`48,7%`** vs `40,4%` (**`+8,3 p.p.`**).
4. **Variedade & Qualidade nas 5 Opções por Caixa (`n = 150` looks nas 5 ocasiões):**
   - **4 caixas completas:** `100,0%` | **Coerência de gênero:** `100,0%` | **Harmonia cromática:** `93,7%` | **Diversidade Multi-Marca:** **`97,3%`** | **Combinação BR + HF `900×1200`:** **`93,3%`** | **Média por caixa (de 5 opções):** **`4,74` subcategorias**, **`4,50` cores** e **`3,86` marcas distintas**.

---

## 4. Auditoria de Governança
- **Zero caminhos absolutos ou segredos** em `src/`.
- **Total versionado em `data/processed/`:** **`1.636 KB` (`1,60 MB`) < `1,8 MB`**.
- **Isolamento preservado:** Projetos 1 a 5 intocados e nenhum `git push` ou deploy externo executado.
