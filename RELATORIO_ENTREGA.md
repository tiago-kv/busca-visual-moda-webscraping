# Relatório Final de Entrega — Projeto 6 (V3): Consultor de Estilo Visual & Scorer Neural Polyvore

## 1. Resumo Executivo
O Projeto 6 (`busca-visual-moda-webscraping`) foi consolidado em sua **Versão V3 (V2.1 UX + V3 Modelagem)** como um **Consultor de Estilo Visual (*Personal Stylist* Multimodal)** completo, unindo **Web Scraping Ético brasileiro + dataset aberto Hugging Face (`7.026` peças)**, **Fashion-CLIP (`ViT-B/32`)**, **Scorer Neural Siamês de Compatibilidade treinado no Polyvore Outfits (`72 KB`)**, **Prompt Ensembles + Negative Prompting**, **Máscara de Cor YCbCr sem fundo/pele**, **Recorte Arrastável (`streamlit-cropper`)**, **Trava Multi-Peça** e **Manequim Visual em 4 Caixas** com download de **Card PNG**.

---

## 2. Entregáveis Implementados e Validados (V3)

| Pilar | Módulos | Evidência Verificada |
|---|---|---|
| **Acervo Unificado (`7.026` peças)** | `src/scrape_catalog.py`, `src/expand_catalog.py` | **2.026** reais de 8 vitrines BR (`robots.txt` auditado; Animale respeitada) + **5.000** balanceadas de `ashraq/fashion-product-images-small` (`superior: 2.340`, `inferior: 1.886`, `calcado: 1.497`, `acessorio: 1.303`). |
| **Máscara de Cor YCbCr + Isolamento** | `src/color_mask.py` | Remove fundo de estúdio e tom de pele YCbCr; recalculou as `7.026` peças **corrigindo `2.114` cores dominantes** e elevando o `Recall@1` Híbrido em **`+8,5 p.p.`** (`57,5% → 66,0%`). |
| **Scorer Neural Polyvore Outfits** | `src/compatibility_model.py`, `data/processed/polyvore_compat_scorer.npz` | Rede siamesa simétrica treinada nos splits oficiais disjuntos do **Polyvore Outfits** (`xthan/polyvore-dataset`, *Type-Aware Hard Negatives*). Exportada em **`72,2 KB`** (`float16`, NumPy puro `< 0,5 ms`). |
| **Prompt Ensemble + Negative Prompt + Multi-Crop** | `src/config.py`, `src/embeddings.py` | 4 prompts positivos + 2 negativos por ocasião + 5 prompts + *center-zoom* para `acessorio` (**`80% → 88%`**, `+8,0 p.p.`). |
| **Motor V3 + Trava Multi-Peça + MMR** | `src/recommender.py`, `src/lookbook_card.py` | Suporta travar 1–3 caixas e re-harmonizar o restante; diversidade multi-acervo BR+HF saltou de **`28,0% → 59,3%` (+31,3 p.p.)**; gera Card PNG `1000×1360 px` limpo. |
| **App Streamlit V3** | `src/app.py` | Manequim em 4 Caixas, **recorte arrastável com o mouse** (`streamlit-cropper`), toggle *Isolar peça*, upload opcional de 2ª peça, trava `🔒` + botão **Re-harmonizar**, `Opção 1/2/3`, Foto+Texto, Card PNG e aba de Benchmark Polyvore. |
| **Avaliação, Notebooks & Testes** | `src/evaluate.py`, `notebooks/01_eda.ipynb`, `notebooks/02_model.ipynb`, `tests/test_pipeline.py` | Notebooks executados no kernel `visual-fashion-venv`, **8 figuras (`01`–`08`)** inspecionadas visualmente e **5/5 testes passando** (`pytest -v`). |

---

## 3. Resultados Quantitativos Consolidados (V3)

1. **Benchmark Supervisionado Polyvore Outfits (Split Oficial Disjunto `test_no_dup.json`):**
   - **Pairwise ROC-AUC:** **`69,0%`** (Scorer Neural V3) vs `58,6%` (Cosseno CLIP) → **`+10,4 p.p.`**
   - **Average Precision (AP):** **`69,3%`** vs `58,8%` → **`+10,5 p.p.`**
   - **Fill-in-the-Blank (`n = 1.000` outfits, 4 opções mesma categoria):** **`48,7%`** vs `40,4%` (Cosseno CLIP; aleatório `25,0%`) → **`+8,3 p.p.`**
2. **Retrieval sob Foto de Celular (`n = 200`, `7.026` peças):**
   - **Fashion-CLIP:** `Recall@1 = 75,5%`, `Recall@5 = 89,5%`, `MRR@5 = 0,8113`, `Cat Prec@5 = 93,2%`.
   - **Híbrido (CLIP + Cor YCbCr):** `Recall@1 = 66,0%` (`+8,5 p.p.` vs V2), `Recall@5 = 80,5%`.
   - **Baseline HSV:** `Recall@1 = 8,5%`, `Recall@5 = 15,5%`.
3. **Zero-Shot Multi-Crop & Recorte Focado:**
   - **Acurácia Geral 4×4:** **`90,5%`** (`Superior: 98%`, `Calçado: 90%`, `Acessório: 88%`, `Inferior: 86%`).
   - **Impacto do recorte em `inferior` (`n = 80`):** `66,3% → 82,5%` (**`+16,25 p.p.`**).
4. **Manequim em 4 Caixas V3 (`n = 150` looks nas 5 ocasiões):**
   - **4 caixas completas:** `100,0%` | **Coerência de gênero:** `100,0%` | **Harmonia cromática:** `93,5%` | **Compatibilidade Neural Polyvore:** `79,8%` | **Diversidade Multi-Acervo BR+HF:** **`59,3%`** (`+31,3 p.p.` vs V2).

---

## 4. Auditoria de Governança & Tamanho no Git
- **Zero caminhos absolutos ou segredos** em `src/` (validado por teste automatizado).
- **Total versionado em `data/processed/`:** **`1.656 KB` (`1,62 MB`) < `1,8 MB`** (`catalogo_moda.parquet` + `catalogo_cloud.parquet` + `demo_embeddings_f16.npz` + `polyvore_compat_scorer.npz`).
- **Isolamento preservado:** Projetos 1 a 5 intocados, nenhum `git push` ou deploy externo executado.
