# Relatório Final de Entrega — Projeto 6 (V2): Consultor de Estilo Visual & Motor Multimodal em 4 Caixas

## 1. Resumo Executivo
O Projeto 6 (`busca-visual-moda-webscraping`) foi evoluído para a **Versão V2**, consolidando-se como um **Consultor de Estilo Visual (*Personal Stylist* Multimodal)** focado em recomendação de looks completos, harmonização cromática e busca multimodal composta (**Foto + Texto**), preservando integralmente o acervo brasileiro raspado na V1 e expandindo a cobertura visual para **7.026 peças**.

---

## 2. Entregáveis Implementados e Validados

| Pilar | Artefato | Evidência Verificada |
|---|---|---|
| **Web Scraping Ético + Expansão HF** | `src/scrape_catalog.py`, `src/expand_catalog.py` | **7.026 peças unificadas** = **2.026** reais de 8 vitrines BR (`robots.txt` auditado; Animale respeitada) + **5.000** balanceadas de `ashraq/fashion-product-images-small` (`superior: 2.340`, `inferior: 1.886`, `calcado: 1.497`, `acessorio: 1.303`). |
| **Embeddings Incrementais & Cloud `< 1,8 MB`** | `src/embeddings.py`, `data/processed/` | `patrickjohncyh/fashion-clip` (ViT-B/32, 512-d) + FAISS `IndexFlatIP`, reaproveitando 2.026 vetores da V1 e indexando 5.000 novas peças em `531,7s` de CPU. Pacote Cloud de **1.000 peças** (`800` BR URL + `200` HF base64) somando apenas **`1.583 KB` (`1,55 MB`) < `1,8 MB`** em `data/processed/`. |
| **Motor Personal Stylist V2** | `src/recommender.py` | **5 Ocasiões Zero-Shot**, **Busca Composta Foto + Texto** ($\vec{v} = \alpha \vec{v}_{\text{img}} + (1-\alpha)\vec{v}_{\text{txt}}$ com glossário PT→EN), coerência de gênero, 4 rótulos de harmonia cromática (`Neutra Versátil`, `Monocromática`, `Análoga`, `Complementar`), higiene semântica na caixa Acessório, diversidade MMR (3 opções/caixa) e explicação **"Por que este look funciona?"**. |
| **Recorte + Card PNG 4 Caixas** | `src/lookbook_card.py` | Recorte percentual seguro (`crop_image_margins`), loader resiliente (local → base64 → HTTPS → placeholder) e gerador de **Card Visual PNG (1000×1360 px)** via `Pillow` no formato estruturado de 4 Caixas. |
| **App Interativo Streamlit V2** | `src/app.py` | Layout de **Manequim Visual em 4 Caixas** (Topo: `1. Parte Superior`; Meio: `2. Parte Inferior`; Base 2 colunas: `3. Calçado` e `4. Acessório`), selo `★ Sua Peça`, troca individual `Opção 1 / 2 / 3`, sliders de recorte, campo Foto + Texto, botão **Baixar Card do Look (PNG)** e variações visuais recolhidas em expander (sem foco comercial/preços). |
| **Benchmark & Notebooks** | `src/evaluate.py`, `notebooks/01_eda.ipynb`, `notebooks/02_model.ipynb` | Executados integralmente no kernel `visual-fashion-venv`, gerando `reports/visual_eval_metrics.json` e 7 figuras inspecionadas visualmente (`01` a `07`). |
| **Testes, Roadmap e Governança** | `tests/test_pipeline.py`, `pytest.ini`, `DECISOES.md`, `README.md` | **5/5 testes automatizados PASS** (portabilidade, taxonomia BR+HF, tradução PT→EN, recorte, Card PNG 4 Caixas, 5 ocasiões MMR e import headless do app) + **Roadmap de Evolução Futura** documentado. |

---

## 3. Principais Resultados Quantitativos (V2 — `7.026` peças)

1. **Retrieval sob Augmentations de Foto de Celular (`n = 200`):**
   - **Baseline HSV (96-d):** `Recall@1 = 8,5%`, `Recall@5 = 15,5%`, `MRR@5 = 0,1087`, `Cat Prec@5 = 42,8%`.
   - **Fashion-CLIP (512-d):** **`Recall@1 = 75,5%` (+67,0 p.p.)**, **`Recall@5 = 89,5%` (+74,0 p.p.)**, **`MRR@5 = 0,8113`**, **`NDCG@5 = 0,8324`**, **`Cat Prec@5 = 93,2%`**.
   - **Híbrido (CLIP + Meta):** `Recall@1 = 57,5%`, `Recall@5 = 76,0%`, `Cat Prec@5 = 92,8%`.
2. **Zero-Shot de Categoria (4×4) & Impacto do Recorte Focado:**
   - **Acurácia Geral Zero-Shot:** **`90,5%`** (`96%` em Parte Superior e Calçado, `90%` em Parte Inferior, `80%` em Acessório).
   - **Prova empírica do recorte em `inferior` (`n = 80` fotos reais de corpo inteiro):** acurácia saltou de **`68,8%` para `85,0%` (+16,25 p.p.)**, endereçando diretamente o modo de erro identificado na V1.
3. **Busca Multimodal Composta (Foto + Texto PT, `n = 60 × 4`, `α = 0,65`):**
   - **Ganho médio relativo de alinhamento à ocasião-alvo:** **`+6,64%`** (`+10,88%` em *"tons escuros e neutros"*, `+6,85%` em *"leve para verão praia"*, `+4,83%` em *"versão mais social"*, `+4,01%` em *"pegada esportiva academia"*).
4. **Qualidade do Manequim em 4 Caixas (`n = 150` looks nas 5 ocasiões):**
   - **Preenchimento das 4 caixas:** **`100,0%`**
   - **Coerência de gênero:** **`100,0%`**
   - **Harmonia cromática média:** **`93,4%`**
   - **Coerência de estilo média:** **`95,8%`**
   - **Coerência de ocasião zero-shot:** **`75,6%`** (pico de **`80,0%`** em *Verão / Resort* e **`76,6%`** em *Casual / Dia a Dia*).

---

## 4. Auditoria de Governança & Portabilidade
- **Zero caminhos absolutos ou segredos** em `src/` (validado por teste automatizado).
- **Zero artefatos pesados no Git:** `.venv/`, `data/raw/`, `data/processed/catalogo_completo.parquet` e `data/processed/index/` ignorados no `.gitignore`.
- **Total de dados versionados em `data/processed/`:** **`1.583 KB` (`1,55 MB`) < `1,8 MB`**.
- **Isolamento preservado:** Projetos 1 a 5 mantidos intactos e nenhum `git push` ou deploy externo executado.
