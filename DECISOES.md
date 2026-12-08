# Registro de Decisões Técnicas — Consultor de Estilo Visual & Motor Multimodal (V3)

Este documento registra as decisões de engenharia de dados, visão computacional multimodal, compatibilidade neural supervisionada, UX do Manequim em 4 Caixas, governança de deploy e o **Roadmap de Produção** do projeto `busca-visual-moda-webscraping`.

---

## 1. Acervo Híbrido: Web Scraping Ético Brasileiro + Expansão Aberta Hugging Face (`7.026` peças)
- **Decisão:** Preservar integralmente as **2.026 peças reais** coletadas pelo web scraper ético (`src/scrape_catalog.py`, respeitando `robots.txt`, *rate limiting* e parsing com `BeautifulSoup4` em 8 vitrines brasileiras: **Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club e Yuool**; Animale respeitada e ignorada via `robots.txt`) e expandi-las via `src/expand_catalog.py` com **5.000 peças balanceadas** de `ashraq/fashion-product-images-small` (`superior: 2.340`, `inferior: 1.886`, `calcado: 1.497`, `acessorio: 1.303`).

## 2. Scorer Neural Siamês de Compatibilidade treinado no Polyvore Outfits (V3)
- **Motivação científica:** Similaridade visual (cosseno no Fashion-CLIP) aproxima itens visualmente parecidos, mas **compatibilidade de look ≠ similaridade visual**.
- **Decisão (`src/compatibility_model.py`):** Baixar os splits oficiais disjuntos do dataset público **Polyvore Outfits** (`xthan/polyvore-dataset`: `train_no_dup`, `valid_no_dup`, `test_no_dup`), projetar os itens no espaço compartilhado de 512-d do Fashion-CLIP e treinar um **Scorer Neural Siamês Simétrico** em PyTorch (`Linear(512→64)` + `LayerNorm` + `GELU` + interação simétrica `[0.5*(za+zb), |za-zb|, za*zb]` → `32` → `1`) com *Type-Aware Hard Negatives* (mesma categoria-alvo, outro outfit).
- **Achados empíricos no split oficial de teste disjunto (`7.028` pares + `1.000` questões FITB):**
  - **Pairwise ROC-AUC:** **`69,0%`** vs `58,6%` do baseline cosseno Fashion-CLIP (**`+10,4 p.p.`**);
  - **Average Precision (AP):** **`69,3%`** vs `58,8%` (**`+10,5 p.p.`**);
  - **Fill-in-the-Blank (`1.000` outfits, 4 opções da mesma categoria):** **`48,7%`** vs `40,4%` do cosseno CLIP (**`+8,3 p.p.`**; aleatório = `25,0%`).
- **Engenharia de inferência:** Os pesos são exportados em `float16` (`data/processed/polyvore_compat_scorer.npz`, apenas **`72,2 KB`**) e executados em **NumPy puro (`< 0,5 ms` por consulta)** sem custo de carga PyTorch na inferência.

## 3. Prompt Ensembles + Negative Prompting, Zero-Shot Multi-Crop e Máscara de Cor YCbCr (V2.1 + V3)
- **Máscara de Cor sem Fundo nem Pele (`src/color_mask.py`):**
  - Remove fundo estimado pelas bordas da imagem e pixels de tom de pele no espaço **YCbCr** (`77 ≤ Cb ≤ 127`, `133 ≤ Cr ≤ 173`) antes de quantizar a paleta.
  - **Impacto empírico:** Recalculou as `7.026` peças corrigindo **`2.114` cores dominantes** distorcidas por fundo/pele e elevou o `Recall@1` do motor Híbrido (CLIP + Cor) de **`57,5%` → `66,0%` (+8,5 p.p.)**.
- **Zero-Shot Multi-Crop + Prompt Ensemble em `Acessório` (`src/embeddings.py`):**
  - Combinação de 5 prompts específicos para acessórios + fusão visual global + *center-zoom* (`65%/35%`) elevou a acurácia zero-shot em **`Acessório` de `80,0%` → `88,0%` (+8,0 p.p.)** e em **`Superior` para `98,0%`** (`90,5%` geral em 7k peças).
- **Recorte Interativo (`streamlit-cropper` arrastável + sliders + isolar fundo):**
  - Em `80` fotos reais de corpo inteiro da categoria `inferior`, o recorte focado elevou a acurácia zero-shot em **`+16,25 p.p.`** (`66,3% → 82,5%`).
- **Prompt Ensembles (4 positivos) + Negative Prompting (2 negativos) nas 5 Ocasiões + MMR Multi-Acervo:**
  - Pontua `sim_pos - 0,35 * sim_neg` por ocasião e adiciona bônus de diversidade entre vitrines BR e acervo HF no MMR:
  - A **diversidade multi-acervo (BR + HF)** nos looks mais que dobrou, de **`28,0%` → `59,3%` (+31,3 p.p.)**, mantendo **`100%`** de preenchimento das 4 caixas, **`100%`** de coerência de gênero, **`93,5%`** de harmonia cromática e **`79,8%`** de compatibilidade neural Polyvore média.

## 4. Trava Multi-Peça & UX do Manequim em 4 Caixas (`src/app.py` + `src/lookbook_card.py`)
- **Decisão:** Permitir que o usuário envie **1 ou 2 peças próprias**, ou marque **🔒 Travar** em qualquer caixa do Manequim em 4 Caixas e clique em **"🔄 Re-harmonizar caixas destravadas"**, usando o conjunto de vetores travados como âncora conjunta no Scorer Polyvore e na harmonia cromática, com explicação transparente **"Por que este look funciona?"** e download de **Card PNG (`1000×1360 px`)**.

## 5. Governança Git e Boot Rápido no Streamlit Cloud (`< 1,8 MB` no Git)
- `data/raw/` (thumbs, HF Parquet e Polyvore tar.gz), `catalogo_completo.parquet` e `data/processed/index/` permanecem fora do Git.
- **Total versionado em `data/processed/`:** `catalogo_moda.parquet` (`395 KB`) + `catalogo_cloud.parquet` (`277 KB`, `800` BR HTTPS + `200` HF base64) + `demo_embeddings_f16.npz` (`912 KB`) + `polyvore_compat_scorer.npz` (`72 KB`) = **`1.656 KB` (`1,62 MB`) < `1,8 MB`**, com **0% de imagens quebradas** no Cloud.

---

## 6. Roadmap de Evolução Futura (Arquitetura de Produção)
1. **Monitor Histórico de Catálogo & Tendências (Batch):** pipeline agendado para acompanhar disponibilidade e sazonalidade de paletas por estação.
2. **API REST Desacoplada (`FastAPI`) + Banco Vetorial (`Qdrant`/`pgvector`):** servir `/v1/encode`, `/v1/mannequin` e `/v1/compose` com cache Redis e monitoramento P95.
3. **Loop de Feedback Implícito (Contextual Bandits / Reranker):** usar escolhas anônimas de `Opção 1/2/3` e downloads de Cards PNG para calibrar continuamente o ranqueador.
4. **Segmentação Automática de Corpo Inteiro & *Virtual Try-On*:** detecção automática de cada peça sem recorte manual e síntese de look vestido em GPU dedicada.
