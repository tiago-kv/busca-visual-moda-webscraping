# Busca Visual de Moda, Diagnóstico de Preço e "Complete o Look" (Fashion-CLIP + FAISS)

[![CI — Testes Busca Visual de Moda](https://github.com/tiago-kv/busca-visual-moda-webscraping/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/busca-visual-moda-webscraping/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit Ready](https://img.shields.io/badge/Deploy-Streamlit%20Cloud%20%7C%20HF%20Spaces-FF4B4B.svg)
![Multimodal AI](https://img.shields.io/badge/Stack-Fashion--CLIP%20%7C%20FAISS%20%7C%20BS4%20%7C%20Streamlit-059669.svg)

Motor multimodal ponta a ponta de **Visão Computacional e Recomendação para Varejo de Moda** ("Google Lens de Nicho") construído sobre um catálogo real multi-estilo de **2.026 peças coletadas via web scraping ético em 8 vitrines brasileiras** (**Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club e Yuool**), resolvendo *cold start* (zero histórico de cliques) com:
1. **Busca Visual por Foto (`Fashion-CLIP ViT-B/32` + `FAISS IndexFlatIP`):** encontra peças visualmente equivalentes sob variações reais de foto de celular;
2. **Inteligência de Preço Visual (Mediana & IQR):** classifica qualquer oferta em *Abaixo da média*, *Preço justo* ou *Acima da média* pela vizinhança visual real multi-loja;
3. **Recomendação Complementar ("Complete o Look"):** monta um **catálogo visual de fotos na tela** com peças complementares combinando *zero-shot* Fashion-CLIP, coerência de gênero, harmonia cromática, diversidade MMR, teto opcional de orçamento (R\$) e **3 alternativas clicáveis por categoria**.

---

## Arquitetura Multimodal do Sistema

```mermaid
flowchart LR
    A["8 Vitrines Brasileiras<br/>robots.txt + Rate Limit<br/>requests + BeautifulSoup4"] --> B["scrape_catalog.py<br/>2.026 peças + Paleta HSV<br/>thumbs 224x224 (ignorado)"]
    B --> C["Fashion-CLIP ViT-B/32<br/>Embeddings L2 (512-d)<br/>FAISS + Cloud Demo f16 (840 KB)"]
    U["Upload de Foto<br/>(jpg/png/webp)"] --> D["Zero-Shot Fashion-CLIP<br/>Categoria + Estilo + Paleta"]
    D --> E1["Motor 1: Top-K Similares<br/>+ Preço Justo (Mediana/IQR)"]
    D --> E2["Motor 2: Complete o Look<br/>Gênero + Estilo + Cores + MMR + R$"]
    C --> E1
    C --> E2
    E1 --> F["src/app.py (Streamlit)<br/>Upload + Preço + Lookbook Visual"]
    E2 --> F
```

---

## Principais Resultados da Avaliação Offline

| Pergunta de Produto / Engenharia | Resultado Quantificado (Catálogo Real — 2.026 Peças / 8 Lojas) |
| :--- | :--- |
| **Q1 — Recuperação Visual sob Foto de Celular (`n = 160`)** | **Fashion-CLIP** atinge **`Recall@1 = 88,1%`** e **`Recall@5 = 100,0%`** (`MRR@5 = 0,932`, `NDCG@5 = 0,949`), superando o **Baseline HSV** (`30,0%` Recall@1 / `46,9%` Recall@5) em **+58,1 p.p.** de Recall@1! O modo **Híbrido** lidera em `Category Precision@5` (**`92,6%`** vs `46,0%` HSV). |
| **Q2 — Cold Start Zero-Shot & Complete o Look (`n = 120`)** | Classificação **zero-shot** atinge **`90,0%` de acurácia** (`97,5%` em Superior e Calçados) sem treino supervisionado. Os 120 looks gerados alcançam **`100%` de preenchimento dos 3 slots**, **`100%` de coerência de gênero**, **`93,4%` de harmonia cromática**, **`97,2%` de coerência de estilo** e **`62,5%` de diversidade multi-loja**. |
| **Q3 — Inteligência de Preço Visual (`n = 300`, LOO)** | A mediana dos Top-10 vizinhos visuais reduz o **MdAPE** de **`56,7%`** (mediana global da categoria) para **`21,8%`** (**−61,6% de erro**, chegando a **`12,5%` em Calçados**), com **Spearman `r = 0,858`** (vs `0,197`) e **cobertura IQR de `53,7%`**. |

---

## 1. Catálogo Multi-Estilo, Preços Reais e Mosaico Visual (`01_eda.ipynb`)

![Cobertura de Lojas, Categorias e Estilos](reports/figures/01_eda_distribuicao_lojas_categorias.png)
![Faixas de Preço e Paleta Cromática Real](reports/figures/02_eda_precos_cores_estilos.png)
![Mosaico Visual Real do Catálogo Coletado](reports/figures/03_eda_mosaico_catalogo_real.png)

---

## 2. Benchmark de Retrieval, Preço Visual, Erros e Lookbooks (`02_model.ipynb`)

### Comparativo sob Augmentations de Foto de Celular (`n = 160` queries)

| Motor de Recuperação | Recall@1 | Recall@5 | MRR@5 | NDCG@5 | Category Precision@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fashion-CLIP Visual (`ViT-B/32`) ★** | **88,1%** | **100,0%** | **0,9317** | **0,9490** | 92,0% |
| **Híbrido (`CLIP + HSV + Cor/Categoria`)** | 81,9% | 98,1% | 0,8908 | 0,9140 | **92,6%** |
| **Baseline Clássico (`Histograma HSV 96-d`)** | 30,0% | 46,9% | 0,3667 | 0,3922 | 46,0% |

![Benchmark HSV vs Fashion-CLIP e Matriz Zero-Shot](reports/figures/04_eval_retrieval_hsv_vs_clip.png)
![Inteligência de Preço Visual](reports/figures/05_eval_diagnostico_preco_vizinhos.png)
![Análise Qualitativa de Acertos e Erros Visuais](reports/figures/06_eval_analise_erros_visuais.png)
![Lookbooks Reais Gerados pelo Motor Complete o Look](reports/figures/07_lookbook_complete_o_look.png)

---

## 3. Estrutura do Repositório e Governança (< 1,5 MB no Git)

```text
busca-visual-moda-webscraping/
├── .github/workflows/ci.yml           # CI: pytest -v em Python 3.11 (imagens/catálogo sintéticos)
├── data/
│   ├── raw/                           # Ignorado no Git (thumbs 224x224 das 2.026 peças)
│   └── processed/
│       ├── catalogo_moda.parquet      # Catálogo tabular leve (394,8 KB) com URLs reais das fotos
│       └── demo_embeddings_f16.npz    # Amostra balanceada 800 peças f16 (840,0 KB) p/ Cloud <10s
├── notebooks/
│   ├── 01_eda.ipynb                   # Auditoria do catálogo, preços, paleta e mosaico visual
│   └── 02_model.ipynb                 # Benchmark HSV vs CLIP, preço visual, erros e Lookbooks
├── reports/
│   ├── figures/                       # 7 figuras executivas (01 a 07) incluindo Lookbooks reais
│   ├── scraping_metadata.json         # Auditoria ética robots.txt e cobertura das lojas
│   └── visual_eval_metrics.json       # Métricas offline de retrieval, zero-shot, preço e looks
├── src/
│   ├── config.py                      # Caminhos portáteis pathlib, taxonomia e prompts zero-shot
│   ├── scrape_catalog.py              # Web scraping ético (RobotFileParser + BS4 + paleta HSV)
│   ├── embeddings.py                  # Fashion-CLIP ViT-B/32, baseline HSV, FAISS e pacote f16
│   ├── recommender.py                 # Similaridade + Preço IQR + Complete o Look (MMR/cores/R$)
│   ├── evaluate.py                    # Benchmark offline com simulação de foto de celular
│   └── app.py                         # App Streamlit interativo com upload de foto (Deploy Ready)
├── tests/
│   └── test_pipeline.py               # Suíte pytest (portabilidade, BS4, paleta, preço, Look, app)
├── DECISOES.md                        # Decisões técnicas e análise de erros
├── PLANO_EXECUCAO.md                  # Escopo e critérios de aceite
├── RELATORIO_ENTREGA.md               # Balanço final e roteiro de publicação/deploy
└── requirements.txt                   # Dependências fixadas (Python 3.11)
```

---

## 4. Como Executar Localmente e Fazer Deploy Gratuito

### Execução Local
```bash
git clone https://github.com/tiago-kv/busca-visual-moda-webscraping.git
cd busca-visual-moda-webscraping
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt

# (Opcional) Re-executar coleta completa e re-indexar todas as 2.026 peças em FAISS local
python -m src.scrape_catalog --force
python -m src.embeddings
python -m src.evaluate

# Rodar testes automatizados (sem rede, < 10s)
pytest -v

# Iniciar o App Interativo com Upload de Foto
streamlit run src/app.py
```

### Deploy Gratuito no Streamlit Community Cloud
1. Publique o repositório em `tiago-kv/busca-visual-moda-webscraping`.
2. Acesse **[share.streamlit.io](https://share.streamlit.io)** → **New app**:
   - **Repository:** `tiago-kv/busca-visual-moda-webscraping`
   - **Branch:** `main`
   - **Main file path:** `src/app.py`
3. Clique em **Deploy** — o app sobe em `< 10s` usando o pacote leve `demo_embeddings_f16.npz` (`840 KB`, 800 peças balanceadas nas 8 lojas) e exibe as fotos reais direto das URLs das lojas!
