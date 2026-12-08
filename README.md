# 🧥 Consultor de Estilo Visual — Personal Stylist Multimodal (V2)

Motor multimodal de **Recomendação de Estilo & Montagem de Looks em 4 Caixas** com **Web Scraping Ético + Expansão Hugging Face (`7.026` peças)**, **Fashion-CLIP (`ViT-B/32`)**, **FAISS**, **Busca Composta Foto + Texto**, **Recorte Interativo**, **5 Ocasiões Zero-Shot** e exportação de **Card Visual PNG** em Streamlit.

---

## 🎯 O que o projeto entrega

- **Acervo Visual Unificado (`7.026` peças local | `1.000` peças otimizadas no Cloud):**
  - **2.026 peças reais** coletadas eticamente de **8 vitrines brasileiras** (Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club e Yuool) com respeito auditado ao `robots.txt`, *rate limiting* e `BeautifulSoup4`;
  - **5.000 peças balanceadas** incorporadas do dataset aberto `ashraq/fashion-product-images-small` (Hugging Face Parquet público), cobrindo com folga os 4 slots (`superior: 2.340`, `inferior: 1.886`, `calcado: 1.497`, `acessorio: 1.303`) e os 3 gêneros (`masculino`, `feminino`, `unissex`).
- **Manequim Visual Estruturado em 4 Caixas (`src/app.py`):**
  1. **Caixa 1 (Topo — largura total):** `1. PARTE SUPERIOR`
  2. **Caixa 2 (Meio — largura total):** `2. PARTE INFERIOR`
  3. **Caixa 3 (Base esquerda):** `3. CALÇADO`
  4. **Caixa 4 (Base direita):** `4. ACESSÓRIO`
  - A foto enviada pelo usuário (com **recorte interativo de margens**) é fixada com selo **`★ Sua Peça`** na caixa detectada automaticamente via **Fashion-CLIP zero-shot**;
  - Cada uma das outras 3 caixas traz seletor individual **`Opção 1 / Opção 2 / Opção 3`** (diversidade MMR) para trocar uma peça mantendo o restante do manequim fixo;
  - Exibe **paleta cromática harmonizada**, justificativa **"Por que este look funciona?"** e botão **"Baixar Card do Look (PNG)"** (`src/lookbook_card.py`).
- **Busca Multimodal Composta (*Composed Image Retrieval* — Foto + Texto):**
  - Direcionamento opcional em português (ex.: *"versão mais social"*, *"tons escuros e neutros"*, *"pegada esportiva academia"*) traduzido e fundido no espaço vetorial Fashion-CLIP: $\vec{v} = \text{norm}(\alpha \vec{v}_{\text{img}} + (1 - \alpha)\vec{v}_{\text{txt}})$.
- **Foco 100% em Estilo & Deploy Gratuito (`< 1,8 MB` no Git):**
  - Sem anúncios, preços comerciais ou links de venda no protagonismo do app;
  - Todos os dados versionados em `data/processed/` somam apenas **`1,55 MB`** (`1.583 KB`), com miniaturas base64 compactas nas peças HF do pacote Cloud para garantir **0% de imagens quebradas** no Streamlit Community Cloud / Hugging Face Spaces.

---

## 📊 Resultados do Benchmark Offline V2 (`7.026` peças)

| Avaliação | Métrica / Comparação | Resultado V2 |
|---|---|---|
| **Retrieval sob Foto de Celular** (`n = 200`, 7k itens) | **Fashion-CLIP** vs Baseline HSV (`Recall@1`) | **`75,5%`** vs `8,5%` (**+67,0 p.p.** / 8,9×) |
| **Retrieval Top-5** (`n = 200`, 7k itens) | **Fashion-CLIP** vs Baseline HSV (`Recall@5` / `Cat Prec@5`) | **`89,5%` / `93,2%`** vs `15,5%` / `42,8%` |
| **Zero-Shot de Categoria (4×4)** | Acurácia geral sem rótulos treinados | **`90,5%`** (`96%` Superior e Calçado) |
| **Impacto do Recorte Focado (`inferior`)** (`n = 80`) | Acurácia zero-shot: Sem Recorte → Com Recorte | `68,8%` → **`85,0%` (+16,25 p.p.)** |
| **Busca Composta (Foto + Texto PT)** (`n = 60 × 4`) | Ganho médio de alinhamento à ocasião-alvo (`α = 0,65`) | **`+6,64%`** (pico **`+10,9%`** em *"tons escuros e neutros"*) |
| **Manequim 4 Caixas nas 5 Ocasiões** (`n = 150`) | Preenchimento / Gênero / Harmonia Cor / Estilo | **`100%` / `100%` / `93,4%` / `95,8%`** |

### Evidências Visuais (`reports/figures/`)
- **Benchmark Retrieval & Matriz Zero-Shot 4×4:** `reports/figures/04_eval_retrieval_hsv_vs_clip.png`
- **Recorte Focado, Busca Foto + Texto e 5 Ocasiões:** `reports/figures/05_eval_recorte_foto_texto_ocasioes.png`
- **Análise Visual de Acertos (CLIP vs HSV) e Erros:** `reports/figures/06_eval_analise_erros_visuais.png`
- **Cards Oficiais do Manequim em 4 Caixas (PNG):** `reports/figures/07_lookbook_complete_o_look.png`

---

## 🗂️ Estrutura do Repositório

```text
busca-visual-moda-webscraping/
├── src/
│   ├── config.py             # Caminhos portáteis, taxonomia 4 Caixas, 5 Ocasiões e glossário PT->EN
│   ├── scrape_catalog.py     # Web scraping ético (robots.txt, rate limit, retry, BeautifulSoup4)
│   ├── expand_catalog.py     # Conector Hugging Face (5.000 peças balanceadas -> 7.026 unificadas)
│   ├── embeddings.py         # Fashion-CLIP incremental, composição Foto+Texto, FAISS e pacote Cloud
│   ├── recommender.py        # Personal Stylist V2 (ocasiões, gênero, 4 harmonias, MMR, explicação)
│   ├── lookbook_card.py      # Recorte de margens, loader resiliente e gerador de Card PNG 4 Caixas
│   ├── evaluate.py           # Benchmark offline V2 (7k itens, crop, Foto+Texto e 5 ocasiões)
│   └── app.py                # App interativo Streamlit (Manequim em 4 Caixas + Download PNG)
├── notebooks/
│   ├── 01_eda.ipynb          # EDA do catálogo real brasileiro coletado via web scraping
│   └── 02_model.ipynb        # Avaliação V2 (7.026 peças) + geração das Figuras 04–07
├── data/processed/           # Versionado (< 1,8 MB): catalogo_moda + catalogo_cloud + demo_embeddings_f16
├── reports/                  # Metadados de coleta/expansão, métricas JSON e figuras 01–07
├── tests/test_pipeline.py    # Testes automatizados (5/5 PASS)
├── DECISOES.md               # Decisões técnicas, achados empíricos e Roadmap de Evolução Futura
└── RELATORIO_ENTREGA.md      # Relatório final consolidado da entrega V2
```

---

## 🚀 Como Executar Localmente

```powershell
# 1. Crie e ative o ambiente virtual isolado (Python 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. (Opcional) Reconstruir catálogo expandido (7.026 peças) + índice FAISS local
python -m src.expand_catalog
python -m src.embeddings

# 3. Rodar o Consultor de Estilo Visual (funciona imediato com o pacote Cloud ou base completa 7k)
streamlit run src/app.py

# 4. Rodar avaliação offline V2 e testes automatizados
python -m src.evaluate
pytest -v
```

> **Deploy gratuito (Streamlit Community Cloud / Hugging Face Spaces):** aponte o entrypoint para `src/app.py`. O app inicia em menos de 10 segundos usando o pacote balanceado de `1.000` peças (`1,55 MB` no Git) com 0% de imagens quebradas. Consulte [DECISOES.md](DECISOES.md) para detalhes de arquitetura e o **Roadmap de Evolução Futura**.
