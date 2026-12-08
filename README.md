# 🧥 Consultor de Estilo Visual — Personal Stylist Multimodal (V3)

Motor multimodal de **Consultoria de Estilo & Montagem de Looks em 4 Caixas** com **Web Scraping Ético + Hugging Face (`7.026` peças)**, **Fashion-CLIP (`ViT-B/32`)**, **Scorer Neural Siamês treinado no Polyvore Outfits (`72 KB`)**, **Prompt Ensembles + Negative Prompting**, **Máscara de Cor YCbCr sem Fundo/Pele**, **Recorte Arrastável (`streamlit-cropper`)**, **Trava Multi-Peça**, **Busca Foto + Texto** e **Card Visual PNG**.

---

## 🎯 Principais Diferenciais (V3)

- **Acervo Híbrido Unificado (`7.026` peças local | `1.000` peças Cloud `< 1,8 MB`):**
  - **2.026 peças reais** coletadas eticamente de **8 vitrines brasileiras** (Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club e Yuool) com auditoria `robots.txt` e `BeautifulSoup4`;
  - **5.000 peças balanceadas** de `ashraq/fashion-product-images-small` (`superior: 2.340`, `inferior: 1.886`, `calcado: 1.497`, `acessorio: 1.303`).
- **Scorer Neural de Compatibilidade treinado no Polyvore Outfits (`src/compatibility_model.py`):**
  - Rede neural siamesa simétrica treinada nos splits oficiais disjuntos do **Polyvore Outfits** (`xthan/polyvore-dataset`) com *Type-Aware Hard Negatives*, provando empiricamente **`+10,4 p.p.` em ROC-AUC** (`69,0%` vs `58,6%`) e **`+8,3 p.p.` em Fill-in-the-Blank** (`48,7%` vs `40,4%`) sobre a similaridade cosseno do Fashion-CLIP — com apenas **`72,2 KB`** em `float16` e inferência NumPy `< 0,5 ms`.
- **Manequim Visual Estruturado em 4 Caixas com Trava Multi-Peça (`src/app.py`):**
  1. `1. PARTE SUPERIOR` (Topo — largura total)
  2. `2. PARTE INFERIOR` (Meio — largura total)
  3. `3. CALÇADO` (Base esquerda) | `4. ACESSÓRIO` (Base direita)
  - Suporta envio de **1 ou 2 peças próprias**, **recorte arrastável com o mouse** (`streamlit-cropper`) + **Isolar peça (remover fundo)**, **🔒 Travar** qualquer caixa para **re-harmonizar apenas o restante**, troca `Opção 1 / 2 / 3`, busca **Foto + Texto**, explicação **"Por que este look funciona?"** e download de **Card PNG**.
- **Máscara de Cor YCbCr + Prompt Ensembles com Negative Prompting:**
  - Extração de cor dominante removendo fundo de estúdio e pele (`2.114` cores corrigidas nas `7.026` peças);
  - 5 Ocasiões com 4 prompts positivos + 2 prompts negativos cada + zero-shot multi-crop (`Acessório` subiu de `80%` → **`88%`**) + MMR multi-acervo (**`59,3%`** dos looks combinam vitrines BR + acervo HF).

---

## 📊 Resultados do Benchmark Offline V3 (`7.026` peças + Polyvore Outfits)

| Avaliação | Comparação / Protocolo | Resultado V3 |
|---|---|---|
| **Polyvore Pairwise Compatibility** (`7.028` pares teste) | **Scorer Neural V3 (`72 KB`)** vs Cosseno CLIP (`AUC-ROC` / `AP`) | **`69,0%` / `69,3%`** vs `58,6%` / `58,8%` (**`+10,4 p.p.`**) |
| **Polyvore Fill-in-the-Blank** (`1.000` outfits, 4 opções) | **Scorer Neural V3** vs Cosseno CLIP (aleatório `25%`) | **`48,7%`** vs `40,4%` (**`+8,3 p.p.`**) |
| **Retrieval sob Foto de Celular** (`n = 200`, 7k itens) | **Fashion-CLIP** vs Híbrido (YCbCr) vs HSV (`Recall@1`) | **`75,5%`** vs `66,0%` vs `8,5%` (`Cat Prec@5 = 93,2%`) |
| **Zero-Shot Multi-Crop (4×4)** | Acurácia geral / `Superior` / `Acessório` | **`90,5%`** / **`98,0%`** / **`88,0%` (+8 p.p. vs V2)** |
| **Impacto do Recorte Focado (`inferior`)** (`n = 80`) | Acurácia zero-shot: Sem Recorte → Com Recorte | `66,3%` → **`82,5%` (+16,25 p.p.)** |
| **Manequim 4 Caixas V3** (`n = 150` looks, 5 ocasiões) | 4 Caixas / Gênero / Cor / Multi-Acervo BR+HF / Polyvore | **`100%` / `100%` / `93,5%` / `59,3%` (+31 p.p.) / `79,8%`** |

### Evidências Visuais (`reports/figures/`)
- `04_eval_retrieval_hsv_vs_clip.png` — Retrieval 7k + Matriz Zero-Shot Multi-Crop 4×4
- `05_eval_recorte_foto_texto_ocasioes.png` — Recorte Focado, Busca Foto + Texto e 5 Ocasiões V3
- `06_eval_analise_erros_visuais.png` — Acertos (CLIP vs HSV) e Diagnóstico de Erros Top-1
- `07_lookbook_complete_o_look.png` — Cards Oficiais V3 do Manequim em 4 Caixas (PNG)
- `08_eval_polyvore_neural_compatibility.png` — Benchmark Polyvore Outfits (AUC-ROC, AP e FITB)

---

## 🗂️ Estrutura do Repositório

```text
busca-visual-moda-webscraping/
├── src/
│   ├── config.py                # Caminhos portáteis, 4 Caixas, Prompt Ensembles + Negative Prompts
│   ├── color_mask.py            # Máscara de cor sem fundo/pele (YCbCr) + isolamento de peça
│   ├── scrape_catalog.py        # Web scraping ético (robots.txt, rate limit, BeautifulSoup4)
│   ├── expand_catalog.py        # Conector Hugging Face (5.000 peças -> 7.026 unificadas)
│   ├── embeddings.py            # Fashion-CLIP incremental, multi-crop zero-shot, Foto+Texto, Cloud
│   ├── compatibility_model.py   # Scorer Neural Siamês Polyvore Outfits (treino PyTorch + inferência NumPy)
│   ├── recommender.py           # Motor V3 (Polyvore Neural, trava multi-peça, Negative Prompt, MMR)
│   ├── lookbook_card.py         # Recorte de margens, loader resiliente e Card PNG 4 Caixas
│   ├── evaluate.py              # Benchmark offline V3 completo
│   └── app.py                   # App Streamlit V3 (crop arrastável, trava multi-peça, 4 Caixas, PNG)
├── notebooks/
│   ├── 01_eda.ipynb             # EDA do catálogo brasileiro raspado
│   └── 02_model.ipynb           # Avaliação V3 (7.026 peças + Polyvore) e Figuras 04–08
├── data/processed/              # Versionado (1,62 MB < 1,8 MB): moda + cloud + f16 + polyvore_scorer
├── reports/                     # Metadados, métricas JSON (eval + polyvore) e figuras 01–08
├── tests/test_pipeline.py       # Testes automatizados (5/5 PASS)
├── DECISOES.md                  # Decisões técnicas, evidências V3 e Roadmap de Produção
└── RELATORIO_ENTREGA.md         # Relatório final consolidado V3
```

---

## 🚀 Como Executar Localmente

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Rodar o Consultor de Estilo Visual V3 (funciona imediato no pacote Cloud 1k ou local 7k)
streamlit run src/app.py

# (Opcional) Reconstruir catálogo 7k, indexar, treinar Polyvore Scorer e avaliar
python -m src.expand_catalog
python -m src.color_mask
python -m src.embeddings
python -m src.compatibility_model
python -m src.evaluate
pytest -v
```

> **Deploy gratuito (Streamlit Community Cloud / Hugging Face Spaces):** aponte o entrypoint para `src/app.py`. Todos os dados versionados em `data/processed/` somam apenas **`1,62 MB` (< `1,8 MB`)** com boot rápido (< 10s) e 0% de imagens quebradas.
