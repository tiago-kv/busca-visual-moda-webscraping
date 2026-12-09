---
title: Consultor de Estilo Visual
emoji: 🧥
colorFrom: slate
colorTo: green
sdk: streamlit
python_version: "3.11"
app_file: src/app.py
pinned: false
---

# 🧥 Consultor de Estilo Visual — Vitrine 100% HD & Personal Stylist Multimodal (V4)

Motor multimodal de **Consultoria de Estilo & Montagem de Looks em 4 Caixas** com **Vitrine 100% HD (`10.361` peças = 18 marcas brasileiras editoriais + 4 shards Hugging Face `900×1200 px`, 90 subcategorias)**, **5 opções diversas por caixa (MMR multi-atributo) + paginação "Ver outras opções"**, **Visual Quality Gate + Auto-Trim Editorial**, **Fashion-CLIP (`ViT-B/32`)**, **Scorer Neural Siamês Polyvore (`72 KB`)**, **Máscara de Cor YCbCr**, **Recorte Arrastável**, **Trava Multi-Peça** e **Card Visual PNG HD**.

---

## 🎯 Principais Diferenciais (V4)

- **Vitrine 100% HD (`display_eligible = True` — zero fotos `60×80` borradas na tela):**
  - **5.017 peças reais HD** coletadas eticamente (com auditoria `robots.txt`) em **18 marcas brasileiras editoriais**: *Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club, Yuool, Osklen, Aramis, Dudalina, Le Lis, John John, Track&Field, Democrata, Santa Lolla, Constance e Chilli Beans*;
  - **5.344 peças HD (`900×1200 px`)** dos shards `0..3` de `benitomartin/fashion-product-images-small-900x1200` (reforçando *Acessório*, *Calçado* e *Inferior* → **`10.361` peças 100% HD** em **90 subcategorias distintas**);
  - **Visual Quality Gate + Auto-Trim Editorial (`src/image_quality.py`):** valida resolução nativa `≥ 360 px` e nitidez (Laplaciano) e remove bordas brancas excessivas para cada peça preencher o Manequim com padrão de revista editorial;
  - **Cloud 100% HD (`1,60 MB` no Git):** `1.000` peças balanceadas nas **18 marcas brasileiras** carregadas em HD direto de CDNs HTTPS (zero base64 borrado `96×96`).
- **Scorer Neural Siamês treinado no Polyvore Outfits (`src/compatibility_model.py`):**
  - Treinado nos splits oficiais disjuntos do **Polyvore Outfits** (`xthan/polyvore-dataset`) com *Type-Aware Hard Negatives*: **`+10,4 p.p.` em ROC-AUC** (`69,0%` vs `58,6%`) e **`+8,3 p.p.` em Fill-in-the-Blank** (`48,7%` vs `40,4%`) sobre o cosseno Fashion-CLIP — apenas **`72,2 KB`** em `float16` (NumPy `< 0,5 ms`).
- **Manequim Visual Estruturado em 4 Caixas (`src/app.py`):**
  1. `1. PARTE SUPERIOR` (Topo — largura total)
  2. `2. PARTE INFERIOR` (Meio — largura total)
  3. `3. CALÇADO` (Base esquerda) | `4. ACESSÓRIO` (Base direita)
  - Envio de **1 ou 2 peças próprias**, **recorte arrastável (`streamlit-cropper`)** + **Isolar peça**, **🔒 Travar** qualquer caixa para **Re-harmonizar**, **5 opções diversas (`Op. 1`–`Op. 5`)** com seletor de variedade + botão **"🔄 Ver outras opções"**, busca **Foto + Texto**, explicação **"Por que este look funciona?"** e download do **Card PNG HD**.

---

## 📊 Resultados do Benchmark Offline V4.1 (`10.361` peças 100% HD + Polyvore)

| Avaliação | Comparação / Protocolo | Resultado V4.1 HD |
|---|---|---|
| **Retrieval sob Foto de Celular** (`n = 200`, `10.361` HD) | **Fashion-CLIP** vs Híbrido (YCbCr) vs HSV (`Recall@1`) | **`95,0%`** vs `86,0%` vs `23,5%` |
| **Retrieval Top-5 & Precisão** (`n = 200`) | **Fashion-CLIP** (`Recall@5` / `MRR@5` / `Cat Prec@5`) | **`98,5%` / `0,967` / `95,4%`** |
| **Polyvore Pairwise Compatibility** (`7.028` pares teste) | **Scorer Neural (`72 KB`)** vs Cosseno CLIP (`AUC-ROC` / `AP`) | **`69,0%` / `69,3%`** vs `58,6%` / `58,8%` (**`+10,4 p.p.`**) |
| **Polyvore Fill-in-the-Blank** (`1.000` outfits, 4 opções) | **Scorer Neural** vs Cosseno CLIP (aleatório `25%`) | **`48,7%`** vs `40,4%` (**`+8,3 p.p.`**) |
| **Zero-Shot Multi-Crop (4×4)** | Acurácia geral / `Calçado` / `Superior` / `Acessório` | **`90,5%`** / **`98,0%`** / **`96,0%`** / **`92,0%`** |
| **Impacto do Recorte Focado (`inferior`)** (`n = 80`) | Acurácia zero-shot: Sem Recorte → Com Recorte | `65,0%` → **`87,5%` (+22,5 p.p.)** |
| **Variedade nas 5 Opções por Caixa** (`n = 150` looks) | Subcategorias / Cores / Marcas distintas (de 5) | **`4,74` / `4,50` / `3,86`** (`97,3%` multi-marca; `93,3%` BR+HF) |

### Evidências Visuais (`reports/figures/`)
- `04_eval_retrieval_hsv_vs_clip.png` — Retrieval HD (`94,0%` Recall@1) + Matriz Zero-Shot 4×4
- `05_eval_recorte_foto_texto_ocasioes.png` — Recorte Focado (`+22,5 p.p.`), Foto+Texto e 5 Ocasiões HD
- `06_eval_analise_erros_visuais.png` — Acertos HD (CLIP vs HSV) e Diagnóstico de Erros Top-1
- `07_lookbook_complete_o_look.png` — **Cards Oficiais 100% HD do Manequim em 4 Caixas (PNG)**
- `08_eval_polyvore_neural_compatibility.png` — Benchmark Polyvore Outfits (AUC-ROC, AP e FITB)

---

## 🚀 Como Executar Localmente

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Rodar o Consultor de Estilo Visual V4 HD (funciona imediato no Cloud 1k HD ou local 6.3k HD)
streamlit run src/app.py

# (Opcional) Reconstruir catálogo HD completo (18 marcas BR + HF 900x1200), indexar e avaliar
python -m src.scrape_catalog --expand-hd --force
python -m src.expand_catalog --force
python -m src.embeddings
python -m src.evaluate
pytest -v
```

> **Deploy gratuito (Streamlit Community Cloud / Hugging Face Spaces):** aponte o entrypoint para `src/app.py`. Todos os arquivos versionados em `data/processed/` somam apenas **`1,60 MB` (`1.636 KB`) < `1,8 MB`** com **fotos 100% HD** nas 18 marcas brasileiras.
