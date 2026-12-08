# Relatório de Entrega — Projeto 6 (`busca-visual-moda-webscraping`)

**Repositório:** `busca-visual-moda-webscraping` (branch `main`, ambiente Python `3.11.8` isolado)  
**Tema:** Varejo & E-commerce de Moda — Busca Visual por Foto ("Google Lens de Nicho"), Inteligência de Preço Justo e Recomendação Complementar ("Complete o Look")  
**Fonte Real:** Web Scraping Ético em **8 vitrines brasileiras reais** (`Hering`, `Reserva`, `FARM Rio`, `Olympikus`, `Insider`, `Zerezes`, `Minimal Club`, `Yuool`) com verificação automática de `robots.txt`

---

## 1. Balanço das Etapas Concluídas (Papéis 1, 2 e 3)

1. **Papel 1 — Arquiteto de Visão Computacional e Recomendação:**
   - Criada estrutura modular padrão, `.gitignore` rigoroso (bloqueando `.venv/`, `.env`, `data/raw/*`, `data/raw/thumbs/`, `data/processed/index/*` e `*.faiss`), `PLANO_EXECUCAO.md` e `DECISOES.md`, com commit inicial limpo na `main`.
2. **Papel 2 — Engenheiro de Scraping, Multimodal ML e Avaliação:**
   - Ambiente `.venv` (Python `3.11.8`) + kernel `visual-fashion-venv` (`--sys-prefix`), com 19 dependências fixadas em `requirements.txt` (`transformers==5.27.0`, `torch==2.15.0`, `faiss-cpu==1.16.1`, `beautifulsoup4==4.15.0`, `streamlit==1.68.0`, `pytest==9.2.0`, etc.).
   - Coletadas **2.026 peças reais** em 8 lojas (`superior: 840`, `inferior: 636`, `acessorio: 303`, `calcado: 247`; 6 estilos; `robots.txt` respeitado automaticamente na 9ª loja), com extração de paleta cromática real e persistência leve em `data/processed/catalogo_moda.parquet` (**394,8 KB**).
   - Extraídos embeddings multimodais com **`patrickjohncyh/fashion-clip`** (`ViT-B/32`, 512-d) + descritor clássico **HSV (96-d)** + índice **FAISS** local + pacote leve balanceado **`data/processed/demo_embeddings_f16.npz`** (**840,0 KB**, 800 peças nas 8 lojas — somando **1,20 MB < 1,5 MB no Git** para boot rápido no cloud).
   - Executados de ponta a ponta `notebooks/01_eda.ipynb` e `notebooks/02_model.ipynb` no kernel `visual-fashion-venv`, gerando e inspecionando visualmente **7 figuras executivas** (`01` a `07`, incluindo mosaico real do catálogo e 3 Lookbooks completos).
3. **Papel 3 — App Interativo (Upload de Foto), QA e Revisor de Portfólio:**
   - Implementado `src/app.py` (Streamlit com upload `jpg/png/webp`, 6 demos clicáveis, zero-shot Fashion-CLIP, diagnóstico de preço IQR, Top-K similares e Complete o Look com filtro de gênero, teto de orçamento R\$ e 3 alternativas clicáveis por categoria).
   - Criada suíte `tests/test_pipeline.py` (**5 passed em 7,24s**, sem rede, incluindo importação headless do `src/app.py`), CI em `.github/workflows/ci.yml` e `README.md` executivo.

---

## 2. Respostas Quantificadas às 3 Perguntas de Produto / Engenharia

| Pergunta | Resultado Validado (`reports/visual_eval_metrics.json`) |
| :--- | :--- |
| **Q1 — Recuperação Visual sob Foto de Celular (`n = 160`)** | **Fashion-CLIP** atinge **`Recall@1 = 88,1%`**, **`Recall@5 = 100,0%`**, **`MRR@5 = 0,9317`** e **`NDCG@5 = 0,9490`**, contra **`30,0%` Recall@1 / `46,9%` Recall@5** do **Baseline HSV** (**+58,1 p.p.** de ganho em Recall@1!). O modo **Híbrido** atinge a maior `Category Precision@5` (**`92,6%`** vs `46,0%` HSV). |
| **Q2 — Cold Start & Complete o Look (`n = 120`)** | Classificação **zero-shot Fashion-CLIP** atinge **`90,0%`** de acurácia (`97,5%` em Parte Superior e Calçados). Nos 120 looks gerados: **`100%` dos 3 slots preenchidos**, **`100%` de coerência de gênero**, **`93,4%` de harmonia cromática**, **`97,2%` de coerência de estilo** e **`62,5%` de diversidade multi-loja**. |
| **Q3 — Inteligência de Preço Visual (`n = 300` LOO)** | A mediana dos Top-10 vizinhos visuais CLIP reduz o **MdAPE** de **`56,7%`** (mediana global da categoria) para **`21,8%`** (**−61,6% de erro**, chegando a **`12,5%` em Calçados** e **`18,2%` em Acessórios**), com **Spearman `r = 0,858`** e **cobertura do IQR = `53,7%`**. |

---

## 3. Auditoria de Qualidade e Governança

- **Portabilidade:** 0 ocorrências de `C:\Users` ou segredos em `src/` (validado via `pytest`).
- **Peso no Git:** apenas **1,20 MB** em `data/processed/` (`catalogo_moda.parquet` 394,8 KB + `demo_embeddings_f16.npz` 840,0 KB); `data/raw/thumbs/`, `data/processed/index/*` (`*.faiss`) e `.venv/` 100% ignorados no `.gitignore`.
- **Isolamento:** Projetos 1, 2, 3, 4 e 5 permaneceram totalmente intocados.

---

## 4. Comandos Manuais para Publicar no GitHub e Subir o App

> Nenhum `git push` ou deploy externo foi executado automaticamente.

### Passo 1 — Publicar no GitHub (`tiago-kv`)
Crie o repositório vazio `busca-visual-moda-webscraping` em `https://github.com/new` e execute:
```powershell
cd C:\Users\conta\Downloads\Estudos\busca-visual-moda-webscraping
git remote add origin https://github.com/tiago-kv/busca-visual-moda-webscraping.git
git branch -M main
git push -u origin main
```

### Passo 2 — Testar Localmente e Fazer Deploy no Streamlit Community Cloud
```powershell
cd C:\Users\conta\Downloads\Estudos\busca-visual-moda-webscraping
.\.venv\Scripts\streamlit.exe run src/app.py
```
No **[share.streamlit.io](https://share.streamlit.io)**, aponte para `tiago-kv/busca-visual-moda-webscraping` → branch `main` → `src/app.py`.
