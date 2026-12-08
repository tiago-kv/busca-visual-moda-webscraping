# Registro de Decisões Técnicas — Busca Visual de Moda, Preço Justo e "Complete o Look"

Este documento registra as decisões de web scraping ético, visão computacional multimodal, recomendação complementar e governança de deploy para defesa em entrevistas.

---

## 1. Web Scraping Ético Multi-Estilo e Respeito Real ao `robots.txt`
- **Decisão:** Auditar `robots.txt` de cada vitrine com `urllib.robotparser.RobotFileParser` antes de qualquer requisição, aplicando *rate limiting*, *retry/backoff*, `User-Agent` identificado e limpeza HTML com `BeautifulSoup4` (`lxml`).
- **Evidência real da coleta:** Das 9 vitrines inicialmente avaliadas, 8 permitiram coleta pública de catálogo (**Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club e Yuool**), totalizando **2.026 peças reais** (`superior: 840`, `inferior: 636`, `acessorio: 303`, `calcado: 247`) cobrindo os 6 estilos de moda e faixas de preço de **R\$ 135 (mediana Hering)** a **R\$ 795 (mediana Zerezes)**. A 9ª loja (Animale) restringiu o caminho no `robots.txt` e foi respeitosamente ignorada automaticamente pelo pipeline.

## 2. Escolha do Fashion-CLIP (`ViT-B/32`) e Benchmark sob Foto de Celular (Pergunta 1)
- **Decisão:** Utilizar `patrickjohncyh/fashion-clip` (512-d, L2-normalizado, FAISS `IndexFlatIP`, auto-detecção CUDA/CPU com fallback `openai/clip-vit-base-patch32`) em vez de descritores clássicos de cor/textura.
- **Achado empírico (`n = 160` fotos reais sob crop/rotação/brilho/contraste/desfoque):**
  - **Baseline HSV (96-d):** `Recall@1 = 30,0%`, `Recall@5 = 46,9%`, `MRR@5 = 0,367`, `Cat Prec@5 = 46,0%`.
  - **Fashion-CLIP Visual:** **`Recall@1 = 88,1%` (+58,1 p.p.)**, **`Recall@5 = 100,0%` (+53,1 p.p.)**, **`MRR@5 = 0,932`**, **`NDCG@5 = 0,949`** e `Cat Prec@5 = 92,0%`.
  - **Híbrido (`CLIP + HSV + Cor/Categoria`):** atingiu a maior **`Category Precision@5` (`92,6%`)** em substitutos, enquanto o CLIP puro venceu em re-identificação exata sob iluminação alterada (porque o histograma HSV sofre com variações de brilho/contraste da foto de celular).

## 3. Resolução de *Cold Start* e Motor Complementar "Complete o Look" (Pergunta 2)
- **Decisão:** Combinar classificação **zero-shot Fashion-CLIP** (categoria + estilo) com coerência de gênero (`masculino`/`feminino`/`unissex`), matriz de afinidade de estilo, teoria de **harmonia cromática** (neutros, análogas, contrastes suaves), **diversidade MMR** (penalizando repetição de loja/peça nas 3 alternativas por slot) e teto opcional de orçamento (R\$).
- **Achados empíricos (`160` fotos zero-shot + `120` looks reais):**
  - **Zero-Shot Categoria:** **`90,0%` de acurácia** sem nenhum rótulo treinado (`97,5%` em *Parte Superior* e *Calçados*, `90,0%` em *Acessórios* e `75,0%` em *Parte Inferior* — onde a análise de erros mostrou que fotos de corpo inteiro com modelo usando camisa + calça confundem o zero-shot, apontando segmentação de vestuário como evolução V2).
  - **Qualidade dos Looks:** **`100%` de preenchimento dos 3 slots complementares**, **`100%` de coerência de gênero**, **`93,4%` de harmonia cromática**, **`97,2%` de coerência de estilo** e **`62,5%` de looks multi-loja** (combinando ≥ 2 marcas reais no mesmo conjunto).

## 4. Inteligência de Preço Visual — Vizinhança CLIP vs Mediana Global (Pergunta 3)
- **Decisão:** Estimar a faixa de preço justa via **Mediana e IQR (Q1–Q3)** dos Top-10 vizinhos visualmente mais próximos da mesma categoria no espaço Fashion-CLIP.
- **Achado empírico (`n = 300` *leave-one-out*):** O **MdAPE** caiu de **`56,7%`** (baseline mediana global da categoria) para **`21,8%`** (**−61,6% de redução de erro**; destaque de **`12,5%` em Calçados** e **`18,2%` em Acessórios**), com **correlação de Spearman `r = 0,858`** (vs `0,197` do baseline) e **cobertura do IQR = `53,7%`** (alinhada à calibração teórica de 50%).

## 5. Governança Git e Boot < 10s no Streamlit Cloud (< 1,5 MB no Git)
- **Decisão:** Manter `data/raw/thumbs/` (2.027 JPEGs) e `data/processed/index/` (`*.faiss` / `*.npy`) fora do Git; versionar apenas `data/processed/catalogo_moda.parquet` (**394,8 KB**) e `data/processed/demo_embeddings_f16.npz` (**840,0 KB**, 800 peças balanceadas nas 8 lojas em `float16`).
- **Por quê:** Total de apenas **1,20 MB** no Git, garantindo boot instantâneo no tier gratuito do **Streamlit Community Cloud / Hugging Face Spaces** exibindo as fotos reais direto das URLs das lojas, enquanto localmente o app carrega automaticamente o índice completo das **2.026 peças**.
