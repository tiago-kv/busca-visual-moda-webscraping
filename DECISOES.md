# Registro de Decisões Técnicas — Consultor de Estilo Visual & Motor Multimodal (V2)

Este documento registra as decisões de engenharia de dados, visão computacional multimodal, UX de recomendação em 4 caixas, governança de deploy e o **Roadmap de Evolução Futura** do projeto `busca-visual-moda-webscraping`.

---

## 1. Acervo Híbrido: Web Scraping Ético Brasileiro + Expansão Aberta Hugging Face (`7.026` peças)
- **Decisão:** Preservar integralmente as **2.026 peças reais** coletadas pelo web scraper ético (`src/scrape_catalog.py`, respeitando `robots.txt`, *rate limiting* e parsing com `BeautifulSoup4` em 8 vitrines brasileiras: **Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club e Yuool**; Animale respeitada e ignorada via `robots.txt`) e expandi-las via conector portátil (`src/expand_catalog.py`) com **5.000 peças balanceadas** do dataset aberto `ashraq/fashion-product-images-small` (via Parquet público do Hugging Face, sem necessidade de API key).
- **Por quê:** Amplia em **3,5×** a cobertura visual nas 4 caixas do manequim (**`2.340` Parte Superior, `1.886` Parte Inferior, `1.497` Calçados, `1.303` Acessórios**) e nos 3 perfis (**`3.182` Masculino, `2.750` Feminino, `1.094` Unissex**), mantendo 100% de rastreabilidade entre acervo nacional raspado e acervo editorial aberto.

## 2. Reposicionamento de Produto para Personal Stylist Visual (Manequim em 4 Caixas)
- **Decisão:** Retirar preços e links comerciais do protagonismo da interface e centrar a experiência no **Manequim Visual Estruturado em 4 Caixas** (`1. Parte Superior` no topo, `2. Parte Inferior` no meio, `3. Calçado` e `4. Acessório` lado a lado na base), com:
  - A foto enviada pelo usuário fixada com selo **`★ Sua Peça`** na caixa detectada (ou escolhida manualmente);
  - Troca individual (`Opção 1` / `Opção 2` / `Opção 3`) em cada uma das outras 3 caixas mantendo o resto do look fixo;
  - Filtro de **5 Ocasiões Zero-Shot** (*Casual / Dia a Dia*, *Trabalho / Esporte Fino*, *Esportivo / Academia*, *Noite / Urbano*, *Verão / Resort*);
  - Higiene semântica na caixa `Acessório` para impedir que peças de vestuário com títulos ambíguos (ex.: *"Blusa Lenço"*) contaminem a recomendação de acessórios;
  - Explicação clara **"Por que este look funciona?"** e botão **"Baixar Card do Look (PNG)"** gerado localmente via `Pillow` (`src/lookbook_card.py`).

## 3. Fashion-CLIP (`ViT-B/32`), Indexação Incremental e Impacto do Recorte Focado
- **Decisão:** Utilizar `patrickjohncyh/fashion-clip` (512-d, L2-normalizado, FAISS `IndexFlatIP`, auto-detecção CUDA/CPU com fallback para `openai/clip-vit-base-patch32`), com **indexação incremental** por `item_id` (reaproveitando os 2.026 embeddings da V1 e codificando apenas as 5.000 novas imagens em ~8,8 min de CPU).
- **Achados empíricos no catálogo expandido de `7.026` peças (`n = 200` fotos sob augmentations de celular):**
  - **Baseline HSV (96-d):** colapsou em escala 7k (`Recall@1 = 8,5%`, `Recall@5 = 15,5%`, `MRR@5 = 0,1087`, `Cat Prec@5 = 42,8%`).
  - **Fashion-CLIP Visual (512-d):** **`Recall@1 = 75,5%` (+67,0 p.p. — 8,9× superior ao HSV)**, **`Recall@5 = 89,5%` (+74,0 p.p.)**, **`MRR@5 = 0,8113`**, **`NDCG@5 = 0,8324`** e **`Cat Prec@5 = 93,2%`**.
  - **Híbrido (`CLIP + HSV + Meta`):** `Recall@1 = 57,5%`, `Recall@5 = 76,0%`, `Cat Prec@5 = 92,8%` — comprovando que o ruído de iluminação no histograma HSV penaliza a re-identificação em escala 7k e justificando o uso do Fashion-CLIP puro como encoder principal.
- **Resolução empírica do erro V1 em `inferior` via Recorte Interativo (`n = 80` fotos reais de corpo inteiro):**
  - Na V1, fotos de corpo inteiro confundiam o zero-shot de `inferior` (`75,0%` vs `97,5%` em `superior`/`calcado`).
  - Na V2, adicionamos controles de recorte de margens (`crop_image_margins`). Avaliando `80` fotos de corpo inteiro da categoria `inferior`, a acurácia zero-shot saltou de **`68,8%` (sem recorte) para `85,0%` (com recorte focado)** — um ganho direto de **`+16,25 p.p.`**.

## 4. Busca Multimodal Composta (*Composed Image Retrieval* — Foto + Texto em Português)
- **Decisão:** Combinar o vetor visual da foto $\vec{v}_{\text{img}}$ com um direcionamento textual opcional em português traduzido via glossário de moda PT→EN (`translate_pt_fashion_query`), formando $\vec{v} = \text{normalize}(\alpha \vec{v}_{\text{img}} + (1 - \alpha)\vec{v}_{\text{txt}})$ (`α = 0,68` por padrão).
- **Achado empírico (`n = 60` queries × 4 diretivas em português, `α = 0,65`):**
  - **`+6,64%`** de ganho médio relativo de alinhamento cosseno à ocasião-alvo frente à busca só por foto, com destaque de **`+10,88%`** para *"tons escuros e neutros"* (`Noite / Urbano`), **`+6,85%`** para *"leve para verão praia"* (`Verão / Resort`), **`+4,83%`** para *"versão mais social"* (`Trabalho / Esporte Fino`) e **`+4,01%`** para *"pegada esportiva academia"* (`Esportivo / Academia`).

## 5. Qualidade do Manequim em 4 Caixas e Governança Cloud `< 1,8 MB` no Git
- **Avaliação do Manequim (`n = 150` looks distribuídos nas 5 ocasiões):**
  - **`100,0%`** de preenchimento completo das 4 caixas;
  - **`100,0%`** de coerência de gênero;
  - **`93,4%`** de harmonia cromática média (`Neutra Versátil`, `Monocromática`, `Análoga`, `Complementar`);
  - **`95,8%`** de coerência de estilo e **`75,6%`** de coerência de ocasião zero-shot (chegando a `80,0%` em *Verão / Resort*).
- **Orçamento estrito de Cloud & Git (`< 1,8 MB` e zero imagens quebradas):**
  - `data/raw/` (`7.027` JPEGs + Parquet bruto HF), `data/processed/catalogo_completo.parquet` e `data/processed/index/` (`*.faiss`/`*.npy`) ficam fora do Git;
  - Versionamos apenas `catalogo_moda.parquet` (**`394,8 KB`**), `catalogo_cloud.parquet` (**`276,6 KB`**, com `800` peças BR com URL HTTPS + `200` peças HF balanceadas nos 4 slots com miniaturas JPEG `96×96` embutidas em base64 para garantir **0% de caixas quebradas** no Streamlit Cloud) e `demo_embeddings_f16.npz` (**`911,6 KB`**, `float16` das `1.000` peças).
  - **Total versionado em `data/processed/`:** **`1.583 KB` (`1,55 MB`) < `1,8 MB`**, com boot rápido (< 10s) no tier gratuito do Streamlit Community Cloud / Hugging Face Spaces e detecção automática da base completa de **7.026 peças** em execução local.

---

## 6. Roadmap de Evolução Futura (Arquitetura de Produção)

Funcionalidades estratégicas deliberadamente mapeadas para ciclos futuros (fora do escopo síncrono do app V2 para preservar leveza, foco em estilo e deploy 100% gratuito):

1. **Monitor Histórico de Catálogo & Tendências (Agendado / Batch):**
   - Pipeline semanal (Airflow / GitHub Actions) para versionar snapshots de catálogo, acompanhar disponibilidade e sazonalidade de paletas de cores por estação (sem onerar a inferência em tempo real).
2. **API REST Desacoplada em FastAPI + Serving Vetorial:**
   - Separar o motor de inferência Fashion-CLIP + FAISS (ou Qdrant/pgvector) em um microserviço `FastAPI` (`/v1/encode`, `/v1/mannequin`, `/v1/compose`) com fila assíncrona, cache Redis por hash de imagem e observabilidade de latência P95.
3. **Loop de Feedback Persistente & Personalização (Bandits / Reranker):**
   - Registrar de forma anônima quais `Opção 1 / 2 / 3` o usuário escolhe em cada caixa do manequim e quais cards PNG baixa, alimentando um reranker leve (*Learning-to-Rank* / *Contextual Bandits*) para calibrar os pesos entre afinidade CLIP, ocasião e harmonia cromática.
4. **Segmentação Automática de Vestuário & Provador Virtual (*Virtual Try-On*):**
   - Integrar segmentação semântica leve (ex.: SegFormer/SAM para moda) para automatizar o recorte em fotos de corpo inteiro e evoluir o Manequim em 4 Caixas para geração de composição em corpo (*Virtual Try-On* baseado em difusão controlada em GPU dedicada).
