# Plano de Execução — Busca Visual de Moda, Preço Justo e "Complete o Look"

## 1. Problema de Negócio e Escopo
- **Área:** Varejo & E-commerce de Moda — Visão Computacional Multimodal e Sistemas de Recomendação.
- **Problema:** Consumidores frequentemente veem uma peça de roupa/calçado em foto (redes sociais, rua, vitrine) e querem: (1) encontrar peças visualmente parecidas em lojas reais, (2) saber se o preço cobrado é justo frente ao mercado visualmente equivalente, e (3) descobrir **peças complementares que combinem** (montando um look completo) — tudo isso mesmo para **peças novas sem histórico de cliques (*cold start*)**.
- **Solução:** Motor híbrido multimodal com:
  1. **Web Scraping Ético Multi-Estilo (`src/scrape_catalog.py`):** coleta ~2.200 a 2.500 peças reais em **9 vitrines brasileiras** cobrindo estilos distintos (Hering, Reserva, Insider, Minimal Club, Olympikus, Yuool, FARM Rio, Animale/Le Lis e Zerezes), verificando `robots.txt` (`RobotFileParser`), aplicando *rate limiting* e extraindo paleta cromática real dos pixels centrais;
  2. **Embeddings Multimodais (`src/embeddings.py`):** `patrickjohncyh/fashion-clip` (`ViT-B/32`, 512-d, fallback `openai/clip-vit-base-patch32`) + índice **FAISS (`IndexFlatIP`)**;
  3. **Motor 1 — Similaridade Visual + Diagnóstico de Preço:** Top-K substitutos visuais + mediana/IQR de preço (*Abaixo da média* / *Preço justo* / *Acima da média*);
  4. **Motor 2 — "Complete o Look" Inteligente:** classificação *zero-shot* CLIP (categoria + estilo) + coerência de gênero (`masculino`/`feminino`/`unissex`) + harmonia cromática + diversidade MMR + teto opcional de orçamento (R\$) + até 3 alternativas clicáveis por categoria complementar;
  5. **App Interativo com Upload de Foto (`src/app.py`):** Streamlit pronto para **Streamlit Community Cloud / Hugging Face Spaces** com boot < 10s usando amostra balanceada `float16` (< 1,5 MB no Git) e fotos reais das lojas.

---

## 2. As 3 Perguntas de Negócio / Produto
1. **Pergunta 1 (Recuperação Visual sob Foto de Celular):** Quanto os embeddings multimodais **Fashion-CLIP** (e a combinação **Híbrida CLIP + Cor/Categoria**) superam um baseline clássico de **Histograma HSV** em **Recall@1, Recall@5, MRR@5 e NDCG@5** sob *augmentations* realistas de foto de celular (crop, rotação, variação de brilho/contraste)?
2. **Pergunta 2 (Cold Start & "Complete o Look"):** Como resolver *cold start* (zero histórico de cliques) combinando classificação **zero-shot Fashion-CLIP**, **afinidade multimodal de estilo**, **coerência de gênero** e **harmonia cromática** para recomendar peças complementares — e não apenas idênticas?
3. **Pergunta 3 (Inteligência de Preço Visual):** Qual a precisão (**MdAPE** e cobertura do **IQR**) da estimativa da faixa de preço justa a partir dos vizinhos visuais mais próximos no espaço Fashion-CLIP entre 9 lojas de faixas de preço distintas?

---

## 3. Governança de Dados e Estratégia Cloud (< 1,5 MB no Git)
- **Fora do Git (`.gitignore`):** `.venv/`, `.env`, `data/raw/*` (`thumbs/` 224×224), `data/processed/index/*` (`*.faiss`).
- **Versionados no Git (< 1,5 MB somados):** `data/processed/catalogo_moda.parquet` (~0,4 MB com URLs oficiais das imagens) + `data/processed/demo_embeddings_f16.npz` (~800 peças balanceadas nas 9 lojas em `float16` ≈ 0,8 MB) para boot rápido no Streamlit Cloud. Localmente o app utiliza automaticamente o índice completo das ~2.400 peças.

---

## 4. Etapas e Critérios de Aceite
- **Etapa 1 (Papel 1):** Estrutura padrão, `.gitignore`, `PLANO_EXECUCAO.md`, `DECISOES.md`, `requirements.txt`, `README.md` e commit inicial limpo na `main`.
- **Etapa 2 (Papel 2a):** `.venv` Python 3.11 + kernel `visual-fashion-venv`, scraping ético das 9 lojas (~2.200–2.500 peças), paleta cromática real, `notebooks/01_eda.ipynb` e figuras `01`–`03` em `reports/figures/`.
- **Etapa 3 (Papel 2b):** `src/embeddings.py`, `src/recommender.py`, `src/evaluate.py`, execução de `notebooks/02_model.ipynb` com benchmark `HSV` vs `Fashion-CLIP` vs `Híbrido`, avaliação de preço, análise de erros visuais, Lookbooks reais (`04`–`07`) e atualização de `DECISOES.md`.
- **Etapa 4 (Papel 3):** `src/app.py` (Streamlit com upload de foto, preço justo e Complete o Look interativo), `tests/test_pipeline.py` (100% PASS sem rede), `.github/workflows/ci.yml` em Python 3.11, `README.md` executivo final, `RELATORIO_ENTREGA.md` e auditoria Git limpa.
