# Registro de Decisões Técnicas — Busca Visual de Moda, Preço Justo e "Complete o Look"

Este documento registra as decisões de engenharia de web scraping ético, visão computacional multimodal, recomendação complementar e governança de deploy para defesa em entrevistas.

---

## 1. Web Scraping Ético Multi-Estilo (9 Lojas Brasileiras Reais Sem CAPTCHA)
- **Decisão:** Coletar ~2.200 a 2.500 peças reais em **9 vitrines brasileiras** de estilos e faixas de preço complementares (**Hering, Reserva, Insider, Minimal Club, Olympikus, Yuool, FARM Rio, Animale/Le Lis e Zerezes**), validando `robots.txt` via `urllib.robotparser.RobotFileParser`, utilizando `User-Agent` identificado, *rate limiting*, *retry/backoff* e `BeautifulSoup4` (`lxml`) para parsing textual.
- **Por quê:** Diversidade real de estilos (básico, smart casual, minimalista/techwear, esportivo, estampado/resort, alfaiataria, calçados e acessórios) e múltiplas faixas de preço em R\$ são essenciais para que tanto o **Diagnóstico de Preço** quanto o **"Complete o Look"** gerem recomendações genuinamente úteis.

## 2. Escolha do Modelo Multimodal (`patrickjohncyh/fashion-clip`) + FAISS
- **Decisão:** Utilizar **Fashion-CLIP (`ViT-B/32`, 512 dimensões)** com fallback automático para `openai/clip-vit-base-patch32`, auto-detecção `cuda`/`cpu` e índice vetorial **FAISS `IndexFlatIP`** sobre embeddings L2-normalizados (= similaridade de cosseno).
- **Por quê:** O Fashion-CLIP foi especializado em +800 mil peças de moda, superando CLIP genérico em modelagens, texturas e classificação *zero-shot* de categoria/estilo com o mesmo custo computacional em CPU.

## 3. Governança Enxuta no Git e Boot Rápido no Cloud (< 1,5 MB)
- **Decisão:** Manter `data/raw/thumbs/` e `data/processed/index/*.faiss` fora do Git, versionando apenas o catálogo tabular leve (`catalogo_moda.parquet`, ~0,4 MB com URLs oficiais das fotos) e uma amostra balanceada pré-indexada de ~800 peças em `float16` (`demo_embeddings_f16.npz`, ~0,8 MB).
- **Por quê:** Garante boot em < 10 segundos no tier gratuito do Streamlit Community Cloud / Hugging Face Spaces sem precisar baixar e processar milhares de imagens no startup da nuvem, mantendo o repositório leve (< 1,5 MB de dados).
