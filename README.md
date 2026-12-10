# Consultor de Estilo Visual — Busca por Foto e Montagem de Looks

[![CI](https://github.com/tiago-kv/busca-visual-moda-webscraping/actions/workflows/ci.yml/badge.svg)](https://github.com/tiago-kv/busca-visual-moda-webscraping/actions/workflows/ci.yml)
[![Demo no Hugging Face](https://img.shields.io/badge/Demo-Hugging%20Face%20Spaces-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/LossAndFound/visual_style_consultant)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-Fashion--CLIP%20%7C%20FAISS%20%7C%20Streamlit-1d4ed8)

**Teste a aplicação:** https://huggingface.co/spaces/LossAndFound/visual_style_consultant

Você envia a foto de uma peça de roupa e o sistema identifica a categoria, extrai a paleta de cores e monta um look completo em quatro partes (superior, inferior, calçado e acessório) com peças de um catálogo real. Cada parte oferece cinco alternativas diferentes entre si, e qualquer peça pode ser travada enquanto as outras são trocadas.

Por baixo, o projeto combina web scraping de vitrines brasileiras, embeddings do Fashion-CLIP indexados no FAISS e um modelo de compatibilidade treinado no Polyvore Outfits.

![Exemplos de looks montados pelo sistema](reports/figures/07_lookbook_complete_o_look.png)

---

## Como funciona

```mermaid
flowchart LR
    A["Foto enviada<br/>(recorte opcional)"] --> B["Fashion-CLIP<br/>embedding 512-d"]
    A --> C["Paleta de cores<br/>(máscara de pele e fundo)"]
    B --> D["Categoria zero-shot<br/>superior / inferior / calçado / acessório"]
    T["Texto opcional<br/>ex.: 'mais social'"] --> E
    B --> E["Vetor de consulta<br/>imagem + texto"]
    E --> F["FAISS<br/>catálogo de 10.361 peças"]
    F --> G["Ranqueamento<br/>ocasião + compatibilidade Polyvore<br/>+ harmonia de cores + MMR"]
    C --> G
    D --> G
    G --> H["Look em 4 partes<br/>+ explicação + card PNG"]
```

1. **Catálogo.** 5.017 peças coletadas de 18 marcas brasileiras (Hering, Reserva, FARM Rio, Osklen, Aramis, Dudalina, Chilli Beans, entre outras), respeitando `robots.txt`, com *rate limiting* e registro de metadados da coleta. Somam-se 5.344 peças em 900×1200 px do dataset aberto `benitomartin/fashion-product-images-small-900x1200`. Só entram na vitrine fotos com pelo menos 360 px no menor lado e nitidez mínima (variância do Laplaciano).
2. **Embeddings.** `patrickjohncyh/fashion-clip` gera vetores L2-normalizados das imagens, indexados em `IndexFlatIP`. A busca aceita foto e texto juntos: o vetor de consulta é uma média ponderada dos dois embeddings, renormalizada.
3. **Cor.** Antes de extrair a paleta, uma máscara em YCbCr remove pele e fundo de estúdio, para que uma calça preta fotografada em fundo branco não seja classificada como branca.
4. **Compatibilidade.** Um scorer siamês pequeno (72 KB em float16), treinado nos splits oficiais do Polyvore Outfits com negativos difíceis por tipo de peça, estima se duas peças combinam. O ranking final também considera ocasião (prompts zero-shot), harmonia cromática e diversidade (MMR penalizando repetição de subcategoria, cor e marca).

## Resultados

Avaliação offline em `notebooks/02_model.ipynb`, com fotos do catálogo alteradas por recorte, rotação e brilho para simular foto de celular.

| Avaliação | Protocolo | Resultado |
|---|---|---|
| Recuperação da peça (n = 200) | Recall@1: Fashion-CLIP vs híbrido vs histograma HSV | **95,0%** vs 86,0% vs 23,5% |
| Recuperação Top-5 (n = 200) | Fashion-CLIP: Recall@5 / MRR@5 / precisão de categoria | 98,5% / 0,967 / 95,4% |
| Compatibilidade Polyvore (7.028 pares de teste) | ROC-AUC: scorer treinado vs cosseno CLIP | **69,0%** vs 58,6% |
| Fill-in-the-Blank Polyvore (1.000 questões, 4 opções) | Acurácia: scorer treinado vs cosseno CLIP (aleatório = 25%) | **48,7%** vs 40,4% |
| Categoria zero-shot | Acurácia geral / calçado / superior / acessório | 90,5% / 98,0% / 96,0% / 92,0% |
| Recorte em fotos de corpo inteiro (inferior, n = 80) | Acurácia zero-shot sem → com recorte | 65,0% → 87,5% |
| Variedade das 5 opções por parte (n = 150 looks) | Subcategorias / cores / marcas distintas | 4,74 / 4,50 / 3,86 |

O histograma HSV praticamente não funciona quando a foto muda de enquadramento ou iluminação, enquanto o Fashion-CLIP se mantém estável. O ponto mais fraco é a parte inferior em fotos de corpo inteiro: sem recorte, o modelo tende a enxergar a peça de cima. Por isso a interface oferece recorte arrastável.

![Recuperação: HSV vs Fashion-CLIP e matriz zero-shot](reports/figures/04_eval_retrieval_hsv_vs_clip.png)

![Efeito do recorte, busca foto + texto e ocasiões](reports/figures/05_eval_recorte_foto_texto_ocasioes.png)

![Compatibilidade no Polyvore Outfits](reports/figures/08_eval_polyvore_neural_compatibility.png)

<details>
<summary>Análise exploratória do catálogo</summary>

![Mosaico do catálogo coletado](reports/figures/03_eda_mosaico_catalogo_real.png)

![Distribuição por loja e categoria](reports/figures/01_eda_distribuicao_lojas_categorias.png)

![Análise de erros visuais](reports/figures/06_eval_analise_erros_visuais.png)

</details>

---

## Estrutura do repositório

```text
busca-visual-moda-webscraping/
├── .github/workflows/ci.yml      # pytest em Python 3.11 a cada push/PR
├── data/
│   ├── raw/                      # miniaturas e downloads (fora do Git)
│   └── processed/                # pacote leve versionado (~1,6 MB) para a demo
├── notebooks/
│   ├── 01_eda.ipynb              # análise exploratória do catálogo
│   └── 02_model.ipynb            # benchmark de recuperação, zero-shot e looks
├── reports/figures/              # gráficos usados neste README
├── src/
│   ├── scrape_catalog.py         # coleta das vitrines (robots.txt, retry, rate limit)
│   ├── expand_catalog.py         # incorporação do dataset aberto em alta resolução
│   ├── image_quality.py          # filtro de resolução/nitidez e corte de bordas
│   ├── color_mask.py             # máscara de pele e fundo para a paleta
│   ├── embeddings.py             # Fashion-CLIP, FAISS e busca foto + texto
│   ├── compatibility_model.py    # scorer siamês treinado no Polyvore
│   ├── recommender.py            # montagem do look e diversidade (MMR)
│   ├── lookbook_card.py          # exportação do card PNG
│   ├── evaluate.py               # métricas offline
│   └── app.py                    # interface Streamlit
├── tests/test_pipeline.py        # testes com imagens e catálogo sintéticos
├── DECISOES.md                   # decisões técnicas e próximos passos
├── LICENSE
├── pytest.ini
└── requirements.txt
```

O índice FAISS completo, as miniaturas e os catálogos intermediários ficam fora do Git. A versão publicada usa um subconjunto balanceado de 1.000 peças com embeddings em float16; rodando localmente com o catálogo reconstruído, o app usa as 10.361 peças.

## Executar localmente

```powershell
git clone https://github.com/tiago-kv/busca-visual-moda-webscraping.git
cd busca-visual-moda-webscraping
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

streamlit run src/app.py      # sobe com o pacote leve de data/processed/
python -m pytest -v
```

Para reconstruir o catálogo completo, os índices e as métricas:

```powershell
python -m src.scrape_catalog --expand-hd --force
python -m src.expand_catalog --force
python -m src.embeddings
python -m src.evaluate
```

## Fontes de dados

- Vitrines públicas de 18 marcas brasileiras de moda, coletadas com User-Agent identificado e respeitando `robots.txt`. As imagens não são redistribuídas; o app as carrega pelas URLs originais.
- [`benitomartin/fashion-product-images-small-900x1200`](https://huggingface.co/datasets/benitomartin/fashion-product-images-small-900x1200) (Hugging Face).
- [Polyvore Outfits](https://github.com/xthan/polyvore-dataset), usado apenas para treinar e avaliar o modelo de compatibilidade.
- Modelo [`patrickjohncyh/fashion-clip`](https://huggingface.co/patrickjohncyh/fashion-clip).
