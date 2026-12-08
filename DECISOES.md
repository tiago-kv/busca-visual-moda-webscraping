# Registro de Decisões Técnicas — Consultor de Estilo Visual & Vitrine 100% HD (V4)

Este documento registra as decisões de curadoria fotográfica HD, engenharia de dados, visão computacional multimodal, compatibilidade neural supervisionada, governança de deploy e o **Roadmap de Evolução Futura** do projeto `busca-visual-moda-webscraping`.

---

## 1. Separação Treino vs Vitrine 100% HD (`display_eligible = True`) & Impacto *Data-Centric AI* (V4)
- **Problema diagnosticado na V3:** o dataset aberto `ashraq/fashion-product-images-small` possui resolução nativa de apenas `60×80 px`, causando recomendações borradas/pequenas na tela do usuário, além de o app priorizar thumbs `224×224` mesmo quando a peça brasileira tinha foto editorial `1000×1500 px`.
- **Decisão (Opção A — Vitrine 100% HD):**
  1. **Visual Quality Gate + Auto-Trim Editorial (`src/image_quality.py`):** bloqueia qualquer foto com `min(w, h) < 360 px` ou baixa nitidez (variância do Laplaciano), recorta excesso de bordas brancas mortas (`auto_trim_editorial`) e salva miniaturas locais nítidas em `384×384 px` (`quality=88`).
  2. **Expansão ética para 18 vitrines brasileiras HD (`src/scrape_catalog.py --expand-hd`):** além das 8 lojas iniciais (**Hering, Reserva, FARM Rio, Olympikus, Insider, Zerezes, Minimal Club, Yuool**), auditamos via `robots.txt` e incorporamos **10 novas marcas brasileiras editoriais HD** (**Osklen, Aramis, Dudalina, Le Lis, John John, Track&Field, Democrata, Santa Lolla, Constance e Chilli Beans**), totalizando **`5.017` peças reais HD** com URLs HTTPS diretas.
  3. **Substituição do HF `60×80` pelo Dataset Aberto HD `900×1200 px` (`src/expand_catalog.py`):** incorporamos `1.332` peças HD do 1º shard de `benitomartin/fashion-product-images-small-900x1200` (aprovadas no Quality Gate), totalizando **`6.349` peças 100% HD** (`superior: 2.143`, `calcado: 1.597`, `inferior: 1.543`, `acessorio: 1.066`).
  4. **Renderização HD-First (`src/lookbook_card.py` + `src/app.py`):** o Streamlit e o Card PNG priorizam a URL HD original (`1000×1500 px`) ou a miniatura `384×384` auto-trimada, enquanto `only_display_eligible=True` garante no motor que nenhuma imagem de baixa resolução apareça na vitrine.
- **Evidência empírica de *Data-Centric AI* (mesmo modelo Fashion-CLIP, apenas trocando fotos `60×80` por fotos HD):**
  - **`Recall@1` Fashion-CLIP sob foto de celular (`n = 200`):** saltou de **`75,5%` → `94,0%` (+18,5 p.p.)**;
  - **`Recall@5`:** **`89,5%` → `98,0%`** (`MRR@5 = 0,956`, `NDCG@5 = 0,962`, `Cat Prec@5 = 93,8%`);
  - **Híbrido (CLIP + Máscara YCbCr):** `Recall@1` saltou de **`66,0%` → `85,0%` (+19,0 p.p.)**;
  - **Zero-Shot `Acessório`:** saltou para **`92,0%`** (`Superior = 96%`, `Calçado = 94%`), e o **recorte focado em `inferior`** gerou **`+22,5 p.p.`** (`65,0% → 87,5%`);
  - **Manequim 4 Caixas HD (`n = 150` looks):** **`99,3%`** de diversidade multi-marca (`149/150` looks), **`78,0%`** mesclando marcas BR + HF `900×1200`, **`94,0%`** de harmonia cromática e **`82,9%`** em *Trabalho / Esporte Fino*.

## 2. Scorer Neural Siamês de Compatibilidade treinado no Polyvore Outfits (V3)
- **Decisão (`src/compatibility_model.py`):** treinado em PyTorch nos splits oficiais disjuntos do **Polyvore Outfits** (`xthan/polyvore-dataset`) com *Type-Aware Hard Negatives* no espaço Fashion-CLIP 512-d e exportado em `float16` (`72,2 KB`, inferência pura em NumPy `< 0,5 ms`).
- **Resultados no split oficial de teste disjunto (`7.028` pares + `1.000` questões FITB):**
  - **Pairwise ROC-AUC:** **`69,0%`** vs `58,6%` do cosseno CLIP (**`+10,4 p.p.`**); **AP:** **`69,3%`** vs `58,8%` (**`+10,5 p.p.`**);
  - **Fill-in-the-Blank (4 opções da mesma categoria):** **`48,7%`** vs `40,4%` (**`+8,3 p.p.`**; aleatório = `25,0%`).

## 3. Máscara de Cor YCbCr, Prompt Ensembles + Negative Prompting & Trava Multi-Peça
- **Máscara de Cor (`src/color_mask.py`):** remove fundo de estúdio e tom de pele no espaço YCbCr antes de quantizar a paleta, evitando que fundos claros ou pele distorçam a harmonia cromática.
- **5 Ocasiões + Busca Foto + Texto (`src/embeddings.py`):** Prompt Ensembles (4 positivos + 2 negativos por ocasião), tradução PT→EN e fusão vetorial $\vec{v} = \text{norm}(\alpha \vec{v}_{\text{img}} + (1-\alpha)\vec{v}_{\text{txt}})$ (`+5,3%` de ganho médio de alinhamento à ocasião-alvo).
- **UX Interativa (`src/app.py`):** Manequim em 4 Caixas com **recorte arrastável (`streamlit-cropper`)**, toggle *Isolar peça*, upload de 1 ou 2 peças próprias, trava **🔒** + botão **Re-harmonizar**, troca `Opção 1/2/3`, explicação *"Por que este look funciona?"* e download de **Card PNG HD**.

## 4. Governança Git & Cloud 100% HD (`< 1,8 MB` sem base64 borrado)
- `data/raw/` (miniaturas `384×384`, shard HF `900×1200` e Polyvore tar.gz), `catalogo_br_hd.parquet`, `catalogo_completo.parquet` e `data/processed/index/` permanecem fora do Git.
- **Pacote Cloud 100% HD (`catalogo_cloud.parquet`):** `1.000` peças balanceadas nas **18 marcas brasileiras HD** com URL pública HTTPS direta — **zero base64 `96×96` borrado**!
- **Total versionado em `data/processed/`:** `catalogo_moda.parquet` (`392 KB`) + `catalogo_cloud.parquet` (`252 KB`) + `demo_embeddings_f16.npz` (`920 KB`) + `polyvore_compat_scorer.npz` (`72 KB`) = **`1.636 KB` (`1,60 MB`) < `1,8 MB`**.

---

## 5. Roadmap de Evolução Futura (Fora do Escopo Atual)
1. **Monitor Histórico de Catálogo & Tendências (Batch):** snapshots semanais de disponibilidade e paletas por estação.
2. **API REST Desacoplada (`FastAPI`) + Banco Vetorial (`Qdrant`/`pgvector`) + Docker:** serving dedicado com cache Redis e telemetria P95.
3. **Loop de Feedback Persistente (SQLite/Bandits):** aprender preferências individuais a partir das trocas `Opção 1/2/3` e downloads PNG.
4. **Segmentação Automática de Corpo Inteiro & *Virtual Try-On*:** detecção automática de cada peça sem recorte manual e síntese de look vestido em GPU.
