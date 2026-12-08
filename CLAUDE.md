# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## O que é este repositório

Fork do material da disciplina **Mineração de Textos** (Senac DF, Prof. Rogério Lopes; `upstream` = `rglopesdf/mineracao-textos-2026`, `origin` = repositório do grupo). O projeto **Voz do Cliente** analisa as avaliações do B2W-Reviews01 (132 mil, em português). Enunciado, itens de cada etapa e pesos: `projeto/enunciado.md`. Não há código fora dos notebooks: sem build, sem lint, sem testes. Todo o texto (markdown, comentários, respostas) é escrito em português.

## Rodar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
python -m spacy download pt_core_news_sm
jupyter lab
# execução sem interface (o kernel roda dentro de notebooks/, onde ficam embeddings.npy e amostra_corrigida.csv):
jupyter nbconvert --to notebook --execute --inplace notebooks/entrega_final_data_mining.ipynb
```

- O CSV (~50 MB) é lido do GitHub da Americanas a cada execução. Para usar uma cópia local: `B2W_CSV=/caminho/B2W-Reviews01.csv` (só no `entrega_final`). CSV, `.npy`, `.pkl` e `dados/` ficam fora do git.
- O alvo é o Colab com GPU T4; os embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) e a lematização de 25 mil textos com spaCy demoram minutos na CPU. Numa máquina com 8 GB de RAM, feche o navegador antes da execução completa: ela já foi interrompida por falta de memória.

## Notebooks e quem é dono de quê

| Arquivo | Dono | Observação |
|---|---|---|
| `01_do_texto_ao_vetor.ipynb`, `02_classificar_e_agrupar.ipynb` | professor | Cópia intacta do upstream. Não editar. |
| `GRUPO_DO_MARCOS_01_*.ipynb`, `GRUPO_DO_MARCOS_02_*.ipynb` | professor + grupo | Tudo **acima** de `# Etapa 1 do projeto` (01) / `# Etapa 2 do projeto` (02) é aula do professor e não se mexe. Só as seções de Etapa são do grupo. |
| `entrega_final_data_mining.ipynb` | grupo | Notebook consolidado da entrega (Etapas 1 e 2 em um só fluxo). É o principal. |

**Regra de sincronização:** toda mudança no `entrega_final` é replicada no trecho equivalente das seções de Etapa dos dois `GRUPO_DO_MARCOS_*`. Se o grupo precisar de uma biblioteca que o professor não instala, a instalação e o import vão logo depois do título da Etapa, nunca no código do professor. **Exceção:** a revisão para a apresentação final (branch `feat/revisao-apresentacao`) reestruturou o `entrega_final` e não foi replicada; os `GRUPO_*` ficam como registro das entregas das Etapas 1 e 2.

**Instalação:** `!pip install -q ...` e `!python -m spacy download ...` direto, seguidos dos imports normais. Nada de `find_spec`, `subprocess` ou try/except para "instalar só o que falta".

**Tom:** o notebook é escrito como relatório de pesquisa: objetivo, sem "o professor pediu", "o grupo deve" ou referências ao enunciado.

## Arquitetura do `entrega_final`

Uma sequência linear em que cada parte depende de variáveis globais das anteriores (a ordem das células importa):

1. **0.1 Ambiente:** pip install e depois todos os imports, as cores fixas (`AZUL`, `LARANJA`, `CINZA`) e o `nlp` do spaCy (sem parser e NER).
2. **0.2 Dados:** `df_full` (original, usado na exploração) e `df` (sem vazios e sem textos duplicados).
3. **0.3 Ferramentas de apoio:** `stop_nltk`, `modelo` (SentenceTransformer) e `buscar()`. `buscar()` depende de `tfidf`, `X`, `E` e `preprocessar`, que só passam a existir em 1.4 e 1.5.
4. **1. Do texto ao vetor (1.1 a 1.8):** `SEMENTE = 50`; `amostra` = 5 mil por nota (25 mil, estratificada), com `id_original` = linha da avaliação no CSV. 1.4 define o pipeline v1 (`normalizar`, `STOP`, `preprocessar`), usado só em 1.4 a 1.7 (as contas à mão da 1.7 foram feitas sobre ele). 1.5 gera `X` (TF-IDF) e `E` (embeddings do texto original) e salva `embeddings.npy`. 1.7 é individual: uma subseção por integrante. 1.8 define o pipeline v2 (`anonimizar`, `normalizar_v2`, `preprocessar_v2`, `analisador_v2`, `STOP_V2`), cria a coluna `texto_limpo_v2` e testa treino × teste e as sementes 1, 3 e 50.
5. **2. Classificar e agrupar:** tudo sobre o pipeline v2.
   - **2.1:** filtra `recommend_to_a_friend ∈ {Yes, No}` (`mask_valido` também corta `E`, para manter o alinhamento) e cria `recomenda`. A variável `amostra` é sobrescrita aqui. `neg` = índices das notas 1 e 2.
   - **2.2:** `novo_classificador()` (TF-IDF v2 + Regressão Logística balanceada) é a fábrica usada em 2.2, 2.3 e 2.4. Divisão única `idx_tr`/`idx_te` (75/25). Rodada 1, limiar 0,40 e o teste com 5 mil avaliações na proporção real.
   - **2.3:** previsões fora da dobra (5 dobras) só no treino; os 20 erros de maior confiança de cada tipo. `CORRECOES` guarda a leitura de cada um (categoria e ação).
   - **2.4:** aplica as ações, grava `amostra_corrigida.csv`, relê o arquivo e refaz o modelo do zero (rodada 2), no mesmo teste. Compara as matrizes, faz o McNemar e testes complementares.
   - **2.5:** K-Means sobre embeddings do texto normalizado das negativas (`En`), com `K_KM = 6`. LDA com o mesmo K, pyLDAvis e a tabela cruzada K-Means × LDA.
   - **2.6:** casos mal agrupados (`CASOS_AGRUPAMENTO`). **2.7:** análises individuais de erro.
6. **3. Conclusões e limitações.**

## Ao editar

- Os notebooks são JSON com as saídas salvas (o `entrega_final` tem ~5 MB). Use NotebookEdit ou um script que carregue e salve o JSON, e localize as células pelo título markdown, não pelo índice: os índices mudam entre o `entrega_final` e os `GRUPO_*`.
- As leituras manuais ficam presas ao `id_original`: `CORRECOES` (2.3), as âncoras `TEMAS_KM` e `TEMAS_LDA` (2.5) e `CASOS_AGRUPAMENTO` (2.6). Se a amostra, a divisão, o pipeline v2 ou o modelo mudarem, as conferências imprimem `False` ou os `assert` das âncoras falham, e essas leituras precisam ser refeitas. Os textos de leitura citam números das saídas: confira-os depois de executar.
- O README tem uma seção "Grupo e declaração de uso de IA" que o enunciado exige. Quando a IA fizer um trabalho novo e relevante no projeto, isso precisa constar lá.
- LGPD: nomes, telefones e e-mails dos textos são removidos antes de qualquer envio a uma API externa. A chave do Gemini (Etapa 3) fica em `.env` ou nos Secrets do Colab, nunca no repositório.
