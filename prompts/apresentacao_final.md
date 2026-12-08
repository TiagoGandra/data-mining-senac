# Prompt · Apresentação final do projeto Voz do Cliente

> **Como usar.** Cole este arquivo inteiro numa conversa com um assistente de IA que gere slides, ou use-o como roteiro para montar os slides à mão. Todos os números vêm do notebook [`notebooks/entrega_final_data_mining.ipynb`](../notebooks/entrega_final_data_mining.ipynb), na seção indicada em cada linha. Se o notebook for executado de novo e algum número mudar, atualize a seção 3 antes de gerar os slides.

---

## Papel e tarefa

Você é especialista em comunicar resultados de ciência de dados. Monte a apresentação final de um projeto de mineração de textos em português: o mapa de slides, o conteúdo de cada slide, as notas do apresentador com a fala e o tempo, o roteiro da demonstração ao vivo e as respostas para as perguntas prováveis. Use só os números da seção 3. Não invente dados, não arredonde para mais e não prometa o que o modelo não entrega.

## 1. Briefing

- **O trabalho:** um pipeline que lê avaliações de clientes de e-commerce e responde a duas perguntas: **quem não recomendaria o produto** (classificação) e **do que reclamam os insatisfeitos** (agrupamento).
- **Enquadramento:** somos o time de dados de um grande e-commerce e apresentamos à diretoria. Todo mês chegam dezenas de milhares de avaliações, e ninguém lê todas.
- **Quem assiste e avalia:** o Prof. Rogério Lopes e a turma da pós-graduação em Data Science e IA (Faculdade Senac DF).
- **Autores:** Gabrielle Santana, Jhonatan, Marcos e Tiago. Qualquer um pode ser chamado a explicar qualquer decisão.
- **Duração:** 12 minutos de apresentação, mais 3 de perguntas. **A demonstração ao vivo vale mais que os slides** (enunciado). Reserve cerca de 3 minutos para ela.
- **Critérios de avaliação:** correção técnica (30%), justificativa das escolhas (20%), análise de erro e leitura crítica dos resultados (20%), organização do repositório (15%), comunicação e demonstração ao vivo (15%).
- **O pedido final à diretoria:** três ações, cada uma apoiada num resultado: (1) usar o classificador com limiar 0,40 para mandar ao atendimento quem provavelmente não recomenda; (2) encaminhar cada reclamação pelo tema (loja ou produto); (3) antes de tudo, revisar a definição do rótulo e filtrar o que não é avaliação, porque o ruído do rótulo é hoje o limite da medida.

## 2. Itens obrigatórios do roteiro (todos precisam aparecer)

**Classificação**
- [ ] O classificador rodado na amostra do grupo, com a semente do grupo (**50**).
- [ ] O pré-processamento explicado: limpezas, stopwords e técnicas.
- [ ] Os 20 erros de cada tipo (40 no total): o modelo disse "recomenda" e o cliente não recomendou, e o contrário.
- [ ] Para cada erro, o que corrigir: trocar o rótulo, reescrever a frase ou outro ajuste, de forma descritiva.
- [ ] As correções aplicadas e o CSV novo salvo (`amostra_corrigida.csv`).
- [ ] O modelo refeito do zero com a base corrigida.
- [ ] A 1ª e a 2ª matriz de confusão comparadas, olhando a matriz inteira. Piorar é um resultado aceitável, desde que explicado.

**Agrupamento**
- [ ] O K ideal do K-Means justificado, sem depender de um cotovelo (que não existe).
- [ ] As palavras principais e o nome de cada grupo.
- [ ] O LDA com o mesmo K, os círculos do pyLDAvis estudados e os tópicos nomeados.
- [ ] A tabela cruzada K-Means × LDA explicada pelas duas hipóteses: os mesmos assuntos distribuídos de outro jeito, ou assuntos diferentes, que um método achou e o outro não. Os métodos são independentes.

## 3. Números (cada um com a seção do notebook)

### Dados e amostra
| Número | O que significa | Seção | Cuidado |
|---|---|---|---|
| 132.373 | avaliações no B2W-Reviews01 (Americanas, jan. a mai. de 2018) | 0.2 | cerca de 26 mil por mês |
| 126.724 | avaliações depois de tirar 3.275 nulas e 2.374 repetidas | 0.2 | |
| 25.000 | amostra: 5 mil por nota, semente 50 | 1.1 | estratificada, não é a proporção real |
| 37,2% × 26% | "não recomenda" na amostra × na base | 2.1 e 2.2 | a estratificação dobra as notas 1 e 2 |
| 17 palavras | mediana do comprimento | 1.2 | negativas são mais longas (25 na nota 1, 13 na nota 5) |
| 25% e 11% | notas 2 que recomendam; notas 3 que não recomendam | 1.2 | nota e recomendação não são a mesma coisa |

### Pré-processamento (pipeline v2)
| Número | O que significa | Seção | Cuidado |
|---|---|---|---|
| 244 | stopwords: 207 do NLTK − 4 negações + 41 termos na forma do lema | 1.8.5 | "não", "nem", "sem" e "mas" ficam no texto |
| 57 | trocas de abreviação e acento ("vc" → "você", "nao" → "não") | 1.8.5 | |
| 0 | avaliações com algum dígito depois da limpeza | 1.8.1 | garante que telefone e CPF em formato livre saem (LGPD) |
| 9.429 → 8.271 | colunas do TF-IDF, v1 → v2 (−12%), com o mesmo F1 | 1.8.3 | a limpeza não muda a métrica; deixa o modelo mais limpo |
| 469 → 399 | alarmes falsos entre clientes que recomendam e escrevem "não", ao tirar o "não" isolado depois dos bigramas | 1.8.3 | "não recomendo" continua como bigrama |

### Classificação (rodada 1)
| Número | O que significa | Seção | Cuidado |
|---|---|---|---|
| 0,809 | F1 da classe "não recomenda", TF-IDF v2 + Regressão Logística balanceada | 2.2 | métrica principal |
| 0,846 | acurácia no teste (6.250 avaliações) | 2.2 | o baseline já tem 0,628 |
| 0 | F1 do baseline "sempre recomenda" | 2.2 | acurácia engana |
| 0,795 | F1 com embeddings | 2.2 | TF-IDF vence por 1,4 ponto |
| 2.042 · 285 · 677 · 3.246 | matriz de confusão da rodada 1 (linhas: real não rec., real rec.; colunas: previsto não rec., previsto rec.) | 2.2 | |
| [LIMIAR] | limiar 0,40: insatisfeitos perdidos e alarmes falsos | 2.2 | preencher com a tabela de limiares |

### Os 40 erros
| Número | O que significa | Seção | Cuidado |
|---|---|---|---|
| 2.752 | erros fora da dobra no treino (786 tipo A, 1.966 tipo B) | 2.3 | validação cruzada de 5 dobras: o teste fica intocado |
| 74% | dos erros estão nas notas 2 e 3 | 2.3 | zona cinzenta: opinião mista, rótulo ambíguo |
| 29 de 40 | rótulos trocados (16 do tipo A, 13 do tipo B) | 2.3 | o modelo acertou, o rótulo errou |
| 4 | textos que não são avaliação (status de entrega, pergunta): excluídos | 2.3 | |
| 1 | texto reescrito: "produto.nao recomendo" perde o "não" no pipeline | 2.3 | defeito de pontuação colada |
| 6 | rótulos defensáveis, mantidos: 3 contrastes ("bom, porém...") e 3 clientes que separam loja e produto | 2.3 | ação no modelo e no processo, não no dado |
| 85,7% e 89,6% | do treino marca "não recomenda" quando escreve "não recebi" ou pede reembolso | 2.3 | a convenção da própria base justifica a troca |

### Rodada 2
| Número | O que significa | Seção | Cuidado |
|---|---|---|---|
| 18.750 → 18.746 | avaliações no treino (4 excluídas); teste igual | 2.4 | as matrizes são comparáveis célula a célula |
| 2.040 · 287 · 674 · 3.249 | matriz de confusão da rodada 2 | 2.4 | diferença: −2, +2, −3, +3 |
| 0,8094 → 0,8094 | F1 "não recomenda" (acurácia 0,8461 → 0,8462) | 2.4 | nada muda |
| 35 (18 × 17), p = 1,0 | previsões que mudaram (melhoraram × pioraram) e teste de McNemar | 2.4 | diferença dentro do acaso |
| 274 de 962 | erros do teste com nota e rótulo em contradição (28,5%) | 2.4 | o teste também tem ruído |
| 0,856 | F1 do mesmo modelo no teste sem as contradições | 2.4 | o ruído limita a medida, não o aprendizado |
| 0,808 e 0,804 | F1 com a regra em escala (108 trocas) e com o treino sem as 1.147 contradições | 2.4 | corrigir mais também não melhora |

### Agrupamento (10 mil negativas, notas 1 e 2)
| Número | O que significa | Seção | Cuidado |
|---|---|---|---|
| 332 de 395 | textos em caixa alta que caíam num grupo só com embeddings do texto original | 2.5.1 | com o texto normalizado, ficam entre 2% e 6% de cada grupo |
| 0,05 a 0,12 | silhouette de K = 2 a 12 | 2.5.1 | baixa em todo K: as reclamações se sobrepõem |
| 1% a 3% | queda da inércia a cada K a mais | 2.5.1 | sem cotovelo |
| ≥ 0,95 → 0,62 | estabilidade entre sementes (ARI): até K = 7 → em K = 8 | 2.5.1 | |
| K = 6 | estável, menor grupo com 10%, e o último K em que o grupo novo é um problema novo com dono próprio | 2.5.1 | K = 7 só divide eletrônicos em TV e celular |
| 6 temas K-Means | não entregue 19,6% (loja) · atendimento da loja e do parceiro 10,3% (loja) · diferente do esperado 20,1% · defeito em eletrônicos 15,8% · material frágil 20,1% · curtas e variadas 14,2% | 2.5.1 | |
| 6 tópicos LDA | anúncio e originalidade 12,1% · material frágil 17,9% · desempenho de eletrônicos 11,4% · defeito e assistência 14,0% · entrega e contato com a loja 33,1% · abaixo do prometido 11,5% | 2.5.2 | |
| 30% × 33% | reclamações da loja: K-Means × LDA | 2.5.3 | o resto é do produto (K-Means tem 14% de grupo misto) |
| 87% e 74% | dos grupos "não entregue" e "atendimento" do K-Means caem no tópico de entrega do LDA | 2.5.3 | H1: o LDA junta a operação num tópico só |
| 0,23 / 0,26 / 43% | ARI, NMI e avaliações na diagonal do pareamento ótimo | 2.5.3 | concordância parcial, esperada para métodos independentes |

## 4. Arco narrativo

Use **contexto → tensão → resolução**, com fechamento em ciclo: o último slide volta à cena do primeiro, com outro desfecho.

- **Gancho (Sistema 1):** um número que o público sente. Exemplo: "Todo mês, cerca de 26 mil clientes avaliam o que compraram na Americanas. Um em cada quatro não recomendaria. Quem lê essas avaliações?"
- **O trabalho aparece no primeiro minuto,** numa frase: "Construímos um pipeline que lê essas avaliações e responde quem não recomenda e do que reclama."
- **A tensão cresce até um pico:** o modelo acerta 85%, mas os erros de maior confiança revelam que **o rótulo erra mais do que o modelo**, e corrigir 40 rótulos não muda nada. Esse é o momento mais forte da apresentação: um resultado "negativo" que ensina algo.
- **A resolução tem três partes:** o que os dados mostram (rótulo ruidoso, 6 temas, 30% da loja), como usar (limiar, roteamento por tema) e o pedido (as três ações do briefing).
- **Frase final curta, que retoma o gancho.** Exemplo: "As 26 mil avaliações continuam chegando. Agora alguém lê." Não explique a frase depois de dizê-la.

**Sanduíche Sistema 1 / Sistema 2:** abertura e fechamento com números grandes e frases curtas; as matrizes, a tabela de K e a tabela cruzada ficam no meio, quando o público já está envolvido. Use Sistema 2 só onde o público precisa comparar.

## 5. Mapa de slides sugerido (cerca de 9 minutos de slides + 3 de demonstração)

| Nº | Título (é a conclusão) | Visual | Arco | Tempo |
|---|---|---|---|---|
| 1 | "Um em cada quatro clientes não recomendaria o que comprou" | número grande | gancho | 0:00–0:30 |
| 2 | "Duas perguntas: quem não recomenda e do que reclama" | as duas perguntas e a resposta curta de cada uma | apresentação | 0:30–1:00 |
| 3 | "25 mil avaliações, 5 mil de cada nota" | barras da base × amostra | contexto | 1:00–1:30 |
| 4 | "A limpeza preserva o que decide: a negação" | uma avaliação real atravessando o pipeline (1.8.5) | contexto | 1:30–2:15 |
| 5 | "O modelo encontra 88% dos insatisfeitos; o baseline, nenhum" | matriz da rodada 1 com o recall em destaque | tensão | 2:15–2:50 |
| 6 | "Limiar 0,40: menos insatisfeitos perdidos, mais alarmes" | curva de limiar com 0,40 marcado | tensão | 2:50–3:20 |
| 7 | "Os erros mais confiantes do modelo são, na maioria, rótulos errados" | waffle de 40: 29 / 4 / 1 / 6 | pico | 3:20–4:05 |
| 8 | Dois exemplos lado a lado | um tipo A e um tipo B, com a ação | pico | 4:05–4:35 |
| 9 | "Corrigir os 40 não muda o teste" | matriz 1 × matriz 2 × diferença | pico | 4:35–5:15 |
| 10 | "O ruído do rótulo limita a medida, não o modelo" | F1 0,809 × 0,856 sem contradições | ponte | 5:15–5:50 |
| 11 | "Sem cotovelo: K = 6 pela estabilidade e pelo uso" | 3 mini-gráficos (silhouette, inércia, ARI) | resolução | 5:50–6:30 |
| 12 | "Seis temas; 30% das reclamações são da loja" | barras horizontais dos 6 grupos, loja em destaque | resolução | 6:30–7:10 |
| 13 | "No LDA, a entrega fica isolada e os problemas de produto se sobrepõem" | mapa dos círculos (versão estática de 2.5.2) | resolução | 7:10–7:50 |
| 14 | "Os métodos concordam nos grandes temas e divergem nos detalhes" | tabela cruzada com H1 e H2 anotadas | resolução | 7:50–8:40 |
| 15 | Demonstração ao vivo | (ver seção 6) | — | 8:40–11:20 |
| 16 | "Três ações para a operação" | três cards: limiar, roteamento, rótulo e filtro | pedido | 11:20–11:45 |
| 17 | Frase final em ciclo | fundo escuro, uma frase | fechamento | 11:45–12:00 |
| 18 | Repositório e fontes | link, dataset, citação | perguntas | — |

**Divisão da fala:** quatro blocos de cerca de 3 minutos: (A) slides 1 a 4; (B) slides 5 a 10; (C) slides 11 a 14; (D) demonstração e slides 16 e 17. Cada autor fica com um bloco; todos preparam as perguntas de todos os blocos.

## 6. Demonstração ao vivo (cerca de 3 minutos)

Abra o notebook **já executado** no Colab ou no Jupyter. Não execute do zero ao vivo: a execução completa leva vários minutos.

1. **Uma previsão explicada (2.2):** rode `explicar(j)` com uma avaliação do teste e mostre a conta z = b + Σ w·x batendo com o `predict_proba`. Mensagem: "o modelo é auditável; dá para mostrar por que cada cliente foi marcado".
2. **Os 40 casos (2.3):** role a lista e leia em voz alta um tipo A ("Super recomendo", nota 5, rótulo "não recomenda") e um tipo B (produto não entregue marcado "recomenda").
3. **O CSV e a rodada 2 (2.4):** mostre `amostra_corrigida.csv` (colunas `particao` e `revisao`) e as duas matrizes lado a lado.
4. **O mapa do pyLDAvis (2.5.2):** clique no círculo T4 (entrega e contato com a loja), isolado; depois em T1 e T5, sobrepostos; mexa no λ para mostrar os termos exclusivos.
5. **A tabela cruzada (2.5.3):** aponte o grupo "não entregue" caindo 87% no tópico de entrega (H1) e o grupo "diferente do esperado" espalhado por cinco tópicos (H2).

**Plano B:** se a internet ou o Colab falhar, use o notebook com as saídas salvas (abre offline no Jupyter ou no VS Code) e capturas de tela de cada passo no fim dos slides.

## 7. Design

- **Paleta com papéis fixos:** azul `#257de0` para o modelo e o que ele acerta; laranja `#f47230` para atenção (erros, rótulos trocados, reclamações da loja); cinza `#666666` para o contexto; fundo branco ou creme nos slides de dados e azul-marinho no gancho e no fechamento. Azul × laranja é seguro para daltônicos; nunca vermelho × verde.
- **Um ponto focal por slide de dados:** um único elemento colorido, o resto em cinza. O título diz o que o destaque significa.
- **O título é a conclusão,** não a descrição: "Corrigir os 40 não muda o teste", não "Matrizes de confusão".
- **Rótulo colado no dado,** sem legenda separada quando o rótulo direto resolve. Sem grade.
- **Não repita a mesma informação de duas formas** (por exemplo, "29 de 40" e "72,5%" no mesmo slide).
- **Tamanhos mínimos para 1920 × 1080:** título 64 px; número de destaque 160 px ou mais; texto 40 px; rótulos de gráfico 32 px; fonte no rodapé 22 a 24 px.
- **Pouco texto:** um título e no máximo uma frase de apoio. O resto vai para a fala.
- **Rodapé em todo slide de dados:** "Fonte: B2W-Reviews01 (Real, Oshiro e Mafra, 2019); análise própria, notebook, seção X".
- Refaça os gráficos do notebook para o slide com um único destaque. Exemplo: no mapa de tópicos, só o T4 (loja) em laranja e os tópicos de produto em cinza.

## 8. Perguntas prováveis (respostas curtas para as notas do apresentador)

- **Por que os 40 erros vêm do treino e não do teste?** Para corrigir sem tocar no teste. Com previsões fora da dobra (validação cruzada de 5 dobras), cada avaliação do treino é prevista por um modelo que não a viu; o teste fica igual nas duas rodadas, e as matrizes são comparáveis.
- **Se 29 rótulos estavam errados, por que corrigir não melhorou?** São 40 linhas em 18.750 (0,2%). O treino tem 1.147 contradições entre nota e rótulo, e o teste tem 383: o teto da medida é o ruído do rótulo. Mesmo corrigindo em escala (108 trocas por regra, ou tirando as 1.147 contradições), o F1 fica entre 0,804 e 0,809.
- **Piorar ou empatar é um problema?** Não. O teste de McNemar dá p = 1,0: as 35 mudanças são acaso. O achado é que o gargalo está no rótulo, não no modelo.
- **Por que TF-IDF ganha dos embeddings?** A recomendação está em palavras explícitas ("recomendo", "não recomendo", "péssimo"), e o TF-IDF com bigramas pega esses sinais; o embedding resume a frase em 384 números e dilui a negação.
- **Por que K = 6 se a silhouette é maior em K = 3?** A silhouette é baixa em todos os K (0,05 a 0,12), então não decide sozinha. K = 6 é estável entre sementes (ARI ≥ 0,95), tem o menor grupo com 10% e é o último K em que o grupo novo é um problema novo com dono próprio (o atendimento da loja se separa da entrega). Em K = 7 só se divide eletrônicos em TV e celular.
- **Por que o LDA com o mesmo K?** Para comparar como os dois métodos repartem as mesmas avaliações. Com K diferentes, a tabela cruzada misturaria a diferença de método com a diferença de granularidade.
- **ARI de 0,23 é ruim?** Não para métodos independentes: um agrupa sentido (embeddings), o outro conta palavras com mistura de tópicos (27,5% das avaliações têm dois tópicos fortes). A concordância está nos grandes temas, que é o que a operação usa.
- **Por que embeddings do texto normalizado no K-Means?** Com o texto original, 332 dos 395 textos em caixa alta caíam num grupo só, formado pelo estilo e não pelo assunto.
- **E a LGPD?** Nomes, e-mails, telefones e CPF são removidos antes das minúsculas, e nenhum dígito sobra no texto limpo. A amostra tinha só 4 "nomes", 2 deles falsos positivos.
- **Limitações?** Rótulo ruidoso no treino e no teste; amostra estratificada (testada também com a proporção real); a leitura dos 40 casos foi feita uma vez, sem segundo avaliador; o LDA é sensível a textos repetidos e a lixo; silhouette baixa, porque os temas se sobrepõem.

## 9. Formato da resposta

1. Primeiro, o **mapa de slides** em tabela (número, título, visual, momento do arco, tempo), para aprovação.
2. Depois, **cada slide** com: título; o que aparece na tela (texto curto, gráfico e dados do gráfico); notas do apresentador com o tempo (por exemplo, [2:15–2:50]), a fala entre aspas, as respostas para perguntas sobre aquele slide e uma linha "Para você" com o conceito aplicado (ponto focal, sanduíche Sistema 1/2, ancoragem, fechamento em ciclo).
3. Por fim, a **soma das falas** (cerca de 150 palavras por minuto) e, se passar de 12 minutos, o que cortar primeiro: os slides que só reforçam outro.
