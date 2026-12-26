# Modelos e parâmetros

Cada tabela diz o que o parâmetro faz e o que acontece se você aumentar ou diminuir. Vale como ponto de partida: o efeito real depende dos seus dados. Teste com a **Busca de parâmetros**.

## Como escolher o modelo

| Modelo | Use quando | Cuidado |
|---|---|---|
| **Random Forest** | Quer um bom resultado sem ajustar muito. Lida bem com colunas de tipos misturados. | Fica lento com muitas árvores. Não extrapola (não prevê além do que viu). |
| **XGBoost** | Quer a melhor nota possível e aceita ajustar. | Tem mais parâmetros e decora fácil se mal ajustado. |
| **Árvore de decisão** | Quer um modelo simples e fácil de entender. | Decora o treino com facilidade. Limite a profundidade. |
| **Linear (logística ou Ridge)** | A relação é "mais disso, mais daquilo". Poucos dados. | Não capta relações curvas ou combinações de colunas. |
| **KNN (vizinhos mais próximos)** | Poucos dados e poucas colunas. | Depende da escala dos números. Fica lento com muitos dados. |
| **Referência (chute)** | Sempre, como régua. | Não aprende. Não tem parâmetros. |

"Logística ou Ridge" quer dizer: o app usa regressão logística na classificação e Ridge na regressão.

## Peso das classes

Só aparece na **classificação**, nos modelos Random Forest, XGBoost, Árvore de decisão e Linear (o KNN não tem essa opção).

- **Igual para todas** (padrão): cada linha pesa o mesmo no aprendizado.
- **Mais peso para a classe rara:** um erro em uma classe rara custa mais do que um erro em uma classe comum. O modelo passa a prestar mais atenção nela.

Use quando o app avisar de **classes desiguais**. O efeito costuma ser: o **Recall** sobe (o modelo acha mais casos da classe rara) e a **Precisão** cai (ele também dá mais alarmes falsos). Se isso vale a pena depende do problema: no Calote, deixar passar um caloteiro costuma custar mais do que recusar um bom pagador. O app não liga isso sozinho. Compare os dois jeitos olhando o F1, o Recall e a Precisão.

## Random Forest

Cria muitas árvores de decisão em sorteios diferentes dos dados e tira a média das respostas.

| Parâmetro | O que faz | Se aumentar | Se diminuir | Faixa (padrão) |
|---|---|---|---|---|
| **Número de árvores** | Quantas árvores formam a floresta. | A nota fica mais estável. Passa de um ponto e para de melhorar, só fica mais lento. | Mais rápido, porém mais instável. | 10 a 500 (100) |
| **Profundidade máxima** | Quantas perguntas em sequência cada árvore pode fazer. 0 = sem limite. | O modelo capta detalhes e pode decorar o treino. | O modelo fica mais simples e pode não aprender o suficiente. | 0 a 30 (10) |
| **Mínimo de exemplos por folha** | Quantas linhas, no mínimo, cada ponta final da árvore precisa ter. | O modelo fica mais suave e decora menos. | O modelo pode ajustar até casos isolados e decorar. | 1 a 50 (1) |
| **Colunas por divisão** | Quantas colunas cada pergunta da árvore considera: raiz quadrada, log2 ou todas. | "todas" deixa cada árvore mais forte, mas as árvores ficam mais parecidas entre si. | "raiz quadrada" e "log2" dão mais variedade. Qual é melhor depende dos dados: na regressão, experimente "todas". | raiz quadrada |
| **Peso das classes** | Só na classificação. Quanto cada exemplo pesa no aprendizado. Veja **Peso das classes** acima. | — | — | Igual para todas (padrão) ou Mais peso para a classe rara |

**Treino perto de 100% é esperado.** A floresta começa com profundidade 10, e mesmo assim cada árvore quase decora o treino: a nota de treino fica muito alta mesmo quando o modelo é bom. Com 0 (sem limite) ela costuma chegar a 100%. Só a nota do **teste** diz como ele vai se sair. Olhe a distância entre as duas: ela só preocupa quando o teste também cai muito.

## XGBoost

Cria árvores uma depois da outra. Cada árvore nova corrige os erros das anteriores.

| Parâmetro | O que faz | Se aumentar | Se diminuir | Faixa (padrão) |
|---|---|---|---|---|
| **Número de árvores** | Quantas rodadas de correção. | Aprende mais, até decorar o treino. | Aprende menos. | 10 a 500 (100) |
| **Profundidade máxima** | Tamanho de cada árvore. | Capta combinações complexas e decora mais. | Árvores simples, menos risco de decorar. | 1 a 15 (6) |
| **Taxa de aprendizado** | O tamanho de cada correção. | Aprende rápido, mas pode errar o ponto ideal e ficar instável. | Aprende devagar e com mais cuidado. Precisa de mais árvores. | 0,01 a 1,00 (0,10) |
| **Fração de linhas por árvore** | A parte das linhas que cada árvore vê. 1,0 = todas. | Todas as árvores veem quase tudo, e o modelo pode decorar. | Cada árvore vê menos. Reduz a decoreba, mas tira informação. | 0,10 a 1,00 (1,00) |
| **Regularização L2** | Uma penalidade para respostas extremas. | O modelo fica mais cauteloso e mais simples. | O modelo segue mais os dados e pode decorar. | 0 a 20 (1,0) |
| **Peso das classes** | Só na classificação. Quanto cada exemplo pesa no aprendizado. Veja **Peso das classes** acima. | — | — | Igual para todas (padrão) ou Mais peso para a classe rara |

**Dica:** taxa de aprendizado menor pede mais árvores. Se baixar a taxa pela metade, comece dobrando o número de árvores.

## Árvore de decisão

Uma única árvore de perguntas. É a base do Random Forest e do XGBoost.

| Parâmetro | O que faz | Se aumentar | Se diminuir | Faixa (padrão) |
|---|---|---|---|---|
| **Profundidade máxima** | Quantas perguntas em sequência. 0 = sem limite. | Capta mais detalhes e decora o treino. | Árvore simples e fácil de entender. | 0 a 30 (5) |
| **Mínimo de exemplos por folha** | Quantas linhas cada ponta final precisa ter. | Árvore mais suave. | Árvore pode ajustar casos isolados. | 1 a 50 (5) |
| **Peso das classes** | Só na classificação. Quanto cada exemplo pesa no aprendizado. Veja **Peso das classes** acima. | — | — | Igual para todas (padrão) ou Mais peso para a classe rara |

A árvore **já começa com limite** (5 perguntas em sequência e pelo menos 5 linhas por ponta final), porque sem limite ela decora o treino. Para ver isso acontecer, ponha a profundidade em 0 e o mínimo por folha em 1: a nota de treino vai a 100% (ou quase), mas a do teste não acompanha. Conforme os dados, a nota de teste cai ou até sobe. Se ela subir, o limite estava apertado demais para esses dados: experimente uma profundidade maior. Olhe sempre a nota do teste.

Uma árvore é **instável**: tirar ou trocar algumas linhas dos dados pode mudar as perguntas do topo e, com elas, a árvore inteira. Por isso a nota dela oscila bastante entre sorteios com poucos dados. A divisão de cada pergunta é escolhida pelo critério **gini**, que procura deixar cada lado com uma classe só (na regressão, o erro ao quadrado).

## Linear (logística ou Ridge)

Encontra um peso para cada coluna e soma. Rápido e simples.

| Parâmetro | O que faz | Se aumentar | Se diminuir | Faixa (padrão) |
|---|---|---|---|---|
| **Força da regularização** | Penaliza pesos grandes. | O modelo fica mais simples e menos sensível a ruído, e pode aprender de menos. | O modelo segue os dados de perto e pode decorar. | 0,01 · 0,1 · 1 · 10 · 100 (1,0) |
| **Peso das classes** | Só na classificação. Quanto cada exemplo pesa no aprendizado. Veja **Peso das classes** acima. | — | — | Igual para todas (padrão) ou Mais peso para a classe rara |

Funciona melhor com a **escala padronizada** (já é o padrão). Veja **Preparação dos dados**.

## KNN (vizinhos mais próximos)

Para prever uma linha, procura as linhas mais parecidas e usa a resposta delas.

| Parâmetro | O que faz | Se aumentar | Se diminuir | Faixa (padrão) |
|---|---|---|---|---|
| **Número de vizinhos** | Quantas linhas parecidas votam. | Previsão mais suave e estável, mas perde detalhes. | Previsão sensível a ruído e a casos isolados. | 1 a 50 (5) |
| **Peso dos vizinhos** | Se todos votam igual ou se os mais próximos valem mais. | — | — | igual (padrão) ou pela distância |

- **igual:** todos os vizinhos têm o mesmo voto.
- **pela distância:** vizinhos mais próximos pesam mais.

O número de vizinhos não pode passar do tamanho do treino. O app avisa se passar.

O KNN usa **distâncias**, então cada coluna a mais entra na conta. Com muitas colunas (principalmente as de 0 e 1 criadas a partir de textos), todas as linhas ficam "longe" umas das outras e os vizinhos deixam de ser parecidos de verdade. Por isso o KNN pede poucas colunas. Com votos de peso igual, um número **ímpar** de vizinhos evita empate entre duas classes.

Uma coluna com números grandes (como `renda_mensal` no Calote) domina a conta. Use a escala **Padronizar** ou **De 0 a 1**.

## Referência (chute)

Na classificação, responde sempre a classe mais comum. Na regressão, responde sempre a média. Não tem parâmetros.

Todo treino também treina o chute na mesma divisão e mostra a diferença. **Se o seu modelo não ganha do chute, ele não aprendeu nada útil.**

## Quando o resultado está ruim

| Sintoma | Provável causa | O que tentar |
|---|---|---|
| Nota de treino muito maior que a do teste | **Sobreajuste** (overfitting): o modelo decorou. | Diminua a profundidade máxima. Aumente o mínimo por folha. Aumente a regularização. Use menos árvores no XGBoost. Junte mais dados. |
| Notas baixas no treino e no teste | **Subajuste** (underfitting): o modelo é simples demais. | Aumente a profundidade. Diminua a regularização. Troque por um modelo mais forte. Adicione colunas úteis. |
| A nota muda muito entre sorteios | Poucos dados ou modelo instável. | Use a validação cruzada. Aumente o número de árvores. Prefira um modelo mais simples. |
| Nota quase igual à do chute | As colunas não explicam o alvo. | Revise as colunas. Explore a correlação. |
| Nota perfeita demais (99% a 100%) | Possível **vazamento**. | Procure colunas que entregam a resposta. |
