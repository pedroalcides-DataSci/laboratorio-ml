# Árvore de decisão

Uma única árvore de perguntas. É a base da Random Forest e do XGBoost.

**Quando usar:** você quer um modelo simples, que se explica como uma sequência de perguntas.

## Parâmetros

Mexa primeiro em **Profundidade máxima**.

| Parâmetro | O que faz | Se aumentar | A busca começa em | Faixa (padrão) |
|---|---|---|---|---|
| **Profundidade máxima** | Quantas perguntas em sequência. 0 = sem limite. | Capta mais detalhes e decora o treino. | 3 a 11 | 0 a 30 (5) |
| **Mínimo de exemplos por folha** | Linhas que cada ponta da árvore precisa ter. | Árvore mais suave. | 1 a 9 | 1 a 50 (5) |
| **Peso das classes** | Só na classificação. Veja **Visão geral**. | — | — | Igual para todas |

## Boas práticas

- Ela **já começa com limite**, porque sem limite decora o treino. Para ver isso, ponha a profundidade em 0 e o mínimo por folha em 1: o treino vai a 100% (ou quase), e o teste não acompanha.
- Se a nota do **teste** subir sem o limite, ele estava apertado: experimente uma profundidade maior.
- Com poucos dados, use a validação cruzada. A árvore é **instável**: trocar algumas linhas pode mudar as perguntas do topo.
- Ela não prevê fora do que viu no treino.

## O que olhar

- **Treino × teste** e **Colunas mais importantes**.
- A tabela **Réguas**: se a sua árvore mal passa da árvore pequena, a menor é mais fácil de explicar.

## Sinais de problema

- **Treino muito acima do teste:** diminua a profundidade ou aumente o mínimo por folha.
- **As duas notas baixas:** aumente a profundidade ou acrescente colunas úteis.

Cada pergunta é escolhida pelo critério **gini**, que procura deixar cada lado com uma classe só (na regressão, o erro ao quadrado).

## Para estudar

- **Comece por este:** Loh (2011), [*Classification and regression trees*](https://doi.org/10.1002/widm.8), WIREs Data Mining and Knowledge Discovery.
- **Clássico:** Breiman, Friedman, Olshen e Stone (1984), [*Classification and Regression Trees*](https://doi.org/10.1201/9781315139470). É um livro.
