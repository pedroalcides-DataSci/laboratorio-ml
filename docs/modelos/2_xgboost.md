# XGBoost

Cria árvores uma depois da outra. Cada árvore nova corrige os erros das anteriores.

**Quando usar:** você quer buscar a melhor nota e aceita ajustar parâmetros.

## Parâmetros

Mexa primeiro em **Profundidade máxima** e **Taxa de aprendizado**.

| Parâmetro | O que faz | Se aumentar | A busca começa em | Faixa (padrão) |
|---|---|---|---|---|
| **Profundidade máxima** | O tamanho de cada árvore. | Capta combinações complexas e decora mais. | 3 a 6 | 1 a 15 (6) |
| **Taxa de aprendizado** | O tamanho de cada correção. | Aprende rápido, mas pode passar do ponto. | 0,05 a 0,15 | 0,01 a 1,00 (0,10) |
| **Número de árvores** | Quantas rodadas de correção. | Aprende mais, até decorar o treino. | 100 a 300 | 10 a 500 (100) |
| **Fração de linhas por árvore** | A parte das linhas que cada árvore vê. 1,0 = todas. | As árvores ficam mais parecidas e podem decorar. | 0,6 a 1,0 | 0,10 a 1,00 (1,00) |
| **Regularização L2** | Uma penalidade para respostas extremas. | Modelo mais cauteloso e simples. | 1 a 5 | 0 a 20 (1,0) |
| **Peso das classes** | Só na classificação. Veja **Visão geral**. | — | — | Igual para todas |

## Boas práticas

- Vale testar **profundidade 3**: na média de vários sorteios dos exemplos do app, ela empatou ou ganhou da 6.
- Taxa menor pede mais árvores. Se baixar a taxa pela metade, comece dobrando o número de árvores.
- Faça a busca com poucos parâmetros por vez: o limite é de 30 combinações.
- Ele não prevê fora do que viu no treino.

## O que olhar

- A distância entre a nota de **treino** e a de **teste**.
- A **curva de aprendizado**: validação ainda subindo quer dizer que mais dados ajudariam.

## Sinais de problema

- **Treino muito acima do teste:** diminua a profundidade, a taxa ou o número de árvores, ou aumente a regularização.
- **As duas notas baixas:** aumente o número de árvores ou a profundidade.

## Para estudar

- **Comece por este:** Chen e Guestrin (2016), [*XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754), KDD (versão grátis no arXiv).
- **Clássico:** Friedman (2001), [*Greedy function approximation: a gradient boosting machine*](https://doi.org/10.1214/aos/1013203451), The Annals of Statistics.
