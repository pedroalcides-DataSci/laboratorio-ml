# Random Forest

Cria muitas árvores de decisão em sorteios diferentes dos dados e tira a média das respostas.

**Quando usar:** você quer um bom resultado sem ajustar muito, com colunas de tipos misturados.

## Parâmetros

Mexa primeiro em **Colunas por divisão**. Os outros costumam mudar menos a nota.

| Parâmetro | O que faz | Se aumentar | A busca começa em | Faixa (padrão) |
|---|---|---|---|---|
| **Colunas por divisão** | Quantas colunas cada pergunta considera: raiz quadrada, log2 ou todas. | "todas": árvores mais fortes, porém mais parecidas entre si. | marque os valores | raiz quadrada |
| **Número de árvores** | Quantas árvores formam a floresta. | A nota fica mais estável e depois para de melhorar. | 100 a 300 | 10 a 500 (100) |
| **Profundidade máxima** | Perguntas em sequência em cada árvore. 0 = sem limite. | Capta detalhes e decora mais. | 5 a 15 | 0 a 30 (10) |
| **Mínimo de exemplos por folha** | Linhas que cada ponta da árvore precisa ter. | Modelo mais suave. Nem sempre ajuda. | 1 a 11 | 1 a 50 (1) |
| **Peso das classes** | Só na classificação. Veja **Visão geral**. | — | — | Igual para todas |

## Boas práticas

- Os padrões costumam bastar. Antes de ajustar, veja se ela passa do chute e do modelo Linear.
- Na regressão, experimente **todas** em **Colunas por divisão**.
- Ela não prevê fora do que viu: nunca vai responder um preço maior que o maior do treino.

## O que olhar

- A nota do **teste**. A de treino costuma ficar perto de 100%, e isso é esperado: cada árvore quase decora o treino.
- **Colunas mais importantes** e a **curva de aprendizado**.

## Sinais de problema

- **Teste baixo e muito abaixo do treino:** diminua a profundidade ou aumente o mínimo por folha.
- **Quase igual ao chute:** o problema está nas colunas, não nos parâmetros.

## Para estudar

- **Comece por este:** Probst, Wright e Boulesteix (2019), [*Hyperparameters and tuning strategies for random forest*](https://doi.org/10.1002/widm.1301), WIREs Data Mining and Knowledge Discovery.
- **Clássico:** Breiman (2001), [*Random Forests*](https://doi.org/10.1023/A:1010933404324), Machine Learning.
