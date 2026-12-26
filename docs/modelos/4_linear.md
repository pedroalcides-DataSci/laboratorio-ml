# Linear

Encontra um peso para cada coluna e soma. O app usa **regressão logística** na classificação e **Ridge** na regressão.

**Quando usar:** a relação é do tipo "mais disso, mais daquilo", ou há poucos dados. É um bom primeiro modelo.

## Parâmetros

O principal é a **Força da regularização**. Na busca, marque os 5 valores dela.

| Parâmetro | O que faz | Se aumentar | A busca começa em | Faixa (padrão) |
|---|---|---|---|---|
| **Força da regularização** | Penaliza pesos grandes. | Modelo mais simples, que pode aprender de menos. | marque os valores | 0,01 · 0,1 · 1 · 10 · 100 (1,0) |
| **Peso das classes** | Só na classificação. Veja **Visão geral**. | — | — | Igual para todas |

## Boas práticas

- Deixe a escala em **Padronizar** (o padrão): a penalidade depende do tamanho dos números.
- Em **Textos**, use **Uma coluna de 0 e 1 por categoria**. "Um número por categoria" inventa uma ordem.
- Ele não capta curvas nem combinações de colunas. Se isso importa, crie a coluna no arquivo (por exemplo, a razão entre duas).
- Diferente dos outros daqui, ele segue a tendência além do que viu. Isso pode ajudar ou errar feio.

## O que olhar

- Se a Random Forest quase não ganha dele, fique com o Linear, que é mais simples.
- **Treino × teste:** costumam ficar parecidos.

## Sinais de problema

- **Aviso "não convergiu":** padronize os números ou aumente a força da regularização.
- **As duas notas baixas:** a relação não é reta. Tente uma árvore, floresta ou XGBoost.

## Para estudar

- **Comece por este:** Couronné, Probst e Boulesteix (2018), [*Random forest versus logistic regression: a large-scale benchmark experiment*](https://doi.org/10.1186/s12859-018-2264-5), BMC Bioinformatics (grátis).
- **Clássico (Ridge):** Hoerl e Kennard (1970), [*Ridge regression: biased estimation for nonorthogonal problems*](https://doi.org/10.1080/00401706.1970.10488634), Technometrics.
- **Clássico (logística):** Cox (1958), [*The regression analysis of binary sequences*](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x), Journal of the Royal Statistical Society, Series B.
