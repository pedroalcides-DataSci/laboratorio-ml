# Modelos

Use os botões acima para abrir a ficha de cada modelo, com os parâmetros, as boas práticas, o que olhar e artigos para estudar. O efeito de um parâmetro depende dos seus dados: confira com a **Busca de parâmetros**.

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

## Qual nota olhar

- **Classificação:** o **F1** e, na **Matriz de confusão**, o quanto ele acerta da classe rara. O **Recall** do app é a média das classes, não o da classe rara.
- **Regressão:** o **MAE** para explicar o erro a alguém, e o **R²** para comparar modelos.
- O significado de cada uma está na aba **Notas e gráficos**.

## Peso das classes

Só aparece na **classificação**, nos modelos Random Forest, XGBoost, Árvore de decisão e Linear (o KNN não tem essa opção).

- **Igual para todas** (padrão): cada linha pesa o mesmo no aprendizado.
- **Mais peso para a classe rara:** um erro em uma classe rara custa mais do que um erro em uma classe comum. O modelo passa a prestar mais atenção nela.

Use quando o app avisar de **classes desiguais**. O efeito costuma ser: o **Recall** sobe (o modelo acha mais casos da classe rara) e a **Precisão** cai (ele também dá mais alarmes falsos). Ele não deixa o modelo melhor: troca um tipo de erro por outro. Se vale a pena depende do problema: no Calote, deixar passar um caloteiro costuma custar mais do que recusar um bom pagador. O app não liga isso sozinho. Compare os dois jeitos olhando o F1, o Recall e a Precisão.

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

## Para estudar

- **Quais parâmetros importam mais:** Probst, Boulesteix e Bischl (2019), [*Tunability: importance of hyperparameters of machine learning algorithms*](https://jmlr.org/papers/v20/18-444.html), Journal of Machine Learning Research (grátis).
- **Classes raras:** Saito e Rehmsmeier (2015), [*The precision-recall plot is more informative than the ROC plot*](https://doi.org/10.1371/journal.pone.0118432), PLOS ONE (grátis). Vale ler porque o app desenha a curva ROC, que pode parecer otimista quando uma classe é rara.
