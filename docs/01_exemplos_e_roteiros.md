# Exemplos e roteiros

A página **Exemplos** tem cinco bases **inventadas** e sempre iguais, com defeitos de dados reais. Cada roteiro abaixo ensina uma coisa. Deixe como vêm os controles que o roteiro não citar.

Como as bases saíram de fórmulas, o modelo que vai bem nelas pode não ir bem nos seus dados.

## Os cinco exemplos

| Exemplo | Tipo | O que tem |
|---|---|---|
| Demanda alta ou baixa (dias de uma loja) | Classificação | Uma coluna de texto e números vazios. |
| Falha de máquinas (sensores de uma fábrica) | Classificação | 3 classes (normal, superaquecimento, desgaste), com as falhas raras. Alguns sensores não respondem. |
| Calote no crédito (pedidos de empréstimo) | Classificação | Só 10% dão calote, e há textos e campos em branco. |
| Preço de imóveis (anúncios de venda) | Regressão | Números em escalas muito diferentes (área, metrô, preço) e casas sem andar. |
| Demanda de sorvete (vendas por dia) | Regressão | Um dia por linha, em ordem. Dias fortes variam mais que dias fracos. |

## 1. Primeiro treino, em 5 minutos (imóveis)

**Lição:** comparar com o chute, e por que o KNN precisa de escala.

1. Em **Conjunto de exemplo**, escolha **Preço de imóveis (anúncios de venda)**. O alvo já vem como `preco_mil`.
2. Em **Modelo**, escolha **Random Forest** e clique em **Treinar**.
3. Olhe o **R²** e a diferença contra o chute. O chute fica perto de 0, e a floresta deve ficar bem acima: ela aprendeu.
4. Troque para **KNN (vizinhos mais próximos)** e treine.
5. Abra **Preparação dos dados**, em **Escala dos números** escolha **Nenhuma (como está)** e treine de novo. O R² do KNN deve **cair**: sem escala, as colunas de números grandes decidem sozinhas quem é vizinho. Depois volte para **Padronizar**.
6. Abra **Histórico**, marque os três experimentos para comparar, escreva uma anotação e marque o melhor como favorito.

## 2. Complicado nem sempre é melhor (loja)

**Lição:** usar as réguas.

1. Escolha **Demanda alta ou baixa (dias de uma loja)**. O app prepara sozinho o texto e os números vazios.
2. Escolha o modelo **Linear (logística ou Ridge)** e treine. Anote o **F1**.
3. Olhe a tabela **Réguas**: o modelo deve passar com folga do chute e da árvore pequena.
4. Treine a **Random Forest**. Mais complicada, ela deve **empatar ou ficar abaixo** do Linear.
5. Marque **Validação cruzada**, treine os dois de novo e veja se a diferença entre eles é maior que o desvio.

## 3. Onde o modelo erra (máquinas)

**Lição:** ler a matriz de confusão e a importância das colunas.

1. Escolha **Falha de máquinas (sensores de uma fábrica)** e treine a **Random Forest**.
2. Compare a **Acurácia** com o **F1**: a acurácia é alta e o F1, bem menor, porque as falhas são raras.
3. Na **Matriz de confusão**, leia linha por linha. A linha `normal` é quase toda acertada, mas a maioria dos casos de `superaquecimento` é confundida.
4. Em **Colunas mais importantes**, `rpm` e `umidade_pct` devem ficar perto de zero: elas foram inventadas sem influência. Vibração, temperatura e horas desde a manutenção devem aparecer no alto.

## 4. Achar mais calotes custa alarmes falsos (calote)

**Lição:** o que o **Peso das classes** troca.

1. Escolha **Calote no crédito (pedidos de empréstimo)** e abra **Balanço das classes**: os calotes são poucos.
2. Treine o modelo **Linear**. Na matriz de confusão, conte quantos `calote` reais ele achou.
3. Em **Peso das classes**, escolha **Mais peso para a classe rara** e treine.
4. Ele deve achar **bem mais** calotes (o **Recall** sobe), e a **Precisão** deve **cair**: mais bons pagadores seriam recusados.
5. Qual é melhor? Depende de quanto custa cada erro. A nota sozinha não responde.

## 5. Quando os dados seguem o tempo (sorvete)

**Lição:** testar no futuro, e não em dias sorteados.

1. Escolha **Demanda de sorvete (vendas por dia)** e treine a **Random Forest** com **Sortear as linhas**.
2. Em **Como separar treino e teste**, escolha **Pelo tempo**, deixe **A ordem das linhas do arquivo** e treine.
3. Agora o teste são os **últimos dias**, e as **Réguas** ganham o **chute recente**.
4. Compare as duas notas. Neste exemplo, a de "Pelo tempo" pode subir ou cair. Em qualquer caso, é ela que diz como o modelo se sairia no futuro.
