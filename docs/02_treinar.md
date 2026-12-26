# Treinar

As páginas **Exemplos** e **Meu CSV** são iguais: três passos (Dados, O que prever, Modelo), o botão de treinar e o resultado. A única diferença é de onde vêm os dados. Cada página guarda o seu resultado: ao trocar de uma para a outra, o resultado da primeira sai da tela (ele continua no Histórico).

## 1. Dados

- **Exemplos:** bases inventadas e sempre iguais, prontas para experimentar. Cada uma tem uma descrição abaixo do seletor.
- **Meu CSV:** seu arquivo. O **Separador** (`;`, `,` ou tabulação) e o **Símbolo decimal** (vírgula ou ponto) começam em **Automático**: o app olha as primeiras linhas do arquivo e descobre sozinho, e uma legenda diz o que ele usou. Se a tabela sair errada (uma coluna só, ou números como texto), escolha o formato certo nas caixas. Veja o formato em **Formato dos dados**.

### Exemplos disponíveis

| Exemplo | Tipo | Para que serve |
|---|---|---|
| Demanda alta ou baixa (dias de uma loja) | Classificação | Um bom primeiro treino: tem uma coluna de texto e números vazios, para treinar a preparação dos dados. |
| Falha de máquinas (sensores de uma fábrica) | Classificação | 3 classes (normal, superaquecimento, desgaste), com as falhas raras. Alguns sensores não respondem, e `rpm` e `umidade_pct` não influenciam nada. Bom para ver o ranking de importância. |
| Calote no crédito (pedidos de empréstimo) | Classificação | Só 10% dão calote: a acurácia engana, então olhe o Recall e o F1. Tem textos e campos em branco. |
| Preço de imóveis (anúncios de venda) | Regressão | O bairro e a área mandam. Números em escalas muito diferentes (área, metrô, preço) e casas sem andar. Bom para ver o efeito de padronizar no KNN. |
| Demanda de sorvete (vendas por dia) | Regressão | Dias fortes variam mais que dias fracos. |

### Explorar os dados

Abra **Explorar os dados** antes de treinar.

- **Resumo das colunas:** tipo, % de vazios, valores diferentes, mínimo, média e máximo.
- **Distribuição:** histograma da coluna que você escolher.
- **Correlação:** mostra quais colunas de números sobem juntas (perto de 1) ou em sentidos opostos (perto de -1). Precisa de pelo menos 2 colunas de números e mostra até 25.

## 2. O que prever

- **Alvo:** a coluna a prever. Por padrão é a última.
- **Tipo de problema:** o app sugere. Texto, verdadeiro/falso ou até 10 números inteiros diferentes viram **Classificação**. O resto vira **Regressão**. Você pode trocar.
- **Colunas que o modelo pode usar:** o alvo nunca entra. O app deixa de fora por padrão:
  - colunas de texto com mais de 20 valores diferentes (nomes, códigos);
  - colunas que parecem cópia do alvo (vazamento), mesmo com alguns erros: por exemplo, uma coluna de texto que quase sempre aponta para a mesma classe;
  - colunas cujo **vazio** já revela a classe (vazamento), como `motivo_do_cancelamento`, que só existe para quem cancelou;
  - colunas que parecem um **número de identificação**: inteiros em sequência (1, 2, 3...) ou valores todos diferentes com nome como `id`, `codigo` ou `cpf`.

  O app mostra quais ficaram de fora e avisa se você incluir uma delas.
- **Linhas repetidas:** se 5% ou mais das linhas são idênticas a outra no arquivo (em todas as colunas), aparece um aviso. Uma linha pode cair no treino e a igual no teste, e a nota fica boa demais.
- **Balanço das classes** (só na classificação): se a classe mais comum tem 3 vezes ou mais exemplos que a mais rara, aparece um aviso. Nesse caso olhe o F1, não a acurácia. Em **3. Modelo**, a caixa **Peso das classes** dá mais peso à classe rara (veja **Modelos e parâmetros**).

## 3. Modelo

**Modelo:** escolha entre Random Forest, XGBoost, Árvore de decisão, Linear, KNN ou Referência (chute). Os parâmetros de cada um estão na aba **Modelos e parâmetros**.

**O que fazer:**

- **Um treino:** treina uma vez com os parâmetros que você escolheu.
- **Busca de parâmetros:** testa várias combinações e mostra a melhor (veja abaixo). O chute não tem parâmetros, então não tem busca.

### Controles comuns

| Controle | Faixa | Padrão | Se aumentar |
|---|---|---|---|
| **Como separar treino e teste** | Sortear as linhas, ou Pelo tempo | Sortear as linhas | Pelo tempo, o teste são as linhas mais recentes (veja "Separar pelo tempo"). |
| **Parte dos dados usada no teste** | 0,10 a 0,40 | 0,20 | A nota do teste fica mais confiável, mas sobra menos dado para o modelo aprender. |
| **Semente** | 0 a 1.000.000 | 42 | Controla o que é sorteado (as linhas e o acaso de alguns modelos). Com o mesmo número, o resultado se repete. |
| **Validação cruzada** | marcada ou não | desmarcada | Treina várias vezes e mostra média ± desvio. Fica mais lento. |
| **Repetir o sorteio quantas vezes** | 1 a 5 | 1 | Mais repetições dão uma média mais estável, e levam mais tempo. Some quando a separação é pelo tempo, porque não há sorteio. |

### Separar pelo tempo

Por padrão o app **sorteia** as linhas para o treino e o teste. Isso é bom quando as linhas não têm ordem (cada cliente, cada imóvel). Mas, se os dados seguem o **tempo** (vendas por dia, sensores por hora), o sorteio mistura passado e futuro: o modelo vê o dia anterior e o seguinte e "adivinha" o do meio. A nota do teste fica boa demais, e na vida real você vai prever um futuro que o modelo nunca viu (é um tipo de vazamento).

Em **Como separar treino e teste**, escolha **Pelo tempo**:

- O app põe as linhas em ordem de tempo. O modelo treina com o começo, e o **teste são as linhas mais recentes** (o fim).
- Em **Ordem do tempo**, escolha **A ordem das linhas do arquivo** (as linhas já estão da mais antiga para a mais nova) ou uma coluna de data ou de números (como o ano). As datas podem estar como `2024-12-31` ou `31/12/2024`. O jeito americano (`12/31/2024`, mês/dia/ano) gera um aviso, para a ordem não sair trocada. Valores vazios ou que não são data nem número geram um aviso, e nada é treinado.
- A coluna escolhida **só ordena**: ela não entra no modelo. Para usar o mês ou o dia da semana, crie essas colunas no arquivo.
- A **validação cruzada** anda em **janelas no tempo**: cada janela treina com o passado e testa no trecho seguinte. Como não há sorteio, a opção "Repetir o sorteio" some.
- A **busca de parâmetros** usa 3 janelas no tempo, só dentro do treino.
- A **curva de aprendizado** usa uma divisão só (o fim testa) e começa pelas linhas mais recentes do passado. Por isso ela não tem a faixa de variação.
- Todas as classes precisam aparecer no começo dos dados. Se uma classe só existe nas linhas mais recentes, o app avisa.

Espere notas **mais baixas** do que no sorteio: elas são mais honestas. O Histórico mostra a **Separação treino/teste** de cada experimento, e **Repetir este experimento** refaz a mesma separação.

### Validação cruzada

Divide os dados em 5 partes (menos, se a classe mais rara não tiver exemplos para tanto). Treina 5 vezes, cada vez testando em uma parte diferente. O resultado é a **média ± desvio** de cada nota.

- Desvio pequeno: o modelo é estável.
- Desvio grande: o resultado depende muito do sorteio. Não confie em uma nota só.

A validação cruzada usa **todas as linhas** (treino e teste juntos), e cada parte fica de fora uma vez. Por isso ela serve para ver **o quanto a nota é estável**, e não deve guiar a escolha de parâmetros: escolher a configuração que vai melhor nela é "olhar o gabarito". Para escolher parâmetros, use a **Busca de parâmetros**, que usa só o treino.

Uma barra mostra em qual treino a validação está (por exemplo, "treino 3 de 10").

### Busca de parâmetros

1. Marque **Variar: ...** nos parâmetros que quer testar.
2. Para cada um, escolha a faixa e **Quantos valores testar nessa faixa**. A faixa já começa num intervalo comum (na Random Forest, profundidade de 5 a 15); arraste as pontas para testar mais longe.
3. Escolha **a melhor combinação pela nota** (por exemplo, F1 ou R²).
4. Clique em **Buscar os melhores parâmetros**.

Regras:

- O limite é de **30 combinações**. O app mostra o total e **os valores que serão testados** de cada parâmetro antes de começar. O total é o produto dos valores de cada parâmetro (3 valores × 4 valores = 12).
- **Não mexa nos controles enquanto a busca roda.** Mexer em qualquer controle reinicia a página e joga o trabalho fora: a barra de progresso lembra disso. As tentativas só vão para o Histórico quando a busca termina.
- Cada combinação é avaliada com **validação cruzada de 3 dobras, só nos dados de treino**. O teste não entra na escolha. Se entrasse, você acabaria "viciando" o modelo no teste e a nota final seria otimista demais.
- O ranking ordena pela média da validação. Em empate, vence quem tem menor desvio.
- O app mostra a nota do teste de cada tentativa só para conferir.
- Cada tentativa vira um experimento no Histórico, ligado à mesma busca (coluna **Busca**).
- **Nome do melhor modelo (opcional):** o campo logo acima do botão. Dê o nome depois de achar a melhor combinação: ele vai para a tentativa no Histórico e já aparece no campo **Nome do experimento** do treino (você ainda pode mudar). Assim o modelo salvo fica com o mesmo nome na página **Prever**. Vazio: fica só com o número.
- **Usar a melhor combinação:** o botão, logo abaixo do campo do nome, preenche os controles lá em cima (modelo, parâmetros, colunas, teste) com a melhor tentativa e volta ao modo **Um treino**. Aí é só clicar em **Treinar** e, se quiser usar o modelo na página **Prever**, em **Salvar este modelo**.

## Resultado de um treino

Se você mudar qualquer controle depois de treinar (modelo, parâmetro, colunas, teste...), o resultado continua na tela, mas aparece o aviso **"Os controles mudaram desde este resultado"**. Ele sai quando você treina de novo, ou quando volta os controles ao que eram.

- **Notas:** a nota no teste, a nota no treino e a diferença para o chute. Logo abaixo, o app diz **o que o chute respondeu** (por exemplo, sempre `"pagou"`) e quanto tempo o treino levou neste computador. Veja **Notas e gráficos**.
- **Réguas:** uma tabela compara o seu modelo com o chute e com uma árvore de no máximo 3 perguntas. Em **Pelo tempo** com regressão, aparece também o **chute recente**.
- **Matriz de confusão** (classificação): para cada classe real, o que o modelo respondeu.
- **Real × previsto** (regressão): cada valor real contra o que o modelo previu.
- **Colunas mais importantes:** quais colunas mais ajudam.
- **Curva ROC** (classificação): qualidade da separação entre as classes.
- **Calcular curva de aprendizado:** mede a nota com 20%, 40%, 60%, 80% e 100% das linhas de treino de cada rodada (usa a tabela inteira, como a validação cruzada). É lenta, por isso só roda quando você clica. Mostra se mais dados ajudariam.
- **Salvar este modelo:** guarda o modelo para a página **Prever**.

## Linhas removidas

Linhas sem o alvo preenchido são removidas, e o app mostra quantas. São necessárias pelo menos 10 linhas com alvo.
