# Notas e gráficos

Como ler cada nota e cada gráfico. Todas as notas do teste vêm com a diferença para o **chute**: quanto o seu modelo ganhou de um modelo que não aprende.

## Classificação

A nota é calculada nos dados de teste. Em todas, **maior é melhor** (0 a 1).

| Nota | O que mede | Quando olhar |
|---|---|---|
| **Acurácia** | A fração de respostas certas. | Classes equilibradas. |
| **Precisão** | Das vezes que o modelo disse "é desta classe", quantas estavam certas. | Quando errar um "sim" custa caro (alarme falso). |
| **Recall** | De todos os casos reais da classe, quantos o modelo achou. | Quando deixar passar um caso custa caro. |
| **F1** | Um equilíbrio entre Precisão e Recall. | Classes desiguais. É a nota mais honesta nesses casos. |

Precisão, Recall e F1 são a **média simples entre as classes** (macro): cada classe pesa igual, mesmo a rara.

**Acurácia engana quando as classes são desiguais.** Se 90% dos dias são "baixa", chutar sempre "baixa" já dá 90%. O app avisa quando a classe mais comum tem 3 vezes ou mais exemplos que a mais rara.

## Regressão

| Nota | O que mede | Melhor |
|---|---|---|
| **MAE** | O erro médio, na mesma unidade do alvo. (MAE de 12 em `vendas`: erra 12 vendas, em média.) | **Menor** |
| **RMSE** | Como o MAE, mas erros grandes pesam mais. | **Menor** |
| **R²** | Quanto da variação do alvo o modelo explica. 1 = perfeito, 0 = igual ao chute (a média). Pode ser negativo se for pior que o chute. | **Maior** |

Se RMSE é bem maior que MAE, existem poucos erros muito grandes.

## Réguas: o modelo vale a complicação?

Passar do chute é o mínimo. A tabela **Réguas**, no resultado do treino e da busca, mostra também o que respostas simples conseguem **no mesmo teste**:

| Régua | O que faz |
|---|---|
| **Chute** | Não olha as colunas: responde sempre a classe mais comum (ou a média) do treino. A tela diz qual foi a resposta. |
| **Chute recente** | Só em **Pelo tempo** com regressão: a média apenas das linhas de treino mais recentes (1 em cada 5, as últimas). |
| **Árvore pequena** | Faz no máximo 3 perguntas sobre as colunas (2 perguntas em sequência). Abra **Ver as perguntas da árvore pequena** para ler a regra inteira. |

Como ler:

- **Modelo muito acima da árvore pequena:** a complicação está valendo.
- **Modelo quase igual a ela:** talvez a regra de poucas perguntas já baste, e ela você consegue explicar para qualquer pessoa.
- **Chute recente melhor que o chute comum:** os valores estão subindo ou caindo com o tempo. Se for pior, os dados provavelmente variam em ciclos (como as estações do ano).

A árvore pequena usa as mesmas colunas e o mesmo treino do seu modelo, mas a preparação é sempre a mesma (sem mudar a escala), para as perguntas saírem nas unidades do arquivo. O limite de uma pergunta só ganha ponto de milhar em colunas com casas decimais (`renda até 1.098,8?`): numa coluna só de inteiros ele pode ser um ano ou um código (`ano até 2020,5?`). Quando as duas respostas de uma pergunta são iguais, ela não aparece. A validação cruzada e os gráficos continuam comparando só com o chute.

## Treino × teste

O app mostra a nota do treino e a do teste.

- **Parecidas:** o modelo generaliza bem.
- **Treino muito maior que o teste:** sobreajuste, ou *overfitting* (o modelo decorou). Veja **Modelos e parâmetros**.
- **As duas baixas:** subajuste, ou *underfitting* (o modelo é simples demais).

Só a nota do **teste** diz como o modelo vai se sair em dados novos.

## Avisos sobre o resultado

Depois de treinar, o app escreve um aviso quando:

- **O modelo não passou do chute:** a nota principal no teste (F1 na classificação, R² na regressão) é igual, ou até 0,01 acima, da nota do chute. O modelo ainda não aprendeu nada útil.
- **Passou do chute, mas não do chute recente:** só em **Pelo tempo** com regressão. Os valores podem estar mudando com o tempo, e o modelo não está acompanhando.
- **Talvez não valha a complicação:** a nota principal no teste é igual, até 0,01 acima, ou pior que a da árvore pequena. Não aparece quando o seu modelo já é uma árvore desse tamanho.
- **O treino está muito acima do teste:** a nota de treino passa da do teste por mais de 0,15. O modelo pode ter decorado os exemplos. Na Random Forest isso é comum, e o aviso lembra que só vale a nota do teste.

- **O modelo não terminou de se ajustar (não convergiu):** ele parou antes de achar os melhores pesos, e as notas podem não ser confiáveis. Costuma aparecer no modelo **Linear**: use **Padronizar** ou aumente a **Força da regularização**.

Na **Busca de parâmetros**, a nota de validação da melhor combinação é um pouco otimista, porque foi a melhor entre várias. A nota justa é a do teste.

## Validação cruzada: média ± desvio

Aparece como `0,91 ± 0,03`. É a média das notas em várias divisões e o quanto elas variam.

- Diferença entre modelos bem maior que o desvio: é um bom sinal de que um é melhor, mas não é uma prova.
- Diferença do tamanho do desvio, ou menor: não dá para afirmar qual é melhor.

## Matriz de confusão (classificação)

Mostra, para cada classe **real** (linhas), o que o modelo **previu** (colunas), nos dados de teste. O número dentro do quadro é a quantidade de exemplos.

- **Verde (na diagonal):** acertos. **Laranja (fora da diagonal):** erros. Cada quadro com exemplos ganha uma borda na cor do resultado, para você não depender só da intensidade da cor.
- **A cor forte vale a fração da linha**, e não o número bruto: cada linha (classe real) soma 100%. Assim a classe rara não fica sempre apagada. Um quadro verde forte numa linha quer dizer que o modelo acertou a maior parte daquela classe.
- Para saber **quanto o modelo acerta de uma classe**, divida o número verde da linha pela soma dos números da linha. Em classes desiguais, olhe a linha da classe rara: é onde o modelo costuma errar mais, mesmo com a acurácia alta.

## Real × previsto (regressão)

Cada ponto é uma linha do teste: o valor **real** na horizontal e o que o modelo **previu** na vertical.

- **Linha tracejada:** a previsão perfeita. Quanto mais perto dela os pontos, melhor.
- **Acima da linha:** o modelo previu mais que o real. **Abaixo:** previu menos.
- **Cor:** verde = erro pequeno, laranja = erro grande. A cor compara os erros **entre si**: o maior erro fica laranja mesmo que seja pequeno. Para saber o tamanho do erro, olhe o **MAE** ou passe o mouse no ponto.

## Colunas mais importantes

Mede quanto a nota cai quando os valores de uma coluna são embaralhados nos dados de teste. Se a nota cai muito, o modelo dependia da coluna.

- A medida é o **F1** (classificação) ou o **R²** (regressão). Não é a acurácia, porque com classes desiguais ela quase não se mexe: uma coluna que acha a classe rara parecia inútil.
- O **traço** em cada barra é o quanto o valor varia entre os 5 embaralhamentos. Se o traço cruza o zero, a coluna pode não ajudar de verdade.
- **Valor perto de 0:** a coluna não ajuda.
- **Valor negativo:** costuma ser acaso, e quer dizer que a coluna não está ajudando. Não tire colunas só por este número: ele é medido no teste.
- Cada coluna é embaralhada 5 vezes. Com mais de 2.000 linhas no teste, usa uma amostra de 2.000 para não demorar.
- Colunas **correlacionadas** dividem a importância entre si. Uma delas pode parecer pouco importante por causa da outra.
- Uma coluna com importância enorme e suspeita pode ser vazamento.
- O chute não tem ranking de colunas.

## Curva ROC (classificação)

Mostra o quanto o modelo separa as classes, em todos os limites de decisão.

- A linha **tracejada** é o chute (AUC = 0,5), e a legenda diz isso.
- **AUC** é a área sob a curva: 0,5 = chute, 1,0 = perfeito. Aparece na legenda.
- Com 2 classes, há uma curva. Com mais, uma curva por classe (uma contra todas).
- Quanto mais a curva se aproxima do canto superior esquerdo, melhor.
- Com poucos exemplos de uma classe, a curva sobe em **degraus** grandes. Isso não é defeito: cada degrau é um exemplo, e o AUC fica pouco confiável.

## Curva de aprendizado

Treina o modelo com 20%, 40%, 60%, 80% e 100% das linhas de treino e mede a nota de **treino** e de **validação** (validação cruzada). A nota é o **F1** (classificação) ou o **R²** (regressão). A linha **tracejada** é o chute, medido nas mesmas dobras. Ela usa **todas as linhas** do arquivo (treino e teste juntos), e não só o treino: em cada rodada, uma parte fica de fora para a validação. Por isso 100% quer dizer toda a parte de treino da rodada (cerca de 80% do arquivo, com 5 rodadas).

**Pelo tempo** é diferente: há uma divisão só (as últimas 20% das linhas testam, e o passado treina), cada tamanho usa as linhas mais recentes do passado e não há faixa de variação.

| O que você vê | O que significa | O que fazer |
|---|---|---|
| Validação colada na linha do chute | O modelo ainda não aprendeu nada útil. | Revise as colunas, ou tente outro modelo. |
| Linhas distantes (treino muito acima da validação) | Sobreajuste (*overfitting*). | Modelo mais simples, ou mais dados. |
| Linhas juntas e baixas | Modelo simples demais. | Modelo mais forte, ou mais colunas. |
| Linhas juntas e altas | O modelo generaliza bem. | Pode parar. |
| Validação ainda sobe no fim | Mais dados melhorariam a nota. | Junte mais dados. |
| Validação já parou de subir | Mais dados parecidos ajudam pouco. | Mexa no modelo ou nas colunas. |
| Validação caiu em relação ao melhor ponto | Com mais linhas a nota piorou. | Veja se os dados antigos são diferentes dos recentes. |

O app escreve essas frases sozinho abaixo do gráfico. As regras: "colada no chute" é uma validação até 0,05 acima da linha do chute (esta frase vem primeiro). "Distantes" é uma diferença maior que 0,1. "Baixas" é abaixo de 0,7 na classificação e de 0,5 na regressão.

## Gráficos da busca de parâmetros

- **Ranking:** as combinações em ordem. A coluna principal é a média da validação cruzada (3 dobras, ou 3 janelas quando a separação é pelo tempo). A coluna do teste é só para conferir.
- **Nota em cada valor testado:** cada ponto é uma combinação, a linha liga a melhor nota de cada valor e o traço tracejado é o chute. Procure um "morro" (valor ideal) ou uma linha que só sobe (tente valores ainda maiores). Na **Profundidade máxima**, o 0 quer dizer sem limite, mas aparece como o menor valor do eixo: leia esse ponto como a maior profundidade.
- **Poucas diferenças:** se todas as combinações têm notas parecidas, os parâmetros importam pouco para estes dados.

## Comparar experimentos

No Histórico, marque 2 ou mais linhas. O app mostra um gráfico de barras da nota escolhida (com um traço fino para a variação da validação cruzada, quando houve, e uma marca cinza para o chute, e a nota escrita dentro das barras) e uma tabela de configurações lado a lado com as diferenças destacadas. Só compare experimentos com **os mesmos dados e o mesmo alvo**: o app avisa quando não são. Ele também avisa quando as validações cruzadas foram feitas de jeitos diferentes, como sorteio em uma e pelo tempo na outra.
