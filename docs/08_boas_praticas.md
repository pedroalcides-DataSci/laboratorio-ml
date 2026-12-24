# Boas práticas

Hábitos que evitam conclusões erradas. Cada item diz o que fazer e por quê.

## 1. Compare sempre com o chute

Todo treino mostra a diferença para o chute. Se o modelo não ganha dele, não aprendeu nada útil. Não ajuste parâmetros antes de ganhar do chute: revise as colunas.

Depois olhe a tabela **Réguas**: um modelo grande que quase não passa da árvore de 3 perguntas talvez não compense.

## 2. Nunca escolha parâmetros olhando o teste

Se você testa 20 combinações e fica com a de melhor nota **no teste**, o teste deixa de ser independente e a nota final fica otimista. Faça assim:

- Use a **Busca de parâmetros**: ela escolhe pela validação cruzada, só no treino.
- Ou use a **validação cruzada** para comparar configurações.
- Olhe o teste só no fim, para confirmar.

## 3. Não confie em uma nota só

Uma nota depende do sorteio. Para saber se um modelo é melhor que outro:

1. Marque **Validação cruzada** e repita o sorteio 3 a 5 vezes.
2. Compare a média ± desvio.
3. Se a diferença é menor que o desvio, os modelos são equivalentes.

## 4. Fixe a semente para comparar, varie para confiar

- Mesma **semente** em dois experimentos: a diferença vem do que você mudou, não do sorteio.
- Sementes diferentes: mostram se o resultado se sustenta.

## 5. Mude uma coisa por vez

Se você troca o modelo, a escala e as colunas de uma vez, não sabe o que causou a mudança. Mude um item, treine, anote o resultado.

## 6. Cuidado com vazamento

Vazamento é quando uma coluna entrega a resposta. As notas ficam ótimas e o modelo não serve no mundo real.

Sinais:

- nota perfeita demais (99% a 100%);
- uma coluna com importância muito maior que as outras;
- uma coluna que só é conhecida **depois** do que você quer prever (ex.: prever "cancelou" usando "data do cancelamento").

Pergunte a cada coluna: **"Eu teria este valor na hora de prever?"** Se não, tire.

Dados que seguem o **tempo** têm um vazamento parecido: se o app sortear as linhas, o modelo vê o dia anterior e o seguinte, e o teste fica fácil demais. Nesse caso escolha **Pelo tempo** em "Como separar treino e teste": o modelo treina com o passado e é testado no futuro.

## 7. Compare só o que é comparável

Compare experimentos com **os mesmos dados e o mesmo alvo**. Notas de dados diferentes não dizem qual modelo é melhor. O app avisa quando o conteúdo mudou (impressão digital).

## 8. Poucos dados: simples e com validação

Com poucas linhas (centenas):

- prefira Linear, KNN ou árvores rasas;
- use validação cruzada, porque um teste pequeno oscila muito;
- use menos colunas;
- olhe a **curva de aprendizado** para ver se mais dados ajudariam.

## 9. Classes desiguais: olhe o F1

Se uma classe é rara, a acurácia engana. Olhe F1, Precisão e Recall. Veja o **Balanço das classes** antes de treinar.

## 10. Prepare a escala quando usar KNN ou Linear

Esses modelos dependem da escala. Mantenha **Padronizar** (o padrão). Para as árvores, a escala não importa.

## 11. Parta do simples

Ordem sugerida:

1. Treine o **Random Forest** com os padrões. É um bom ponto de partida.
2. Compare com o chute e com um modelo **Linear**.
3. Faça uma **busca de parâmetros** pequena (2 parâmetros, 3 a 5 valores).
4. Só então tente o XGBoost.

## 12. Organize o histórico

- Escreva uma **anotação** em cada experimento importante, com o que testou e o que concluiu.
- Use **etiquetas** (`base`, `promissor`, `descartado`) e **favoritos** para achar depois.
- Faça **backup** com regularidade.
- Salve com **Salvar este modelo** só os que vai usar. Cada modelo ocupa espaço.
- Apague experimentos de teste que não servem. Eles poluem as comparações.

## 13. Reprodutibilidade

Para repetir um resultado, você precisa dos mesmos **dados**, da mesma **configuração** e da mesma **semente**. O histórico guarda a configuração, a semente e as versões das bibliotecas. A impressão digital confere os dados. Use **Repetir este experimento**, que avisa o que mudou, ou **Ver como código Python** para repetir fora do app.

## 14. Antes de usar um modelo salvo

- O arquivo novo tem as mesmas colunas, com os mesmos tipos?
- Os dados novos se parecem com os do treino (mesma época, mesmo tipo de loja, mesma unidade)? Um modelo treinado em um tipo de dado não vale para outro.
- Confira as primeiras previsões à mão, antes de usar todas.
- Olhe a `probabilidade`: previsões com probabilidade baixa merecem revisão. Ela é uma estimativa, não uma garantia: 0,8 não quer dizer que acerta 80% das vezes.

## Checklist rápido

- [ ] Ganhei do chute?
- [ ] Ganhei da árvore pequena por uma diferença que vale a complicação?
- [ ] Alguma coluna entrega a resposta?
- [ ] A nota do treino está muito acima da do teste?
- [ ] Usei validação cruzada para comparar modelos?
- [ ] Escolhi os parâmetros sem olhar o teste?
- [ ] Meus experimentos usam os mesmos dados e o mesmo alvo?
- [ ] As classes são desiguais? Olhei o F1?
- [ ] Anotei o que aprendi?
