# Comece aqui

O laboratório ensina um modelo a prever algo a partir de uma tabela e mostra se ele aprendeu de verdade. Cada treino fica salvo no histórico para você comparar.

## O fluxo em 5 passos

1. **Dados:** escolha um exemplo (página **Exemplos**) ou envie um CSV (página **Meu CSV**).
2. **Alvo:** escolha a coluna que o modelo deve prever e as colunas que ajudam a prever.
3. **Modelo:** escolha o modelo e ajuste os parâmetros.
4. **Treinar:** veja as notas e compare com o "chute".
5. **Comparar:** no Histórico, marque 2 ou mais experimentos e veja qual foi melhor.

## As páginas do menu

| Página | Para que serve |
|---|---|
| **Exemplos** | Treinar um modelo com uma base pronta, fazer busca de parâmetros e ver gráficos. |
| **Meu CSV** | O mesmo treino, com um arquivo CSV seu. |
| **Histórico** | Ver, comparar, anotar, repetir e fazer backup dos experimentos. |
| **Prever** | Usar um modelo salvo em um arquivo novo. |
| **Documentação** | Esta página. |

**Tema claro ou escuro:** clique no menu **⋮** (três pontinhos, no canto de cima à direita), em **Settings**, e escolha o tema. A opção "Use system setting" segue o tema do seu Windows.

## Roteiro de 5 minutos

1. Abra **Exemplos**.
2. Escolha **Demanda de sorvete (vendas por dia)**. O alvo já vem como `vendas`.
3. Escolha o modelo **Random Forest** e clique em **Treinar**.
4. Olhe o **R²** e a diferença contra o chute. Se o R² está bem acima do chute, o modelo aprendeu.
5. Clique em **Salvar este modelo**.
6. Abra **Histórico**: seu experimento está lá. Escreva uma anotação e marque como favorito.

## Glossário

| Termo | Significa |
|---|---|
| **Alvo** | A coluna que o modelo deve prever (ex.: `vendas`). |
| **Coluna** (ou variável) | Uma informação da tabela (ex.: `temperatura`). |
| **Linha** (ou exemplo) | Um registro da tabela (ex.: um dia). |
| **Classificação** | Prever uma categoria (ex.: demanda "alta" ou "baixa"). |
| **Regressão** | Prever um número (ex.: vendas do dia). |
| **Treino e teste** | O modelo aprende com os dados de treino e é avaliado nos de teste, que ele nunca viu. |
| **Sobreajuste** (overfitting) | O modelo decorou o treino e vai mal em dados novos. |
| **Subajuste** (underfitting) | O modelo é simples demais e vai mal até no treino. |
| **Vazamento** | Uma coluna entrega a resposta ao modelo (ex.: uma cópia do alvo). As notas ficam boas demais e não valem. |
| **Semente** | Número que fixa o sorteio. A mesma semente repete o mesmo resultado. |
| **Chute** | Modelo bobo que sempre responde a classe mais comum (ou a média). Serve de régua. |
| **Árvore pequena** | Segunda régua: uma árvore de no máximo 3 perguntas. Se o seu modelo mal passa dela, talvez não valha a complicação. |
| **Hiperparâmetro** (ou parâmetro) | Um botão do modelo que você ajusta antes de treinar. |

## Onde ler mais

- Cada controle das páginas Exemplos e Meu CSV: aba **Treinar**.
- O que cada parâmetro faz: aba **Modelos e parâmetros**.
- Como preparar o CSV: aba **Formato dos dados**.
- Erros comuns: aba **Boas práticas**.
