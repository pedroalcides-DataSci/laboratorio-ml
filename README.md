# Laboratório de Random Forest e XGBoost

Um lugar para estudar e testar modelos de Random Forest e XGBoost no seu computador.

## Como rodar

```powershell
uv run laboratorio-ml
```

A tela abre no navegador. Para fechar, aperte `Ctrl+C` no terminal.

## O que dá para fazer

- **Treinar:** escolha dados de exemplo ou envie um CSV, ajuste os parâmetros e veja as notas no treino e no teste.
  - **Chute:** todo treino também treina um modelo "bobo" (a classe mais comum, ou a média) e mostra a diferença. Se o seu modelo não passa dele, ainda não aprendeu nada.
  - **Validação cruzada:** marque a caixa para treinar várias vezes com divisões diferentes e ver a nota como média ± variação. É mais lento, mas mais confiável com poucos dados.
- **Histórico:** veja todos os treinos já feitos, com notas e parâmetros. Eles ficam em `dados/processados/historico.db`, só no seu computador.
  - **Comparar:** marque 2 ou mais linhas da tabela para ver um gráfico das notas e as escolhas lado a lado (o que difere fica em laranja).
  - **Repetir:** o botão "Repetir este experimento" volta para a tela de Treinar com tudo preenchido. Se os dados eram um CSV, é preciso enviar o arquivo de novo.
  - **Baixar:** exporta a tabela em CSV (abre direto no Excel em português).

O CSV enviado é usado só na memória. O histórico guarda apenas o nome do arquivo, uma "impressão digital" dele (um código curto que muda se o conteúdo mudar), os nomes das colunas e as notas.

## Como o código se divide

| Pasta | O que tem |
|---|---|
| `src/laboratorio_ml/motor/` | Back-end: dados, modelos, treino e histórico. Não usa o Streamlit. |
| `src/laboratorio_ml/tela/` | Front-end: as páginas e os gráficos, feitos com Streamlit. |
| `tests/` | Testes do motor e da tela. |

## Fiscais de qualidade

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest
```
