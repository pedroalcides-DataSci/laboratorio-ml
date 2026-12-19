# Laboratório de Random Forest e XGBoost

Um lugar para estudar e testar modelos de Random Forest e XGBoost no seu computador.

## Como rodar

```powershell
uv run laboratorio-ml
```

A tela abre no navegador. Para fechar, aperte `Ctrl+C` no terminal.

## O que dá para fazer

- **Treinar:** escolha dados de exemplo ou envie um CSV, ajuste os parâmetros e veja as notas no treino e no teste.
- **Histórico:** veja todos os treinos já feitos, com notas e parâmetros. Eles ficam em `dados/processados/historico.db`, só no seu computador.

O CSV enviado é usado só na memória. O histórico guarda apenas o nome do arquivo, os nomes das colunas e as notas.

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
