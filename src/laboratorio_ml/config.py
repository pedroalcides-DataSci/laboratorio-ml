"""Caminhos e valores fixos usados no projeto inteiro."""

from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
CAMINHO_HISTORICO = RAIZ_PROJETO / "dados" / "processados" / "historico.db"
CAMINHO_TELA = Path(__file__).resolve().parent / "tela" / "app.py"

SEMENTE_PADRAO = 42
TAMANHO_TESTE_PADRAO = 0.2
