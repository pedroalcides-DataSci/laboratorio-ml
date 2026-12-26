"""Caminhos e valores fixos usados no projeto inteiro."""

from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
CAMINHO_HISTORICO = RAIZ_PROJETO / "dados" / "processados" / "historico.db"
# Os modelos salvos ficam numa pasta "modelos" ao lado do arquivo do histórico.
NOME_PASTA_MODELOS = "modelos"
CAMINHO_TELA = Path(__file__).resolve().parent / "tela" / "app.py"
# Os textos da página Documentação (um arquivo .md por aba).
CAMINHO_DOCS = RAIZ_PROJETO / "docs"
# A logo no topo do README (gerada por tela/logo.py).
CAMINHO_LOGO_DO_README = CAMINHO_DOCS / "imagens" / "logo.svg"

SEMENTE_PADRAO = 42
TAMANHO_TESTE_PADRAO = 0.2

# Limites dos controles da tela de Treinar (também usados ao repetir um experimento).
TAMANHO_TESTE_MINIMO = 0.1
TAMANHO_TESTE_MAXIMO = 0.4
SEMENTE_MAXIMA = 1_000_000
REPETICOES_MAXIMAS = 5
