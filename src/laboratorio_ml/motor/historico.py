"""Salva e lista os experimentos em um banco SQLite (um arquivo só)."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime

from laboratorio_ml import config

# Estas colunas guardam listas e dicionários, por isso são salvas como texto JSON.
COLUNAS_JSON = ["colunas", "parametros", "notas_treino", "notas_teste"]

CRIAR_TABELA = """
CREATE TABLE IF NOT EXISTS experimentos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    data_hora TEXT NOT NULL,
    dados TEXT NOT NULL,
    linhas INTEGER NOT NULL,
    colunas TEXT NOT NULL,
    alvo TEXT NOT NULL,
    tipo_problema TEXT NOT NULL,
    modelo TEXT NOT NULL,
    parametros TEXT NOT NULL,
    tamanho_teste REAL NOT NULL,
    semente INTEGER NOT NULL,
    notas_treino TEXT NOT NULL,
    notas_teste TEXT NOT NULL
)
"""

INSERIR_EXPERIMENTO = """
INSERT INTO experimentos (
    data_hora, dados, linhas, colunas, alvo, tipo_problema, modelo,
    parametros, tamanho_teste, semente, notas_treino, notas_teste
) VALUES (
    :data_hora, :dados, :linhas, :colunas, :alvo, :tipo_problema, :modelo,
    :parametros, :tamanho_teste, :semente, :notas_treino, :notas_teste
)
"""


def _abrir_banco() -> sqlite3.Connection:
    """Abre o banco e cria a pasta e a tabela na primeira vez."""
    config.CAMINHO_HISTORICO.parent.mkdir(parents=True, exist_ok=True)
    conexao = sqlite3.connect(config.CAMINHO_HISTORICO)
    conexao.row_factory = sqlite3.Row
    conexao.execute(CRIAR_TABELA)
    return conexao


def salvar_experimento(experimento: dict) -> int:
    """Salva um experimento com a data e hora de agora. Devolve o número dele."""
    linha = {
        **experimento,
        "data_hora": datetime.now().isoformat(sep=" ", timespec="seconds"),
    }
    for coluna in COLUNAS_JSON:
        linha[coluna] = json.dumps(linha[coluna], ensure_ascii=False)
    with closing(_abrir_banco()) as conexao, conexao:
        return conexao.execute(INSERIR_EXPERIMENTO, linha).lastrowid


def listar_experimentos() -> list[dict]:
    """Devolve todos os experimentos, do mais novo para o mais antigo."""
    with closing(_abrir_banco()) as conexao:
        linhas = conexao.execute(
            "SELECT * FROM experimentos ORDER BY id DESC"
        ).fetchall()
    experimentos = [dict(linha) for linha in linhas]
    for experimento in experimentos:
        for coluna in COLUNAS_JSON:
            experimento[coluna] = json.loads(experimento[coluna])
    return experimentos
