"""O que o treino e a busca gravam no histórico, campo por campo, lido direto do banco.

Coluna nova no histórico? Estes testes falham até você dizer aqui o que o treino e a
busca gravam nela.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

import pytest
from streamlit.testing.v1 import AppTest

from laboratorio_ml import config
from laboratorio_ml.motor import dados, exemplos, historico, versoes
from laboratorio_ml.tela import controles, pagina_treinar

CLASSES = "Demanda alta ou baixa (dias de uma loja)"
NUMEROS = "Demanda de sorvete (vendas por dia)"
ARVORE = "Árvore de decisão"

# Nome → (tipo, valor padrão), como o SQLite guarda.
COLUNAS_DO_BANCO = {
    "id": ("INTEGER", None),
    "data_hora": ("TEXT", None),
    "dados": ("TEXT", None),
    "linhas": ("INTEGER", None),
    "colunas": ("TEXT", None),
    "alvo": ("TEXT", None),
    "tipo_problema": ("TEXT", None),
    "modelo": ("TEXT", None),
    "parametros": ("TEXT", None),
    "tamanho_teste": ("REAL", None),
    "semente": ("INTEGER", None),
    "notas_treino": ("TEXT", None),
    "notas_teste": ("TEXT", None),
    "impressao_digital": ("TEXT", "''"),
    "notas_referencia": ("TEXT", "'{}'"),
    "validacao": ("TEXT", "'{}'"),
    "preparacao": ("TEXT", "'{}'"),
    "grupo_busca": ("INTEGER", "0"),
    "anotacao": ("TEXT", "''"),
    "etiquetas": ("TEXT", "'[]'"),
    "favorito": ("INTEGER", "0"),
    "nome": ("TEXT", "''"),
    "divisao": ("TEXT", "'{}'"),
    "versoes": ("TEXT", "'{}'"),
    "segundos_treino": ("REAL", "0"),
    "matriz_confusao": ("TEXT", "'{}'"),
    "importancia": ("TEXT", "'{}'"),
    "reguas": ("TEXT", "'{}'"),
}


@pytest.fixture(autouse=True)
def usar_banco_temporario(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "teste.db")


def abrir_treino(exemplo, separacao):
    """Abre a página de exemplos com valores diferentes do padrão."""

    def pagina():
        from laboratorio_ml.tela import controles, pagina_treinar

        pagina_treinar.mostrar(controles.FONTE_EXEMPLO)

    tela = AppTest.from_function(pagina, default_timeout=60).run()
    tela.selectbox(key="exemplo").select(exemplo)
    tela.selectbox(key="modelo").select(ARVORE)
    tela.slider(key="tamanho_teste").set_value(0.3)
    tela.number_input(key="semente").set_value(7)
    tela.radio(key="divisao_modo").set_value(separacao).run()
    return tela


def clicar(tela, botao):
    tela.button(key=botao).click().run()
    assert not tela.exception
    assert not tela.error


def ler_linhas_do_banco() -> list[dict]:
    """As linhas como estão no arquivo, sem passar pelo motor/historico.py."""
    with closing(sqlite3.connect(config.CAMINHO_HISTORICO)) as conexao:
        conexao.row_factory = sqlite3.Row
        colunas = conexao.execute("PRAGMA table_info(experimentos)").fetchall()
        assert {c["name"]: (c["type"], c["dflt_value"]) for c in colunas} == (
            COLUNAS_DO_BANCO
        )
        linhas = conexao.execute("SELECT * FROM experimentos ORDER BY id").fetchall()
    return [dict(linha) for linha in linhas]


def montar_esperado(tela, linha, exemplo, medidas, **proprios) -> dict:
    """Os 28 campos que a linha precisa ter. "proprios" muda entre treino e busca."""
    escolhas = tela.session_state[pagina_treinar.CHAVE_ASSINATURA]["escolhas"]
    assert (escolhas["tamanho_teste"], escolhas["semente"]) == (0.3, 7)
    # A data é a de agora (com folga, porque o banco guarda só até os segundos).
    idade = datetime.now() - datetime.fromisoformat(linha["data_hora"])
    assert timedelta(0) <= idade < timedelta(minutes=5)
    tabela = exemplos.carregar_exemplo(exemplo)
    esperado = {
        "data_hora": linha["data_hora"],
        "versoes": versoes.versoes_atuais(),
        "dados": exemplo,
        "impressao_digital": dados.calcular_impressao_digital(tabela),
        # Só a pessoa preenche estes, depois, na página Histórico.
        "anotacao": "",
        "etiquetas": [],
        "favorito": 0,
    }
    for campo in (
        "alvo",
        "colunas",
        "tipo_problema",
        "modelo",
        "tamanho_teste",
        "semente",
        "preparacao",
        "divisao",
    ):
        esperado[campo] = escolhas[campo]
    for campo in (
        "notas_treino",
        "notas_teste",
        "notas_referencia",
        "reguas",
        "segundos_treino",
    ):
        assert medidas[campo], campo
        esperado[campo] = medidas[campo]
    return {
        campo: json.dumps(valor, ensure_ascii=False)
        if isinstance(valor, dict | list)
        else valor
        for campo, valor in (esperado | proprios).items()
    }


@pytest.mark.parametrize(
    ("exemplo", "separacao", "nome", "com_validacao"),
    [(CLASSES, "sorteio", "Árvore rasa", True), (NUMEROS, "tempo", "", False)],
    ids=["classificacao", "regressao"],
)
def test_treino_grava_todos_os_campos(exemplo, separacao, nome, com_validacao):
    tela = abrir_treino(exemplo, separacao)
    tela.text_input(key="nome_do_experimento_0").set_value(f"  {nome} ")
    if com_validacao:
        tela.checkbox(key="validacao").check()
    clicar(tela, "treinar")

    (linha,) = ler_linhas_do_banco()
    resultado = tela.session_state["resultado"]
    escolhas = tela.session_state[pagina_treinar.CHAVE_ASSINATURA]["escolhas"]
    matriz = {}
    if exemplo == CLASSES:
        tabela = resultado["matriz_confusao"]  # na tela, continua sendo uma tabela
        matriz = {"classes": list(tabela.index), "contagens": tabela.values.tolist()}
        assert sum(map(sum, matriz["contagens"])) > 0
    importancia = resultado["importancia"]
    assert len(importancia) == len(escolhas["colunas"])
    assert ("validacao" in resultado) == com_validacao
    assert linha == montar_esperado(
        tela,
        linha,
        exemplo,
        resultado,
        id=resultado["numero"],
        nome=nome,
        grupo_busca=0,
        linhas=resultado["linhas_usadas"],
        parametros=escolhas["parametros"],
        validacao=resultado["validacao"] if com_validacao else {},
        matriz_confusao=matriz,
        importancia={
            "medida": resultado["medida_importancia"],
            "colunas": list(importancia.index),
            "valores": importancia.tolist(),
            "desvios": resultado["importancia_desvio"].tolist(),
        },
    )


@pytest.mark.parametrize(
    ("exemplo", "separacao"),
    [(CLASSES, "sorteio"), (NUMEROS, "tempo")],
    ids=["classificacao", "regressao"],
)
def test_busca_grava_todos_os_campos_de_cada_tentativa(exemplo, separacao):
    tela = abrir_treino(exemplo, separacao)
    tela.radio(key="modo").set_value(controles.MODO_BUSCA).run()
    chave = f"busca_{ARVORE}_profundidade_maxima"
    tela.checkbox(key=f"{chave}_variar").check().run()
    clicar(tela, "buscar")

    linhas = ler_linhas_do_banco()
    resultado = tela.session_state["busca"]
    # Gravadas da pior para a melhor: a melhor fica no alto do Histórico.
    tentativas = resultado["tentativas"][::-1]
    assert [linha["id"] for linha in linhas] == [t["numero"] for t in tentativas]
    assert len({linha["parametros"] for linha in linhas}) == 3
    fixos = tela.session_state[pagina_treinar.CHAVE_ASSINATURA]["escolhas"][
        "parametros"
    ]
    for linha, tentativa in zip(linhas, tentativas, strict=True):
        # As escolhas da tela só têm os fixos: o que varia vem da tentativa.
        assert set(tentativa["parametros"]) == {*fixos, "profundidade_maxima"}
        assert bool(tentativa["matriz_confusao"]) == (exemplo == CLASSES)
        assert tentativa["validacao"]["dobras"] == 3
        assert linha == montar_esperado(
            tela,
            linha,
            exemplo,
            tentativa,
            id=tentativa["numero"],
            nome="",  # a pessoa só dá nome à melhor, depois da busca
            grupo_busca=1,
            linhas=resultado["linhas_usadas"],
            parametros=tentativa["parametros"],
            validacao=tentativa["validacao"],
            matriz_confusao=tentativa["matriz_confusao"],
            importancia={},  # não é calculada: deixaria a busca lenta
        )


@pytest.mark.parametrize(
    ("modo", "botao"),
    [(controles.MODO_UM_TREINO, "treinar"), (controles.MODO_BUSCA, "buscar")],
)
def test_linhas_sem_o_alvo_nao_entram_na_conta(modo, botao):
    def pagina():
        from laboratorio_ml.tela import controles, pagina_treinar

        pagina_treinar.mostrar(controles.FONTE_CSV)

    # 100 linhas, 20 delas com o alvo vazio: o histórico guarda as 80 usadas.
    linhas = [f"{i % 13};{'' if i % 5 == 0 else 'ab'[i % 2]}" for i in range(100)]
    conteudo = "\n".join(["valor;classe", *linhas]).encode()
    tela = AppTest.from_function(pagina, default_timeout=60).run()
    tela.file_uploader(key="arquivo").set_value(("t.csv", conteudo, "text/csv")).run()
    tela.selectbox(key="modelo").select(ARVORE).run()
    tela.radio(key="modo").set_value(modo).run()
    if modo == controles.MODO_BUSCA:
        chave = f"busca_{ARVORE}_profundidade_maxima"
        tela.checkbox(key=f"{chave}_variar").check().run()
    clicar(tela, botao)
    assert {linha["linhas"] for linha in ler_linhas_do_banco()} == {80}


@pytest.mark.parametrize("esquecido", historico.CAMPOS_MEDIDOS)
def test_esquecer_uma_medida_da_erro_em_vez_de_salvar_em_branco(esquecido):
    medidas = {campo: {} for campo in historico.CAMPOS_MEDIDOS if campo != esquecido}
    with pytest.raises(KeyError, match=esquecido):
        historico.montar_registro(
            {},
            medidas,
            dados="vendas.csv",
            impressao_digital="",
            linhas=1,
            nome="",
            grupo_busca=0,
            importancia={},
        )
