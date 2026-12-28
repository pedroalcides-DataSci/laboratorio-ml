"""Textos que vêm de um arquivo ou de um backup não podem virar formatação na tela.

Um nome de coluna como "![x](http://site/imagem)" seria lido como imagem, e o navegador
a buscaria no site sem ninguém clicar.
"""

from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from laboratorio_ml import config
from laboratorio_ml.motor import historico, preparacao
from laboratorio_ml.tela import repeticao
from laboratorio_ml.tela.controles import FONTE_CSV, FONTE_EXEMPLO

ONDE_LER = ("title", "header", "subheader", "markdown", "caption", "info", "warning")
ONDE_LER += ("error", "success")


def imagem(nome: str) -> str:
    return f"![{nome}](http://exemplo.invalid/{nome})"


DATA, CIDADE, VALOR = imagem("data"), imagem("cidade"), imagem("valor")
COPIA, CODIGO, ALVO = imagem("copia"), imagem("codigo"), imagem("alvo")
ARQUIVO = "![arquivo](a).csv"


@pytest.fixture(autouse=True)
def usar_banco_temporario(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "teste.db")


def montar_csv(colunas: list[str], linhas: int = 60, cidade_nova: str = "") -> bytes:
    """CSV com nomes maliciosos nas colunas e nas classes."""
    corpo = []
    for i in range(linhas):
        classe = imagem("sim") if i % 3 == 0 else imagem("nao")
        valores = {
            DATA: f"{i % 28 + 1:02d}/{i // 28 + 1:02d}/2024",
            CIDADE: cidade_nova or ("norte", "sul")[i % 2],
            VALOR: str(i * 7 % 23),
            COPIA: classe,
            CODIGO: str(i + 1),
            ALVO: classe,
        }
        corpo.append(";".join(valores[c] for c in colunas))
    # O espaço no começo do primeiro nome faz a leitura avisar que o tirou.
    return "\n".join([" " + ";".join(colunas), *corpo]).encode()


TODAS = [DATA, CIDADE, VALOR, COPIA, CODIGO, ALVO]


def abrir(funcao, argumento=None, estado=None) -> AppTest:
    """Roda uma função da tela dentro de um app de teste."""
    argumentos = () if argumento is None else (argumento,)
    app = AppTest.from_function(funcao, args=argumentos, default_timeout=60)
    for chave, valor in (estado or {}).items():
        app.session_state[chave] = valor
    return app.run()


def pagina_de_treino(fonte):
    from laboratorio_ml.tela import pagina_treinar

    pagina_treinar.mostrar(fonte)


def pagina_prever_modelo():
    from laboratorio_ml.tela import pagina_prever

    pagina_prever.mostrar()


def pagina_historico_tela():
    from laboratorio_ml.tela import pagina_historico

    pagina_historico.mostrar()


def conferir(app: AppTest, *trechos: str) -> None:
    """Nenhum texto com formatação guarda um "![" solto, e os trechos apareceram."""
    assert not app.exception, app.exception
    textos = [str(e.value) for tipo in ONDE_LER for e in getattr(app, tipo)]
    soltos = [t for t in textos if "![" in t]
    assert not soltos, soltos
    for trecho in trechos:
        assert any(trecho in t for t in textos), (trecho, textos)


def enviar(app: AppTest, chave: str, nome: str, conteudo: bytes) -> None:
    app.file_uploader(key=chave).set_value((nome, conteudo, "text/csv")).run()


def test_treino_e_prever_com_nomes_maliciosos_no_csv():
    app = abrir(pagina_de_treino, FONTE_CSV)
    enviar(app, "arquivo", ARQUIVO, montar_csv(TODAS))
    conferir(app, "Na leitura do CSV", "Deixadas de fora")

    colunas = app.multiselect[0]
    colunas.set_value([DATA, CIDADE, VALOR, COPIA]).run()
    conferir(app, "Cuidado")
    app.radio(key="divisao_modo").set_value("tempo").run()
    next(s for s in app.selectbox if s.label == "Ordem do tempo").set_value(DATA).run()
    conferir(app, "só ordena")
    app.button(key="treinar").click().run()
    conferir(app, "Experimento 1:")
    app.button(key="salvar_modelo").click().run()
    conferir(app, "salvo")

    prever = abrir(pagina_prever_modelo)
    conferir(prever, "treinado com")
    usadas = [CIDADE, VALOR, COPIA]
    novos = montar_csv(usadas, linhas=5, cidade_nova="oeste")
    enviar(prever, "prever_arquivo", "novos.csv", novos)
    prever.button(key="prever").click().run()
    conferir(prever, "fora do que o")
    enviar(prever, "prever_arquivo", "falta.csv", montar_csv([CIDADE, VALOR], linhas=5))
    prever.button(key="prever").click().run()
    assert prever.error
    conferir(prever)
    prever.button(key="apagar_modelo").click().run()
    conferir(prever, "Vai apagar o arquivo do modelo")


def salvar_malicioso(**mudancas) -> None:
    """Um experimento como um backup preparado traria."""
    experimento = {
        "dados": imagem("dados"),
        "impressao_digital": "aaaa1111",
        "linhas": 100,
        "colunas": [CIDADE],
        "alvo": ALVO,
        "tipo_problema": "Classificação",
        "modelo": imagem("modelo"),
        "parametros": {},
        "tamanho_teste": 0.2,
        "semente": 42,
        "notas_treino": {"F1": 0.9},
        "notas_teste": {"F1": 0.8},
        "notas_referencia": {"F1": 0.4},
        "preparacao": preparacao.PADRAO_NOVO,
        "divisao": {"modo": "sorteio"},
        "reguas": {"chute": {"resposta": imagem("resposta")}},
        "nome": imagem("nome"),
    }
    historico.salvar_experimento(experimento | mudancas)


@pytest.mark.parametrize("marcadas", [[], [0], [0, 1]], ids=["nenhuma", "uma", "duas"])
def test_historico_com_nomes_maliciosos(monkeypatch, marcadas):
    salvar_malicioso()
    salvar_malicioso(impressao_digital="bbbb2222", alvo=imagem("outro"))
    # O AppTest não marca linhas da tabela: as marcações são simuladas.
    if marcadas:
        selecao = SimpleNamespace(selection=SimpleNamespace(rows=marcadas))
        monkeypatch.setattr(st, "dataframe", lambda *args, **kwargs: selecao)

    app = abrir(pagina_historico_tela)
    conferir(app, "com conteúdos diferentes")
    if marcadas:
        app.button(key="apagar_marcados").click().run()
        conferir(app, "exemplo.invalid/modelo")


@pytest.mark.parametrize("fonte", [FONTE_CSV, FONTE_EXEMPLO])
def test_repeticao_esperando_um_arquivo_de_nome_malicioso(fonte):
    pendente = {
        "id": 7,
        "dados": imagem("dados"),
        "impressao_digital": imagem("marca"),
    }
    app = abrir(pagina_de_treino, fonte, {repeticao.PENDENTE: pendente})
    conferir(app, "exemplo.invalid/dados")


def test_busca_com_nome_de_arquivo_e_nome_da_melhor_maliciosos():
    app = abrir(pagina_de_treino, FONTE_CSV)
    enviar(app, "arquivo", ARQUIVO, montar_csv(TODAS))
    app.selectbox(key="modelo").select("Árvore de decisão").run()
    app.radio(key="modo").set_value("Busca de parâmetros").run()
    app.checkbox(key="busca_Árvore de decisão_profundidade_maxima_variar").check().run()
    app.button(key="buscar").click().run()
    conferir(app, "exemplo.invalid")
    campo = next(t for t in app.text_input if t.key.startswith("nome_da_melhor_"))
    campo.input(imagem("melhor")).run()
    app.button(key="usar_melhor").click().run()
    conferir(app, "Controles preenchidos")
