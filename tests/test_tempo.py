"""Separação pelo tempo: a coluna de data manda na ordem e a curva não olha o futuro."""

import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import busca, modelos, treino, validacao
from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from laboratorio_ml.tela import repeticao

PELA_DATA = {"modo": treino.TEMPO, "coluna": "data"}
PELAS_LINHAS = {"modo": treino.TEMPO, "coluna": treino.ORDEM_DO_ARQUIVO}
ARVORE = modelos.ARVORE_DECISAO


def tabela_com_data(linhas=120):
    """Um alvo que sobe com o tempo, em ordem de data."""
    gerador = np.random.default_rng(0)
    datas = pd.date_range("2023-06-01", periods=linhas).strftime("%d/%m/%Y")
    tabela = pd.DataFrame({"data": datas, "x": gerador.normal(size=linhas)})
    tabela["alvo"] = tabela["x"] * 3 + np.arange(linhas) / 20
    return tabela


def validar(tabela, divisao):
    return validacao.validar_cruzado(
        tabela, "alvo", ["x"], REGRESSAO, ARVORE,
        modelos.parametros_padrao(ARVORE), 1, 1, divisao=divisao,
    )  # fmt: skip


def calcular_curva(tabela, divisao, tipo=REGRESSAO):
    return validacao.calcular_curva_aprendizado(
        tabela, "alvo", ["x"], tipo, ARVORE,
        modelos.parametros_padrao(ARVORE), 1, divisao=divisao,
    )  # fmt: skip


def buscar(tabela, divisao):
    escolhas = {
        "alvo": "alvo",
        "colunas": ["x"],
        "tipo_problema": REGRESSAO,
        "modelo": ARVORE,
        "tamanho_teste": 0.2,
        "semente": 1,
        "preparacao": None,
        "divisao": divisao,
    }
    fixos = {"minimo_por_folha": 1}
    faixas = {"profundidade_maxima": [2, 4, 8]}
    tentativas = busca.executar_busca(tabela, escolhas, fixos, faixas, "R²")[
        "tentativas"
    ]
    for tentativa in tentativas:
        del tentativa["segundos_treino"]  # o relogio nunca repete o mesmo tempo
    return tentativas


@pytest.mark.parametrize(
    "analise", [validar, calcular_curva, buscar], ids=["validacao", "curva", "busca"]
)
def test_tabela_embaralhada_com_data_da_o_mesmo_que_a_tabela_em_ordem(analise):
    em_ordem = tabela_com_data()
    embaralhada = em_ordem.sample(frac=1, random_state=5)
    esperado = analise(em_ordem, PELAS_LINHAS)
    obtido = analise(embaralhada, PELA_DATA)
    if isinstance(esperado, pd.DataFrame):
        pd.testing.assert_frame_equal(obtido, esperado)
    else:
        assert obtido == esperado


def tabela_que_muda_de_regra(linhas_com_a_primeira_regra, sinal_inicial):
    """Cem linhas em ordem: a relação entre x e o alvo troca de sinal no meio."""
    x = np.random.default_rng(1).uniform(-1, 1, size=100)
    sinais = np.where(np.arange(100) < linhas_com_a_primeira_regra, 1, -1)
    return pd.DataFrame({"x": x, "alvo": 10 * x * sinais * sinal_inicial})


def test_curva_no_tempo_comeca_pelas_linhas_mais_recentes_do_passado():
    # As 60 primeiras linhas seguem a regra contrária à do resto (e à do teste).
    curva = calcular_curva(tabela_que_muda_de_regra(60, -1), PELAS_LINHAS)
    assert curva["Validação"].iloc[0] > 0.5


def test_curva_no_tempo_testa_o_fim_que_o_treino_nao_viu():
    # Só o teste (as 20 últimas) segue a regra contrária: quem não o viu vai mal.
    curva = calcular_curva(tabela_que_muda_de_regra(80, 1), PELAS_LINHAS)
    assert (curva["Validação"] < 0).all()


def test_curva_no_tempo_com_classe_so_no_futuro_gera_mensagem_clara():
    alvo = ["a"] * 40 + ["b"] * 40 + ["c"] * 20
    tabela = pd.DataFrame({"x": range(100), "alvo": alvo})
    with pytest.raises(ErroLaboratorio, match='"c" só aparece nas linhas mais'):
        calcular_curva(tabela, PELAS_LINHAS, CLASSIFICACAO)


def test_repetir_avisa_quando_a_coluna_do_tempo_sumiu(monkeypatch):
    estado = {}
    monkeypatch.setattr(repeticao.st, "session_state", estado)
    experimento = {
        "dados": "arquivo.csv",
        "impressao_digital": "",
        "alvo": "alvo",
        "colunas": ["x"],
        "tipo_problema": REGRESSAO,
        "divisao": PELA_DATA,
    }
    tabela = pd.DataFrame({"x": [1, 2], "alvo": [1, 2]})
    avisos = repeticao.preencher_alvo_e_colunas(experimento, "c", tabela)
    assert any('"data", que dava a ordem do tempo, não existe' in a for a in avisos)
    assert not any(chave.startswith("divisao_coluna") for chave in estado)


def _classes_em_ordem(partes: list[tuple[str, int]]) -> pd.DataFrame:
    """Linhas em ordem de tempo: ("ab", 40) são 40 linhas alternando "a" e "b"."""
    alvo = [letras[i % len(letras)] for letras, linhas in partes for i in range(linhas)]
    return pd.DataFrame({"x": range(len(alvo)), "alvo": alvo})


def _treinar_na_ordem(tabela: pd.DataFrame, teste: float = 0.2) -> None:
    treino.treinar_modelo(
        tabela, "alvo", ["x"], CLASSIFICACAO, ARVORE,
        modelos.parametros_padrao(ARVORE), teste, 42,
        divisao=PELAS_LINHAS,
    )  # fmt: skip


def _validar_na_ordem(tabela: pd.DataFrame) -> None:
    validacao.validar_cruzado(
        tabela, "alvo", ["x"], CLASSIFICACAO, ARVORE,
        modelos.parametros_padrao(ARVORE), 42, 1,
        divisao=PELAS_LINHAS,
    )  # fmt: skip


# Cada mensagem dá conselhos: aqui eles são seguidos ao pé da letra e têm que resolver.
def test_conselho_da_validacao_sem_a_classe_no_comeco_resolve():
    tabela = _classes_em_ordem([("ab", 40), ("abc", 60)])
    with pytest.raises(ErroLaboratorio, match="Comece os dados perto") as erro:
        _validar_na_ordem(tabela)
    assert "sorteio" not in str(erro.value)  # com datas, sortear mistura o futuro
    assert "desmarcar a validação cruzada" in str(erro.value)
    _validar_na_ordem(tabela.iloc[40:])
    _treinar_na_ordem(tabela)


def test_conselhos_do_treino_sem_a_classe_mais_nova_resolvem():
    tabela = _classes_em_ordem([("ab", 85), ("abc", 15)])
    with pytest.raises(ErroLaboratorio, match="Diminua a parte usada no teste") as erro:
        _treinar_na_ordem(tabela)
    assert "sorteio" not in str(erro.value)
    _treinar_na_ordem(tabela, teste=0.1)
    _treinar_na_ordem(tabela.iloc[80:])


def test_conselhos_do_teste_sem_a_classe_que_parou_de_aparecer_resolvem():
    tabela = _classes_em_ordem([("abc", 70), ("ab", 30)])
    with pytest.raises(ErroLaboratorio, match="Aumente a parte usada no teste") as erro:
        _treinar_na_ordem(tabela)
    assert "sorteio" not in str(erro.value)
    _treinar_na_ordem(tabela, teste=0.4)
    _treinar_na_ordem(tabela[tabela["alvo"] != "c"])
