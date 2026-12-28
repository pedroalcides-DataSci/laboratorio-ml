import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import modelos, preparacao
from laboratorio_ml.motor.dados import CLASSIFICACAO
from laboratorio_ml.motor.treino import treinar_modelo
from tests.apoio import exemplo_com_alvo

COMBINACOES = [
    {"numeros_vazios": vazios, "escala": escala, "textos": textos}
    for vazios in preparacao.OPCOES["numeros_vazios"]["valores"]
    for escala in preparacao.OPCOES["escala"]["valores"]
    for textos in preparacao.OPCOES["textos"]["valores"]
]


def transformar(tabela, **mudancas):
    """Aplica só a preparação (sem modelo) e devolve a tabela de números."""
    escolha = preparacao.PADRAO_SEM_ESCALA | mudancas
    return preparacao.criar_preparacao(tabela, escolha).fit_transform(tabela)


def test_mediana_media_e_zero_preenchem_o_vazio_de_jeitos_diferentes():
    tabela = pd.DataFrame({"x": [1.0, 2.0, 9.0, np.nan]})
    assert transformar(tabela, numeros_vazios="mediana")[3, 0] == 2.0
    assert transformar(tabela, numeros_vazios="media")[3, 0] == pytest.approx(4.0)
    assert transformar(tabela, numeros_vazios="zero")[3, 0] == 0.0


def test_padronizar_deixa_media_zero_e_desvio_um():
    tabela = pd.DataFrame({"x": [1.0, 2.0, 3.0, 10.0]})
    resultado = transformar(tabela, escala="padronizar")[:, 0]
    assert resultado.mean() == pytest.approx(0)
    assert resultado.std() == pytest.approx(1, abs=0.01)


def test_zero_a_um_fica_entre_zero_e_um():
    tabela = pd.DataFrame({"x": [5.0, 7.0, 15.0]})
    assert transformar(tabela, escala="zero_a_um")[:, 0] == pytest.approx(
        [0.0, 0.2, 1.0]
    )


def test_a_escala_nao_mexe_nas_colunas_de_texto():
    tabela = pd.DataFrame({"x": [1.0, 5.0, 9.0], "cidade": ["A", "B", "A"]})
    resultado = transformar(tabela, escala="padronizar")
    assert sorted(resultado[:, 1:].ravel().tolist()) == [0, 0, 0, 1, 1, 1]


def test_textos_em_numeros_dao_um_numero_por_categoria_e_menos_um_para_a_nova():
    treino = pd.DataFrame({"cidade": ["A", "B", "A", "C"]})
    fluxo = preparacao.criar_preparacao(
        treino, preparacao.PADRAO_SEM_ESCALA | {"textos": "numeros_em_ordem"}
    )
    fluxo.fit(treino)
    assert fluxo.transform(treino).shape == (4, 1)
    assert fluxo.transform(pd.DataFrame({"cidade": ["Z"]}))[0, 0] == -1


def test_a_preparacao_da_arvore_pequena_so_muda_a_escala():
    assert preparacao.PADRAO_SEM_ESCALA["escala"] == "nenhuma"
    assert preparacao.PADRAO_NOVO["escala"] == "padronizar"
    assert (
        preparacao.PADRAO_SEM_ESCALA["numeros_vazios"]
        == preparacao.PADRAO_NOVO["numeros_vazios"]
    )


@pytest.mark.parametrize("escolha", COMBINACOES)
def test_todas_as_combinacoes_treinam_uma_tabela_baguncada(escolha):
    linhas = 60
    tabela = pd.DataFrame(
        {
            "numero": np.arange(linhas, dtype=float),
            "cidade": ["A", "B", None] * (linhas // 3),
            "vazia": np.nan,
            "alvo": ["sim", "não"] * (linhas // 2),
        }
    )
    tabela.loc[3, "numero"] = np.nan
    parametros = modelos.parametros_padrao(modelos.RANDOM_FOREST) | {
        "numero_arvores": 10
    }
    resultado = treinar_modelo(
        tabela,
        "alvo",
        ["numero", "cidade", "vazia"],
        CLASSIFICACAO,
        modelos.RANDOM_FOREST,
        parametros,
        0.2,
        42,
        escolha,
    )
    assert set(resultado["importancia"].index) == {"numero", "cidade", "vazia"}


def test_sem_escolher_a_preparacao_usa_o_padrao_novo():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelos.RANDOM_FOREST) | {
        "numero_arvores": 10
    }
    argumentos = (
        tabela,
        "alvo",
        colunas,
        CLASSIFICACAO,
        modelos.RANDOM_FOREST,
        parametros,
        0.2,
        42,
    )
    sem_escolha = treinar_modelo(*argumentos)
    com_padrao = treinar_modelo(*argumentos, preparacao.PADRAO_NOVO)
    assert sem_escolha["notas_teste"] == com_padrao["notas_teste"]
