import pandas as pd
import pytest

from laboratorio_ml.motor import dados, modelos
from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from laboratorio_ml.motor.validacao import validar_cruzado


def validar(tabela, tipo, modelo=modelos.RANDOM_FOREST, repeticoes=1):
    """Valida com poucas árvores, para o teste ser rápido."""
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelo) | {"numero_arvores": 20}
    return validar_cruzado(
        tabela, "alvo", colunas, tipo, modelo, parametros, 42, repeticoes
    )


def test_validacao_do_iris_tem_media_desvio_e_ganha_do_chute():
    tabela = dados.carregar_exemplo("Iris (espécies de flores)")
    resultado = validar(tabela, CLASSIFICACAO, repeticoes=2)
    assert resultado["dobras"] == 5
    assert resultado["avaliacoes"] == 10
    acuracia = resultado["notas_modelo"]["Acurácia"]
    assert acuracia["media"] > 0.9
    assert 0 <= acuracia["desvio"] < 0.1
    assert resultado["notas_referencia"]["Acurácia"]["media"] == pytest.approx(1 / 3)


def test_validacao_de_regressao_usa_as_notas_de_regressao():
    tabela = dados.carregar_exemplo("Inventados (make_friedman1)").head(200)
    resultado = validar(tabela, REGRESSAO, modelos.XGBOOST)
    assert set(resultado["notas_modelo"]) == {"MAE", "RMSE", "R²"}
    assert resultado["notas_modelo"]["R²"]["media"] > 0.5


def test_mais_repeticoes_fazem_mais_treinos_e_a_mesma_semente_repete():
    tabela = dados.carregar_exemplo("Iris (espécies de flores)")
    um = validar(tabela, CLASSIFICACAO, repeticoes=1)
    tres = validar(tabela, CLASSIFICACAO, repeticoes=3)
    assert (um["avaliacoes"], tres["avaliacoes"]) == (5, 15)
    assert validar(tabela, CLASSIFICACAO, repeticoes=3) == tres


def test_classe_rara_diminui_o_numero_de_dobras():
    tabela = pd.DataFrame({"x": range(30), "alvo": ["a"] * 27 + ["b"] * 3})
    assert validar(tabela, CLASSIFICACAO)["dobras"] == 3


def test_validar_o_proprio_chute_da_notas_iguais():
    tabela = dados.carregar_exemplo("Iris (espécies de flores)")
    resultado = validar(tabela, CLASSIFICACAO, modelos.REFERENCIA)
    assert resultado["notas_modelo"] == resultado["notas_referencia"]


@pytest.mark.parametrize(
    ("alvo", "trecho"),
    [(["a"] * 19 + ["b"], "só aparece 1 vez"), (["a"] * 20, "uma classe")],
)
def test_classe_impossivel_de_dividir_gera_mensagem_clara(alvo, trecho):
    tabela = pd.DataFrame({"x": range(20), "alvo": alvo})
    with pytest.raises(ErroLaboratorio, match=trecho):
        validar(tabela, CLASSIFICACAO)
