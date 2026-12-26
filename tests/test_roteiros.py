"""Os roteiros da Documentação prometem "deve subir" e "deve cair": aqui se confere.

Cada efeito é a média de 3 sementes, com a 42 da tela entre elas.
"""

import warnings
from functools import cache
from statistics import mean

import pytest

from laboratorio_ml import config
from laboratorio_ml.motor import dados, exemplos, modelos, preparacao, treino

SEMENTES = (42, 0, 1)
LOJA, MAQUINAS, CALOTE, IMOVEIS, SORVETE = exemplos.EXEMPLOS
MAIS_PESO = list(modelos.PESOS_DAS_CLASSES)[1]


@cache
def rodar(
    exemplo: str,
    modelo: str,
    semente: int,
    escala: str = "padronizar",
    modo: str = treino.SORTEIO,
    peso: str | None = None,
) -> dict:
    """Treina um exemplo como a tela treina, mudando só o que o roteiro muda."""
    tabela = exemplos.carregar_exemplo(exemplo)
    alvo = tabela.columns[-1]
    parametros = modelos.parametros_padrao(modelo)
    if peso:
        parametros["peso_das_classes"] = peso
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return treino.treinar_modelo(
            tabela,
            alvo,
            dados.analisar_colunas(tabela, alvo)["sugeridas"],
            dados.sugerir_tipo_problema(tabela[alvo]),
            modelo,
            parametros,
            0.2,
            semente,
            preparacao.PADRAO_NOVO | {"escala": escala},
            {"modo": modo},
        )


def media(medir) -> float:
    return mean(medir(semente) for semente in SEMENTES)


def acerto_da_classe(resultado: dict, classe: str) -> float:
    linha = resultado["matriz_confusao"].loc[classe]
    return linha[classe] / linha.sum()


def test_todo_exemplo_tem_um_roteiro():
    texto = (config.CAMINHO_DOCS / "01_exemplos_e_roteiros.md").read_text("utf-8")
    roteiros = texto.split("## 1. ", 1)[1]
    for exemplo in exemplos.EXEMPLOS:
        assert f"**{exemplo}**" in roteiros, exemplo


def test_imoveis_a_floresta_passa_do_chute_e_o_knn_precisa_de_escala():
    def ganho_sobre_o_chute(semente):
        r = rodar(IMOVEIS, modelos.RANDOM_FOREST, semente)
        return r["notas_teste"]["R²"] - r["notas_referencia"]["R²"]

    def perda_sem_escala(semente):
        com = rodar(IMOVEIS, modelos.KNN, semente)
        sem = rodar(IMOVEIS, modelos.KNN, semente, escala="nenhuma")
        return com["notas_teste"]["R²"] - sem["notas_teste"]["R²"]

    assert media(ganho_sobre_o_chute) > 0.5
    assert media(perda_sem_escala) > 0.05


def test_loja_a_floresta_nao_ganha_do_linear_e_os_dois_passam_da_arvore_pequena():
    def f1(modelo, semente):
        return rodar(LOJA, modelo, semente)["notas_teste"]["F1"]

    linear = media(lambda s: f1(modelos.LINEAR, s))
    floresta = media(lambda s: f1(modelos.RANDOM_FOREST, s))
    arvore = media(
        lambda s: rodar(LOJA, modelos.LINEAR, s)["reguas"]["arvore"]["notas"]["F1"]
    )
    assert floresta < linear + 0.01
    assert floresta > arvore + 0.05


def test_maquinas_o_erro_esta_no_superaquecimento_e_duas_colunas_nao_importam():
    def notas(semente):
        return rodar(MAQUINAS, modelos.RANDOM_FOREST, semente)["notas_teste"]

    def importancia(coluna):
        return media(
            lambda s: rodar(MAQUINAS, modelos.RANDOM_FOREST, s)["importancia"][coluna]
        )

    assert media(lambda s: notas(s)["Acurácia"] - notas(s)["F1"]) > 0.15

    def acerto(classe):
        return media(
            lambda s: acerto_da_classe(
                rodar(MAQUINAS, modelos.RANDOM_FOREST, s), classe
            )
        )

    assert acerto("normal") > 0.9
    assert acerto("superaquecimento") < 0.5
    for coluna in ("rpm", "umidade_pct"):
        assert importancia(coluna) < 0.02, coluna
    for coluna in ("vibracao_mm_s", "temperatura_c", "horas_desde_manutencao"):
        assert importancia(coluna) > 0.05, coluna


def test_calote_o_peso_acha_mais_calotes_e_perde_precisao():
    def mudanca(semente, medir):
        igual = rodar(CALOTE, modelos.LINEAR, semente)
        mais = rodar(CALOTE, modelos.LINEAR, semente, peso=MAIS_PESO)
        return medir(mais) - medir(igual)

    assert media(lambda s: mudanca(s, lambda r: acerto_da_classe(r, "calote"))) > 0.15
    assert media(lambda s: mudanca(s, lambda r: r["notas_teste"]["Recall"])) > 0.05
    assert media(lambda s: mudanca(s, lambda r: r["notas_teste"]["Precisão"])) < -0.05


@pytest.mark.parametrize("modo, aparece", [(treino.TEMPO, True), ("sorteio", False)])
def test_sorvete_o_chute_recente_so_aparece_pelo_tempo(modo, aparece):
    resultado = rodar(SORVETE, modelos.RANDOM_FOREST, 42, modo=modo)
    assert ("chute_recente" in resultado["reguas"]) is aparece
