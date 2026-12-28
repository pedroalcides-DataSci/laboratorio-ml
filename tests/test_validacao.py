import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import modelos, validacao
from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from laboratorio_ml.motor.validacao import (
    calcular_curva_aprendizado,
    interpretar_curva,
    validar_cruzado,
)
from tests.apoio import exemplo_com_alvo


def validar(tabela, tipo, modelo=modelos.RANDOM_FOREST, repeticoes=1):
    """Valida com poucas árvores, para o teste ser rápido."""
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelo) | {"numero_arvores": 20}
    return validar_cruzado(
        tabela, "alvo", colunas, tipo, modelo, parametros, 42, repeticoes
    )


def test_validacao_do_iris_tem_media_desvio_e_ganha_do_chute():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    resultado = validar(tabela, CLASSIFICACAO, repeticoes=2)
    assert resultado["dobras"] == 5
    assert resultado["avaliacoes"] == 10
    acuracia = resultado["notas_modelo"]["Acurácia"]
    assert acuracia["media"] > 0.9
    assert 0 <= acuracia["desvio"] < 0.1
    assert resultado["notas_referencia"]["Acurácia"]["media"] == pytest.approx(1 / 3)


def test_validacao_de_regressao_usa_as_notas_de_regressao():
    tabela = exemplo_com_alvo("Inventados (make_friedman1)").head(200)
    resultado = validar(tabela, REGRESSAO, modelos.XGBOOST)
    assert set(resultado["notas_modelo"]) == {"MAE", "RMSE", "R²"}
    assert resultado["notas_modelo"]["R²"]["media"] > 0.5


def test_mais_repeticoes_fazem_mais_treinos_e_a_mesma_semente_repete():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    um = validar(tabela, CLASSIFICACAO, repeticoes=1)
    tres = validar(tabela, CLASSIFICACAO, repeticoes=3)
    assert (um["avaliacoes"], tres["avaliacoes"]) == (5, 15)
    assert validar(tabela, CLASSIFICACAO, repeticoes=3) == tres


def test_validacao_avisa_o_progresso_do_zero_ao_total():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelos.ARVORE_DECISAO)
    avisos = []
    validar_cruzado(
        tabela,
        "alvo",
        colunas,
        CLASSIFICACAO,
        modelos.ARVORE_DECISAO,
        parametros,
        42,
        2,
        progresso=lambda feitos, total: avisos.append((feitos, total)),
    )
    # 5 dobras × 2 sorteios = 10 treinos: avisa antes de cada um e no fim.
    assert avisos == [(posicao, 10) for posicao in range(11)]


def test_classe_rara_diminui_o_numero_de_dobras():
    tabela = pd.DataFrame({"x": range(30), "alvo": ["a"] * 27 + ["b"] * 3})
    assert validar(tabela, CLASSIFICACAO)["dobras"] == 3


def test_validar_o_proprio_chute_da_notas_iguais():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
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


def calcular_curva(tabela, tipo, modelo=modelos.ARVORE_DECISAO, **mudancas):
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelo) | mudancas
    return calcular_curva_aprendizado(
        tabela, "alvo", colunas, tipo, modelo, parametros, 42
    )


def test_curva_de_aprendizado_tem_cinco_tamanhos_crescentes_e_notas():
    # O Iris vem ordenado por espécie: sem embaralhar, os primeiros treinos teriam 1 classe.
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    # Sem limite, a árvore decora o treino (nota 1,0): é o que o teste confere.
    curva = calcular_curva(
        tabela, CLASSIFICACAO, profundidade_maxima=0, minimo_por_folha=1
    )
    assert len(curva) == 5
    assert curva["Exemplos de treino"].is_monotonic_increasing
    assert curva["Exemplos de treino"].iloc[-1] == 120  # 4/5 de 150 (5 dobras)
    assert curva["Treino"].iloc[-1] == pytest.approx(1.0)
    assert curva["Validação"].iloc[-1] > 0.85
    assert curva["Validação"].iloc[0] <= curva["Validação"].iloc[-1]


def test_curva_de_regressao_usa_r2():
    tabela = exemplo_com_alvo("Inventados (make_friedman1)").head(200)
    curva = calcular_curva(tabela, REGRESSAO, modelos.KNN, vizinhos=5)
    assert curva["Validação"].iloc[-1] > 0.3


def test_curva_com_knn_pedindo_mais_vizinhos_que_o_menor_treino_gera_erro():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    with pytest.raises(ErroLaboratorio, match="vizinhos"):
        calcular_curva(tabela, CLASSIFICACAO, modelos.KNN, vizinhos=50)


def test_curva_com_poucos_dados_ou_classe_impossivel_gera_erro_claro():
    tabela = pd.DataFrame({"x": range(20), "alvo": ["a"] * 19 + ["b"]})
    with pytest.raises(ErroLaboratorio, match="só aparece 1 vez"):
        calcular_curva(tabela, CLASSIFICACAO)


def test_curva_traz_a_nota_do_chute_e_o_modelo_fica_acima_dele():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    curva = calcular_curva(tabela, CLASSIFICACAO)
    assert curva["Chute"].between(0, 1).all()
    assert (curva["Validação"] > curva["Chute"] + 0.3).all()


def test_modelo_sem_sinal_recebe_a_frase_do_chute_e_nao_generaliza_bem():
    # Sem relação entre colunas e alvo, a árvore só repete a classe comum, como o chute.
    azar = np.random.default_rng(3)
    tabela = pd.DataFrame(
        {
            "ruido": azar.normal(size=600),
            "alvo": azar.choice(["a", "b"], size=600, p=[0.9, 0.1]),
        }
    )
    curva = calcular_curva(tabela, CLASSIFICACAO, profundidade_maxima=1)
    frases = interpretar_curva(curva)
    assert "quase não passa do chute" in frases[0]
    assert not any("generaliza bem" in frase for frase in frases)


def curva_de(treino, validacao, chute=None):
    curva = pd.DataFrame({"Treino": treino, "Validação": validacao})
    if chute is not None:
        curva["Chute"] = chute
    return curva


def test_frase_do_chute_vem_antes_das_outras_e_curva_antiga_sem_chute_nao_quebra():
    colada = curva_de([0.95, 0.95], [0.5, 0.52], chute=[0.49, 0.5])
    assert "quase não passa do chute" in interpretar_curva(colada)[0]
    acima = curva_de([0.95, 0.95], [0.9, 0.92], chute=[0.5, 0.5])
    assert "generaliza bem" in interpretar_curva(acima)[0]
    assert "generaliza bem" in interpretar_curva(curva_de([0.95, 0.95], [0.9, 0.92]))[0]


def test_interpretacao_sobreajuste_simples_demais_e_boa():
    sobreajuste = curva_de([1.0, 1.0], [0.7, 0.72])
    assert "decorou" in interpretar_curva(sobreajuste)[0]
    simples = curva_de([0.6, 0.6], [0.55, 0.56])
    assert "simples demais" in interpretar_curva(simples)[0]
    boa = curva_de([0.95, 0.95], [0.9, 0.92])
    assert "generaliza bem" in interpretar_curva(boa)[0]


def test_interpretacao_diz_se_a_validacao_ainda_sobe():
    sobe = interpretar_curva(curva_de([1.0, 1.0], [0.6, 0.8]))
    assert "ainda sobe" in sobe[1]
    parou = interpretar_curva(curva_de([1.0, 1.0], [0.8, 0.8]))
    assert "parou de subir" in parou[1]


def test_na_regressao_r2_de_0_6_nas_duas_linhas_nao_e_baixo():
    curva = curva_de([0.62, 0.62], [0.6, 0.6])
    assert "generaliza bem" in interpretar_curva(curva, REGRESSAO)[0]
    assert "simples demais" in interpretar_curva(curva, CLASSIFICACAO)[0]


# --- Validação, curva e busca pelo tempo ---

NO_TEMPO = {"modo": "tempo", "coluna": ""}


def tabela_com_tendencia(linhas=120):
    """O alvo sobe com o tempo: sortear "cola" o futuro no passado e engana o teste."""
    return pd.DataFrame(
        {"x": np.arange(linhas, dtype=float), "alvo": np.arange(linhas, dtype=float)}
    )


def validar_regressao(tabela, divisao=None, repeticoes=1, progresso=None):
    parametros = modelos.parametros_padrao(modelos.RANDOM_FOREST) | {
        "numero_arvores": 10
    }
    return validar_cruzado(
        tabela,
        "alvo",
        ["x"],
        REGRESSAO,
        modelos.RANDOM_FOREST,
        parametros,
        42,
        repeticoes,
        divisao=divisao,
        progresso=progresso,
    )


def test_validacao_no_tempo_e_mais_dura_que_a_sorteada_numa_tendencia():
    tabela = tabela_com_tendencia()
    sorteada = validar_regressao(tabela)["notas_modelo"]["R²"]["media"]
    no_tempo = validar_regressao(tabela, NO_TEMPO)["notas_modelo"]["R²"]["media"]
    assert sorteada > 0.9
    assert no_tempo < 0.5  # a floresta não prevê além do que viu


def test_validacao_no_tempo_nao_repete_sorteio_e_conta_as_janelas():
    passos = []
    resultado = validar_regressao(
        tabela_com_tendencia(),
        NO_TEMPO,
        repeticoes=3,
        progresso=lambda feitos, total: passos.append((feitos, total)),
    )
    assert resultado["no_tempo"] is True
    assert resultado["repeticoes"] == 1
    assert resultado["avaliacoes"] == resultado["dobras"] == 5
    assert passos[0] == (0, 5) and passos[-1] == (5, 5)
    assert validar_regressao(tabela_com_tendencia())["no_tempo"] is False


def test_janelas_do_tempo_sempre_treinam_com_o_passado():
    divisor = validacao._criar_divisor(REGRESSAO, 5, 1, 42, True)
    for treino, teste in divisor.split(np.zeros((60, 1))):
        assert treino.max() < teste.min()


def test_validacao_no_tempo_com_classe_que_so_aparece_no_futuro_gera_erro():
    tabela = pd.DataFrame({"x": range(40), "alvo": ["a"] * 30 + ["b"] * 10})
    parametros = modelos.parametros_padrao(modelos.ARVORE_DECISAO)
    with pytest.raises(ErroLaboratorio, match='"b" ainda não aparece na janela 1'):
        validar_cruzado(
            tabela,
            "alvo",
            ["x"],
            CLASSIFICACAO,
            modelos.ARVORE_DECISAO,
            parametros,
            42,
            1,
            divisao=NO_TEMPO,
        )


def test_curva_no_tempo_usa_uma_divisao_so_e_nao_tem_faixa():
    tabela = tabela_com_tendencia(100)
    parametros = modelos.parametros_padrao(modelos.RANDOM_FOREST) | {
        "numero_arvores": 10
    }
    curva = calcular_curva_aprendizado(
        tabela,
        "alvo",
        ["x"],
        REGRESSAO,
        modelos.RANDOM_FOREST,
        parametros,
        42,
        divisao=NO_TEMPO,
    )
    assert len(curva) == 5
    assert curva["Exemplos de treino"].is_monotonic_increasing
    assert curva["Exemplos de treino"].iloc[-1] == 80  # 100 linhas, 20 no teste
    assert (curva["Validação (desvio)"] == 0).all()
    assert {"Treino", "Validação", "Chute"} <= set(curva.columns)


def test_validacao_com_knn_grande_demais_para_a_janela_diz_quantas_linhas_ha():
    parametros = modelos.parametros_padrao(modelos.KNN) | {"vizinhos": 25}
    with pytest.raises(ErroLaboratorio) as erro:
        validar_cruzado(
            tabela_com_tendencia(60),
            "alvo",
            ["x"],
            REGRESSAO,
            modelos.KNN,
            parametros,
            42,
            1,
            divisao=NO_TEMPO,
        )
    frase = str(erro.value)
    assert "a janela 1 de 5" in frase and "só 10 linhas" in frase
    # Sem busca não há treino separado: o total são os dados todos.
    assert "os dados todos têm 60" in frase


@pytest.mark.parametrize(("divisao", "linhas_do_menor"), [(None, 16), (NO_TEMPO, 16)])
def test_curva_com_knn_grande_demais_diz_que_o_problema_e_o_menor_tamanho(
    divisao, linhas_do_menor
):
    parametros = modelos.parametros_padrao(modelos.KNN) | {"vizinhos": 50}
    with pytest.raises(ErroLaboratorio) as erro:
        calcular_curva_aprendizado(
            tabela_com_tendencia(100),
            "alvo",
            ["x"],
            REGRESSAO,
            modelos.KNN,
            parametros,
            42,
            divisao=divisao,
        )
    frase = str(erro.value)
    assert "o menor tamanho da curva de aprendizado" in frase
    assert f"só {linhas_do_menor} linhas" in frase
    assert "os dados todos têm 100" in frase


@pytest.mark.parametrize(
    ("linhas", "divisao", "janelas"),
    [(10, NO_TEMPO, 4), (11, NO_TEMPO, 4), (12, NO_TEMPO, 5), (10, None, 5)],
)
def test_regressao_com_poucas_linhas_nao_testa_uma_linha_so(linhas, divisao, janelas):
    # O R² não existe com uma linha: cada parte testada precisa de pelo menos duas.
    resultado = validar_regressao(tabela_com_tendencia(linhas), divisao)
    assert resultado["dobras"] == janelas
    assert not np.isnan(resultado["notas_modelo"]["R²"]["media"])


@pytest.mark.parametrize("validacao_da_curva", [[0.3, -5.0], [0.3, -5.0, -5.0]])
def test_curva_que_cai_nao_diz_que_parou_de_subir(validacao_da_curva):
    treino_da_curva = [1.0] * len(validacao_da_curva)
    frases = interpretar_curva(curva_de(treino_da_curva, validacao_da_curva), REGRESSAO)
    assert "caiu" in frases[1]
    assert "parou de subir" not in frases[1]


def test_validacao_explica_o_numero_gigante():
    x = np.arange(60, dtype=float)
    tabela = pd.DataFrame({"massa": np.where(x == 5, 9e99, x), "alvo": x * 2})
    parametros = modelos.parametros_padrao(modelos.ARVORE_DECISAO)
    escolhas = (REGRESSAO, modelos.ARVORE_DECISAO, parametros, 42, 1)
    with pytest.raises(ErroLaboratorio, match="como os de: massa"):
        validar_cruzado(tabela, "alvo", ["massa"], *escolhas)
