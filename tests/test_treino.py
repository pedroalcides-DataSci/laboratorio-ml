import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import modelos, preparacao, reguas, treino
from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from laboratorio_ml.motor.treino import treinar_modelo
from tests.apoio import exemplo_com_alvo

MODELOS = [modelos.RANDOM_FOREST, modelos.XGBOOST]


def treinar(tabela, tipo, modelo=modelos.RANDOM_FOREST, colunas=None, teste=0.2):
    """Treina com poucas árvores, para os testes serem rápidos."""
    if colunas is None:
        colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelo) | {"numero_arvores": 20}
    return treinar_modelo(tabela, "alvo", colunas, tipo, modelo, parametros, teste, 42)


def criar_tabela_baguncada(linhas=60):
    """Tabela com vazios, texto, verdadeiro/falso, infinito e coluna toda vazia."""
    tabela = pd.DataFrame(
        {
            "numero": np.arange(linhas, dtype=float),
            "cidade": ["A", "B", None] * (linhas // 3),
            "ativo": [True, False] * (linhas // 2),
            "vazia": np.nan,
            "alvo": ["sim", "não"] * (linhas // 2),
        }
    )
    tabela.loc[3, "numero"] = np.nan
    tabela.loc[4, "numero"] = np.inf
    return tabela


@pytest.mark.parametrize("modelo", MODELOS)
def test_classificacao_acerta_o_iris(modelo):
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    resultado = treinar(tabela, CLASSIFICACAO, modelo)
    assert resultado["notas_teste"]["Acurácia"] > 0.85
    assert resultado["matriz_confusao"].to_numpy().sum() == 30
    assert resultado["matriz_confusao"].index.tolist() == [
        "setosa",
        "versicolor",
        "virginica",
    ]


@pytest.mark.parametrize("modelo", MODELOS)
def test_regressao_aprende_os_dados_inventados(modelo):
    tabela = exemplo_com_alvo("Inventados (make_friedman1)")
    resultado = treinar(tabela, REGRESSAO, modelo)
    assert resultado["notas_teste"]["R²"] > 0.6
    assert len(resultado["previsoes"]) == 200
    # Só as 5 primeiras colunas influenciam o alvo.
    assert set(resultado["importancia"].index[:4]) <= {
        f"coluna_{i}" for i in range(1, 6)
    }


@pytest.mark.parametrize("modelo", MODELOS)
def test_tabela_baguncada_treina_e_resume_importancia_por_coluna(modelo):
    tabela = criar_tabela_baguncada()
    tabela.loc[0, "alvo"] = None
    resultado = treinar(tabela, CLASSIFICACAO, modelo)
    assert resultado["linhas_removidas"] == 1
    assert resultado["linhas_usadas"] == 59
    assert set(resultado["importancia"].index) == {"numero", "cidade", "ativo", "vazia"}
    # Coluna toda vazia não informa nada: embaralhar não muda a nota.
    assert resultado["importancia"]["vazia"] == pytest.approx(0)


@pytest.mark.parametrize("modelo", MODELOS)
def test_categoria_que_so_existe_no_teste_nao_quebra(modelo):
    tabela = criar_tabela_baguncada()
    # Cada linha tem um texto só dela: o teste sempre terá categorias novas.
    tabela["cidade"] = [f"cidade {i}" for i in range(len(tabela))]
    assert treinar(tabela, CLASSIFICACAO, modelo)["notas_teste"]


@pytest.mark.parametrize("modelo", MODELOS)
def test_classes_numericas_que_nao_comecam_em_zero(modelo):
    tabela = pd.DataFrame({"x": range(40), "alvo": [3, 7] * 20})
    resultado = treinar(tabela, CLASSIFICACAO, modelo)
    assert resultado["matriz_confusao"].index.tolist() == ["3", "7"]


def test_mesma_semente_repete_o_resultado():
    tabela = exemplo_com_alvo("Demanda de sorvete (vendas por dia)")
    primeiro, segundo = (treinar(tabela, REGRESSAO) for _ in range(2))
    assert primeiro["notas_teste"] == pytest.approx(segundo["notas_teste"])


def test_nao_altera_a_tabela_original():
    tabela = criar_tabela_baguncada()
    copia = tabela.copy()
    treinar(tabela, CLASSIFICACAO)
    pd.testing.assert_frame_equal(tabela, copia)


@pytest.mark.parametrize(
    ("alvo", "tipo", "colunas", "trecho"),
    [
        (["a"] * 20, CLASSIFICACAO, None, "uma classe"),
        (["a"] * 19 + ["b"], CLASSIFICACAO, None, "só aparece 1 vez"),
        (list("aabbccddeeffgghhiijj"), CLASSIFICACAO, None, "pequeno demais"),
        (["a", "b"] * 10, REGRESSAO, None, "coluna de números"),
        (["a", "b"] * 10, CLASSIFICACAO, [], "pelo menos uma coluna"),
        (["a", "b"] * 10, CLASSIFICACAO, ["x", "alvo"], "não pode estar"),
        (["a", "b"] + [None] * 18, CLASSIFICACAO, None, "linhas com o alvo"),
    ],
)
def test_problemas_esperados_geram_mensagem_clara(alvo, tipo, colunas, trecho):
    tabela = pd.DataFrame({"x": range(20), "alvo": alvo})
    with pytest.raises(ErroLaboratorio, match=trecho):
        treinar(tabela, tipo, colunas=colunas)


def test_chute_de_classificacao_acerta_so_a_classe_mais_comum():
    tabela = pd.DataFrame({"x": range(50), "alvo": ["a"] * 40 + ["b"] * 10})
    resultado = treinar(tabela, CLASSIFICACAO, modelos.REFERENCIA)
    assert resultado["notas_teste"]["Acurácia"] == pytest.approx(0.8)
    assert resultado["notas_teste"]["Recall"] == pytest.approx(0.5)
    assert resultado["importancia"].empty


def test_chute_de_regressao_preve_a_media_e_tem_r2_proximo_de_zero():
    tabela = exemplo_com_alvo("Inventados (make_friedman1)")
    resultado = treinar(tabela, REGRESSAO, modelos.REFERENCIA)
    assert abs(resultado["notas_teste"]["R²"]) < 0.05
    assert resultado["previsoes"]["Previsto"].nunique() == 1


@pytest.mark.parametrize("modelo", MODELOS)
def test_modelo_de_verdade_ganha_do_chute_e_guarda_as_notas_dele(modelo):
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    resultado = treinar(tabela, CLASSIFICACAO, modelo)
    assert resultado["notas_referencia"]["Acurácia"] == pytest.approx(1 / 3)
    assert (
        resultado["notas_teste"]["Acurácia"] > resultado["notas_referencia"]["Acurácia"]
    )


def test_notas_do_chute_usam_o_mesmo_teste_do_modelo():
    tabela = exemplo_com_alvo("Demanda de sorvete (vendas por dia)")
    modelo = treinar(tabela, REGRESSAO)
    so_chute = treinar(tabela, REGRESSAO, modelos.REFERENCIA)
    assert modelo["notas_referencia"] == pytest.approx(so_chute["notas_teste"])
    assert so_chute["notas_referencia"] == so_chute["notas_teste"]


NOVOS_MODELOS = [modelos.ARVORE_DECISAO, modelos.LINEAR, modelos.KNN]


@pytest.mark.parametrize("modelo", NOVOS_MODELOS)
def test_novos_modelos_acertam_o_iris_e_ganham_do_chute(modelo):
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    resultado = treinar(tabela, CLASSIFICACAO, modelo)
    assert resultado["notas_teste"]["Acurácia"] > 0.85
    assert (
        resultado["notas_teste"]["Acurácia"] > resultado["notas_referencia"]["Acurácia"]
    )
    assert resultado["matriz_confusao"].to_numpy().sum() == 30


def test_arvore_nasce_com_limite_e_sem_limite_decora_o_treino():
    padrao = modelos.parametros_padrao(modelos.ARVORE_DECISAO)
    assert (padrao["profundidade_maxima"], padrao["minimo_por_folha"]) == (5, 5)

    tabela = exemplo_com_alvo("Calote no crédito (pedidos de empréstimo)")
    colunas = [c for c in tabela.columns if c != "alvo"]
    sem_limite = padrao | {"profundidade_maxima": 0, "minimo_por_folha": 1}

    def nota_de_treino(parametros):
        resultado = treinar_modelo(
            tabela,
            "alvo",
            colunas,
            CLASSIFICACAO,
            modelos.ARVORE_DECISAO,
            parametros,
            0.2,
            42,
        )
        return resultado["notas_treino"]["Acurácia"]

    assert nota_de_treino(sem_limite) == pytest.approx(1.0)
    assert nota_de_treino(padrao) < 0.99


@pytest.mark.parametrize("modelo", NOVOS_MODELOS)
def test_novos_modelos_fazem_regressao(modelo):
    tabela = exemplo_com_alvo("Demanda de sorvete (vendas por dia)")
    resultado = treinar(tabela, REGRESSAO, modelo)
    assert set(resultado["notas_teste"]) == {"MAE", "RMSE", "R²"}
    assert len(resultado["previsoes"]) == 146  # 20% de 730


@pytest.mark.parametrize("modelo", NOVOS_MODELOS)
def test_novos_modelos_aceitam_tabela_baguncada(modelo):
    tabela = criar_tabela_baguncada()
    assert treinar(tabela, CLASSIFICACAO, modelo)["notas_teste"]


def test_escala_dos_numeros_melhora_muito_o_knn_no_vinho():
    tabela = exemplo_com_alvo("Wine (tipos de vinho)")
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelos.KNN)

    def acuracia(escala):
        escolha = preparacao.PADRAO_NOVO | {"escala": escala}
        resultado = treinar_modelo(
            tabela,
            "alvo",
            colunas,
            CLASSIFICACAO,
            modelos.KNN,
            parametros,
            0.2,
            42,
            escolha,
        )
        return resultado["notas_teste"]["Acurácia"]

    assert acuracia("padronizar") > acuracia("nenhuma") + 0.1


def test_knn_com_mais_vizinhos_do_que_linhas_de_treino_gera_mensagem_clara():
    tabela = pd.DataFrame({"x": range(20), "alvo": ["a", "b"] * 10})
    parametros = modelos.parametros_padrao(modelos.KNN) | {"vizinhos": 40}
    with pytest.raises(ErroLaboratorio, match="pede 40 vizinhos"):
        treinar_modelo(
            tabela, "alvo", ["x"], CLASSIFICACAO, modelos.KNN, parametros, 0.2, 42
        )


def test_modelo_linear_que_nao_converge_avisa_em_vez_de_calar():
    tabela = exemplo_com_alvo("Wine (tipos de vinho)")
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelos.LINEAR)
    sem_escala = preparacao.PADRAO_NOVO | {"escala": "nenhuma"}
    resultado = treinar_modelo(
        tabela,
        "alvo",
        colunas,
        CLASSIFICACAO,
        modelos.LINEAR,
        parametros,
        0.2,
        42,
        sem_escala,
    )
    assert "não convergiu" in resultado["avisos"][0]
    com_escala = treinar_modelo(
        tabela, "alvo", colunas, CLASSIFICACAO, modelos.LINEAR, parametros, 0.2, 42
    )
    assert com_escala["avisos"] == []


TODOS_OS_MODELOS_COM_RANKING = [
    modelos.RANDOM_FOREST,
    modelos.XGBOOST,
    modelos.ARVORE_DECISAO,
    modelos.LINEAR,
    modelos.KNN,
]


@pytest.mark.parametrize("modelo", TODOS_OS_MODELOS_COM_RANKING)
def test_importancia_por_permutacao_acha_a_coluna_que_importa_em_qualquer_modelo(
    modelo,
):
    rng = np.random.default_rng(1)
    util = rng.normal(size=200)
    tabela = pd.DataFrame(
        {
            "util": util,
            "ruido": rng.normal(size=200),
            "alvo": np.where(util > 0, "sim", "não"),
        }
    )
    importancia = treinar(tabela, CLASSIFICACAO, modelo)["importancia"]
    assert importancia.index[0] == "util"
    assert importancia["util"] > 0.2
    assert importancia["ruido"] < importancia["util"] / 2


def test_importancia_diz_qual_nota_esta_caindo():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    assert treinar(tabela, CLASSIFICACAO)["medida_importancia"] == "F1"
    tabela = exemplo_com_alvo("Demanda de sorvete (vendas por dia)")
    assert treinar(tabela, REGRESSAO)["medida_importancia"] == "R²"


def test_importancia_por_f1_enxerga_coluna_util_quando_a_classe_e_rara():
    # No Calote só 10% dão calote: pela acurácia, o score_credito parecia inútil.
    tabela = exemplo_com_alvo("Calote no crédito (pedidos de empréstimo)")
    resultado = treinar(tabela, CLASSIFICACAO)
    assert resultado["importancia"]["score_credito"] > 0.02
    assert (resultado["importancia_desvio"] >= 0).all()
    assert list(resultado["importancia_desvio"].index) == list(
        resultado["importancia"].index
    )


def test_importancia_repete_com_a_mesma_semente():
    tabela = exemplo_com_alvo("Demanda de sorvete (vendas por dia)")
    primeiro, segundo = (treinar(tabela, REGRESSAO)["importancia"] for _ in range(2))
    pd.testing.assert_series_equal(primeiro, segundo)


def test_importancia_usa_amostra_quando_o_teste_e_grande(monkeypatch):
    monkeypatch.setattr(treino, "MAXIMO_LINHAS_IMPORTANCIA", 20)
    tabela = exemplo_com_alvo("Inventados (make_friedman1)")
    importancia = treinar(tabela, REGRESSAO)["importancia"]
    assert len(importancia) == 10


@pytest.mark.parametrize("modelo", MODELOS)
@pytest.mark.parametrize("limite", [0, 10**9], ids=["varios_nucleos", "um_nucleo"])
def test_importancia_devolve_o_modelo_com_todos_os_nucleos(monkeypatch, modelo, limite):
    # O modelo é salvo depois: ele não pode ficar preso em 1 núcleo pelo cálculo.
    monkeypatch.setattr(treino, "CELULAS_PARA_USAR_VARIOS_NUCLEOS", limite)
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    fluxo = treinar(tabela, CLASSIFICACAO, modelo)["fluxo"]
    assert fluxo.get_params()["modelo__n_jobs"] == -1


def test_chute_nao_tem_ranking_de_colunas():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    assert treinar(tabela, CLASSIFICACAO, modelos.REFERENCIA)["importancia"].empty


def test_roc_com_duas_classes_tem_uma_curva_e_auc_alto():
    tabela = exemplo_com_alvo("Demanda alta ou baixa (dias de uma loja)")
    curva = treinar(tabela, CLASSIFICACAO)["curva_roc"]
    assert curva["Classe"].nunique() == 1
    assert curva["AUC"].iloc[0] > 0.8
    # A curva sai de (0, 0) e chega em (1, 1).
    assert curva.iloc[0][["Falsos positivos", "Verdadeiros positivos"]].tolist() == [
        0,
        0,
    ]
    assert curva.iloc[-1][["Falsos positivos", "Verdadeiros positivos"]].tolist() == [
        1,
        1,
    ]


@pytest.mark.parametrize("modelo", [*MODELOS, *NOVOS_MODELOS])
def test_roc_com_tres_classes_tem_uma_curva_por_classe(modelo):
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    curva = treinar(tabela, CLASSIFICACAO, modelo)["curva_roc"]
    assert curva["Classe"].unique().tolist() == ["setosa", "versicolor", "virginica"]
    assert (curva.groupby("Classe")["AUC"].first() > 0.9).all()


def test_roc_do_chute_fica_na_diagonal():
    tabela = exemplo_com_alvo("Demanda alta ou baixa (dias de uma loja)")
    curva = treinar(tabela, CLASSIFICACAO, modelos.REFERENCIA)["curva_roc"]
    assert curva["AUC"].iloc[0] == pytest.approx(0.5)


def test_regressao_nao_tem_curva_roc():
    tabela = exemplo_com_alvo("Demanda de sorvete (vendas por dia)")
    assert "curva_roc" not in treinar(tabela, REGRESSAO)


def avisos_com(modelo, treino_f1, teste_f1, chute_f1, tipo=CLASSIFICACAO, nome="F1"):
    return treino.avisos_do_resultado(
        modelo,
        tipo,
        {nome: treino_f1},
        {nome: teste_f1},
        {nome: chute_f1},
    )


def test_aviso_quando_o_modelo_empata_ou_perde_para_o_chute():
    empate = avisos_com(modelos.XGBOOST, 0.5, 0.5, 0.5)
    assert "não passou do chute" in empate[0]
    assert avisos_com(modelos.XGBOOST, 0.5, 0.505, 0.5)  # ganhou por quase nada
    assert avisos_com(modelos.XGBOOST, 0.5, 0.4, 0.5)
    assert avisos_com(modelos.XGBOOST, 0.7, 0.7, 0.5) == []


def test_aviso_de_treino_muito_acima_do_teste_muda_o_texto_na_floresta():
    comum = avisos_com(modelos.ARVORE_DECISAO, 1.0, 0.7, 0.4)
    assert "decorado" in comum[0] and "Random Forest" not in comum[0]
    floresta = avisos_com(modelos.RANDOM_FOREST, 1.0, 0.7, 0.4)
    assert "Random Forest isso é comum" in floresta[0]
    assert avisos_com(modelos.ARVORE_DECISAO, 0.8, 0.7, 0.4) == []


def test_avisos_da_regressao_usam_o_r2_e_o_proprio_chute_nao_avisa():
    avisos = avisos_com(modelos.LINEAR, 0.9, 0.2, 0.0, REGRESSAO, "R²")
    assert len(avisos) == 1 and "R²" in avisos[0]
    assert avisos_com(modelos.REFERENCIA, 0.0, 0.0, 0.0) == []


def test_modelo_sem_sinal_recebe_o_aviso_de_chute_no_resultado():
    azar = np.random.default_rng(3)
    tabela = pd.DataFrame(
        {
            "ruido": azar.normal(size=600),
            "alvo": azar.choice(["a", "b"], size=600, p=[0.9, 0.1]),
        }
    )
    parametros = {"profundidade_maxima": 1, "minimo_por_folha": 5}
    resultado = treinar_modelo(
        tabela,
        "alvo",
        ["ruido"],
        CLASSIFICACAO,
        modelos.ARVORE_DECISAO,
        parametros,
        0.2,
        42,
    )
    assert any("não passou do chute" in aviso for aviso in resultado["avisos"])


def test_modelo_bom_nao_recebe_aviso_de_chute():
    tabela = exemplo_com_alvo("Iris (espécies de flores)")
    resultado = treinar(tabela, CLASSIFICACAO, modelos.XGBOOST)
    assert not any("não passou do chute" in aviso for aviso in resultado["avisos"])


MAIS_PESO = "Mais peso para a classe rara"
MODELOS_COM_PESO = [
    modelos.RANDOM_FOREST,
    modelos.XGBOOST,
    modelos.ARVORE_DECISAO,
    modelos.LINEAR,
]


def treinar_calote(modelo, peso):
    tabela = exemplo_com_alvo("Calote no crédito (pedidos de empréstimo)")
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelo) | {"peso_das_classes": peso}
    if "numero_arvores" in parametros:
        parametros["numero_arvores"] = 40
    return treinar_modelo(
        tabela, "alvo", colunas, CLASSIFICACAO, modelo, parametros, 0.2, 42
    )


@pytest.mark.parametrize("modelo", MODELOS_COM_PESO)
def test_mais_peso_para_a_classe_rara_faz_o_recall_subir(modelo):
    igual = treinar_calote(modelo, "Igual para todas")["notas_teste"]
    com_peso = treinar_calote(modelo, MAIS_PESO)["notas_teste"]
    assert com_peso["Recall"] > igual["Recall"]
    assert com_peso["Precisão"] < igual["Precisão"]  # o preço: mais alarmes falsos


@pytest.mark.parametrize("modelo", [modelos.RANDOM_FOREST, modelos.ARVORE_DECISAO])
def test_peso_vai_para_o_class_weight_do_modelo(modelo):
    padrao = modelos.parametros_padrao(modelo)
    sem = modelos.criar_modelo(modelo, CLASSIFICACAO, padrao, 1)
    com = modelos.criar_modelo(
        modelo, CLASSIFICACAO, padrao | {"peso_das_classes": MAIS_PESO}, 1
    )
    assert sem.class_weight is None
    assert com.class_weight == "balanced"


def test_xgboost_com_peso_usa_a_versao_balanceada_e_sem_peso_a_normal():
    padrao = modelos.parametros_padrao(modelos.XGBOOST)
    sem = modelos.criar_modelo(modelos.XGBOOST, CLASSIFICACAO, padrao, 1)
    com = modelos.criar_modelo(
        modelos.XGBOOST, CLASSIFICACAO, padrao | {"peso_das_classes": MAIS_PESO}, 1
    )
    assert type(sem).__name__ == "XGBClassifier"
    assert isinstance(com, modelos.XGBClassifierBalanceado)


def test_xgboost_balanceado_sobrevive_a_clone_pickle_validacao_e_curva():
    import pickle

    from sklearn.base import clone

    from laboratorio_ml.motor.validacao import (
        calcular_curva_aprendizado,
        validar_cruzado,
    )

    tabela = exemplo_com_alvo("Calote no crédito (pedidos de empréstimo)").head(600)
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelos.XGBOOST) | {
        "peso_das_classes": MAIS_PESO,
        "numero_arvores": 20,
    }
    resultado = treinar_modelo(
        tabela, "alvo", colunas, CLASSIFICACAO, modelos.XGBOOST, parametros, 0.2, 42
    )
    modelo = resultado["fluxo"].named_steps["modelo"]
    assert isinstance(clone(modelo), modelos.XGBClassifierBalanceado)
    reaberto = pickle.loads(pickle.dumps(resultado["fluxo"]))
    assert isinstance(reaberto.named_steps["modelo"], modelos.XGBClassifierBalanceado)
    validado = validar_cruzado(
        tabela, "alvo", colunas, CLASSIFICACAO, modelos.XGBOOST, parametros, 42, 1
    )
    assert validado["notas_modelo"]["F1"]["media"] > 0
    curva = calcular_curva_aprendizado(
        tabela, "alvo", colunas, CLASSIFICACAO, modelos.XGBOOST, parametros, 42
    )
    assert len(curva) >= 2


def test_peso_das_classes_so_vale_na_classificacao_e_experimento_antigo_continua():
    regressao = modelos.regras_do_modelo(modelos.RANDOM_FOREST, REGRESSAO)
    classificacao = modelos.regras_do_modelo(modelos.RANDOM_FOREST, CLASSIFICACAO)
    assert "peso_das_classes" not in regressao
    assert "peso_das_classes" in classificacao
    assert "peso_das_classes" not in modelos.regras_do_modelo(
        modelos.KNN, CLASSIFICACAO
    )
    antigo = {
        k: v
        for k, v in modelos.parametros_padrao(modelos.RANDOM_FOREST).items()
        if k != "peso_das_classes"
    }
    modelo = modelos.criar_modelo(modelos.RANDOM_FOREST, CLASSIFICACAO, antigo, 1)
    assert modelo.class_weight is None
    # Na regressão, a escolha é ignorada sem erro.
    com_chave = antigo | {"peso_das_classes": MAIS_PESO}
    criado = modelos.criar_modelo(modelos.RANDOM_FOREST, REGRESSAO, com_chave, 1)
    assert type(criado).__name__ == "RandomForestRegressor"


@pytest.mark.parametrize("tipo", [CLASSIFICACAO, REGRESSAO])
@pytest.mark.parametrize("so_na_lista", [False, True])
def test_modelo_desconhecido_gera_erro_claro_e_nao_vira_xgboost(
    monkeypatch, tipo, so_na_lista
):
    # Com os parâmetros do XGBoost: era assim que o nome errado passava sem erro.
    parametros = modelos.parametros_padrao(modelos.XGBOOST)
    if so_na_lista:  # alguém pôs o modelo na lista e esqueceu o criar_modelo
        regras = modelos.PARAMETROS[modelos.XGBOOST]
        monkeypatch.setitem(modelos.PARAMETROS, "Modelo inventado", regras)
    with pytest.raises(ErroLaboratorio, match='"Modelo inventado" não existe'):
        modelos.criar_modelo("Modelo inventado", tipo, parametros, 1)


def tabela_com_classes(**contagens):
    rotulos = [classe for classe, quantas in contagens.items() for _ in range(quantas)]
    return pd.DataFrame({"x": np.arange(len(rotulos), dtype=float), "alvo": rotulos})


def treinar_simples(tabela, tipo, teste=0.2):
    return treinar_modelo(
        tabela,
        "alvo",
        ["x"],
        tipo,
        modelos.ARVORE_DECISAO,
        modelos.parametros_padrao(modelos.ARVORE_DECISAO),
        teste,
        42,
    )


@pytest.mark.parametrize(
    ("contagens", "classe", "total"),
    [
        ({"A": 49, "B": 49, "C": 2}, "C", 2),
        ({"A": 98, "B": 2}, "B", 2),
    ],
)
def test_classe_rara_que_nao_cai_no_teste_gera_erro_claro(contagens, classe, total):
    tabela = tabela_com_classes(**contagens)
    with pytest.raises(ErroLaboratorio) as erro:
        treinar_simples(tabela, CLASSIFICACAO)
    mensagem = str(erro.value)
    assert f'"{classe}" tem só {total} exemplos e nenhum caiu no teste' in mensagem
    assert "aumente a parte usada no teste" in mensagem


def test_com_teste_maior_a_classe_rara_entra_e_o_app_avisa_das_poucas_linhas():
    tabela = tabela_com_classes(A=49, B=49, C=2)
    resultado = treinar_simples(tabela, CLASSIFICACAO, teste=0.4)
    assert resultado["matriz_confusao"].loc["C"].sum() == 1
    assert any('"C" (1)' in aviso for aviso in resultado["avisos"])


def test_aviso_de_poucas_linhas_no_teste_so_aparece_quando_faltam_linhas():
    suficiente = np.array([0] * 10 + [1] * 10)
    assert treino.avisos_do_teste(suficiente, CLASSIFICACAO, ["a", "b"]) == []
    poucas = np.array([0] * 10 + [1] * 3)
    (aviso,) = treino.avisos_do_teste(poucas, CLASSIFICACAO, ["a", "b"])
    assert '"b" (3)' in aviso and '"a"' not in aviso
    muitas = np.repeat(np.arange(6), 2)
    (aviso,) = treino.avisos_do_teste(muitas, CLASSIFICACAO, list("abcdef"))
    assert "e outras" in aviso
    assert treino.avisos_do_teste(np.arange(20.0), REGRESSAO, []) == []
    (aviso,) = treino.avisos_do_teste(np.arange(4.0), REGRESSAO, [])
    assert "só 4 linhas" in aviso


def test_regressao_com_uma_linha_no_teste_gera_erro_e_com_poucas_avisa():
    tabela = pd.DataFrame(
        {"x": np.arange(10.0), "alvo": np.arange(10.0) * 2 + np.sin(np.arange(10.0))}
    )
    with pytest.raises(ErroLaboratorio, match="O teste ficou com 1 linha"):
        treinar_simples(tabela, REGRESSAO, teste=0.1)
    resultado = treinar_simples(tabela, REGRESSAO, teste=0.2)
    assert any("O teste tem só 2 linhas" in aviso for aviso in resultado["avisos"])


def test_regressao_com_alvo_constante_gera_erro_em_vez_de_r2_perfeito():
    tabela = pd.DataFrame({"x": np.arange(30.0), "alvo": [7.0] * 30})
    with pytest.raises(ErroLaboratorio, match="valor só"):
        treinar_simples(tabela, REGRESSAO)


# --- Separar treino e teste pelo tempo ---

NO_TEMPO = {"modo": treino.TEMPO, "coluna": treino.ORDEM_DO_ARQUIVO}


def tabela_com_datas(datas, linhas=20):
    """Tabela em que o número da linha (x) mostra a ordem certa do tempo."""
    return pd.DataFrame(
        {"data": datas, "x": range(linhas), "alvo": np.arange(linhas, dtype=float)}
    )


def treinar_no_tempo(tabela, divisao, colunas=("x",), teste=0.25):
    parametros = modelos.parametros_padrao(modelos.RANDOM_FOREST) | {
        "numero_arvores": 10
    }
    return treinar_modelo(
        tabela,
        "alvo",
        list(colunas),
        REGRESSAO,
        modelos.RANDOM_FOREST,
        parametros,
        teste,
        42,
        divisao=divisao,
    )


def test_no_tempo_pela_ordem_do_arquivo_o_teste_sao_as_ultimas_linhas():
    tabela = tabela_com_datas(["2024-01-01"] * 20)
    resultado = treinar_no_tempo(tabela, NO_TEMPO)
    # alvo = número da linha: o teste são as 5 últimas (15 a 19), em ordem
    assert resultado["previsoes"]["Real"].tolist() == [15.0, 16.0, 17.0, 18.0, 19.0]
    assert resultado["divisao"] == NO_TEMPO


def test_sorteio_continua_sorteando_e_guarda_a_divisao_padrao():
    tabela = tabela_com_datas(["2024-01-01"] * 20)
    resultado = treinar_no_tempo(tabela, None)
    assert resultado["previsoes"]["Real"].tolist() != [15.0, 16.0, 17.0, 18.0, 19.0]
    assert resultado["divisao"] == treino.DIVISAO_PADRAO


@pytest.mark.parametrize(
    "formato", ["%Y-%m-%d", "%d/%m/%Y"], ids=["ano-primeiro", "dia-primeiro"]
)
def test_coluna_de_data_embaralhada_e_ordenada_pelo_tempo(formato):
    datas = pd.date_range("2024-01-01", periods=20, freq="D")
    tabela = tabela_com_datas(datas.strftime(formato))
    embaralhada = tabela.sample(frac=1, random_state=1)
    divisao = {"modo": treino.TEMPO, "coluna": "data"}
    resultado = treinar_no_tempo(embaralhada, divisao)
    assert resultado["previsoes"]["Real"].tolist() == [15.0, 16.0, 17.0, 18.0, 19.0]


def test_coluna_de_numeros_tambem_ordena_o_tempo():
    tabela = tabela_com_datas(range(2000, 2020)).sample(frac=1, random_state=3)
    divisao = {"modo": treino.TEMPO, "coluna": "data"}
    resultado = treinar_no_tempo(tabela, divisao)
    assert resultado["previsoes"]["Real"].tolist() == [15.0, 16.0, 17.0, 18.0, 19.0]


def test_dia_e_mes_do_jeito_brasileiro_nao_viram_mes_e_dia():
    # 03/02/2024 (3 de fevereiro) vem antes de 04/02 e depois de 31/01
    datas = pd.Series(["04/02/2024", "31/01/2024", "03/02/2024"], name="data")
    lidas = treino.ler_ordem_do_tempo(datas)
    assert datas.iloc[np.argsort(lidas.to_numpy())].tolist() == [
        "31/01/2024",
        "03/02/2024",
        "04/02/2024",
    ]


def test_data_ilegivel_gera_mensagem_clara():
    datas = ["2024-01-01"] * 19 + ["ontem à tarde"]
    divisao = {"modo": treino.TEMPO, "coluna": "data"}
    with pytest.raises(ErroLaboratorio, match='1 valor.*"ontem à tarde"'):
        treinar_no_tempo(tabela_com_datas(datas), divisao)


def test_data_vazia_gera_mensagem_clara():
    datas = ["2024-01-01"] * 19 + [None]
    divisao = {"modo": treino.TEMPO, "coluna": "data"}
    with pytest.raises(ErroLaboratorio, match="por exemplo: vazio"):
        treinar_no_tempo(tabela_com_datas(datas), divisao)


def test_coluna_de_tempo_que_nao_existe_gera_mensagem_clara():
    divisao = {"modo": treino.TEMPO, "coluna": "quando"}
    with pytest.raises(ErroLaboratorio, match='"quando" não existe'):
        treinar_no_tempo(tabela_com_datas(["2024-01-01"] * 20), divisao)


def test_classe_que_so_aparece_no_futuro_gera_mensagem_clara():
    alvo = ["a"] * 14 + ["b"] * 6  # "b" só nas linhas mais recentes
    tabela = pd.DataFrame({"x": range(20), "alvo": alvo})
    padrao = modelos.parametros_padrao(modelos.RANDOM_FOREST)
    with pytest.raises(ErroLaboratorio, match='"b" só aparece nas linhas mais'):
        treinar_modelo(
            tabela,
            "alvo",
            ["x"],
            CLASSIFICACAO,
            modelos.RANDOM_FOREST,
            padrao,
            0.5,
            42,
            divisao=NO_TEMPO,
        )


def test_tirar_coluna_do_tempo_so_age_no_modo_tempo():
    colunas = ["data", "x"]
    divisao = {"modo": treino.TEMPO, "coluna": "data"}
    assert treino.tirar_coluna_do_tempo(colunas, divisao) == ["x"]
    assert treino.tirar_coluna_do_tempo(colunas, NO_TEMPO) == colunas
    assert treino.tirar_coluna_do_tempo(colunas, None) == colunas
    assert treino.tirar_coluna_do_tempo(colunas, treino.DIVISAO_PADRAO) == colunas


@pytest.mark.parametrize(
    "datas",
    [
        # Fusos diferentes na mesma coluna (acontece com o horário de verão).
        ["2024-01-01T23:30-02:00", "2024-01-02T00:00-03:00", "2024-01-01T00:00-03:00"],
        # Data com fuso junto com datas no jeito brasileiro, sem fuso.
        ["02/01/2024", "2024-01-03T00:00Z", "01/01/2024"],
    ],
    ids=["fusos-diferentes", "com-e-sem-fuso"],
)
def test_datas_com_fuso_misturado_sao_ordenadas_sem_erro_tecnico(datas):
    lidas = treino.ler_ordem_do_tempo(pd.Series(datas, name="data"))
    assert np.argsort(lidas.to_numpy()).tolist() == [2, 0, 1]


@pytest.mark.parametrize("americana", ["01/31/2024", "1-31-2024", "01.31.24 10:00"])
def test_data_no_jeito_americano_avisa_em_vez_de_ordenar_errado(americana):
    datas = pd.Series(["02/01/2024", americana], name="data")
    with pytest.raises(ErroLaboratorio, match="mês/dia/ano"):
        treino.ler_ordem_do_tempo(datas)


def test_classe_que_para_de_aparecer_nao_e_tratada_como_rara():
    # 300 linhas de "antiga" no começo: nenhuma sobra para o teste, que é o fim.
    tabela = pd.DataFrame(
        {"x": range(400), "alvo": ["antiga"] * 300 + ["nova", "outra"] * 50}
    )
    with pytest.raises(ErroLaboratorio) as erro:
        treinar_modelo(
            tabela,
            "alvo",
            ["x"],
            CLASSIFICACAO,
            modelos.ARVORE_DECISAO,
            modelos.parametros_padrao(modelos.ARVORE_DECISAO),
            0.2,
            42,
            divisao={"modo": treino.TEMPO, "coluna": ""},
        )
    frase = str(erro.value)
    assert '"antiga" não aparece nas linhas mais recentes' in frase
    assert "rara" not in frase and "tem só" not in frase


@pytest.mark.parametrize(
    ("teste", "chute", "trecho"),
    [
        (-4.97, -4.30, "é pior que a do chute"),
        (0.005, 0.0, "é igual ou quase igual à do chute"),
    ],
)
def test_aviso_do_chute_diz_quando_o_modelo_e_pior_e_nao_igual(teste, chute, trecho):
    avisos = treino.avisos_do_resultado(
        modelos.ARVORE_DECISAO, REGRESSAO, {"R²": 0.0}, {"R²": teste}, {"R²": chute}
    )
    assert trecho in avisos[0] and "não passou do chute" in avisos[0]


def test_resposta_do_chute_e_a_mesma_do_modelo_de_chute():
    tabela = pd.DataFrame({"x": range(60), "alvo": ["sim"] * 20 + ["não"] * 40})
    resultado = treino.treinar_modelo(
        tabela, "alvo", ["x"], CLASSIFICACAO, modelos.REFERENCIA, {}, 0.2, 1
    )
    assert resultado["reguas"]["chute"]["resposta"] == "não"
    previsto = resultado["fluxo"].predict(tabela[["x"]])
    assert set(previsto) == {resultado["classes"].index("não")}


def test_resposta_do_chute_na_regressao_e_a_media_so_do_treino():
    tabela = pd.DataFrame({"x": range(50), "alvo": [10.0] * 40 + [1000.0] * 10})
    resultado = treino.treinar_modelo(
        tabela,
        "alvo",
        ["x"],
        REGRESSAO,
        modelos.REFERENCIA,
        {},
        0.2,
        1,
        divisao={"modo": "tempo", "coluna": ""},
    )
    assert resultado["reguas"]["chute"]["resposta"] == 10.0


def tabela_que_sobe(linhas=100):
    return pd.DataFrame({"x": range(linhas), "alvo": [float(i) for i in range(linhas)]})


def treinar_pelo_tempo(tabela, modelo=modelos.ARVORE_DECISAO, tipo=REGRESSAO):
    return treino.treinar_modelo(
        tabela,
        "alvo",
        ["x"],
        tipo,
        modelo,
        modelos.parametros_padrao(modelo),
        0.2,
        1,
        divisao={"modo": "tempo", "coluna": ""},
    )


def test_chute_recente_usa_so_o_fim_do_treino():
    recente = treinar_pelo_tempo(tabela_que_sobe())["reguas"]["chute_recente"]
    # Treino: 0 a 79. As 16 últimas (1 em cada 5) vão de 64 a 79.
    assert recente["linhas"] == 16
    assert recente["resposta"] == 71.5
    # Teste: 80 a 99. O erro médio é a distância até 71,5.
    assert recente["notas"]["MAE"] == pytest.approx(18.0)


def test_chute_recente_nao_olha_o_teste():
    tabela = tabela_que_sobe()
    outra = tabela.copy()
    outra.loc[80:, "alvo"] = -500.0
    antes = treinar_pelo_tempo(tabela)["reguas"]["chute_recente"]
    depois = treinar_pelo_tempo(outra)["reguas"]["chute_recente"]
    assert depois["resposta"] == antes["resposta"]


def test_chute_recente_so_existe_na_regressao_pelo_tempo():
    tabela = tabela_que_sobe()
    sorteio = treinar(tabela, REGRESSAO, modelos.ARVORE_DECISAO)
    assert "chute_recente" not in sorteio["reguas"]
    classes = tabela.assign(alvo=["a", "b"] * 50)
    resultado = treinar_pelo_tempo(classes, tipo=CLASSIFICACAO)
    assert "chute_recente" not in resultado["reguas"]


def test_avisa_quando_o_modelo_passa_do_chute_mas_nao_do_recente():
    reguas = {"chute_recente": {"linhas": 16, "notas": {"R²": 0.5}}}
    avisar = treino.avisos_das_reguas
    notas = lambda valor: {"R²": valor}
    (aviso,) = avisar("m", {}, REGRESSAO, notas(0.4), notas(-1.0), reguas)
    assert "chute recente" in aviso and "16 linhas" in aviso
    assert avisar("m", {}, REGRESSAO, notas(0.9), notas(-1.0), reguas) == []
    # Quem não passa do chute comum já recebe o outro aviso.
    assert avisar("m", {}, REGRESSAO, notas(-1.0), notas(-1.0), reguas) == []


def test_arvore_pequena_tem_no_maximo_3_perguntas_e_a_regra_concorda_com_ela():
    for exemplo, tipo in [
        ("Calote no crédito (pedidos de empréstimo)", CLASSIFICACAO),
        ("Preço de imóveis (anúncios de venda)", REGRESSAO),
    ]:
        tabela = exemplo_com_alvo(exemplo)
        colunas = [c for c in tabela.columns if c != "alvo"]
        entradas, saidas, classes, _ = treino.preparar_dados(
            tabela, "alvo", colunas, tipo
        )
        fluxo = treino.criar_fluxo(
            entradas,
            modelos.ARVORE_DECISAO,
            tipo,
            reguas.PARAMETROS_DA_ARVORE_PEQUENA,
            0,
            preparacao.PADRAO_SEM_ESCALA,
        ).fit(entradas, saidas)
        regra = reguas.extrair_regra(fluxo, classes, entradas)
        previsto = fluxo.predict(entradas)
        medianas = entradas.median(numeric_only=True)
        for posicao, (_, linha) in enumerate(entradas.iterrows()):
            esperado = classes[previsto[posicao]] if classes else previsto[posicao]
            assert seguir_a_regra(regra, linha, medianas) == pytest.approx(esperado)
        assert contar_perguntas(regra) <= 3


def seguir_a_regra(no, linha, medianas):
    """Responde as perguntas da regra para uma linha (vazio vira a mediana)."""
    while "resposta" not in no:
        valor = linha[no["coluna"]]
        if pd.isna(valor):
            valor = medianas[no["coluna"]]
        if no["tipo"] == "ate":
            sim = valor <= no["valor"]
        else:
            sim = valor == no["valor"]
        no = no["sim" if sim else "nao"]
    return no["resposta"]


def contar_perguntas(no):
    if "resposta" in no:
        return 0
    return 1 + contar_perguntas(no["sim"]) + contar_perguntas(no["nao"])


def test_regra_escrita_em_portugues():
    regra = {
        "coluna": "área",
        "tipo": "ate",
        "valor": 72.5,
        "milhar": True,
        "sim": {"resposta": 180.25},
        "nao": {
            "coluna": "bairro",
            "tipo": "igual",
            "valor": "Centro",
            "sim": {"resposta": 950.0},
            "nao": {"resposta": 400.0},
        },
    }
    assert reguas.escrever_regra(regra) == [
        "área até 72,5?",
        "  sim → responde 180,2",
        "  não → bairro é Centro?",
        "        sim → responde 950,0",
        "        não → responde 400,0",
    ]
    assert "nenhuma pergunta" in reguas.escrever_regra({"resposta": "não"})[0]


def test_mudar_o_teste_nao_muda_nenhuma_regua():
    tabela = tabela_que_sobe()
    outra = tabela.copy()
    outra.loc[80:, "alvo"] = -500.0
    antes = treinar_pelo_tempo(tabela)["reguas"]
    depois = treinar_pelo_tempo(outra)["reguas"]
    assert depois["arvore"]["regra"] == antes["arvore"]["regra"]
    assert depois["chute"] == antes["chute"]


def test_avisa_quando_o_modelo_nao_passa_da_arvore_pequena():
    reguas_dadas = {"arvore": {"notas": {"R²": 0.8}}}
    nota = lambda valor: {"R²": valor}

    def avisar(modelo, parametros, valor):
        return treino.avisos_das_reguas(
            modelo, parametros, REGRESSAO, nota(valor), nota(0.0), reguas_dadas
        )

    (igual,) = avisar(modelos.XGBOOST, {}, 0.805)
    (pior,) = avisar(modelos.XGBOOST, {}, 0.5)
    assert "quase igual" in igual and "pior" in pior
    assert avisar(modelos.XGBOOST, {}, 0.9) == []
    rasa = {"profundidade_maxima": 2}
    assert avisar(modelos.ARVORE_DECISAO, rasa, 0.8) == []
    assert avisar(modelos.ARVORE_DECISAO, {"profundidade_maxima": 0}, 0.8)


def test_pergunta_que_nao_muda_a_resposta_sai_da_regra():
    # No calote, um dos ramos pergunta e responde "pagou" dos dois lados.
    tabela = exemplo_com_alvo("Calote no crédito (pedidos de empréstimo)")
    colunas = [c for c in tabela.columns if c != "alvo"]
    entradas, saidas, classes, _ = treino.preparar_dados(
        tabela, "alvo", colunas, CLASSIFICACAO
    )
    fluxo = treino.criar_fluxo(
        entradas,
        modelos.ARVORE_DECISAO,
        CLASSIFICACAO,
        reguas.PARAMETROS_DA_ARVORE_PEQUENA,
        0,
        preparacao.PADRAO_SEM_ESCALA,
    ).fit(entradas, saidas)
    perguntas_da_arvore = int((fluxo.named_steps["modelo"].tree_.feature >= 0).sum())
    assert (
        contar_perguntas(reguas.extrair_regra(fluxo, classes, entradas))
        < perguntas_da_arvore
    )


def regra_da_arvore_pequena(coluna, alvo, nome="x"):
    """Treina com 80% das linhas (as primeiras) e devolve a regra escrita."""
    tabela = pd.DataFrame({nome: coluna, "alvo": alvo})
    resultado = treinar_modelo(
        tabela,
        "alvo",
        [nome],
        REGRESSAO,
        modelos.REFERENCIA,
        {},
        0.2,
        1,
        divisao={"modo": "tempo", "coluna": ""},
    )
    return resultado["reguas"]["arvore"]["regra"]


@pytest.mark.parametrize(
    ("abaixo", "acima", "limite"),
    [
        (202203, 202204, "202203,5"),
        (202203, 202300, "202251,5"),
        (20240214, 20240215, "20240214"),
        (20240216, 20240218, "20240217"),
        (5.16, 5.2, "5,18"),
        (23.8, 23.9, "23,85"),
        (80.3, 80.4, "80,35"),
        (1098.81, 1098.82, "1.098,815"),
        (72.0, 72.91, "72,455"),
        (-0.5, -0.25, "-0,375"),
        (1_000_000.25, 3_000_000.75, "2.000.000,5"),
        (0.00001, 0.00005, "0,00003"),
    ],
)
def test_limite_da_pergunta_nao_e_arredondado(abaixo, acima, limite):
    coluna = [abaixo, acima] * 30
    alvo = [0.0, 50.0] * 30
    assert regra_da_arvore_pequena(coluna, alvo)[0] == f"x até {limite}?"


def test_coluna_de_0_e_1_pergunta_se_e_zero():
    regra = regra_da_arvore_pequena([0, 1, None] * 20, [5.0, 90.0, 90.0] * 20, "feira")
    assert regra == [
        "feira é 0?",
        "  sim → responde 5,00",
        "  não → responde 90,00",
    ]
    # Com um 2 no meio, já não é coluna de sim ou não.
    assert "até 0,5?" in regra_da_arvore_pequena([0, 1, 2] * 20, [5.0, 90, 90] * 20)[0]


def test_pergunta_da_categoria_rara_nao_troca_o_sim_com_o_nao():
    comuns = [f"comum {i}" for i in range(29)] * 10
    raras = [f"rara {i}" for i in range(20)] * 3
    sorteio = np.random.default_rng(0).permutation(len(comuns) + len(raras))
    cidade = np.array(comuns + raras)[sorteio]
    alvo = np.array([10.0] * len(comuns) + [900.0] * len(raras))[sorteio]
    assert regra_da_arvore_pequena(cidade, alvo) == [
        "x é uma categoria rara?",
        "  sim → responde 900,0",
        "  não → responde 10,00",
    ]


def test_cada_resposta_da_arvore_pequena_vem_de_5_linhas_ou_mais():
    # Só as 2 primeiras linhas são altas: a árvore não pode separar só as duas.
    regra = regra_da_arvore_pequena(range(60), [1000.0] * 2 + [0.0] * 58)
    assert regra[0] == "x até 4,5?"


def test_nota_da_arvore_pequena_e_medida_no_teste():
    notas = treinar_pelo_tempo(tabela_que_sobe())["reguas"]["arvore"]["notas"]
    # Treino: 0 a 79, em 4 grupos de 20. O último grupo responde 69,5, e é nele que
    # caem as linhas do teste (80 a 99, média 89,5).
    assert notas["MAE"] == pytest.approx(20.0)
    assert notas["R²"] == pytest.approx(1 - (20**2 + 33.25) / 33.25)


def test_numero_grande_demais_para_a_arvore_pequena_nao_impede_o_treino():
    x = np.arange(60, dtype=float)
    tabela = pd.DataFrame({"massa": x * 1e39, "alvo": x * 2 + x % 7})
    resultado = treinar(tabela, REGRESSAO, modelos.REFERENCIA)
    assert "arvore" not in resultado["reguas"]
    assert "chute" in resultado["reguas"]
    linear = treinar_modelo(
        tabela,
        "alvo",
        ["massa"],
        REGRESSAO,
        modelos.LINEAR,
        modelos.parametros_padrao(modelos.LINEAR),
        0.2,
        1,
    )
    assert linear["notas_teste"]["R²"] > 0.9
    assert not any("complicação" in aviso for aviso in linear["avisos"])


@pytest.mark.parametrize(
    ("escala", "casas"), [(0.0001, 7), (1, 2), (1000, 0), (1000, 2), (20_000, 2)]
)
def test_a_pergunta_escrita_separa_as_linhas_como_a_arvore(escala, casas):
    x = (np.random.default_rng(3).random(200) * escala + escala).round(casas)
    corte = np.median(x)
    regra = regra_da_arvore_pequena(x, np.where(x <= corte, 0.0, 50.0))
    limite = regra[0].removeprefix("x até ").removesuffix("?")
    if casas:
        limite = limite.replace(".", "")  # ponto de milhar
    # Só as linhas do treino (as 160 primeiras) escolheram o limite.
    no_treino = x[:160]
    escrito = no_treino <= float(limite.replace(",", "."))
    assert (escrito == (no_treino <= corte)).all()


def tabela_com_numero_gigante(valor=9e99):
    x = np.arange(60, dtype=float)
    massa = np.where(x % 5 == 0, valor, x)  # cai no treino e no teste
    return pd.DataFrame({"massa": massa, "n": x, "alvo": x * 2})


def treinar_sem_escala(tabela, modelo):
    """Sem escala, porque "Padronizar" encolhe o número gigante, e ele passa a caber."""
    colunas = [c for c in tabela.columns if c != "alvo"]
    parametros = modelos.parametros_padrao(modelo) | {"numero_arvores": 20}
    escolhas = (REGRESSAO, modelo, parametros, 0.2, 42, preparacao.PADRAO_SEM_ESCALA)
    return treinar_modelo(tabela, "alvo", colunas, *escolhas)


@pytest.mark.parametrize("modelo", MODELOS)
def test_numero_gigante_diz_qual_e_a_coluna(modelo):
    with pytest.raises(ErroLaboratorio, match="tão grandes.*como os de: massa"):
        treinar_sem_escala(tabela_com_numero_gigante(), modelo)


def test_numero_gigante_no_alvo_tambem_e_explicado():
    tabela = tabela_com_numero_gigante().rename(columns={"massa": "alvo", "alvo": "m"})
    with pytest.raises(ErroLaboratorio, match="como os de: alvo"):
        treinar_sem_escala(tabela, modelos.XGBOOST)


def test_erro_sem_numero_gigante_nas_colunas_usadas_nao_e_trocado(monkeypatch):
    def falhar(*_args, **_opcoes):
        raise ValueError("outro motivo")

    monkeypatch.setattr(treino, "medir_o_treino", falhar)
    with pytest.raises(ValueError, match="outro motivo"):
        treinar(tabela_com_numero_gigante(), REGRESSAO, colunas=["n"])


def test_aviso_nao_escreve_menos_zero():
    notas = {"R²": -0.001}
    avisos = treino.avisos_do_resultado(modelos.LINEAR, REGRESSAO, notas, notas, notas)
    assert "(0,00)" in avisos[0]
    assert "-0,00" not in avisos[0]


def test_classes_inteiras_com_vazios_no_alvo_nao_ganham_casas():
    x = np.arange(60)
    alvo = pd.Series(x % 2, dtype=float)
    alvo[7] = np.nan
    tabela = pd.DataFrame({"x": x, "alvo": alvo})
    resultado = treinar(tabela, CLASSIFICACAO, modelos.ARVORE_DECISAO)
    assert resultado["classes"] == ["0", "1"]
    assert resultado["linhas_removidas"] == 1
    enorme = tabela.assign(alvo=(x % 2) * 1e300)
    classes = treinar(enorme, CLASSIFICACAO, modelos.ARVORE_DECISAO)["classes"]
    assert classes == ["0.0", "1e+300"]
