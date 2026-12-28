import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import busca, modelos, treino
from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from tests.apoio import exemplo_com_alvo

IRIS = "Iris (espécies de flores)"


def escolhas_do_iris(modelo=modelos.ARVORE_DECISAO):
    tabela = exemplo_com_alvo(IRIS)
    return tabela, {
        "alvo": "alvo",
        "colunas": [c for c in tabela.columns if c != "alvo"],
        "tipo_problema": CLASSIFICACAO,
        "modelo": modelo,
        "tamanho_teste": 0.2,
        "semente": 42,
        "preparacao": None,
    }


@pytest.mark.parametrize(
    "modelo, parametro, esperado",
    [
        (modelos.RANDOM_FOREST, "numero_arvores", [100, 200, 300]),
        (modelos.RANDOM_FOREST, "profundidade_maxima", [5, 10, 15]),
        (modelos.RANDOM_FOREST, "minimo_por_folha", [1, 6, 11]),
        (modelos.XGBOOST, "numero_arvores", [100, 200, 300]),
        (modelos.XGBOOST, "profundidade_maxima", [3, 4, 6]),
        (modelos.XGBOOST, "taxa_aprendizado", [0.05, 0.1, 0.15]),
        (modelos.XGBOOST, "fracao_linhas", [0.6, 0.8, 1.0]),
        (modelos.XGBOOST, "regularizacao_l2", [1.0, 3.0, 5.0]),
        (modelos.ARVORE_DECISAO, "profundidade_maxima", [3, 7, 11]),
        (modelos.ARVORE_DECISAO, "minimo_por_folha", [1, 5, 9]),
        (modelos.KNN, "vizinhos", [3, 9, 15]),
    ],
)
def test_faixa_inicial_da_busca_testa_valores_comuns(modelo, parametro, esperado):
    regra = modelos.PARAMETROS[modelo][parametro]
    assert busca.valores_da_faixa(regra, *regra["faixa_da_busca"], 3) == esperado


def test_todo_parametro_de_numero_tem_faixa_inicial_com_o_padrao_dentro():
    for regras in modelos.PARAMETROS.values():
        for regra in regras.values():
            if "opcoes" in regra:
                continue
            inicio, fim = regra["faixa_da_busca"]
            assert regra["minimo"] <= inicio < fim <= regra["maximo"]
            assert inicio <= regra["padrao"] <= fim
            # O controle da tela exige o mesmo tipo de número nas pontas e no passo.
            assert type(inicio) is type(fim) is type(regra["passo"])


def test_faixa_de_inteiros_continua_inteira_e_sem_repetidos():
    regra = modelos.PARAMETROS[modelos.ARVORE_DECISAO]["profundidade_maxima"]
    assert busca.valores_da_faixa(regra, 1, 9, 5) == [1, 3, 5, 7, 9]
    assert busca.valores_da_faixa(regra, 1, 3, 6) == [1, 2, 3]


def test_faixa_de_decimais_respeita_o_passo():
    regra = modelos.PARAMETROS[modelos.XGBOOST]["taxa_aprendizado"]
    assert busca.valores_da_faixa(regra, 0.01, 0.31, 4) == [0.01, 0.11, 0.21, 0.31]


def test_faixa_com_um_valor_so_devolve_o_minimo():
    regra = modelos.PARAMETROS[modelos.KNN]["vizinhos"]
    assert busca.valores_da_faixa(regra, 3, 9, 1) == [3]


def test_combinacoes_cruzam_todos_os_valores():
    combinacoes = busca.gerar_combinacoes({"a": [1, 2], "b": ["x", "y", "z"]})
    assert len(combinacoes) == 6
    assert {"a": 2, "b": "y"} in combinacoes
    assert busca.contar_combinacoes({"a": [1, 2], "b": [1, 2, 3]}) == 6


def test_mais_de_30_combinacoes_gera_erro_claro():
    with pytest.raises(ErroLaboratorio, match="limite é 30"):
        busca.gerar_combinacoes({"a": list(range(6)), "b": list(range(6))})


def test_busca_sem_nenhuma_faixa_gera_erro_claro():
    with pytest.raises(ErroLaboratorio, match="pelo menos um parâmetro"):
        busca.gerar_combinacoes({})


def test_busca_ordena_pela_validacao_e_guarda_o_teste_para_conferir():
    tabela, escolhas = escolhas_do_iris()
    passos = []
    resultado = busca.executar_busca(
        tabela,
        escolhas,
        {"minimo_por_folha": 1},
        {"profundidade_maxima": [1, 3, 0]},
        "Acurácia",
        progresso=lambda feito, total: passos.append((feito, total)),
    )
    tentativas = resultado["tentativas"]
    assert len(tentativas) == 3
    medias = [t["validacao"]["notas_modelo"]["Acurácia"]["media"] for t in tentativas]
    assert medias == sorted(medias, reverse=True)
    # Profundidade 1 não separa as 3 espécies: fica por último.
    assert tentativas[-1]["parametros"]["profundidade_maxima"] == 1
    assert tentativas[0]["parametros"]["minimo_por_folha"] == 1  # fixos entram junto
    assert resultado["dobras"] == 3
    assert {"notas_treino", "notas_teste", "notas_referencia"} <= set(tentativas[0])
    assert passos[0] == (0, 3) and passos[-1] == (3, 3)


def test_a_validacao_da_busca_nao_olha_o_teste():
    """Mudar o alvo só das linhas de teste não mexe na validação nem na ordem."""
    tabela = exemplo_com_alvo("Inventados (make_friedman1)").head(150)
    colunas = [c for c in tabela.columns if c != "alvo"]
    escolhas = {
        "alvo": "alvo",
        "colunas": colunas,
        "tipo_problema": REGRESSAO,
        "modelo": modelos.ARVORE_DECISAO,
        "tamanho_teste": 0.2,
        "semente": 1,
        "preparacao": None,
    }
    # Na regressão o sorteio não olha o alvo: as linhas de teste continuam as mesmas.
    entradas, saidas, _, _ = treino.preparar_dados(tabela, "alvo", colunas, REGRESSAO)
    linhas_de_teste = treino.dividir_treino_teste(entradas, saidas, REGRESSAO, 0.2, 1)[
        1
    ].index
    mudada = tabela.copy()
    mudada.loc[linhas_de_teste, "alvo"] += 100

    antes, depois = (
        busca.executar_busca(
            dados,
            escolhas,
            {"minimo_por_folha": 1},
            {"profundidade_maxima": [2, 4, 8]},
            "MAE",
        )["tentativas"]
        for dados in (tabela, mudada)
    )

    for campo in ("parametros", "validacao", "notas_treino"):
        assert [t[campo] for t in antes] == [t[campo] for t in depois], campo
    for velha, nova in zip(antes, depois):
        assert nova["notas_teste"]["MAE"] > velha["notas_teste"]["MAE"] + 50
    chutes = {tuple(t["notas_referencia"].items()) for t in antes}
    assert len(chutes) == 1  # a mesma divisão vale para todas as combinações


def test_busca_em_regressao_ordena_pelo_menor_erro():
    tabela = exemplo_com_alvo("Inventados (make_friedman1)").head(150)
    escolhas = {
        "alvo": "alvo",
        "colunas": [c for c in tabela.columns if c != "alvo"],
        "tipo_problema": REGRESSAO,
        "modelo": modelos.KNN,
        "tamanho_teste": 0.2,
        "semente": 1,
        "preparacao": None,
    }
    resultado = busca.executar_busca(
        tabela, escolhas, {"peso": "igual"}, {"vizinhos": [1, 5, 25]}, "MAE"
    )
    assert resultado["maior_e_melhor"] is False
    erros = [
        t["validacao"]["notas_modelo"]["MAE"]["media"] for t in resultado["tentativas"]
    ]
    assert erros == sorted(erros)


def test_busca_com_nota_que_nao_existe_gera_erro():
    tabela, escolhas = escolhas_do_iris()
    with pytest.raises(ErroLaboratorio, match="não existe"):
        busca.executar_busca(
            tabela, escolhas, {"minimo_por_folha": 1},
            {"profundidade_maxima": [1, 2]}, "MAE",
        )  # fmt: skip


def test_busca_com_knn_pedindo_mais_vizinhos_que_o_treino_gera_erro():
    tabela, escolhas = escolhas_do_iris(modelos.KNN)
    with pytest.raises(ErroLaboratorio, match="vizinhos"):
        busca.executar_busca(
            tabela.sample(30, random_state=0), escolhas, {"peso": "igual"}, {"vizinhos": [5, 50]},
            "Acurácia",
        )  # fmt: skip


def tentativa_falsa(media, desvio):
    return {
        "validacao": {"notas_modelo": {"Acurácia": {"media": media, "desvio": desvio}}}
    }


def test_empate_na_validacao_fica_com_o_menor_desvio_e_nan_vai_por_ultimo():
    tentativas = [
        tentativa_falsa(float("nan"), 0.0),
        tentativa_falsa(0.9, 0.05),
        tentativa_falsa(0.9, 0.01),
        tentativa_falsa(0.95, 0.2),
    ]
    ordem = sorted(
        tentativas, key=lambda t: busca._chave_do_ranking(t, "Acurácia", True)
    )
    desvios = [t["validacao"]["notas_modelo"]["Acurácia"]["desvio"] for t in ordem]
    assert desvios == [0.2, 0.01, 0.05, 0.0]


def test_ordem_de_erro_menor_e_melhor_tambem_empata_pelo_desvio():
    tentativas = [
        tentativa_falsa(2.0, 0.5),
        tentativa_falsa(2.0, 0.1),
        tentativa_falsa(1.0, 9),
    ]
    ordem = sorted(
        tentativas, key=lambda t: busca._chave_do_ranking(t, "Acurácia", False)
    )
    medias = [t["validacao"]["notas_modelo"]["Acurácia"]["media"] for t in ordem]
    assert medias == [1.0, 2.0, 2.0]


def test_faixa_com_passo_de_quarto_nao_arredonda_para_decimos():
    regra = {"passo": 0.25}
    assert busca.valores_da_faixa(regra, 0.25, 0.75, 3) == [0.25, 0.5, 0.75]


def test_busca_pode_comparar_os_dois_pesos_das_classes():
    tabela, escolhas = escolhas_do_iris(modelos.ARVORE_DECISAO)
    fixos = modelos.parametros_padrao(modelos.ARVORE_DECISAO)
    del fixos["peso_das_classes"]
    pesos = list(modelos.PESOS_DAS_CLASSES)
    resultado = busca.executar_busca(
        tabela, escolhas, fixos, {"peso_das_classes": pesos}, "F1"
    )
    escolhidos = {t["parametros"]["peso_das_classes"] for t in resultado["tentativas"]}
    assert escolhidos == set(pesos)


def test_busca_com_classe_rara_fora_do_teste_gera_erro_claro():
    import pandas as pd

    tabela = pd.DataFrame({"x": range(100), "alvo": ["a"] * 98 + ["b"] * 2})
    escolhas = {
        "alvo": "alvo",
        "colunas": ["x"],
        "tipo_problema": CLASSIFICACAO,
        "modelo": modelos.ARVORE_DECISAO,
        "tamanho_teste": 0.2,
        "semente": 42,
        "preparacao": None,
    }
    fixos = modelos.parametros_padrao(modelos.ARVORE_DECISAO)
    del fixos["profundidade_maxima"]
    with pytest.raises(ErroLaboratorio, match="nenhum caiu no teste"):
        busca.executar_busca(
            tabela, escolhas, fixos, {"profundidade_maxima": [1, 2]}, "F1"
        )


def test_busca_no_tempo_testa_no_fim_dos_dados_e_valida_em_janelas():
    tabela = pd.DataFrame(
        {"x": np.arange(100, dtype=float), "alvo": np.arange(100, dtype=float)}
    )
    escolhas = {
        "alvo": "alvo",
        "colunas": ["x"],
        "tipo_problema": REGRESSAO,
        "modelo": modelos.ARVORE_DECISAO,
        "tamanho_teste": 0.2,
        "semente": 1,
        "preparacao": None,
    }
    sorteada = busca.executar_busca(
        tabela, escolhas, {"minimo_por_folha": 1}, {"profundidade_maxima": [3, 6]}, "R²"
    )
    no_tempo = busca.executar_busca(
        tabela,
        escolhas | {"divisao": {"modo": "tempo", "coluna": ""}},
        {"minimo_por_folha": 1},
        {"profundidade_maxima": [3, 6]},
        "R²",
    )
    assert all(t["validacao"]["no_tempo"] for t in no_tempo["tentativas"])
    assert not any(t["validacao"]["no_tempo"] for t in sorteada["tentativas"])
    assert no_tempo["dobras"] == 3
    # Numa tendência, a árvore não prevê o futuro (acima do que viu no passado).
    melhor_sorteada = sorteada["tentativas"][0]["notas_teste"]["R²"]
    melhor_no_tempo = no_tempo["tentativas"][0]["notas_teste"]["R²"]
    assert melhor_sorteada > 0.9
    assert melhor_no_tempo < 0.5


def test_busca_no_tempo_com_classe_so_no_futuro_gera_erro_claro():
    tabela = pd.DataFrame({"x": range(40), "alvo": ["a"] * 30 + ["b"] * 10})
    escolhas = {
        "alvo": "alvo",
        "colunas": ["x"],
        "tipo_problema": CLASSIFICACAO,
        "modelo": modelos.ARVORE_DECISAO,
        "tamanho_teste": 0.5,
        "semente": 1,
        "preparacao": None,
        "divisao": {"modo": "tempo", "coluna": ""},
    }
    with pytest.raises(ErroLaboratorio, match='"b" só aparece nas linhas mais'):
        busca.executar_busca(
            tabela, escolhas, {}, {"profundidade_maxima": [2, 3]}, "Acurácia"
        )


def tabela_com_classe_que_comeca_no_meio_do_treino():
    """Cem linhas: a classe "b" só aparece depois das 30 primeiras (o treino tem 25 dela)."""
    alvo = ["a"] * 30 + ["a", "b"] * 35
    tabela = pd.DataFrame(
        {"x": np.arange(100.0), "y": np.arange(100.0) % 7, "alvo": alvo}
    )
    escolhas = {
        "alvo": "alvo",
        "colunas": ["x", "y"],
        "tipo_problema": CLASSIFICACAO,
        "modelo": modelos.ARVORE_DECISAO,
        "tamanho_teste": 0.2,
        "semente": 42,
        "preparacao": None,
        "divisao": {"modo": "tempo", "coluna": ""},
    }
    return tabela, escolhas


def test_busca_no_tempo_com_classe_que_falta_so_na_primeira_janela_diz_a_verdade():
    tabela, escolhas = tabela_com_classe_que_comeca_no_meio_do_treino()
    with pytest.raises(ErroLaboratorio) as erro:
        busca.executar_busca(
            tabela, escolhas, {}, {"profundidade_maxima": [2, 4]}, "Acurácia"
        )
    frase = str(erro.value)
    # O treino TEM a classe "b": só a primeira janela da validação ainda não a tem.
    assert 'classe "b"' in frase
    assert "janela 1 de 3" in frase
    assert "no passado (o treino) ela não existe" not in frase


def escolhas_de_knn_numa_reta(linhas, **mudancas):
    """Tabela em linha reta e as escolhas de uma busca com KNN."""
    tabela = pd.DataFrame(
        {"x": np.arange(linhas, dtype=float), "alvo": np.arange(linhas, dtype=float)}
    )
    escolhas = {
        "alvo": "alvo",
        "colunas": ["x"],
        "tipo_problema": REGRESSAO,
        "modelo": modelos.KNN,
        "tamanho_teste": 0.2,
        "semente": 1,
        "preparacao": None,
    }
    return tabela, escolhas | mudancas


@pytest.mark.parametrize(
    ("linhas", "mudancas", "vizinhos", "trechos"),
    [
        (
            100,
            {"divisao": {"modo": "tempo", "coluna": ""}},
            25,
            ["a janela 1 de 3", "só 20 linhas", "o treino todo tem 80"],
        ),
        (30, {}, 20, ["a dobra 1 de 3", "só 16 linhas", "o treino todo tem 24"]),
    ],
)
def test_busca_com_knn_grande_demais_para_a_validacao_diz_qual_parte(
    linhas, mudancas, vizinhos, trechos
):
    # O treino inteiro comporta os vizinhos: só um pedaço da validação é pequeno.
    tabela, escolhas = escolhas_de_knn_numa_reta(linhas, **mudancas)
    with pytest.raises(ErroLaboratorio) as erro:
        busca.executar_busca(
            tabela, escolhas, {"peso": "igual"}, {"vizinhos": [5, vizinhos]}, "MAE"
        )
    for trecho in trechos:
        assert trecho in str(erro.value)


def test_busca_com_um_exemplo_de_uma_classe_no_treino_diz_qual_classe():
    # Com 2 exemplos e teste de 50%, sobra 1 no treino: a validação não tem como dividir.
    tabela = pd.DataFrame(
        {"x": np.arange(60.0), "alvo": ["a"] * 29 + ["b"] * 29 + ["c"] * 2}
    )
    escolhas = {
        "alvo": "alvo",
        "colunas": ["x"],
        "tipo_problema": CLASSIFICACAO,
        "modelo": modelos.ARVORE_DECISAO,
        "tamanho_teste": 0.5,
        "semente": 42,
        "preparacao": None,
    }
    with pytest.raises(ErroLaboratorio, match='"c" tem só 1 exemplo no treino'):
        busca.executar_busca(
            tabela,
            escolhas,
            {"minimo_por_folha": 1},
            {"profundidade_maxima": [1, 2]},
            "F1",
        )


def test_numero_grande_demais_para_a_arvore_pequena_nao_impede_a_busca():
    x = np.arange(60, dtype=float)
    tabela = pd.DataFrame({"massa": x * 1e39, "alvo": x * 2 + x % 7})
    escolhas = {
        "alvo": "alvo",
        "colunas": ["massa"],
        "tipo_problema": REGRESSAO,
        "modelo": modelos.LINEAR,
        "tamanho_teste": 0.2,
        "semente": 42,
        "preparacao": None,
    }
    resultado = busca.executar_busca(
        tabela, escolhas, {}, {"forca_regularizacao": [0.1, 1.0]}, "R²"
    )
    assert "arvore" not in resultado["reguas"]
    assert resultado["tentativas"][0]["notas_teste"]["R²"] > 0.9


def test_busca_explica_o_numero_gigante():
    x = np.arange(60, dtype=float)
    tabela = pd.DataFrame({"massa": np.where(x == 5, 9e99, x), "alvo": x * 2})
    escolhas = {
        "alvo": "alvo",
        "colunas": ["massa"],
        "tipo_problema": REGRESSAO,
        "modelo": modelos.ARVORE_DECISAO,
        "tamanho_teste": 0.2,
        "semente": 42,
        "preparacao": None,
    }
    fixos = {"minimo_por_folha": 1}
    with pytest.raises(ErroLaboratorio, match="como os de: massa"):
        busca.executar_busca(
            tabela, escolhas, fixos, {"profundidade_maxima": [1, 2]}, "R²"
        )


def test_matriz_da_busca_conta_os_erros_de_verdade():
    tabela, escolhas = escolhas_do_iris()
    resultado = busca.executar_busca(
        tabela,
        escolhas,
        {"minimo_por_folha": 1},
        {"profundidade_maxima": [1, 3]},
        "Acurácia",
    )
    for tentativa in resultado["tentativas"]:
        refeito = treino.treinar_modelo(
            tabela, **escolhas, parametros=tentativa["parametros"]
        )
        matriz = refeito["matriz_confusao"].to_numpy()
        assert tentativa["matriz_confusao"]["contagens"] == matriz.tolist()
    # Com 1 pergunta só, a árvore não separa as 3 flores: a matriz não é perfeita.
    rasa = next(
        t
        for t in resultado["tentativas"]
        if t["parametros"]["profundidade_maxima"] == 1
    )
    contagens = np.array(rasa["matriz_confusao"]["contagens"])
    assert np.trace(contagens) < contagens.sum()
