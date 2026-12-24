import json

import pytest

from laboratorio_ml.motor import busca, modelos
from laboratorio_ml.tela import busca_na_tela, pagina_historico


def tentativa(profundidade, media, numero):
    notas = {"Acurácia": {"media": media, "desvio": 0.02}}
    return {
        "numero": numero,
        "parametros": {"profundidade_maxima": profundidade, "minimo_por_folha": 1},
        "notas_teste": {"Acurácia": media - 0.01},
        "validacao": {"notas_modelo": notas, "notas_referencia": notas},
    }


RESULTADO = {
    "modelo": modelos.ARVORE_DECISAO,
    "nota_principal": "Acurácia",
    "variados": ["profundidade_maxima"],
    "tentativas": [tentativa(3, 0.95, 7), tentativa(1, 0.60, 6)],
}


def test_frase_da_melhor_combinacao_escreve_decimais_com_virgula():
    resultado = {
        "modelo": modelos.XGBOOST,
        "variados": ["taxa_aprendizado", "numero_arvores"],
        "tentativas": [
            {"parametros": {"taxa_aprendizado": 0.34, "numero_arvores": 100}}
        ],
    }
    frase = busca_na_tela.descrever_melhor_combinacao(resultado)
    assert "Taxa de aprendizado = 0,34" in frase
    assert "= 0.34" not in frase
    assert "= 100" in frase  # inteiros ficam como estão


def test_lista_dos_valores_que_a_busca_vai_testar_usa_rotulo_e_virgula():
    faixas = {
        "taxa_aprendizado": [0.01, 0.5, 1.0],
        "numero_arvores": [10, 255, 500],
    }
    texto = busca_na_tela.descrever_valores_da_busca(
        modelos.XGBOOST, "regressao", faixas
    )
    assert texto == (
        "Taxa de aprendizado: 0,01 · 0,5 · 1; Número de árvores: 10 · 255 · 500"
    )


def test_lista_dos_valores_da_busca_aceita_opcoes_de_texto():
    faixas = {"colunas_por_divisao": ["raiz quadrada", "todas"]}
    texto = busca_na_tela.descrever_valores_da_busca(
        modelos.RANDOM_FOREST, "classificacao", faixas
    )
    assert texto == "Colunas por divisão: raiz quadrada · todas"


def test_texto_da_barra_de_progresso_avisa_para_nao_mexer_nos_controles():
    antes = busca_na_tela.escrever_progresso(None, 3)
    durante = busca_na_tela.escrever_progresso(1, 3)
    assert antes.startswith("Preparando a busca")
    assert durante.startswith("Testando a combinação 2 de 3")
    # Mexer num controle com a busca rodando joga o trabalho fora.
    assert "Não mexa nos controles" in antes
    assert "Não mexa nos controles" in durante
    # A última combinação não passa do total.
    assert "combinação 3 de 3" in busca_na_tela.escrever_progresso(3, 3)


def test_ranking_mostra_so_o_que_variou_com_media_e_desvio():
    ranking = busca_na_tela.montar_ranking(RESULTADO)
    assert list(ranking.columns) == [
        "Posição",
        "Nº",
        "Profundidade máxima (0 = sem limite)",
        "Acurácia (validação)",
        "Acurácia (teste)",
    ]
    assert ranking.loc[0, "Acurácia (validação)"] == "0,950 ± 0,020"
    assert ranking.loc[0, "Nº"] == 7
    assert ranking.loc[1, "Posição"] == 2


def test_dados_do_grafico_tem_valor_e_nota_da_validacao():
    dados = busca_na_tela.montar_dados_do_grafico(RESULTADO, "profundidade_maxima")
    assert dados["Valor"].tolist() == [3, 1]
    assert dados["Nota"].tolist() == [0.95, 0.60]


@pytest.mark.parametrize(
    ("faixas", "trecho"),
    [
        ({}, "pelo menos um parâmetro"),
        ({"a": []}, "pelo menos um valor"),
        ({"a": list(range(40))}, "limite é 30"),
        ({"a": [1, 2]}, None),
    ],
)
def test_explicacao_das_combinacoes(faixas, trecho):
    motivo = busca_na_tela.explicar_combinacoes(faixas)
    assert (motivo is None) if trecho is None else (trecho in motivo)
    assert busca.LIMITE_COMBINACOES == 30


def test_rotulos_de_busca_do_historico_ficam_em_ordem_numerica():
    rotulos = {"Busca Nº 10", "Busca Nº 2", pagina_historico.TREINO_UNICO}
    assert pagina_historico._ordenar_rotulos_de_busca(rotulos) == [
        "Treino único",
        "Busca Nº 2",
        "Busca Nº 10",
    ]
    assert pagina_historico.rotulo_busca({"grupo_busca": 0}) == "Treino único"
    assert pagina_historico.rotulo_busca({}) == "Treino único"


def experimento_com_validacao(dobras, grupo=0):
    return {"validacao": {"dobras": dobras}, "grupo_busca": grupo}


def test_aviso_quando_as_validacoes_foram_feitas_de_jeitos_diferentes():
    normal, da_busca = experimento_com_validacao(5), experimento_com_validacao(3, 1)
    assert "jeitos diferentes" in pagina_historico.avisar_validacoes_diferentes(
        [normal, da_busca]
    )
    assert pagina_historico.avisar_validacoes_diferentes([normal, normal]) is None
    sem_validacao = {"validacao": {}, "grupo_busca": 0}
    assert (
        pagina_historico.avisar_validacoes_diferentes([normal, sem_validacao]) is None
    )


def test_ranking_na_tela_alinha_parametros_e_notas_a_direita():
    from streamlit.testing.v1 import AppTest

    def pagina(resultado):
        from laboratorio_ml.tela import busca_na_tela

        busca_na_tela._mostrar_ranking(resultado)

    roteiro = AppTest.from_function(pagina, args=(RESULTADO,)).run()
    assert not roteiro.exception
    configuracao = json.loads(roteiro.dataframe[0].proto.columns)
    for coluna in ("Acurácia (validação)", "Acurácia (teste)"):
        assert configuracao[coluna]["alignment"] == "right"


def test_aviso_quando_uma_validacao_sorteou_e_a_outra_seguiu_o_tempo():
    sorteada = experimento_com_validacao(5) | {"divisao": {"modo": "sorteio"}}
    no_tempo = experimento_com_validacao(5) | {"divisao": {"modo": "tempo"}}
    aviso = pagina_historico.avisar_validacoes_diferentes([sorteada, no_tempo])
    assert "sortearam" in aviso and "tempo" in aviso
    assert "busca" not in aviso
    assert pagina_historico.avisar_validacoes_diferentes([no_tempo, no_tempo]) is None
