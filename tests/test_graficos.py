import pandas as pd
import pytest

from laboratorio_ml.motor import exploracao
from laboratorio_ml.tela import graficos


def test_grafico_de_importancia_tem_um_so_nome_no_eixo():
    importancia = pd.Series({"area": 0.4, "andar": 0.01})
    desvio = pd.Series({"area": 0.05, "andar": 0.02})
    camadas = graficos.criar_grafico_importancia(importancia, desvio).to_dict()["layer"]
    titulos = {camada["encoding"]["x"].get("title") for camada in camadas}
    assert titulos == {"Importância"}


def _achar_eixos_de_categorias(trecho) -> list[dict]:
    """Percorre o gráfico e devolve os eixos x/y que mostram nomes (texto ou ordem)."""
    eixos = []
    if isinstance(trecho, dict):
        for lado in ("x", "y"):
            campo = trecho.get("encoding", {}).get(lado)
            if isinstance(campo, dict) and campo.get("type") in ("nominal", "ordinal"):
                eixos.append(campo.get("axis", {}))
        for valor in trecho.values():
            eixos += _achar_eixos_de_categorias(valor)
    elif isinstance(trecho, list):
        for item in trecho:
            eixos += _achar_eixos_de_categorias(item)
    return eixos


def _montar_graficos_de_categorias() -> dict[str, object]:
    nomes = ["idade", "renda", "tempo_de_emprego_anos"]
    correlacao = pd.DataFrame(
        [[1.0, 0.2, 0.1], [0.2, 1.0, -0.3], [0.1, -0.3, 1.0]],
        index=nomes,
        columns=nomes,
    )
    matriz = pd.DataFrame(
        [[8, 2], [1, 9]],
        index=pd.Index(["pagou", "calote"], name="Real"),
        columns=pd.Index(["pagou", "calote"], name="Previsto"),
    )
    comparacao = pd.DataFrame(
        {
            "Experimento": ["Nº 1 · Árvore", "Nº 2 · Linear"],
            "Nota": [0.8, 0.7],
            "Desvio": [0.02, 0.03],
            "Inicio": [0.78, 0.67],
            "Fim": [0.82, 0.73],
            "Chute": [0.5, 0.5],
        }
    )
    tentativas = pd.DataFrame({"Valor": ["a", "b", "a"], "Nota": [0.5, 0.6, 0.55]})
    return {
        "correlação": graficos.criar_grafico_correlacao(correlacao),
        "matriz de confusão": graficos.criar_grafico_confusao(matriz),
        "importância": graficos.criar_grafico_importancia(
            pd.Series({"area": 0.4, "andar": 0.01})
        ),
        "comparação": graficos.criar_grafico_comparacao(comparacao, "Acurácia"),
        "busca com texto": graficos.criar_grafico_busca(
            tentativas, "peso", "Acurácia", 0.5, True
        ),
        "distribuição de texto": graficos.criar_grafico_distribuicao(
            pd.Series(["sol", "chuva", "sol"], name="clima"), eh_numero=False
        ),
        "classes": graficos.criar_grafico_classes(
            exploracao.contar_classes(pd.Series(["pagou", "calote", "pagou"]))
        ),
    }


@pytest.mark.parametrize("nome", list(_montar_graficos_de_categorias()))
def test_graficos_de_categorias_nao_escondem_nomes_no_eixo(nome):
    # O tema do Streamlit liga labelOverlap e o gráfico pulava nomes de dois em dois.
    grafico = _montar_graficos_de_categorias()[nome]
    eixos = _achar_eixos_de_categorias(grafico.to_dict())
    assert eixos, f"o gráfico de {nome} deveria ter um eixo de nomes"
    assert all(eixo.get("labelOverlap") is False for eixo in eixos)


def test_correlacao_garante_altura_para_cada_linha():
    nomes = [f"coluna_{numero}" for numero in range(12)]
    correlacao = pd.DataFrame(0.0, index=nomes, columns=nomes)
    altura = graficos.criar_grafico_correlacao(correlacao).to_dict()["height"]
    assert altura == {"step": 34}


def _montar_graficos_de_numeros() -> dict[str, object]:
    previsoes = pd.DataFrame({"Real": [1.0, 2.0, 3.0], "Previsto": [1.1, 1.9, 3.2]})
    curva = pd.DataFrame(
        {
            "Exemplos de treino": [100, 200],
            "Treino": [0.9, 0.92],
            "Treino (desvio)": [0.01, 0.01],
            "Validação": [0.8, 0.85],
            "Validação (desvio)": [0.02, 0.02],
        }
    )
    roc = pd.DataFrame(
        {
            "Classe": ["a", "a", "a"],
            "AUC": [0.9, 0.9, 0.9],
            "Falsos positivos": [0.0, 0.5, 1.0],
            "Verdadeiros positivos": [0.0, 0.8, 1.0],
        }
    )
    tentativas = pd.DataFrame({"Valor": [1, 5, 10], "Nota": [0.5, 0.6, 0.55]})
    numeros = pd.Series([1.0, 2.5, 3.0], name="idade")
    return {
        "previsões": graficos.criar_grafico_previsoes(previsoes),
        "curva de aprendizado": graficos.criar_grafico_curva_aprendizado(curva, "F1"),
        "ROC": graficos.criar_grafico_roc(roc),
        "busca com números": graficos.criar_grafico_busca(
            tentativas, "profundidade", "F1", 0.5, True
        ),
        "distribuição de números": graficos.criar_grafico_distribuicao(
            numeros, eh_numero=True
        ),
    }


def _montar_todos_os_graficos() -> dict[str, object]:
    return {**_montar_graficos_de_categorias(), **_montar_graficos_de_numeros()}


@pytest.mark.parametrize("nome", list(_montar_todos_os_graficos()))
def test_todos_os_graficos_usam_virgula_decimal_e_tem_folga_na_direita(nome):
    # Sem isto os eixos mostravam "0.5" e "1,000", e o último número era cortado.
    especificacao = _montar_todos_os_graficos()[nome].to_dict()
    assert especificacao["config"]["locale"]["number"]["decimal"] == ","
    assert especificacao["config"]["locale"]["number"]["thousands"] == "."
    assert especificacao["padding"]["right"] > 0


def test_legenda_da_roc_nao_corta_o_nome_da_curva():
    roc = pd.DataFrame(
        {
            "Classe": ["superaquecimento"] * 3,
            "AUC": [0.851] * 3,
            "Falsos positivos": [0.0, 0.5, 1.0],
            "Verdadeiros positivos": [0.0, 0.8, 1.0],
        }
    )
    camadas = graficos.criar_grafico_roc(roc).to_dict()["layer"]
    legendas = [
        camada["encoding"]["color"]["legend"]
        for camada in camadas
        if "legend" in camada["encoding"].get("color", {})
    ]
    assert legendas
    assert all(legenda["labelLimit"] == 0 for legenda in legendas)
