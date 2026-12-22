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
