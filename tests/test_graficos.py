import pandas as pd

from laboratorio_ml.tela import graficos


def test_grafico_de_importancia_tem_um_so_nome_no_eixo():
    importancia = pd.Series({"area": 0.4, "andar": 0.01})
    desvio = pd.Series({"area": 0.05, "andar": 0.02})
    camadas = graficos.criar_grafico_importancia(importancia, desvio).to_dict()["layer"]
    titulos = {camada["encoding"]["x"].get("title") for camada in camadas}
    assert titulos == {"Importância"}
