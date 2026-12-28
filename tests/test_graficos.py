import colorsys
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import exploracao
from laboratorio_ml.tela import graficos

CAMINHO_CONFIG = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"


def test_grafico_de_importancia_tem_um_so_nome_no_eixo():
    importancia = pd.Series({"area": 0.4, "andar": 0.01})
    desvio = pd.Series({"area": 0.05, "andar": 0.02})
    camadas = graficos.criar_grafico_importancia(importancia, desvio).to_dict()["layer"]
    titulos = {camada["encoding"]["x"].get("title") for camada in camadas}
    assert titulos == {"Importância"}


def _camadas_da_importancia(importancia: dict, desvio: dict | None) -> list[dict]:
    grafico = graficos.criar_grafico_importancia(
        pd.Series(importancia), None if desvio is None else pd.Series(desvio)
    ).to_dict()
    return grafico.get("layer", [grafico])


def _tem_marca_do_zero(camadas: list[dict]) -> bool:
    return any(camada["encoding"]["x"].get("field") == "Zero" for camada in camadas)


def test_importancia_negativa_ganha_uma_linha_no_zero():
    camadas = _camadas_da_importancia({"area": 0.4, "andar": -0.03}, None)
    assert _tem_marca_do_zero(camadas)
    titulos = {camada["encoding"]["x"].get("title") for camada in camadas}
    assert titulos == {"Importância"}  # um título só, senão o eixo junta os nomes


def test_o_traco_de_variacao_que_cruza_o_zero_tambem_ganha_a_linha():
    camadas = _camadas_da_importancia(
        {"area": 0.4, "andar": 0.01}, {"area": 0.05, "andar": 0.03}
    )
    assert _tem_marca_do_zero(camadas)


def test_importancia_toda_positiva_nao_ganha_a_linha_do_zero():
    camadas = _camadas_da_importancia(
        {"area": 0.4, "andar": 0.2}, {"area": 0.05, "andar": 0.03}
    )
    assert not _tem_marca_do_zero(camadas)
    assert not _tem_marca_do_zero(_camadas_da_importancia({"area": 0.4}, None))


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


def _eixo_x_da_busca(valores: list) -> dict:
    tentativas = pd.DataFrame(
        {"Valor": valores, "Nota": [0.5, 0.6, 0.55, 0.7][: len(valores)]}
    )
    grafico = graficos.criar_grafico_busca(tentativas, "profundidade", "F1", 0.4, True)
    return grafico.to_dict()["layer"][1]["encoding"]["x"]


def test_busca_com_numeros_marca_no_eixo_so_os_valores_testados():
    # Antes o eixo marcava 0, 2, 4... e a busca só tinha testado 0, 15 e 30.
    eixo_x = _eixo_x_da_busca([30, 0, 15, 15])
    assert eixo_x["axis"]["values"] == [0, 15, 30]
    assert eixo_x["scale"]["padding"] > 0


@pytest.mark.parametrize(
    ("valores", "formato"),
    [
        ([0.01, 0.34, 0.67, 1.0], ".2~f"),  # taxa de aprendizado: 0,01 não vira 0,0
        ([0.5, 1.0, 1.5], ".1~f"),
        ([10, 50, 100], ".0~f"),
        ([0.123456789, 0.5], ".6~f"),  # no máximo 6 casas
    ],
)
def test_busca_com_decimais_escreve_no_eixo_as_casas_dos_valores_testados(
    valores, formato
):
    # Sem formato, o eixo mostrava 0,0 / 0,3 / 0,7 para 0,01 / 0,34 / 0,67.
    eixo_x = _eixo_x_da_busca(valores)
    assert eixo_x["axis"]["format"] == formato


def test_busca_com_textos_nao_forca_marcas_no_eixo():
    eixo_x = _eixo_x_da_busca(["igual", "distancia", "igual"])
    assert "values" not in eixo_x["axis"]


def test_grafico_de_classes_diz_o_que_cada_eixo_conta():
    contagem = exploracao.contar_classes(pd.Series(["pagou", "calote", "pagou"]))
    codificacao = graficos.criar_grafico_classes(contagem).to_dict()["encoding"]
    assert codificacao["y"]["title"] == "Classe"
    assert codificacao["x"]["title"] == "Quantidade de exemplos"


def _valores_da_distribuicao(textos: list[str]) -> list[str]:
    grafico = graficos.criar_grafico_distribuicao(
        pd.Series(textos, name="dia"), eh_numero=False
    )
    dados = next(iter(grafico.to_dict()["datasets"].values()))
    return [linha["Valor"] for linha in dados]


def test_distribuicao_de_dias_da_semana_segue_o_calendario():
    # Sem isto, os dias vinham por quantidade ("sexta" antes de "segunda").
    textos = ["sexta"] * 5 + ["Sábado"] * 4 + ["segunda-feira"] * 3 + ["domingo"] * 2
    assert _valores_da_distribuicao(textos) == [
        "segunda-feira",
        "sexta",
        "Sábado",
        "domingo",
    ]


def test_distribuicao_de_dias_em_ingles_abreviados_tambem_segue_o_calendario():
    textos = ["Fri"] * 3 + ["Mon"] * 2 + ["Wed"]
    assert _valores_da_distribuicao(textos) == ["Mon", "Wed", "Fri"]


def test_distribuicao_de_textos_comuns_continua_por_quantidade():
    textos = ["sol"] * 3 + ["chuva"] * 2 + ["segunda"]
    assert _valores_da_distribuicao(textos) == ["sol", "chuva", "segunda"]


def _titulos_dos_eixos(nome_alvo: str | None) -> dict[str, set]:
    previsoes = pd.DataFrame({"Real": [1.0, 2.0, 3.0], "Previsto": [1.1, 1.9, 3.2]})
    camadas = graficos.criar_grafico_previsoes(previsoes, nome_alvo).to_dict()["layer"]
    return {
        lado: {camada["encoding"][lado]["title"] for camada in camadas}
        for lado in ("x", "y")
    }


def test_real_x_previsto_mostra_o_nome_do_alvo_nos_dois_eixos():
    # As duas camadas têm o mesmo título; com títulos diferentes o eixo os juntaria.
    assert _titulos_dos_eixos("preco_mil") == {
        "x": {"Real (preco_mil)"},
        "y": {"Previsto (preco_mil)"},
    }


def test_real_x_previsto_sem_nome_do_alvo_continua_com_titulos_simples():
    assert _titulos_dos_eixos(None) == {"x": {"Real"}, "y": {"Previsto"}}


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
    # E nem deixa classes de fora: sem isto, a legenda para na 30ª.
    assert any(legenda.get("symbolLimit") == 0 for legenda in legendas)


def test_legenda_da_roc_nao_troca_o_ponto_do_nome_da_classe():
    # A vírgula é só da AUC: "Dr. Silva" aparecia como "Dr, Silva".
    roc = pd.DataFrame(
        {
            "Classe": ["Dr. Silva", "Dr. Silva", "v1.5", "v1.5"],
            "AUC": [0.851, 0.851, 1.0, 1.0],
            "Falsos positivos": [0.0, 1.0] * 2,
            "Verdadeiros positivos": [0.0, 1.0] * 2,
        }
    )
    camadas = graficos.criar_grafico_roc(roc).to_dict()["layer"]
    cores = [camada["encoding"]["color"] for camada in camadas]
    nomes = [cor["scale"]["domain"] for cor in cores if cor["field"] == "Curva"]
    assert nomes == [["Dr. Silva (AUC 0,851)", "v1.5 (AUC 1,000)"]]


def test_paletas_de_categorias_tem_o_mesmo_tamanho_e_nenhuma_cor_repetida():
    assert len(graficos.CATEGORIAS_CLARO) == len(graficos.CATEGORIAS_ESCURO)
    assert len(set(graficos.CATEGORIAS_CLARO)) == len(graficos.CATEGORIAS_CLARO)
    assert len(set(graficos.CATEGORIAS_ESCURO)) == len(graficos.CATEGORIAS_ESCURO)


def test_cor_principal_do_app_e_ambar():
    assert graficos._escolher_cores()["forte"] == "#9C4F0B"
    assert graficos.CATEGORIAS_CLARO[0] == "#9C4F0B"
    assert graficos.CATEGORIAS_ESCURO[0] == "#E39B3B"


def test_as_seis_categoricas_de_cada_tema_sao_distintas_e_no_formato_hexadecimal():
    for paleta in (graficos.CATEGORIAS_CLARO, graficos.CATEGORIAS_ESCURO):
        assert len(paleta) == 6
        assert len({cor.upper() for cor in paleta}) == 6
        assert all(re.fullmatch(r"#[0-9A-Fa-f]{6}", cor) for cor in paleta)


def _matiz_em_graus(cor: str) -> float:
    vermelho, verde, azul = (int(cor[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hsv(vermelho, verde, azul)[0] * 360


@pytest.mark.parametrize("escuro", [False, True])
def test_nenhuma_cor_do_tema_e_roxa_ou_azul(monkeypatch, escuro):
    monkeypatch.setattr(graficos, "_tema_escuro", lambda: escuro)
    cores = graficos._escolher_cores()
    paleta = graficos.CATEGORIAS_ESCURO if escuro else graficos.CATEGORIAS_CLARO
    for cor in [cores["forte"], cores["fraco"], cores["acerto"], *paleta]:
        assert not 190 <= _matiz_em_graus(cor) <= 290, cor
    # O verde-petróleo da correlação negativa (matiz perto de 180) é permitido.
    assert _matiz_em_graus(cores["negativo"]) < 190


def _matriz_de_confusao(valores: list[list[int]]) -> pd.DataFrame:
    classes = [f"c{numero}" for numero in range(len(valores))]
    matriz = pd.DataFrame(valores, index=classes, columns=classes)
    matriz.index.name, matriz.columns.name = "Real", "Previsto"
    return matriz


def _linhas_da_confusao(valores: list[list[int]]) -> list[dict]:
    grafico = graficos.criar_grafico_confusao(_matriz_de_confusao(valores)).to_dict()
    return next(iter(grafico["datasets"].values()))


def test_confusao_pinta_pela_proporcao_de_cada_linha_e_nao_pelo_maior_valor():
    # Antes a cor seguia o maior valor da matriz inteira, e a classe rara ficava
    # sempre apagada. Agora cada classe real (linha) soma 100%.
    linhas = _linhas_da_confusao([[300, 2], [4, 6]])
    proporcao = {(l["Real"], l["Previsto"]): l["Proporção"] for l in linhas}
    assert proporcao[("c0", "c0")] == pytest.approx(300 / 302)
    assert proporcao[("c1", "c1")] == pytest.approx(0.6)  # 6 de 10, mesmo sendo "pouco"
    assert proporcao[("c1", "c0")] == pytest.approx(0.4)


def test_confusao_com_uma_classe_real_sem_exemplos_nao_gera_nan():
    linhas = _linhas_da_confusao([[5, 1], [0, 0]])
    assert all(l["Proporção"] == l["Proporção"] for l in linhas)  # NaN != NaN
    assert {l["Proporção"] for l in linhas if l["Real"] == "c1"} == {0.0}


def test_confusao_usa_a_proporcao_na_intensidade_e_borda_na_cor_do_resultado():
    cores = graficos._escolher_cores()
    matriz = _matriz_de_confusao([[8, 2], [1, 9]])
    camadas = graficos.criar_grafico_confusao(matriz).to_dict()["layer"]
    quadros = [c for c in camadas if c["mark"]["type"] == "rect"]
    assert len(quadros) == 2
    for quadro, chave in zip(quadros, ("acerto", "erro"), strict=True):
        assert quadro["mark"]["stroke"] == cores[chave]
        assert quadro["mark"]["opacity"] == 1  # o tema do Streamlit esmaecia as marcas
        intensidade = quadro["encoding"]["fillOpacity"]
        assert intensidade["field"] == "Proporção"
        assert intensidade["scale"]["domain"] == [0, 1]
        # A borda só aparece onde há exemplos (um quadro zerado fica sem contorno).
        assert quadro["encoding"]["strokeWidth"]["condition"]["value"] > 0
        assert quadro["encoding"]["strokeWidth"]["value"] == 0


def test_limite_de_texto_da_confusao_muda_com_o_tema_e_com_o_resultado(monkeypatch):
    # Acima de 1 = nunca troca (o texto escuro vence em todo quadro laranja do claro).
    assert graficos.LIMITE_TEXTO_CONFUSAO == {
        "claro": {"Acerto": 0.75, "Erro": 1.01},
        "escuro": {"Acerto": 0.81, "Erro": 0.55},
    }
    matriz = _matriz_de_confusao([[8, 2], [1, 9]])
    for escuro, tema in [(False, "claro"), (True, "escuro")]:
        monkeypatch.setattr(graficos, "_tema_escuro", lambda escuro=escuro: escuro)
        camadas = graficos.criar_grafico_confusao(matriz).to_dict()["layer"]
        teste = camadas[-1]["encoding"]["color"]["condition"]["test"]
        for resultado, limite in graficos.LIMITE_TEXTO_CONFUSAO[tema].items():
            assert f"datum.Resultado == '{resultado}'" in teste
            assert f"> {limite}" in teste
        cores, cor = graficos._escolher_cores(), camadas[-1]["encoding"]["color"]
        assert cor["condition"]["value"] == cores["numero_forte"]
        assert cor["value"] == cores["numero"]


@pytest.mark.parametrize(("tema", "minimo"), [("light", 4.1), ("dark", 4.5)])
def test_numeros_da_confusao_tem_contraste_suficiente_em_qualquer_quadro(
    monkeypatch, tema, minimo
):
    # Quadro = cor do resultado diluída no fundo (de 6% a 100%, pela proporção).
    with CAMINHO_CONFIG.open("rb") as arquivo:
        fundo = _rgb(tomllib.load(arquivo)["theme"][tema]["backgroundColor"])
    monkeypatch.setattr(graficos, "_tema_escuro", lambda: tema == "dark")
    cores = graficos._escolher_cores()
    limites = graficos.LIMITE_TEXTO_CONFUSAO["escuro" if tema == "dark" else "claro"]
    pior = 99.0
    for resultado, chave in (("Acerto", "acerto"), ("Erro", "erro")):
        for passo in range(101):
            proporcao = passo / 100
            forca = 0.06 + 0.94 * proporcao
            quadro = [
                forca * c + (1 - forca) * f
                for c, f in zip(_rgb(cores[chave]), fundo, strict=True)
            ]
            troca = proporcao > limites[resultado]
            texto = cores["numero_forte"] if troca else cores["numero"]
            pior = min(pior, _contraste(_rgb(texto), quadro))
    assert pior >= minimo, f"pior contraste: {pior:.2f}"


def test_fundos_do_config_nao_sao_branco_nem_preto_puro():
    with CAMINHO_CONFIG.open("rb") as arquivo:
        config_toml = tomllib.load(arquivo)
    assert config_toml["client"]["toolbarMode"] == "viewer"
    for tema in ("light", "dark"):
        for chave in ("backgroundColor", "secondaryBackgroundColor"):
            assert config_toml["theme"][tema][chave].upper() not in {
                "#FFFFFF",
                "#000000",
            }


def _rgb(cor_hexadecimal: str) -> list[float]:
    texto = cor_hexadecimal.lstrip("#")
    return [int(texto[i : i + 2], 16) / 255 for i in (0, 2, 4)]


def _luminancia(rgb: list[float]) -> float:
    canais = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * canais[0] + 0.7152 * canais[1] + 0.0722 * canais[2]


def _contraste(rgb_a: list[float], rgb_b: list[float]) -> float:
    clara, escura = sorted((_luminancia(rgb_a), _luminancia(rgb_b)), reverse=True)
    return (clara + 0.05) / (escura + 0.05)


@pytest.mark.parametrize("tema", ["light", "dark"])
def test_legendas_tem_contraste_de_pelo_menos_4_5_nos_dois_fundos(tema):
    # O Streamlit desenha st.caption com a cor do texto a 60% de opacidade.
    with CAMINHO_CONFIG.open("rb") as arquivo:
        cores = tomllib.load(arquivo)["theme"][tema]
    texto = _rgb(cores["textColor"])
    for chave in ("backgroundColor", "secondaryBackgroundColor"):
        fundo = _rgb(cores[chave])
        legenda = [0.6 * t + 0.4 * f for t, f in zip(texto, fundo, strict=True)]
        assert _contraste(legenda, fundo) >= 4.5, f"{tema}/{chave}"


def _cores_do_json(trecho, chave: str) -> list[str]:
    """Todas as cores guardadas sob a chave dada em qualquer ponto do gráfico."""
    achadas = []
    if isinstance(trecho, dict):
        for nome, valor in trecho.items():
            if nome == chave and isinstance(valor, str):
                achadas.append(valor)
            achadas += _cores_do_json(valor, chave)
    elif isinstance(trecho, list):
        for item in trecho:
            achadas += _cores_do_json(item, chave)
    return achadas


def test_o_chute_e_cinza_no_grafico_de_comparacao_e_no_da_busca():
    apoio = graficos._escolher_cores()["apoio"]
    comparacao = pd.DataFrame(
        {
            "Experimento": ["Nº 1"],
            "Nota": [0.8],
            "Desvio": [0.02],
            "Inicio": [0.78],
            "Fim": [0.82],
            "Chute": [0.5],
        }
    )
    tentativas = pd.DataFrame({"Valor": [1, 5], "Nota": [0.5, 0.6]})
    graficos_com_chute = [
        graficos.criar_grafico_comparacao(comparacao, "F1"),
        graficos.criar_grafico_busca(tentativas, "profundidade", "F1", 0.5, True),
    ]
    for grafico in graficos_com_chute:
        marcas = grafico.to_dict()["layer"]
        # A cor do chute vem direto da marca ou da escala que cria a legenda dele.
        cores_das_marcas = {
            cor for marca in marcas for cor in _cores_do_json(marca["mark"], "color")
        } | {
            cor
            for marca in marcas
            for cor in marca["encoding"]
            .get("color", {})
            .get("scale", {})
            .get("range", [])
        }
        assert apoio in cores_das_marcas
        assert graficos._escolher_cores()["erro"] not in cores_das_marcas


def _comparacao_com_tres_experimentos() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Experimento": ["Nº 3 · Floresta", "Nº 2 · Árvore", "Nº 1 · Linear"],
            "Nota": [0.80, 0.60, 0.05],
            "Desvio": [0.02, 0.03, 0.01],
            "Inicio": [0.78, 0.57, 0.04],
            "Fim": [0.82, 0.63, 0.06],
            "Chute": [0.5, 0.5, 0.5],
        }
    )


def _camadas_da_comparacao() -> list[dict]:
    grafico = graficos.criar_grafico_comparacao(
        _comparacao_com_tres_experimentos(), "Acurácia"
    )
    return grafico.to_dict()["layer"]


def test_comparacao_tem_barras_firmes_e_o_chute_mais_grosso():
    camadas = _camadas_da_comparacao()
    barras = next(c for c in camadas if c["mark"]["type"] == "bar")
    assert barras["mark"]["opacity"] >= 0.9
    cinza = graficos._escolher_cores()["apoio"]
    chute = next(c for c in camadas if c["mark"].get("color") == cinza)
    assert chute["mark"]["thickness"] >= 4


def test_comparacao_rotula_a_marca_do_chute_na_propria_figura():
    cinza = graficos._escolher_cores()["apoio"]
    camadas = _camadas_da_comparacao()
    chute = next(
        c for c in camadas if c["encoding"].get("color", {}).get("field") == "Marca"
    )
    cor = chute["encoding"]["color"]
    assert cor["scale"] == {"domain": ["chute"], "range": [cinza]}
    assert cor["legend"]["orient"] == "top"
    assert cor["legend"]["title"] is None
    assert {"calculate": "'chute'", "as": "Marca"} in chute["transform"]


def test_marcas_por_cima_das_barras_da_comparacao_sao_opacas():
    # Sem opacity=1 o cinza do chute saía esmaecido (~2,5:1 de contraste no claro).
    camadas = _camadas_da_comparacao()
    marcas = [c["mark"] for c in camadas if c["mark"]["type"] in ("rule", "tick")]
    assert len(marcas) == 4  # contorno e traço da variação, contorno e traço do chute
    assert all(marca.get("opacity") == 1 for marca in marcas)


def test_comparacao_escreve_a_nota_dentro_das_barras_largas_e_pula_as_curtas():
    textos = [c for c in _camadas_da_comparacao() if c["mark"]["type"] == "text"]
    (texto,) = textos
    assert texto["encoding"]["text"]["field"] == "Nota"
    assert texto["encoding"]["text"]["format"] == ",.3f"
    dados = graficos.criar_grafico_comparacao(
        _comparacao_com_tres_experimentos(), "Acurácia"
    ).to_dict()["datasets"]
    nomes = {
        linha["Experimento"]
        for linhas in dados.values()
        for linha in linhas
        if "Zero" in linha
    }
    # A de nota 0,05 é curta demais para o número caber dentro dela.
    assert nomes == {"Nº 3 · Floresta", "Nº 2 · Árvore"}


def test_comparacao_tem_um_so_titulo_no_eixo_das_notas():
    titulos = {
        camada["encoding"]["x"].get("title")
        for camada in _camadas_da_comparacao()
        if "x" in camada["encoding"]
    }
    assert titulos == {"Acurácia"}


def test_numeros_da_correlacao_encolhem_com_o_quadro():
    # Numa janela estreita, os números ficavam grudados uns nos outros.
    correlacao = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["a", "b"])
    correlacao.columns = ["a", "b"]
    textos = graficos.criar_grafico_correlacao(correlacao).to_dict()["layer"][1]
    assert "bandwidth('x')" in textos["mark"]["fontSize"]["expr"]


def test_correlacao_vai_do_verde_petroleo_ao_ambar_passando_pelo_neutro():
    nomes = ["a", "b"]
    correlacao = pd.DataFrame([[1.0, -0.5], [-0.5, 1.0]], index=nomes, columns=nomes)
    especificacao = graficos.criar_grafico_correlacao(correlacao).to_dict()
    escala = especificacao["layer"][0]["encoding"]["color"]["scale"]
    assert escala["interpolate"] == "lab"
    assert escala["range"][0] == graficos._escolher_cores()["negativo"]
    assert escala["range"][1] == graficos._escolher_cores()["neutro"]
    assert escala["range"][2] == graficos._escolher_cores()["forte"]


def _para_lab(rgb: list[float]) -> list[float]:
    """sRGB (0 a 1) para CIELAB, o espaço em que o gráfico mistura as cores."""

    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    def curva(t: float) -> float:
        return t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116

    r, g, b = (linear(c) for c in rgb)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    fx, fy, fz = curva(x), curva(y), curva(z)
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]


def _de_lab(lab: list[float]) -> list[float]:
    def inversa(t: float) -> float:
        return t**3 if t**3 > 216 / 24389 else (116 * t - 16) * 27 / 24389

    def gama(c: float) -> float:
        c = max(0.0, c)
        return min(1.0, 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)

    fy = (lab[0] + 16) / 116
    x = 0.95047 * inversa(fy + lab[1] / 500)
    y = inversa(fy)
    z = 1.08883 * inversa(fy - lab[2] / 200)
    return [
        gama(3.2404542 * x - 1.5371385 * y - 0.4985314 * z),
        gama(-0.9692660 * x + 1.8760108 * y + 0.0415560 * z),
        gama(0.0556434 * x - 0.2040259 * y + 1.0572252 * z),
    ]


@pytest.mark.parametrize("tema", ["claro", "escuro"])
def test_numeros_da_correlacao_tem_contraste_de_pelo_menos_4_e_meio(tema, monkeypatch):
    # Aqui medimos o pior caso de todas as células possíveis.
    monkeypatch.setattr(graficos, "_tema_escuro", lambda: tema == "escuro")
    cores = graficos._escolher_cores()
    limites = graficos.LIMITE_TEXTO_CORRELACAO[tema]
    texto_fraco, texto_forte = graficos.TEXTOS_DA_CORRELACAO[tema]
    neutro = _para_lab(_rgb(cores["neutro"]))
    pior = 99.0
    for extremo, limite in (
        (cores["forte"], limites[0]),
        (cores["negativo"], limites[1]),
    ):
        ponta = _para_lab(_rgb(extremo))
        for passo in range(101):
            forca = passo / 100
            fundo = _de_lab(
                [n + (p - n) * forca for n, p in zip(neutro, ponta, strict=True)]
            )
            texto = texto_forte if forca > limite else texto_fraco
            pior = min(pior, _contraste(_rgb(texto), fundo))
    assert pior >= 4.5, f"pior contraste: {pior:.2f}"


def test_numeros_das_celulas_fortes_trocam_para_a_cor_que_contrasta():
    texto_fraco, texto_forte = graficos.TEXTOS_DA_CORRELACAO["claro"]
    nomes = ["a", "b"]
    correlacao = pd.DataFrame([[1.0, 0.1], [0.1, 1.0]], index=nomes, columns=nomes)
    camadas = graficos.criar_grafico_correlacao(correlacao).to_dict()["layer"]
    condicao = camadas[1]["encoding"]["color"]
    assert condicao["value"] == texto_fraco
    assert condicao["condition"]["value"] == texto_forte


def _eixo_x_da_distribuicao(numeros: list[float]) -> dict:
    grafico = graficos.criar_grafico_distribuicao(
        pd.Series(numeros, name="idade"), eh_numero=True
    )
    return grafico.to_dict()["encoding"]["x"]


def test_histograma_de_numeros_inteiros_nao_mostra_casas_no_eixo():
    # Sem isto, a idade aparecia como "18,0  20,0  22,0" com os rótulos colados.
    eixo = _eixo_x_da_distribuicao(list(range(18, 77)))
    assert eixo["axis"]["format"] == ".0f"
    assert eixo["bin"]["minstep"] == 1
    assert eixo["axis"]["tickCount"] <= 10


def test_histograma_de_numeros_com_casas_mantem_o_formato_padrao():
    eixo = _eixo_x_da_distribuicao([18.5, 25.25, 40.0])
    assert "format" not in eixo["axis"]
    assert "minstep" not in eixo["bin"]


def _contagem_da_distribuicao(numeros: list) -> dict[str, int]:
    """Quantos exemplos o gráfico mostra em cada barra, na ordem da tela."""
    grafico = graficos.criar_grafico_distribuicao(
        pd.Series(numeros, name="coluna"), eh_numero=True
    ).to_dict()
    assert "bin" not in grafico["encoding"]["x"], "deveria ter uma barra por valor"
    dados = next(iter(grafico["datasets"].values()))
    return {linha["Valor"]: linha["Exemplos"] for linha in dados}


def test_distribuicao_de_0_e_1_mostra_uma_barra_para_cada():
    # Antes o 0 e o 1 caíam na mesma faixa: uma barra só, de 900, enchia o gráfico.
    assert _contagem_da_distribuicao([0] * 683 + [1] * 217) == {"0": 683, "1": 217}


def test_distribuicao_de_0_e_1_com_vazios_nao_conta_os_vazios():
    # Com vazios, o pandas guarda a coluna como 0,0 e 1,0.
    numeros = [0.0, 1.0, float("nan"), 0.0, float("inf")]
    assert _contagem_da_distribuicao(numeros) == {"0": 2, "1": 1}


def test_distribuicao_de_poucos_inteiros_nao_junta_os_dois_ultimos():
    # Antes 5 e 6 quartos viravam uma barra só.
    contagem = _contagem_da_distribuicao([1] * 4 + [5] * 2 + [6] * 3)
    assert contagem == {"1": 4, "5": 2, "6": 3}


def test_distribuicao_de_poucos_inteiros_segue_a_ordem_dos_numeros():
    contagem = _contagem_da_distribuicao([10, 10, 10, 2, 2, -1])
    assert list(contagem) == ["-1", "2", "10"]


def test_distribuicao_de_anos_nao_tem_ponto_de_milhar():
    assert list(_contagem_da_distribuicao([2024, 2023, 2024])) == ["2023", "2024"]


def test_distribuicao_de_coluna_com_um_valor_so():
    assert _contagem_da_distribuicao([7, 7, 7]) == {"7": 3}


def test_distribuicao_so_com_infinitos_fica_vazia_e_nao_quebra():
    grafico = graficos.criar_grafico_distribuicao(
        pd.Series([float("inf"), float("-inf")], name="coluna"), eh_numero=True
    )
    assert "encoding" in grafico.to_dict()


def test_distribuicao_troca_barras_por_histograma_acima_do_limite():
    limite = graficos.MAXIMO_COLUNAS_NO_GRAFICO
    assert len(_contagem_da_distribuicao(list(range(limite)))) == limite
    assert "bin" in _eixo_x_da_distribuicao(list(range(limite + 1)))


@pytest.mark.parametrize(
    ("numeros", "eixo"), [([0, 1, 1], "x"), ([0.5, 1.25, 3.0], "y")]
)
def test_distribuicao_com_poucos_exemplos_nao_marca_meio_exemplo(numeros, eixo):
    # Com 10 exemplos por barra, o eixo da contagem marcava 0,5, 1,5, 2,5...
    grafico = graficos.criar_grafico_distribuicao(
        pd.Series(numeros, name="coluna"), eh_numero=True
    ).to_dict()
    assert grafico["encoding"][eixo]["axis"]["tickMinStep"] == 1


def test_histograma_de_inteiros_deixa_lugar_para_o_ultimo_valor():
    # As faixas iam só até o máximo, e a biblioteca somava o 20 à barra do 19.
    eixo = _eixo_x_da_distribuicao(list(range(1, 21)))
    assert eixo["bin"]["extent"] == [1, 21]


@pytest.mark.parametrize("tema", ["light", "dark"])
def test_barras_fracas_da_importancia_tem_contraste_de_pelo_menos_3_com_o_fundo(
    tema, monkeypatch
):
    # Sem isto, as barras de pouca importância quase sumiam (2,0:1 no claro).
    monkeypatch.setattr(graficos, "_tema_escuro", lambda: tema == "dark")
    with CAMINHO_CONFIG.open("rb") as arquivo:
        fundo = _rgb(tomllib.load(arquivo)["theme"][tema]["backgroundColor"])
    fraco = _rgb(graficos._escolher_cores()["fraco"])
    assert _contraste(fraco, fundo) >= 3.0


@pytest.mark.parametrize(
    ("minimo", "maximo", "esperado"),
    [
        (-0.043, 0.137, [-0.05, 0.0, 0.05, 0.1, 0.15]),
        (0.0, 0.31, [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]),
        (-0.01, 0.03, [-0.01, 0.0, 0.01, 0.02, 0.03]),
        (0.0, 0.0, [0.0]),
        (float("nan"), float("nan"), [0.0]),
    ],
)
def test_marcas_do_eixo_da_importancia_sao_redondas_e_incluem_o_zero(
    minimo, maximo, esperado
):
    assert graficos._marcas_redondas(minimo, maximo) == esperado


def test_grafico_de_importancia_usa_as_mesmas_marcas_em_todas_as_camadas():
    importancia = pd.Series([0.137, 0.02, -0.043], index=["a", "b", "c"])
    desvio = pd.Series([0.01, 0.01, 0.02], index=["a", "b", "c"])
    grafico = graficos.criar_grafico_importancia(importancia, desvio).to_dict()
    eixos = [camada["encoding"]["x"] for camada in grafico["layer"]]
    assert len(eixos) == 3  # barras, linha do zero e traço do desvio
    for eixo in eixos:
        # O traço do desvio de "c" chega a -0,063, e o eixo precisa cobri-lo.
        assert eixo["axis"]["values"] == [-0.1, -0.05, 0.0, 0.05, 0.1, 0.15]


def _nomes_na_legenda(grafico) -> list[str]:
    """Os nomes que a legenda do gráfico mostra, de todas as camadas, em ordem."""
    nomes = []
    for camada in grafico.to_dict()["layer"]:
        cor = camada["encoding"].get("color", {})
        if cor.get("field") == "Marca":
            nomes += cor["scale"]["domain"]
    return nomes


def test_linhas_do_chute_entram_na_legenda_de_todos_os_graficos():
    # Sem isto, só o gráfico da comparação dizia o que era a linha cinza tracejada.
    graficos_de_numeros = _montar_graficos_de_numeros()
    assert _nomes_na_legenda(graficos_de_numeros["ROC"]) == ["chute (AUC 0,5)"]
    assert _nomes_na_legenda(graficos_de_numeros["curva de aprendizado"]) == []
    assert _nomes_na_legenda(graficos_de_numeros["previsões"]) == ["previsão perfeita"]
    assert _nomes_na_legenda(graficos_de_numeros["busca com números"]) == ["chute"]


def test_curva_de_aprendizado_com_chute_mostra_o_chute_na_legenda():
    curva = pd.DataFrame(
        {
            "Exemplos de treino": [100, 200],
            "Treino": [0.9, 0.92],
            "Treino (desvio)": [0.01, 0.01],
            "Validação": [0.8, 0.85],
            "Validação (desvio)": [0.02, 0.02],
            "Chute": [0.5, 0.5],
        }
    )
    grafico = graficos.criar_grafico_curva_aprendizado(curva, "F1")
    assert _nomes_na_legenda(grafico) == ["chute"]


def test_chute_tem_escala_de_cor_propria_na_roc_e_na_curva_de_aprendizado():
    # Sem isto, o "chute" entrava na escala das curvas: ficava com a cor delas, e as
    # curvas ficavam cinza tracejadas na legenda.
    graficos_de_numeros = _montar_graficos_de_numeros()
    curva = pd.DataFrame(
        {
            "Exemplos de treino": [100, 200],
            "Treino": [0.9, 0.92],
            "Treino (desvio)": [0.01, 0.01],
            "Validação": [0.8, 0.85],
            "Validação (desvio)": [0.02, 0.02],
            "Chute": [0.5, 0.5],
        }
    )
    com_chute = [
        graficos_de_numeros["ROC"],
        graficos.criar_grafico_curva_aprendizado(curva, "F1"),
    ]
    for grafico in com_chute:
        resolucao = grafico.to_dict()["resolve"]
        assert resolucao["scale"]["color"] == "independent"
        assert resolucao["legend"]["color"] == "independent"


@pytest.mark.parametrize(
    ("quantas", "angulo", "altura"),
    # Com os nomes em pé a altura é por linha: uma altura total os incluiria.
    [(2, 0, 220), (10, -90, {"step": 45}), (35, -90, {"step": 22})],
)
def test_matriz_com_muitas_classes_poe_os_nomes_do_topo_em_pe(quantas, angulo, altura):
    classes = [f"classe {i}" for i in range(quantas)]
    matriz = pd.DataFrame(
        np.eye(quantas, dtype=int),
        index=pd.Index(classes, name="Real"),
        columns=pd.Index(classes, name="Previsto"),
    )
    grafico = graficos.criar_grafico_confusao(matriz).to_dict()
    assert grafico["height"] == altura
    for camada in grafico["layer"]:
        assert camada["encoding"]["x"]["axis"]["labelAngle"] == angulo
        assert camada["encoding"]["x"]["axis"]["labelLimit"] == 220
        assert camada["encoding"]["y"]["axis"]["labelLimit"] == 220
    assert grafico["layer"][-1]["mark"]["fontSize"] == (15 if quantas <= 10 else 10)


def _curvas_roc(quantas: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Classe": [f"classe {i}" for i in range(quantas) for _ in range(2)],
            "AUC": [0.9] * (2 * quantas),
            "Falsos positivos": [0.0, 1.0] * quantas,
            "Verdadeiros positivos": [0.0, 1.0] * quantas,
        }
    )


@pytest.mark.parametrize(("quantas", "altura"), [(1, 380), (2, 400), (12, 600)])
def test_roc_cresce_com_a_legenda_para_as_curvas_nao_sumirem(quantas, altura):
    # A altura inclui a legenda (uma linha por classe): fixa, as curvas sumiam.
    assert (
        graficos.criar_grafico_roc(_curvas_roc(quantas)).to_dict()["height"] == altura
    )


def test_legenda_do_erro_fica_embaixo_para_nao_espremer_os_pontos():
    previsoes = pd.DataFrame({"Real": [1.0, 2.0], "Previsto": [1.1, 1.9]})
    camadas = graficos.criar_grafico_previsoes(previsoes).to_dict()["layer"]
    assert camadas[1]["encoding"]["color"]["legend"]["orient"] == "bottom"


@pytest.mark.parametrize(
    ("colunas", "classes", "empilha"),
    [
        (["temperatura", "tempo_de_emprego_anos"], ["calote", "pagou"], False),
        (["area_total_construida_em_metros"], [], True),
        (["x"], ["desgaste", "sem falha", "superaquecimento"], True),
        (["x"], [str(i) for i in range(11)], False),
        (["x"], [f"faixa {i}" for i in range(11)], True),
    ],
)
def test_nomes_compridos_pedem_os_graficos_um_embaixo_do_outro(
    colunas, classes, empilha
):
    assert graficos.nomes_pedem_largura_total(colunas, classes) is empilha


@pytest.mark.parametrize(
    ("classes", "angulo"),
    [
        (["desgaste", "sem falha", "superaquecimento"], -90),
        (["calote", "pagou"], 0),
    ],
)
def test_nomes_do_topo_da_matriz_ficam_em_pe_quando_nao_cabem_deitados(classes, angulo):
    valores = [[1] * len(classes) for _ in classes]
    matriz = pd.DataFrame(valores, index=classes, columns=classes)
    matriz.index.name, matriz.columns.name = "Real", "Previsto"
    eixo = graficos.criar_grafico_confusao(matriz).to_dict()["layer"][0]["encoding"]
    assert eixo["x"]["axis"]["labelAngle"] == angulo


def test_eixo_com_diferenca_quase_zero_nao_quebra():
    # Um backup adulterado pode trazer uma importância menor que qualquer conta.
    assert graficos._marcas_redondas(0.0, 5e-324) == [0.0]


@pytest.mark.parametrize("nome", ["distribuição de texto", "classes"])
def test_titulo_do_eixo_fica_acima_das_barras_e_nao_sobre_os_nomes(nome):
    # De pé, à esquerda, o título ficava por cima dos nomes compridos.
    eixo = _montar_graficos_de_categorias()[nome].to_dict()["encoding"]["y"]["axis"]
    assert eixo["titleAngle"] == 0
    assert eixo["titleY"] < 0
    assert eixo["titleAlign"] == "left"


def test_balanco_das_classes_nao_mostra_pedacos_de_exemplo():
    # Com poucas linhas, o eixo mostrava 0,2, 0,4... exemplo.
    grafico = _montar_graficos_de_categorias()["classes"].to_dict()
    assert grafico["encoding"]["x"]["axis"]["tickMinStep"] == 1


def test_nota_muito_pequena_nao_aparece_como_zero_nos_graficos():
    comparacao = pd.DataFrame(
        {
            "Experimento": ["A", "B"],
            "Nota": [0.0000021, 0.0000032],
            "Desvio": [None, None],
            "Inicio": [None, None],
            "Fim": [None, None],
            "Chute": [0.0000051, None],
        }
    )
    escrito = json.dumps(graficos.criar_grafico_comparacao(comparacao, "MAE").to_dict())
    assert ".3f" not in escrito
    assert ",.8f" in escrito
    previsoes = pd.DataFrame({"Real": [0.00002, 0.00001], "Previsto": [0.00001] * 2})
    escrito = json.dumps(graficos.criar_grafico_previsoes(previsoes).to_dict())
    assert ",.7f" in escrito
    tentativas = pd.DataFrame({"Valor": [1, 2], "Nota": [0.0000021, 0.0000032]})
    busca = graficos.criar_grafico_busca(tentativas, "x", "MAE", 0.0000051, False)
    assert ",.8f" in json.dumps(busca.to_dict())
