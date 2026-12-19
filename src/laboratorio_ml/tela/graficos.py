"""Gráficos dos resultados, feitos com o Altair (já vem com o Streamlit)."""

import altair as alt
import pandas as pd
import streamlit as st

MAXIMO_COLUNAS_NO_GRAFICO = 15

# Cores para categorias (uma por classe). Paleta de Okabe-Ito, pensada para quem tem
# daltonismo, em duas versões: tons mais escuros no tema claro, mais vivos no escuro.
CATEGORIAS_CLARO = [
    "#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9", "#8c8c00", "#555555",
]  # fmt: skip
CATEGORIAS_ESCURO = [
    "#56b4e9", "#e69f00", "#2fc79a", "#f0e442", "#cc79a7", "#ff8a4c", "#6c9bff", "#b8b8b8",
]  # fmt: skip


def _escolher_cores() -> dict[str, str]:
    """Devolve as cores que combinam com o tema claro ou escuro da tela."""
    if st.context.theme.type == "dark":
        return {
            "acerto": "#1a9e7a",  # verde-azulado
            "erro": "#e0581f",  # laranja (distingue de verde mesmo no daltonismo)
            "fraco": "#2b4a7a",
            "forte": "#6cb2ff",
            "texto": "#efefef",
            "apoio": "#9c9c9c",
        }
    return {
        "acerto": "#0b7a5c",
        "erro": "#c2410c",
        "fraco": "#a9c8f0",
        "forte": "#1d4ed8",
        "texto": "#191919",
        "apoio": "#666666",
    }


def criar_grafico_importancia(importancia: pd.Series) -> alt.Chart:
    """Barras com as colunas mais importantes, da maior para a menor."""
    cores = _escolher_cores()
    tabela = (
        importancia.head(MAXIMO_COLUNAS_NO_GRAFICO)
        .rename_axis("Coluna")
        .reset_index(name="Importância")
    )
    return (
        alt.Chart(tabela)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Importância:Q"),
            color=alt.Color(
                "Importância:Q",
                scale=alt.Scale(range=[cores["fraco"], cores["forte"]]),
                legend=None,
            ),
            y=alt.Y("Coluna:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=["Coluna:N", alt.Tooltip("Importância:Q", format=".3f")],
        )
        .properties(height=alt.Step(26))
    )


def criar_grafico_confusao(matriz: pd.DataFrame) -> alt.LayerChart:
    """Quadro de acertos (verde) e erros (laranja): cor forte = mais exemplos."""
    cores = _escolher_cores()
    classes = matriz.index.tolist()
    tabela = matriz.stack().reset_index(name="Exemplos")
    tabela["Resultado"] = (tabela["Real"] == tabela["Previsto"]).map(
        {True: "Acerto", False: "Erro"}
    )
    maximo = float(tabela["Exemplos"].max())
    base = alt.Chart(tabela).encode(
        x=alt.X("Previsto:N", sort=classes, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Real:N", sort=classes),
        tooltip=["Real:N", "Previsto:N", "Exemplos:Q", "Resultado:N"],
    )
    # A mesma escala de força nos dois grupos, para a intensidade ser comparável.
    forca = alt.Opacity(
        "Exemplos:Q",
        scale=alt.Scale(domain=[0, maximo], range=[0.06, 1]),
        legend=None,
    )
    camadas = [
        base.transform_filter(alt.datum.Resultado == resultado)
        .mark_rect(color=cores[chave], cornerRadius=4)
        .encode(opacity=forca)
        for resultado, chave in [("Acerto", "acerto"), ("Erro", "erro")]
    ]
    # Texto branco nos quadros fortes, para continuar legível.
    numeros = base.mark_text(fontSize=15).encode(
        text="Exemplos:Q",
        color=alt.condition(
            alt.datum.Exemplos > maximo * 0.6,
            alt.value("#ffffff"),
            alt.value(cores["texto"]),
        ),
    )
    return alt.layer(*camadas, numeros).properties(height=max(220, 45 * len(classes)))


def calcular_limites_previsoes(previsoes: pd.DataFrame) -> list[float]:
    """Menor e maior valor entre o real e o previsto (a coluna Erro não conta)."""
    valores = previsoes[["Real", "Previsto"]]
    return [float(valores.min().min()), float(valores.max().max())]


def criar_grafico_previsoes(previsoes: pd.DataFrame) -> alt.LayerChart:
    """Pontos de real × previsto. Na linha tracejada, a previsão seria perfeita.

    A cor mostra o tamanho do erro: verde = perto do real, laranja = longe.
    """
    cores = _escolher_cores()
    limites = calcular_limites_previsoes(previsoes)
    previsoes = previsoes.assign(Erro=(previsoes["Real"] - previsoes["Previsto"]).abs())
    escala = alt.Scale(domain=limites, nice=True, zero=False)
    linha = (
        alt.Chart(pd.DataFrame({"Real": limites, "Previsto": limites}))
        .mark_line(color=cores["apoio"], strokeDash=[6, 4], strokeWidth=2)
        .encode(x=alt.X("Real:Q", scale=escala), y=alt.Y("Previsto:Q", scale=escala))
    )
    pontos = (
        alt.Chart(previsoes)
        .mark_circle(size=70, opacity=0.75)
        .encode(
            x=alt.X("Real:Q", scale=escala),
            y=alt.Y("Previsto:Q", scale=escala),
            color=alt.Color(
                "Erro:Q",
                scale=alt.Scale(range=[cores["acerto"], cores["erro"]]),
                legend=alt.Legend(title="Tamanho do erro"),
            ),
            tooltip=[
                alt.Tooltip("Real:Q", format=".2f"),
                alt.Tooltip("Previsto:Q", format=".2f"),
                alt.Tooltip("Erro:Q", format=".2f"),
            ],
        )
    )
    return (linha + pontos).properties(height=380)


def criar_grafico_comparacao(
    comparacao: pd.DataFrame, nome_nota: str
) -> alt.LayerChart:
    """Uma barra por experimento. Traço escuro = variação da validação; laranja = chute."""
    cores = _escolher_cores()
    base = alt.Chart(comparacao).encode(
        y=alt.Y("Experimento:N", sort=None, title=None, axis=alt.Axis(labelLimit=260))
    )
    # Barras meio transparentes: assim a linha de variação aparece por cima delas.
    barras = base.mark_bar(
        color=cores["forte"], opacity=0.55, cornerRadiusEnd=4
    ).encode(
        x=alt.X("Nota:Q", title=nome_nota),
        tooltip=[
            "Experimento:N",
            alt.Tooltip("Nota:Q", format=".3f"),
            alt.Tooltip("Desvio:Q", format=".3f"),
            alt.Tooltip("Chute:Q", format=".3f"),
        ],
    )
    variacao = (
        base.transform_filter("isValid(datum.Inicio)")
        .mark_rule(color=cores["texto"], strokeWidth=2)
        .encode(x="Inicio:Q", x2="Fim:Q")
    )
    chute = (
        base.transform_filter("isValid(datum.Chute)")
        .mark_tick(color=cores["erro"], thickness=3, size=26)
        .encode(x="Chute:Q")
    )
    return (barras + variacao + chute).properties(height=alt.Step(36))


def criar_grafico_roc(curva: pd.DataFrame) -> alt.LayerChart:
    """Uma linha por classe. Quanto mais perto do canto de cima à esquerda, melhor."""
    cores = _escolher_cores()
    paleta = CATEGORIAS_ESCURO if st.context.theme.type == "dark" else CATEGORIAS_CLARO
    curva = curva.assign(
        Curva=[
            f"{classe} (AUC {auc:.3f})".replace(".", ",")
            for classe, auc in zip(curva["Classe"], curva["AUC"], strict=True)
        ]
    )
    ordem = list(dict.fromkeys(curva["Curva"]))
    escala = alt.Scale(domain=[0, 1])
    diagonal = (
        alt.Chart(
            pd.DataFrame({"Falsos positivos": [0, 1], "Verdadeiros positivos": [0, 1]})
        )
        .mark_line(color=cores["apoio"], strokeDash=[6, 4], strokeWidth=2)
        .encode(
            x=alt.X("Falsos positivos:Q", scale=escala),
            y=alt.Y("Verdadeiros positivos:Q", scale=escala),
        )
    )
    linhas = (
        alt.Chart(curva)
        .mark_line(strokeWidth=2.5, interpolate="step-after")
        .encode(
            x=alt.X(
                "Falsos positivos:Q", scale=escala, title="Falsos positivos (taxa)"
            ),
            y=alt.Y(
                "Verdadeiros positivos:Q",
                scale=escala,
                title="Acertos nos positivos (taxa)",
            ),
            color=alt.Color(
                "Curva:N",
                sort=ordem,
                scale=alt.Scale(domain=ordem, range=paleta),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=[
                "Curva:N",
                alt.Tooltip("Falsos positivos:Q", format=".2f"),
                alt.Tooltip("Verdadeiros positivos:Q", format=".2f"),
            ],
        )
    )
    return (diagonal + linhas).properties(height=380)
