"""Gráficos dos resultados, feitos com o Altair (já vem com o Streamlit)."""

import altair as alt
import pandas as pd
import streamlit as st

MAXIMO_COLUNAS_NO_GRAFICO = 15


def _escolher_cores() -> dict[str, str]:
    """Devolve as cores que combinam com o tema claro ou escuro da tela."""
    if st.context.theme.type == "dark":
        return {"principal": "#338ced", "texto": "#efefef", "apoio": "#9c9c9c"}
    return {"principal": "#257de0", "texto": "#191919", "apoio": "#666666"}


def criar_grafico_importancia(importancia: pd.Series) -> alt.Chart:
    """Barras com as colunas mais importantes, da maior para a menor."""
    tabela = (
        importancia.head(MAXIMO_COLUNAS_NO_GRAFICO)
        .rename_axis("Coluna")
        .reset_index(name="Importância")
    )
    return (
        alt.Chart(tabela)
        .mark_bar(color=_escolher_cores()["principal"], cornerRadiusEnd=4)
        .encode(
            x=alt.X("Importância:Q"),
            y=alt.Y("Coluna:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=["Coluna:N", alt.Tooltip("Importância:Q", format=".3f")],
        )
        .properties(height=alt.Step(26))
    )


def criar_grafico_confusao(matriz: pd.DataFrame) -> alt.LayerChart:
    """Quadro de acertos e erros: quanto mais forte a cor, mais exemplos."""
    cores = _escolher_cores()
    classes = matriz.index.tolist()
    tabela = matriz.stack().reset_index(name="Exemplos")
    base = alt.Chart(tabela).encode(
        x=alt.X("Previsto:N", sort=classes, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Real:N", sort=classes),
        tooltip=["Real:N", "Previsto:N", "Exemplos:Q"],
    )
    quadros = base.mark_rect(color=cores["principal"], cornerRadius=4).encode(
        opacity=alt.Opacity("Exemplos:Q", scale=alt.Scale(range=[0.06, 1]), legend=None)
    )
    # Texto branco nos quadros fortes, para continuar legível.
    limite = float(tabela["Exemplos"].max()) * 0.6
    numeros = base.mark_text(fontSize=15).encode(
        text="Exemplos:Q",
        color=alt.condition(
            alt.datum.Exemplos > limite,
            alt.value("#ffffff"),
            alt.value(cores["texto"]),
        ),
    )
    return (quadros + numeros).properties(height=max(220, 45 * len(classes)))


def criar_grafico_previsoes(previsoes: pd.DataFrame) -> alt.LayerChart:
    """Pontos de real × previsto. Na linha tracejada, a previsão seria perfeita."""
    cores = _escolher_cores()
    limites = [float(previsoes.min().min()), float(previsoes.max().max())]
    escala = alt.Scale(domain=limites, nice=True, zero=False)
    linha = (
        alt.Chart(pd.DataFrame({"Real": limites, "Previsto": limites}))
        .mark_line(color=cores["apoio"], strokeDash=[6, 4], strokeWidth=2)
        .encode(x=alt.X("Real:Q", scale=escala), y=alt.Y("Previsto:Q", scale=escala))
    )
    pontos = (
        alt.Chart(previsoes)
        .mark_circle(color=cores["principal"], size=70, opacity=0.55)
        .encode(
            x=alt.X("Real:Q", scale=escala),
            y=alt.Y("Previsto:Q", scale=escala),
            tooltip=[
                alt.Tooltip("Real:Q", format=".2f"),
                alt.Tooltip("Previsto:Q", format=".2f"),
            ],
        )
    )
    return (linha + pontos).properties(height=380)
