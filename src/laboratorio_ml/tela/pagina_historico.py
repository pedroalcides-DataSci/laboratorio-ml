"""Página com todos os experimentos já feitos."""

import pandas as pd
import streamlit as st

from laboratorio_ml.motor import historico, modelos

FILTROS = {"Dados": "dados", "Tipo de problema": "tipo_problema", "Modelo": "modelo"}


def _filtrar_experimentos(experimentos: list[dict]) -> list[dict]:
    """Mostra os filtros e devolve os experimentos escolhidos (vazio = todos)."""
    for area, (rotulo, campo) in zip(st.columns(3), FILTROS.items(), strict=True):
        opcoes = sorted({experimento[campo] for experimento in experimentos})
        escolhidos = area.multiselect(
            rotulo, opcoes, placeholder="Todos", key=f"filtro_{campo}"
        )
        if escolhidos:
            experimentos = [e for e in experimentos if e[campo] in escolhidos]
    return experimentos


def _montar_tabela(experimentos: list[dict]) -> pd.DataFrame:
    """Uma linha por experimento, com as notas do teste e do treino."""
    linhas = []
    for experimento in experimentos:
        linha = {
            "Nº": experimento["id"],
            "Data": experimento["data_hora"],
            "Dados": experimento["dados"],
            "Alvo": experimento["alvo"],
            "Modelo": experimento["modelo"],
        }
        for nome, nota in experimento["notas_teste"].items():
            linha[f"{nome} (teste)"] = round(nota, 3)
            linha[f"{nome} (treino)"] = round(experimento["notas_treino"][nome], 3)
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _mostrar_detalhes(experimento: dict) -> None:
    """Mostra os parâmetros e as colunas usadas em um experimento."""
    regras = modelos.PARAMETROS[experimento["modelo"]]
    configuracao = {
        regras[nome]["rotulo"]: valor
        for nome, valor in experimento["parametros"].items()
    }
    configuracao["Parte usada no teste"] = experimento["tamanho_teste"]
    configuracao["Semente"] = experimento["semente"]
    configuracao["Linhas usadas"] = experimento["linhas"]
    st.table(
        pd.DataFrame(
            {"Valor": [str(valor) for valor in configuracao.values()]},
            index=pd.Index(configuracao, name="Configuração"),
        )
    )
    st.markdown("**Colunas usadas**")
    st.text(", ".join(experimento["colunas"]))


def mostrar() -> None:
    """Desenha a página inteira."""
    st.title("Histórico de experimentos")
    experimentos = historico.listar_experimentos()
    if not experimentos:
        st.info("Nenhum experimento ainda. Treine um modelo na página Treinar.")
        return

    experimentos = _filtrar_experimentos(experimentos)
    if not experimentos:
        st.info("Nenhum experimento combina com esses filtros.")
        return
    st.dataframe(_montar_tabela(experimentos), hide_index=True)
    st.caption("Só compare notas de experimentos com os mesmos dados e o mesmo alvo.")

    st.subheader("Detalhes")
    por_numero = {experimento["id"]: experimento for experimento in experimentos}
    numero = st.selectbox("Número do experimento", list(por_numero), key="detalhe")
    _mostrar_detalhes(por_numero[numero])
