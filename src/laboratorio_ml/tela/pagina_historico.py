"""Página com todos os experimentos já feitos."""

import json

import pandas as pd
import streamlit as st

from laboratorio_ml.motor import historico, modelos
from laboratorio_ml.tela import pagina_treinar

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


def encontrar_dados_alterados(experimentos: list[dict]) -> list[str]:
    """Devolve os nomes de dados que aparecem com mais de uma impressão digital."""
    impressoes: dict[str, set[str]] = {}
    for experimento in experimentos:
        if experimento["impressao_digital"]:  # os experimentos antigos não têm
            impressoes.setdefault(experimento["dados"], set()).add(
                experimento["impressao_digital"]
            )
    return sorted(nome for nome, codigos in impressoes.items() if len(codigos) > 1)


def formatar_validacao(experimento: dict) -> str:
    """Resume a validação cruzada em texto: "Acurácia 0,912 ± 0,031; F1 ..."."""
    notas = experimento["validacao"].get("notas_modelo", {})
    return "; ".join(
        f"{nome} {pagina_treinar.formatar_media_e_desvio(nota)}"
        for nome, nota in notas.items()
    )


def _montar_tabela(experimentos: list[dict]) -> pd.DataFrame:
    """Uma linha por experimento, com as notas do teste e do treino."""
    linhas = []
    for experimento in experimentos:
        linha = {
            "Nº": experimento["id"],
            "Data": experimento["data_hora"],
            "Dados": experimento["dados"],
            "Impressão": experimento["impressao_digital"],
            "Alvo": experimento["alvo"],
            "Modelo": experimento["modelo"],
        }
        for nome, nota in experimento["notas_teste"].items():
            linha[f"{nome} (teste)"] = round(nota, 3)
            linha[f"{nome} (treino)"] = round(experimento["notas_treino"][nome], 3)
            if nome in experimento["notas_referencia"]:
                linha[f"{nome} (chute)"] = round(
                    experimento["notas_referencia"][nome], 3
                )
        linhas.append(linha)
    return pd.DataFrame(linhas)


def montar_csv(experimentos: list[dict]) -> bytes:
    """Monta o CSV para baixar: a tabela da tela mais os detalhes de cada experimento.

    Usa ";" e vírgula decimal, que o Excel em português abre direto.
    """
    tabela = _montar_tabela(experimentos)
    tabela["Tipo de problema"] = [e["tipo_problema"] for e in experimentos]
    tabela["Validação cruzada"] = [formatar_validacao(e) for e in experimentos]
    tabela["Colunas usadas"] = [", ".join(e["colunas"]) for e in experimentos]
    tabela["Parâmetros"] = [
        json.dumps(e["parametros"], ensure_ascii=False) for e in experimentos
    ]
    tabela["Parte usada no teste"] = [e["tamanho_teste"] for e in experimentos]
    tabela["Semente"] = [e["semente"] for e in experimentos]
    tabela["Linhas usadas"] = [e["linhas"] for e in experimentos]
    return tabela.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")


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
    if experimento["validacao"]:
        configuracao["Validação cruzada"] = formatar_validacao(experimento)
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
    for nome in encontrar_dados_alterados(experimentos):
        st.warning(
            f'Os dados "{nome}" aparecem com conteúdos diferentes (coluna Impressão). '
            "Não compare as notas desses experimentos."
        )
    st.dataframe(_montar_tabela(experimentos), hide_index=True)
    st.caption("Só compare notas de experimentos com os mesmos dados e o mesmo alvo.")
    st.download_button(
        "Baixar tabela (CSV)",
        data=montar_csv(experimentos),
        file_name="historico_experimentos.csv",
        mime="text/csv",
        icon=":material/download:",
        key="baixar_historico",
    )

    st.subheader("Detalhes")
    por_numero = {experimento["id"]: experimento for experimento in experimentos}
    numero = st.selectbox("Número do experimento", list(por_numero), key="detalhe")
    _mostrar_detalhes(por_numero[numero])
