"""Mostra as réguas: o que um modelo simples acerta, para comparar com o seu."""

import pandas as pd
import streamlit as st

from laboratorio_ml.tela import formato


def montar_tabela_de_reguas(
    reguas: dict,
    notas_chute: dict[str, float],
    notas_do_modelo: dict[str, float] | None,
    rotulo_do_modelo: str,
) -> pd.DataFrame:
    """Uma linha por régua (e a do seu modelo), uma coluna por nota, já formatadas."""
    linhas = {"Chute": notas_chute}
    recente = reguas.get("chute_recente")
    if recente:
        linhas[f"Chute recente (últimas {recente['linhas']} linhas)"] = recente["notas"]
    if "arvore" in reguas:
        linhas["Árvore pequena (até 3 perguntas)"] = reguas["arvore"]["notas"]
    if notas_do_modelo is not None:
        linhas[rotulo_do_modelo] = notas_do_modelo
    return pd.DataFrame(
        {
            nome: [
                formato.formatar_numero(
                    notas[nome], formato.casas_da_nota(nome, nota_do_chute)
                )
                for notas in linhas.values()
            ]
            for nome, nota_do_chute in notas_chute.items()
        },
        index=pd.Index(linhas, name="Régua (notas no teste)"),
    )


def mostrar_perguntas_da_arvore(reguas: dict) -> None:
    """A regra da árvore pequena, num quadro que abre com um clique."""
    arvore = reguas.get("arvore")
    if not isinstance(arvore, dict) or not isinstance(arvore.get("regra"), list):
        return
    with st.expander("Ver as perguntas da árvore pequena"):
        # st.text: nomes de colunas do arquivo não podem virar formatação.
        st.text("\n".join(str(linha) for linha in arvore["regra"]))


def mostrar_reguas(
    reguas: dict,
    notas_chute: dict[str, float],
    notas_do_modelo: dict[str, float] | None,
    rotulo_do_modelo: str = "Seu modelo",
) -> None:
    """A tabela das réguas e as perguntas da árvore pequena."""
    st.markdown("**Réguas: o modelo vale a complicação?**")
    st.caption(
        "O chute não olha as colunas. A árvore pequena faz no máximo 3 perguntas "
        "sobre elas. Um modelo grande que quase não passa dela talvez não compense."
    )
    st.table(
        montar_tabela_de_reguas(reguas, notas_chute, notas_do_modelo, rotulo_do_modelo)
    )
    mostrar_perguntas_da_arvore(reguas)
