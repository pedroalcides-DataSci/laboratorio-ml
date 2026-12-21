"""Página para usar um modelo salvo em um CSV novo."""

import streamlit as st

from laboratorio_ml.motor import dados, historico, modelos_salvos
from laboratorio_ml.tela import escolha_dados, exportacao, formato

LINHAS_NA_TELA = 200
MODELOS_NA_MEMORIA = 2  # um modelo grande pode ter mais de 100 MB


@st.cache_resource(show_spinner="Abrindo o modelo...", max_entries=MODELOS_NA_MEMORIA)
def _abrir_modelo_guardado(numero: int, marca: tuple[int, int]) -> dict:
    """Abre o modelo do disco uma vez só. A marca muda se ele for salvo de novo."""
    return modelos_salvos.carregar_modelo(numero)


def _rotular_modelo(experimento: dict) -> str:
    """Texto da lista de modelos: Nº 5 · Random Forest em Iris (2026-12-20 10:30)."""
    return (
        f"Nº {experimento['id']} · {experimento['modelo']} em {experimento['dados']} "
        f"({experimento['data_hora'][:16]})"
    )


def _mostrar_resumo(pacote: dict) -> None:
    """Diz o que o modelo prevê e quais colunas o arquivo novo precisa ter."""
    if pacote["versao_diferente"]:
        st.warning(
            "Este modelo foi salvo com outra versão do scikit-learn "
            f"({pacote['versao_sklearn']}). Ele pode se comportar de outro jeito: "
            "se algo parecer estranho, treine e salve de novo."
        )
    st.markdown(
        f"Prevê **{pacote['alvo']}** ({pacote['tipo_problema'].lower()}), treinado com "
        f'os dados "{pacote["dados"]}".'
    )
    tipos = {"numero": "número", "texto": "texto"}
    st.caption(
        "Colunas que o arquivo novo precisa ter: "
        + ", ".join(f"{c} ({tipos[t]})" for c, t in pacote["tipos"].items())
    )


def _prever_e_mostrar(pacote: dict, numero: int, tabela, nome_arquivo: str) -> None:
    """Botão de prever, tabela com as previsões e botão para baixar."""
    identificacao = (numero, dados.calcular_impressao_digital(tabela))
    if st.button("Prever", type="primary", key="prever"):
        st.session_state.pop("previsoes", None)
        st.session_state["previsoes"] = (
            identificacao,
            modelos_salvos.prever(pacote, tabela),
        )
    guardado = st.session_state.get("previsoes")
    if guardado is None or guardado[0] != identificacao:
        return  # as previsões guardadas são de outro modelo ou outro arquivo
    previsoes = guardado[1]
    st.subheader("Previsões")
    st.caption(f"{len(previsoes)} linhas previstas.")
    st.dataframe(
        formato.estilizar_tabela_livre(previsoes.head(LINHAS_NA_TELA)),
        hide_index=True,
    )
    if len(previsoes) > LINHAS_NA_TELA:
        st.caption(
            f"A tela mostra só as primeiras {LINHAS_NA_TELA}; o arquivo tem todas."
        )
    st.download_button(
        "Baixar previsões (CSV)",
        data=exportacao.montar_csv_para_excel(previsoes),
        file_name=f"previsoes_{nome_arquivo.removesuffix('.csv')}.csv",
        mime="text/csv",
        icon=":material/download:",
        key="baixar_previsoes",
    )


def mostrar() -> None:
    """Desenha a página inteira."""
    st.title("Prever com um modelo salvo")
    salvos = modelos_salvos.numeros_salvos()
    experimentos = [e for e in historico.listar_experimentos() if e["id"] in salvos]
    if not experimentos:
        st.info(
            'Nenhum modelo salvo ainda. Treine um modelo e clique em "Salvar este '
            'modelo" no resultado.'
        )
        return

    por_numero = {e["id"]: e for e in experimentos}
    numero = st.selectbox(
        "Modelo",
        list(por_numero),
        format_func=lambda n: _rotular_modelo(por_numero[n]),
        key="modelo_salvo",
    )
    try:
        pacote = _abrir_modelo_guardado(numero, modelos_salvos.marca_do_arquivo(numero))
        _mostrar_resumo(pacote)
        escolha = escolha_dados.escolher_csv(
            "prever_", "Envie o CSV com os dados novos para o modelo prever."
        )
        if escolha is not None:
            _, nome_arquivo, tabela = escolha
            st.caption(f"{len(tabela)} linhas e {tabela.shape[1]} colunas.")
            _prever_e_mostrar(pacote, numero, tabela, nome_arquivo)
    except dados.ErroLaboratorio as erro:
        st.session_state.pop("previsoes", None)
        st.error(str(erro))
