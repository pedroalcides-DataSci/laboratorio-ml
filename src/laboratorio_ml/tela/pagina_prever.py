"""Página para usar um modelo salvo em um CSV novo."""

import pandas as pd
import streamlit as st

from laboratorio_ml.motor import dados, historico, modelos_salvos
from laboratorio_ml.tela import escolha_dados, exportacao, formato

LINHAS_NA_TELA = 200
MODELOS_NA_MEMORIA = 2  # um modelo grande pode ter mais de 100 MB
# A tabela não quebra linha dentro da célula, então a coluna de aviso ganha a largura
# (em pixels) que a frase mais longa pede. Medido com a letra do app (tamanho 15).
PIXELS_POR_LETRA_DO_AVISO = 6.5
LARGURA_MINIMA_DO_AVISO = 400
LARGURA_MAXIMA_DO_AVISO = 2400


@st.cache_resource(show_spinner="Abrindo o modelo...", max_entries=MODELOS_NA_MEMORIA)
def _abrir_modelo_guardado(numero: int, marca: tuple[int, int]) -> dict:
    """Abre o modelo do disco uma vez só. A marca muda se ele for salvo de novo."""
    return modelos_salvos.carregar_modelo(numero)


def _rotular_modelo(experimento: dict) -> str:
    """Texto da lista de modelos: Nº 5 · Random Forest em Calote (2026-12-20 10:30).

    Com nome dado pela pessoa: Nº 5 · Meu nome · Random Forest em Calote (...).
    """
    return (
        f"{formato.rotular_experimento(experimento)} · {experimento['modelo']} em "
        f"{experimento['dados']} ({experimento['data_hora'][:16]})"
    )


def _mostrar_resumo(pacote: dict) -> None:
    """Diz o que o modelo prevê e quais colunas o arquivo novo precisa ter."""
    if pacote["versao_diferente"]:
        st.warning(
            "Este modelo foi salvo com outras versões de: "
            f"{', '.join(pacote['versoes_diferentes'])}. Ele pode se comportar de outro "
            "jeito: se algo parecer estranho, treine e salve de novo."
        )
    if pacote["sem_impressao"]:
        st.caption(
            "Este modelo foi salvo antes da conferência do arquivo: o app não sabe se "
            "ele foi alterado. Se não tiver certeza, treine e salve de novo."
        )
    if "perfil" not in pacote:
        st.caption(
            "Este modelo foi salvo antes dos avisos de dados estranhos: o app não "
            "confere se há categorias novas ou números fora da faixa. Treine e salve de "
            "novo para ter essa checagem."
        )
    alvo, nome_dados = map(formato.proteger_markdown, (pacote["alvo"], pacote["dados"]))
    st.markdown(
        f"Prevê **{alvo}** ({pacote['tipo_problema'].lower()}), treinado com "
        f'os dados "{nome_dados}".'
    )
    tipos = {"numero": "número", "texto": "texto"}
    st.caption(
        "Colunas que o arquivo novo precisa ter: "
        + ", ".join(
            f"{formato.proteger_markdown(c)} ({tipos[t]})"
            for c, t in pacote["tipos"].items()
        )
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
    _avisar_dados_estranhos(previsoes)
    st.dataframe(
        _preparar_tabela_para_a_tela(previsoes.head(LINHAS_NA_TELA)),
        hide_index=True,
        column_config=_configurar_colunas(previsoes),
    )
    if len(previsoes) > LINHAS_NA_TELA:
        st.caption(
            f"A tela mostra só as primeiras {LINHAS_NA_TELA}; o arquivo tem todas."
        )
    st.download_button(
        "Baixar previsões (CSV)",
        data=lambda: exportacao.montar_csv_para_excel(previsoes),  # só ao clicar
        file_name=f"previsoes_{nome_arquivo.removesuffix('.csv')}.csv",
        mime="text/csv",
        icon=":material/download:",
        key="baixar_previsoes",
    )


def _preparar_tabela_para_a_tela(previsoes: pd.DataFrame) -> pd.DataFrame:
    """Vírgula decimal, casas iguais por coluna e "—"; o que o modelo calculou, com 3 casas."""
    pronta = formato.formatar_tabela_com_casas_iguais(previsoes)
    coluna = previsoes.attrs.get("coluna_probabilidade")
    if coluna is not None:
        pronta[coluna] = [formato.formatar_numero(valor) for valor in previsoes[coluna]]
    else:  # regressão: a previsão é um número
        coluna = previsoes.attrs["coluna_previsao"]
        pronta[coluna] = formato.formatar_previsoes(previsoes[coluna])
    return pronta


def _largura_do_aviso(avisos: pd.Series) -> int:
    """Largura em pixels para a frase mais longa caber inteira (a tabela rola de lado)."""
    maior = int(avisos.astype(str).str.len().max()) if len(avisos) else 0
    largura = int(maior * PIXELS_POR_LETRA_DO_AVISO) + 24
    return min(max(largura, LARGURA_MINIMA_DO_AVISO), LARGURA_MAXIMA_DO_AVISO)


def _configurar_colunas(previsoes: pd.DataFrame) -> dict:
    """Números à direita e a coluna de aviso larga, para a frase caber inteira."""
    aviso = previsoes.attrs.get("coluna_aviso")
    configuracao = formato.alinhar_numeros_a_direita(previsoes)
    if aviso is not None:
        configuracao[aviso] = st.column_config.TextColumn(
            width=_largura_do_aviso(previsoes[aviso])
        )
    return configuracao


def _avisar_dados_estranhos(previsoes) -> None:
    """Avisa quantas linhas têm categoria nova ou número fora do que o modelo viu."""
    coluna = previsoes.attrs.get("coluna_aviso")
    if coluna is None:
        return
    com_aviso = previsoes[coluna] != ""
    quantas = int(com_aviso.sum())
    tem, dessas = ("tem", "dessa linha") if quantas == 1 else ("têm", "dessas linhas")
    frase = (
        f"{quantas} de {len(previsoes)} linhas {tem} dados fora do que o "
        f'modelo viu no treino (veja a coluna "{coluna}"). A previsão {dessas} '
        "tem muito menos base: confira antes de usar. "
        f"Primeiro caso: {previsoes.loc[com_aviso, coluna].iloc[0]}."
    )
    st.warning(formato.proteger_markdown(frase))


def apagar_modelo_salvo(numero: int) -> None:
    """Apaga só o arquivo do modelo (o experimento fica no Histórico) e limpa a tela."""
    modelos_salvos.apagar_modelo(numero)
    _abrir_modelo_guardado.clear()  # solta da memória o modelo que estava aberto
    st.session_state.pop("previsoes", None)
    st.session_state["mensagem_modelo_apagado"] = (
        f"O modelo do experimento Nº {numero} foi apagado. O experimento continua no "
        "Histórico."
    )


@st.dialog("Apagar este modelo salvo?")
def _confirmar_apagar_modelo(experimento: dict) -> None:
    """Pede a confirmação e diz o que será perdido. Não dá para desfazer."""
    numero = experimento["id"]
    tamanho = formato.formatar_tamanho(modelos_salvos.tamanho_em_mb(numero))
    origem = f"{experimento['modelo']} em {experimento['dados']}"
    st.write(
        f"Vai apagar o arquivo do modelo do experimento Nº {numero} "
        f"({formato.proteger_markdown(origem)}, {tamanho}). Você não "
        "poderá mais usá-lo aqui na página Prever. Não dá para desfazer."
    )
    st.caption(
        "O experimento, as notas e as anotações continuam no Histórico. Para ter o "
        'modelo de novo, treine com as mesmas escolhas ("Repetir este experimento") e '
        'clique em "Salvar este modelo".'
    )
    esquerda, direita = st.columns(2)
    if esquerda.button(
        "Apagar o modelo", type="primary", key="confirmar_apagar_modelo"
    ):
        apagar_modelo_salvo(numero)
        st.rerun()
    if direita.button("Cancelar", key="cancelar_apagar_modelo"):
        st.rerun()


def _mostrar_arquivo_do_modelo(experimento: dict) -> None:
    """Mostra o tamanho do arquivo e o botão de apagar só o modelo."""
    tamanho = formato.formatar_tamanho(modelos_salvos.tamanho_em_mb(experimento["id"]))
    # Linha horizontal: o botão fica colado ao texto, e não solto na ponta da página.
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"Arquivo do modelo: {tamanho}.", width="content")
        if st.button(
            "Apagar este modelo salvo", key="apagar_modelo", icon=":material/delete:"
        ):
            _confirmar_apagar_modelo(experimento)


def mostrar() -> None:
    """Desenha a página inteira."""
    st.title("Prever com um modelo salvo")
    mensagem = st.session_state.pop("mensagem_modelo_apagado", None)
    if mensagem:
        st.success(mensagem)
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
    _mostrar_arquivo_do_modelo(por_numero[numero])
    try:
        pacote = _abrir_modelo_guardado(numero, modelos_salvos.marca_do_arquivo(numero))
        modelos_salvos.conferir_dono(pacote, por_numero[numero])
        _mostrar_resumo(pacote)
        escolha = escolha_dados.escolher_csv(
            "prever_",
            "Envie o CSV com os dados novos para o modelo prever.",
            modelos_salvos.colunas_de_texto(pacote),
        )
        if escolha is not None:
            _, nome_arquivo, tabela = escolha
            st.caption(f"{len(tabela)} linhas e {tabela.shape[1]} colunas.")
            _prever_e_mostrar(pacote, numero, tabela, nome_arquivo)
    except dados.ErroLaboratorio as erro:
        st.session_state.pop("previsoes", None)
        st.error(formato.proteger_markdown(str(erro)))
