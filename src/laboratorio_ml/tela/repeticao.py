"""Preenche a tela de Treinar com a configuração de um experimento do histórico."""

import pandas as pd
import streamlit as st

from laboratorio_ml import config
from laboratorio_ml.motor import dados, exemplos, modelos, preparacao, treino
from laboratorio_ml.tela.controles import MODO_UM_TREINO, ROTULOS_DA_SEPARACAO

NOVA = "repeticao_nova"  # pedido que a página Treinar ainda não viu
PENDENTE = "repeticao_pendente"  # já visto, esperando os dados carregarem
NOME_PEDIDO = "nome_pedido"  # nome que a busca quer ver no campo de nome do treino


def pedir_repeticao(experimento: dict) -> None:
    """Guarda o experimento para a página Treinar preencher na próxima vez."""
    st.session_state[NOVA] = experimento


def pedir_nome_do_experimento(nome: str) -> None:
    """Guarda o nome para o campo "Nome do experimento" do treino já vir preenchido."""
    st.session_state[NOME_PEDIDO] = nome


def iniciar_se_houver_pedido() -> None:
    """Preenche os controles fixos de um pedido novo. Chamar antes de desenhar a tela."""
    experimento = st.session_state.pop(NOVA, None)
    if experimento is None:
        return
    st.session_state[PENDENTE] = experimento
    preencher_controles_fixos(experimento)
    preencher_exemplo(experimento)


def buscar_pendente() -> dict | None:
    """Devolve o experimento a repetir, se houver um esperando."""
    return st.session_state.get(PENDENTE)


def cancelar_repeticao() -> None:
    st.session_state.pop(PENDENTE, None)


def combina_com_os_dados(pendente: dict, fonte_exemplo: bool, nome_dados: str) -> bool:
    """Diz se os dados escolhidos na tela são os que o experimento pede.

    Exemplo: tem de ser o mesmo exemplo. CSV: vale qualquer arquivo enviado
    (o nome pode ter mudado), e a impressão digital avisa se o conteúdo mudou.
    """
    if eh_dado_de_exemplo(pendente):
        return fonte_exemplo and nome_dados == pendente["dados"]
    return not fonte_exemplo


def _valor_cabe_no_controle(regra: dict, valor) -> bool:
    """Confere se o valor salvo ainda é aceito pelo controle (as regras podem mudar)."""
    if "opcoes" in regra:
        return valor in regra["opcoes"]
    return (
        isinstance(valor, int | float) and regra["minimo"] <= valor <= regra["maximo"]
    )


def preencher_controles_fixos(experimento: dict) -> None:
    """Preenche os controles que não dependem dos dados: modelo, parâmetros e sorteio.

    Deve ser chamada antes de os controles serem desenhados.
    """
    modelo = experimento["modelo"]
    if modelo not in modelos.PARAMETROS:
        return
    estado = st.session_state
    estado["modelo"] = modelo
    estado["modo"] = MODO_UM_TREINO  # repetir uma tentativa da busca é um treino único
    for nome, valor in experimento["parametros"].items():
        regra = modelos.PARAMETROS[modelo].get(nome)
        if regra and _valor_cabe_no_controle(regra, valor):
            estado[f"{modelo}_{nome}"] = valor
    faixas = {
        "tamanho_teste": (config.TAMANHO_TESTE_MINIMO, config.TAMANHO_TESTE_MAXIMO),
        "semente": (0, config.SEMENTE_MAXIMA),
    }
    valores = {
        "tamanho_teste": experimento["tamanho_teste"],
        "semente": experimento["semente"],
    }
    # A validação de uma tentativa da busca era só nos dados de treino: não se repete aqui.
    com_validacao = bool(experimento["validacao"]) and not experimento.get(
        "grupo_busca"
    )
    if com_validacao:
        faixas["repeticoes"] = (1, config.REPETICOES_MAXIMAS)
        valores["repeticoes"] = experimento["validacao"]["repeticoes"]
    for chave, valor in valores.items():
        minimo, maximo = faixas[chave]
        if isinstance(valor, int | float) and minimo <= valor <= maximo:
            estado[chave] = valor
    estado["validacao"] = com_validacao
    modo = (experimento.get("divisao") or {}).get("modo")
    if modo in ROTULOS_DA_SEPARACAO:
        estado["divisao_modo"] = modo
    for campo, valor in experimento["preparacao"].items():
        regra = preparacao.OPCOES.get(campo)
        if regra and valor in regra["valores"]:
            estado[f"prep_{campo}"] = valor


def eh_dado_de_exemplo(experimento: dict) -> bool:
    """Diz se o experimento foi feito com um exemplo (e não com um CSV enviado)."""
    return experimento["dados"] in exemplos.EXEMPLOS


def preencher_exemplo(experimento: dict) -> None:
    """Escolhe o exemplo do experimento, se foi um exemplo (o CSV é enviado de novo)."""
    if eh_dado_de_exemplo(experimento):
        st.session_state["exemplo"] = experimento["dados"]


def _preencher_coluna_do_tempo(
    experimento: dict, chave: str, tabela: pd.DataFrame, alvo: str
) -> list[str]:
    """Escolhe de novo a coluna que dava a ordem do tempo (avisa se ela sumiu)."""
    divisao = experimento.get("divisao") or {}
    coluna = divisao.get("coluna", treino.ORDEM_DO_ARQUIVO)
    if not coluna:
        # Sem isto, uma coluna escolhida depois da tentativa continuaria valendo.
        if divisao.get("modo") == treino.TEMPO:
            st.session_state[f"divisao_coluna_{chave}"] = treino.ORDEM_DO_ARQUIVO
        return []
    if coluna in tabela.columns and coluna != alvo:
        st.session_state[f"divisao_coluna_{chave}"] = coluna
        return []
    aviso = (
        f'A coluna "{coluna}", que dava a ordem do tempo, não existe nestes dados. '
        "Escolha outra, ou use a ordem das linhas."
    )
    return [aviso]


def preencher_alvo_e_colunas(
    experimento: dict, identificacao: str, tabela: pd.DataFrame
) -> list[str]:
    """Preenche alvo, tipo e colunas quando os dados já carregaram.

    Devolve os avisos (arquivo diferente, colunas que faltam).
    """
    avisos = []
    nome_antigo = exemplos.NOME_ANTIGO_DO_ALVO in [
        experimento["alvo"],
        *experimento["colunas"],
    ]
    experimento = exemplos.traduzir_nome_antigo_do_alvo(experimento, tabela)
    codigo = dados.calcular_impressao_digital(tabela)
    # Exemplo antigo: só o nome da coluna a prever mudou, os valores são os mesmos.
    mudou_so_o_nome = nome_antigo and experimento["dados"] in exemplos.EXEMPLOS
    if (
        experimento["impressao_digital"]
        and codigo != experimento["impressao_digital"]
        and not mudou_so_o_nome
    ):
        avisos.append(
            f"Estes dados parecem diferentes dos originais (impressão {codigo} em vez "
            f"de {experimento['impressao_digital']}). As notas podem não bater."
        )
    alvo = experimento["alvo"]
    if alvo not in tabela.columns:
        avisos.append(f'A coluna alvo "{alvo}" não existe nestes dados. Escolha outra.')
        return avisos

    st.session_state[f"alvo_{identificacao}"] = alvo
    chave = f"{identificacao}_{alvo}"
    st.session_state[f"tipo_{chave}"] = experimento["tipo_problema"]
    existentes = [
        c for c in experimento["colunas"] if c in tabela.columns and c != alvo
    ]
    st.session_state[f"colunas_{chave}"] = existentes
    avisos += _preencher_coluna_do_tempo(experimento, chave, tabela, alvo)
    faltando = [c for c in experimento["colunas"] if c not in tabela.columns]
    if faltando:
        avisos.append(
            f"Colunas que não existem mais nestes dados: {', '.join(faltando)}."
        )
    return avisos
