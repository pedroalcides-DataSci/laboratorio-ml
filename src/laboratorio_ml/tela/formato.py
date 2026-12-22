"""Como os números aparecem na tela: vírgula decimal e "—" quando falta valor."""

import pandas as pd
import streamlit as st

SEM_VALOR = "—"
ALGARISMOS_TABELA_LIVRE = 10


def formatar_numero(valor: float) -> str:
    """Escreve o número com 3 casas e vírgula: 0,953."""
    return f"{valor:.3f}".replace(".", ",")


def formatar_diferenca(diferenca: float) -> str:
    """Escreve a diferença com sinal e vírgula: +0,123."""
    return f"{diferenca:+.3f}".replace(".", ",")


def formatar_media_e_desvio(nota: dict) -> str:
    """Escreve a nota da validação como 0,912 ± 0,031."""
    return f"{formatar_numero(nota['media'])} ± {formatar_numero(nota['desvio'])}"


def formatar_tamanho(megabytes: float) -> str:
    """Escreve o tamanho de um arquivo: 143,4 MB (ou "menos de 0,1 MB")."""
    if megabytes < 0.05:
        return "menos de 0,1 MB"
    return f"{megabytes:.1f} MB".replace(".", ",")


def _formatar_valor_livre(valor: float) -> str:
    """Número com vírgula e sem zeros sobrando: 12,3456 (e 7, não 7,0000)."""
    return format(valor, f".{ALGARISMOS_TABELA_LIVRE}g").replace(".", ",")


def _converter_numeros_em_texto(tabela: pd.DataFrame, formatar) -> pd.DataFrame:
    """Troca cada coluna de números com casas por texto, com "—" onde falta valor.

    O Streamlit mostra "None" no lugar de um valor ausente e não deixa trocar isso;
    como texto, dá para escrever "—". Só serve para mostrar: o CSV usa a tabela original.
    """
    pronta = tabela.copy()
    for coluna in pronta.columns:
        if pd.api.types.is_float_dtype(pronta[coluna]):
            pronta[coluna] = [
                SEM_VALOR if pd.isna(valor) else formatar(valor)
                for valor in pronta[coluna]
            ]
        elif pd.api.types.is_object_dtype(pronta[coluna]) or (
            pd.api.types.is_string_dtype(pronta[coluna])
        ):
            pronta[coluna] = pronta[coluna].fillna(SEM_VALOR)
    return pronta


def formatar_tabela_de_notas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Para mostrar na tela: notas com 3 casas e vírgula, e "—" onde não há valor."""
    return _converter_numeros_em_texto(tabela, formatar_numero)


def formatar_tabela_livre(tabela: pd.DataFrame) -> pd.DataFrame:
    """Para tabelas do usuário: vírgula sem cortar casas, e "—" onde não há valor."""
    return _converter_numeros_em_texto(tabela, _formatar_valor_livre)


def alinhar_numeros_a_direita(
    tabela: pd.DataFrame, colunas_extras: tuple[str, ...] = ()
) -> dict:
    """Configuração de colunas para `st.dataframe`: números escritos como texto à direita.

    Os números viram texto para ganhar vírgula e "—", e texto fica à esquerda; esta
    configuração devolve o alinhamento de número. `tabela` é a original (com números).
    """
    nomes = [c for c in tabela.columns if pd.api.types.is_float_dtype(tabela[c])]
    return {
        nome: st.column_config.TextColumn(alignment="right")
        for nome in [*nomes, *colunas_extras]
    }
