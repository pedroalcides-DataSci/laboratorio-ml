"""Página Documentação: mostra os arquivos da pasta docs/, uma aba para cada."""

from pathlib import Path

import streamlit as st

from laboratorio_ml import config


def _titulo_do_texto(texto: str, arquivo: Path) -> str:
    """Devolve o título (primeira linha que começa com "# ") ou o nome do arquivo."""
    for linha in texto.splitlines():
        if linha.startswith("# "):
            return linha.removeprefix("# ").strip()
    return arquivo.stem


def listar_secoes() -> list[tuple[str, str]]:
    """Lê os arquivos .md da pasta docs/ em ordem e devolve (título, texto)."""
    secoes = []
    for arquivo in sorted(config.CAMINHO_DOCS.glob("*.md")):
        texto = arquivo.read_text(encoding="utf-8")
        secoes.append((_titulo_do_texto(texto, arquivo), texto))
    return secoes


def _preparar_para_a_aba(texto: str) -> str:
    """Tira o título (a aba já o mostra) e desce um nível nos subtítulos.

    No Streamlit, "##" sai quase do tamanho do título. "###" fica mais leve.
    """
    linhas = texto.splitlines()
    if linhas and linhas[0].startswith("# "):
        linhas = linhas[1:]
    return "\n".join("#" + l if l.startswith("##") else l for l in linhas).lstrip()


def mostrar() -> None:
    st.title("Documentação")
    secoes = listar_secoes()
    if not secoes:
        st.error(f"Não encontrei os textos da documentação em {config.CAMINHO_DOCS}.")
        return
    st.caption(
        "Como usar o laboratório, o que cada parâmetro faz e como preparar os dados."
    )
    abas = st.tabs([titulo for titulo, _ in secoes])
    for aba, (titulo, texto) in zip(abas, secoes, strict=True):
        with aba:
            st.header(titulo)
            st.markdown(_preparar_para_a_aba(texto))
