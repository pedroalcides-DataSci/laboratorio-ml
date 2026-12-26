"""Página Documentação: uma aba por arquivo de docs/ e um botão por ficha de modelo."""

from pathlib import Path

import streamlit as st

from laboratorio_ml import config

ABA_DOS_MODELOS = "Modelos"  # o título do 03_modelos_e_parametros.md
VISAO_GERAL = "Visão geral"


def _titulo_do_texto(texto: str, arquivo: Path) -> str:
    """Devolve o título (primeira linha que começa com "# ") ou o nome do arquivo."""
    for linha in texto.splitlines():
        if linha.startswith("# "):
            return linha.removeprefix("# ").strip()
    return arquivo.stem


def _ler_textos(pasta: Path) -> list[tuple[str, str]]:
    """Lê os arquivos .md da pasta em ordem e devolve (título, texto)."""
    textos = []
    for arquivo in sorted(pasta.glob("*.md")):
        texto = arquivo.read_text(encoding="utf-8")
        textos.append((_titulo_do_texto(texto, arquivo), texto))
    return textos


def listar_secoes() -> list[tuple[str, str]]:
    """Os textos das abas (pasta docs/)."""
    return _ler_textos(config.CAMINHO_DOCS)


def listar_fichas() -> list[tuple[str, str]]:
    """As fichas dos modelos (pasta docs/modelos/), na ordem dos botões."""
    return _ler_textos(config.CAMINHO_DOCS / "modelos")


def _preparar_para_a_aba(texto: str, niveis: int = 1) -> str:
    """Tira o título (a tela já o mostra) e desce os subtítulos.

    No Streamlit, "##" sai quase do tamanho do título. "###" fica mais leve.
    """
    linhas = texto.splitlines()
    if linhas and linhas[0].startswith("# "):
        linhas = linhas[1:]
    descer = "#" * niveis
    return "\n".join(descer + l if l.startswith("##") else l for l in linhas).lstrip()


def _mostrar_modelos(visao_geral: str) -> None:
    """Botões para escolher entre a visão geral e a ficha de cada modelo."""
    fichas = dict(listar_fichas())
    escolha = st.pills(
        "Modelo",
        [VISAO_GERAL, *fichas],
        default=VISAO_GERAL,
        required=True,
        label_visibility="collapsed",
        key="ficha_do_modelo",
    )
    if escolha == VISAO_GERAL:
        st.markdown(_preparar_para_a_aba(visao_geral))
    else:
        st.subheader(escolha)
        st.markdown(_preparar_para_a_aba(fichas[escolha], niveis=2))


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
            if titulo == ABA_DOS_MODELOS:
                _mostrar_modelos(texto)
            else:
                st.markdown(_preparar_para_a_aba(texto))
