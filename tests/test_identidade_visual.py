"""Garante que o IDENTIDADE_VISUAL.md continua igual às cores do código.

Se uma cor mudar no tema ou nos gráficos e o documento não for atualizado, estes
testes falham e dizem qual cor está faltando.
"""

import re
import tomllib
from pathlib import Path

import pytest

from laboratorio_ml.tela import graficos, pagina_historico

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_DOCUMENTO = RAIZ / "IDENTIDADE_VISUAL.md"
CAMINHO_CONFIG = RAIZ / ".streamlit" / "config.toml"
PADRAO_HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")


def ler_documento() -> str:
    """Devolve o texto do documento em maiúsculas, para comparar cores sem se
    importar com maiúscula ou minúscula."""
    return CAMINHO_DOCUMENTO.read_text(encoding="utf-8").upper()


def juntar_cores_do_tema(tema: dict) -> set[str]:
    """Pega todos os valores #RRGGBB de um bloco do tema, inclusive os das listas."""
    textos = []
    for valor in tema.values():
        textos.extend(valor if isinstance(valor, list) else [valor])
    cores = set()
    for texto in textos:
        if isinstance(texto, str):
            cores.update(cor.upper() for cor in PADRAO_HEX.findall(texto))
    return cores


def test_documento_existe_e_nao_ficou_com_marcadores_soltos():
    texto = CAMINHO_DOCUMENTO.read_text(encoding="utf-8")
    assert "{{" not in texto
    assert "Pergaminho e âmbar" in texto


@pytest.mark.parametrize("nome_do_tema", ["light", "dark"])
def test_documento_traz_todas_as_cores_do_config_toml(nome_do_tema):
    config = tomllib.loads(CAMINHO_CONFIG.read_text(encoding="utf-8"))
    cores = juntar_cores_do_tema(config["theme"][nome_do_tema])
    assert cores, "o config.toml não trouxe nenhuma cor?"
    faltando = sorted(cor for cor in cores if cor not in ler_documento())
    assert not faltando, f"cores do tema {nome_do_tema} fora do documento: {faltando}"


@pytest.mark.parametrize("escuro", [False, True])
def test_documento_traz_as_cores_escolhidas_para_os_graficos(monkeypatch, escuro):
    monkeypatch.setattr(graficos, "_tema_escuro", lambda: escuro)
    cores = graficos._escolher_cores()
    faltando = sorted(
        f"{nome}={cor}"
        for nome, cor in cores.items()
        if cor.upper() not in ler_documento()
    )
    assert not faltando, f"cores dos gráficos fora do documento: {faltando}"


def test_documento_traz_as_seis_cores_de_cada_categoria():
    texto = ler_documento()
    todas = graficos.CATEGORIAS_CLARO + graficos.CATEGORIAS_ESCURO
    assert len(graficos.CATEGORIAS_CLARO) == len(graficos.CATEGORIAS_ESCURO) == 6
    faltando = sorted(cor for cor in todas if cor.upper() not in texto)
    assert not faltando, f"cores de categoria fora do documento: {faltando}"


def test_documento_traz_o_destaque_das_linhas_que_diferem():
    texto = CAMINHO_DOCUMENTO.read_text(encoding="utf-8")
    assert pagina_historico.COR_DESTAQUE_CLARO in texto
    assert pagina_historico.COR_DESTAQUE_ESCURO in texto


def test_documento_traz_os_limites_de_texto_das_celulas():
    """Os limites ficam no bloco de Python copiado do código."""
    texto = CAMINHO_DOCUMENTO.read_text(encoding="utf-8")
    assert "LIMITE_TEXTO_CORRELACAO" in texto
    assert "LIMITE_TEXTO_CONFUSAO" in texto
    for limite in graficos.LIMITE_TEXTO_CORRELACAO.values():
        for valor in limite:
            assert str(valor) in texto


def test_documento_nao_traz_codigo_de_outras_linguagens():
    """O CLAUDE.md só permite Python e arquivos de configuração (TOML)."""
    texto = CAMINHO_DOCUMENTO.read_text(encoding="utf-8")
    linguagens = set(re.findall(r"^```(\w*)", texto, flags=re.MULTILINE))
    assert linguagens <= {"", "toml", "python"}, linguagens
