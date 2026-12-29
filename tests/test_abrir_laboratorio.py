"""O arquivo de dois cliques, testado com um uv de mentira em uma pasta temporária."""

import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

RAIZ = Path(__file__).parent.parent
ARQUIVO = RAIZ / "abrir_laboratorio.bat"

pytestmark = pytest.mark.skipif(os.name != "nt", reason="o .bat é só do Windows")


@pytest.fixture
def projeto(tmp_path):
    """Pasta com espaço e acento, que tem só o .bat e o pyproject.toml."""
    pasta = tmp_path / "Área de trabalho" / "laboratorio"
    pasta.mkdir(parents=True)
    shutil.copy(ARQUIVO, pasta)
    shutil.copy(RAIZ / "pyproject.toml", pasta)
    return pasta


def criar_uv_de_mentira(tmp_path: Path, codigo_de_saida: int = 0) -> Path:
    """Um "uv" que só escreve a pasta e o que recebeu."""
    pasta = tmp_path / "programas"
    pasta.mkdir()
    linhas = ["@echo off", "echo PASTA=%CD%", "echo RECEBEU=%*"]
    linhas.append(f"exit /b {codigo_de_saida}")
    (pasta / "uv.bat").write_bytes("\r\n".join(linhas).encode())
    return pasta


def abrir(pasta: Path, *programas: Path) -> subprocess.CompletedProcess:
    """Roda o .bat a partir de outra pasta, só com o Windows e "programas" no PATH."""
    sistema = Path(os.environ["SYSTEMROOT"]) / "System32"
    caminhos = os.pathsep.join(str(p) for p in [*programas, sistema])
    return subprocess.run(
        [str(sistema / "cmd.exe"), "/c", str(pasta / ARQUIVO.name)],
        cwd=pasta.anchor,
        env=os.environ | {"PATH": caminhos},
        stdin=subprocess.DEVNULL,  # o "pause" não fica esperando uma tecla
        check=False,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def test_dois_cliques_rodam_o_comando_do_projeto_na_pasta_dele(projeto, tmp_path):
    configuracao = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    (comando,) = configuracao["project"]["scripts"]
    saida = abrir(projeto, criar_uv_de_mentira(tmp_path))
    assert f"RECEBEU=run {comando}" in saida.stdout
    assert f"PASTA={projeto}" in saida.stdout
    assert "Deixe esta janela aberta" in saida.stdout
    assert saida.returncode == 0


def test_dois_cliques_dentro_do_zip_pedem_para_extrair(projeto, tmp_path):
    (projeto / "pyproject.toml").unlink()
    saida = abrir(projeto, criar_uv_de_mentira(tmp_path))
    assert "Extrair tudo" in saida.stdout
    assert "RECEBEU" not in saida.stdout
    assert saida.returncode == 1


def test_dois_cliques_sem_o_uv_ensinam_a_instalar(projeto):
    saida = abrir(projeto)
    assert "Não achei o uv" in saida.stdout  # os acentos também saem certos
    assert "winget install --id=astral-sh.uv -e" in saida.stdout
    assert saida.returncode == 1


@pytest.mark.parametrize("codigo", [1, 2, -1])
def test_dois_cliques_avisam_se_o_app_falhar(projeto, tmp_path, codigo):
    saida = abrir(projeto, criar_uv_de_mentira(tmp_path, codigo))
    assert "parou com um erro" in saida.stdout
    assert saida.returncode == 1


def test_arquivo_de_dois_cliques_tem_a_quebra_de_linha_do_windows():
    conteudo = ARQUIVO.read_bytes()
    assert conteudo.count(b"\n") == conteudo.count(b"\r\n")
    assert "*.bat text eol=crlf" in (RAIZ / ".gitattributes").read_text("utf-8")
