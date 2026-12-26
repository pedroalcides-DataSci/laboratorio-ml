"""Confere as proteções do servidor do app no .streamlit/config.toml."""

import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def test_o_app_so_aceita_os_nomes_deste_computador():
    # Sem esta lista, um site de fora que aponte o próprio nome para o seu
    # computador (DNS rebinding) conseguiria conversar com o app aberto.
    config = tomllib.loads((RAIZ / ".streamlit" / "config.toml").read_text("utf-8"))
    assert config["server"]["allowedHosts"] == ["localhost", "127.0.0.1"]
