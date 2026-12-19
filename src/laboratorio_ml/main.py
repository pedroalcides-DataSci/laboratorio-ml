"""Ponto de partida: abre a tela do laboratório no navegador."""

import subprocess
import sys

from laboratorio_ml import config


def main() -> None:
    """Abre a tela e espera até você apertar Ctrl+C no terminal."""
    comando = [sys.executable, "-m", "streamlit", "run", str(config.CAMINHO_TELA)]
    try:
        # O Streamlit procura a pasta .streamlit a partir da raiz do projeto.
        subprocess.run(comando, cwd=config.RAIZ_PROJETO, check=False)
    except KeyboardInterrupt:
        print("Laboratório encerrado.")


if __name__ == "__main__":
    main()
