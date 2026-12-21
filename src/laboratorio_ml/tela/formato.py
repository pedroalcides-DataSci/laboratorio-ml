"""Como os números aparecem na tela: vírgula decimal e "—" quando falta valor."""

import pandas as pd
from pandas.io.formats.style import Styler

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


def estilizar_tabela_de_notas(tabela: pd.DataFrame) -> Styler:
    """Para mostrar na tela: 3 casas, vírgula decimal e "—" onde não há valor."""
    return tabela.style.format(na_rep=SEM_VALOR, decimal=",", precision=3)


def _formatar_valor_livre(valor: object) -> str:
    """Números com vírgula e sem zeros sobrando; o resto como texto."""
    if isinstance(valor, float):
        return format(valor, f".{ALGARISMOS_TABELA_LIVRE}g").replace(".", ",")
    return str(valor)


def estilizar_tabela_livre(tabela: pd.DataFrame) -> Styler:
    """Para tabelas do usuário: vírgula decimal sem cortar casas e "—" onde não há valor."""
    return tabela.style.format(_formatar_valor_livre, na_rep=SEM_VALOR)
