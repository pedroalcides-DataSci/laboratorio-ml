"""Resumos dos dados para olhar antes de treinar: colunas, correlação e classes."""

import pandas as pd
from pandas.api.types import is_bool_dtype

from laboratorio_ml.motor.preparacao import eh_numerica

MAXIMO_COLUNAS_CORRELACAO = 25
# A classe mais comum com 3 vezes (ou mais) os exemplos da mais rara já engana a acurácia.
LIMITE_DESBALANCEAMENTO = 3


def _descrever_tipo(valores: pd.Series) -> str:
    if is_bool_dtype(valores):
        return "verdadeiro/falso"
    return "número" if eh_numerica(valores) else "texto"


def resumir_colunas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por coluna: tipo, % de vazios, valores diferentes e mínimo/média/máximo."""
    linhas = []
    for coluna in tabela.columns:
        valores = tabela[coluna]
        linha = {
            "Coluna": coluna,
            "Tipo": _descrever_tipo(valores),
            "% vazios": round(float(valores.isna().mean()) * 100, 1),
            "Valores diferentes": int(valores.nunique()),
            "Mínimo": None,
            "Média": None,
            "Máximo": None,
        }
        if eh_numerica(valores):
            linha["Mínimo"] = float(valores.min())
            linha["Média"] = float(valores.mean())
            linha["Máximo"] = float(valores.max())
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _escrever_numero(valor: float | None) -> str:
    """Número no jeito brasileiro, sem zeros sobrando: 179.100 e 4.502,13."""
    if valor is None or pd.isna(valor):
        return "—"
    texto = f"{valor:,.3f}".rstrip("0").rstrip(".")
    # O formato do Python usa "1,234.5": troca as duas marcas de lugar.
    return texto.translate(str.maketrans(",.", ".,"))


def formatar_resumo(resumo: pd.DataFrame) -> pd.DataFrame:
    """Deixa o resumo pronto para a tela: números com vírgula e "—" onde não há número."""
    pronto = resumo.copy()
    pronto["% vazios"] = [
        f"{valor:.1f}".replace(".", ",") for valor in resumo["% vazios"]
    ]
    for coluna in ("Mínimo", "Média", "Máximo"):
        pronto[coluna] = [_escrever_numero(valor) for valor in resumo[coluna]]
    return pronto


def calcular_correlacao(tabela: pd.DataFrame) -> pd.DataFrame:
    """Correlação entre as colunas de números (vazia se houver menos de 2)."""
    numeros = [c for c in tabela.columns if eh_numerica(tabela[c])]
    numeros = numeros[:MAXIMO_COLUNAS_CORRELACAO]
    if len(numeros) < 2:
        return pd.DataFrame()
    return tabela[numeros].corr()


def contar_classes(valores: pd.Series) -> pd.DataFrame:
    """Quantos exemplos há de cada classe, da mais comum para a mais rara."""
    contagem = valores.dropna().astype(str).value_counts()
    return pd.DataFrame(
        {
            "Classe": contagem.index,
            "Exemplos": contagem.to_numpy(),
            "Proporção": (contagem / contagem.sum()).to_numpy(),
        }
    )


def medir_desbalanceamento(contagem: pd.DataFrame) -> float:
    """Quantas vezes a classe mais comum é maior que a mais rara (1 = equilibrado)."""
    if len(contagem) < 2:
        return 1.0
    return float(contagem["Exemplos"].max() / contagem["Exemplos"].min())
