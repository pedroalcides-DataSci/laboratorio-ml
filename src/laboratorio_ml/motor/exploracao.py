"""Resumos dos dados para olhar antes de treinar: colunas, correlação e classes."""

import math

import pandas as pd
from pandas.api.types import is_bool_dtype

from laboratorio_ml.motor.dados import tirar_casas_de_inteiros
from laboratorio_ml.motor.preparacao import eh_numerica

MAXIMO_COLUNAS_CORRELACAO = 25
# A classe mais comum com 3 vezes (ou mais) os exemplos da mais rara já engana a acurácia.
LIMITE_DESBALANCEAMENTO = 3
CASAS_COMUNS = 3
MAXIMO_DE_CASAS = 20


def _descrever_tipo(valores: pd.Series) -> str:
    if is_bool_dtype(valores):
        return "verdadeiro/falso"
    return "número" if eh_numerica(valores) else "texto"


def _tem_so_inteiros(valores: pd.Series) -> bool:
    """Diz se nenhum número da coluna tem casas decimais (vazios e infinitos não contam)."""
    finitos = valores[valores.abs() < math.inf]
    return bool((finitos % 1 == 0).all())


def resumir_colunas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por coluna: tipo, % de vazios, valores diferentes e mínimo/média/máximo.

    Os attrs guardam, em "so_inteiros", quais colunas não têm casas decimais.
    """
    linhas, so_inteiros = [], []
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
        so_inteiros.append(eh_numerica(valores) and _tem_so_inteiros(valores))
    resumo = pd.DataFrame(linhas)
    resumo.attrs["so_inteiros"] = so_inteiros
    return resumo


def casas_para_o_tamanho(tamanho: float) -> int:
    """Quantas casas mostrar: 3, ou mais se o número é tão pequeno que daria 0,000."""
    if not 0 < abs(tamanho) < 0.1:
        return CASAS_COMUNS
    tres_algarismos = 2 - math.floor(math.log10(abs(tamanho)))
    return min(tres_algarismos, MAXIMO_DE_CASAS)


def _escrever_numero(
    valor: float | None, maior_da_coluna: float, milhar: bool = True
) -> str:
    """Número no jeito brasileiro, sem zeros sobrando: 179.100, 4.502,13 e 0,000062."""
    if valor is None or pd.isna(valor):
        return "—"
    if math.isfinite(maior_da_coluna) and abs(valor) < maior_da_coluna * 1e-9:
        valor = 0.0  # sobra de arredondamento: a média de -5 e 5 pode dar 1e-17
    # O "z" evita o "-0".
    marca = "," if milhar else ""
    texto = f"{valor:z{marca}.{casas_para_o_tamanho(valor)}f}".rstrip("0").rstrip(".")
    # O formato do Python usa "1,234.5": troca as duas marcas de lugar.
    return texto.translate(str.maketrans(",.", ".,"))


def formatar_resumo(resumo: pd.DataFrame) -> pd.DataFrame:
    """Deixa o resumo pronto para a tela: números com vírgula e "—" onde não há número.

    Só as colunas com casas ganham ponto de milhar, como nas outras tabelas: um inteiro
    pode ser um ano ou um código (2019), que não se escreve como 2.019.
    """
    pronto = resumo.copy()
    pronto["% vazios"] = [
        f"{valor:.1f}".replace(".", ",") for valor in resumo["% vazios"]
    ]
    maiores = resumo[["Mínimo", "Máximo"]].astype(float).abs().max(axis=1)
    com_milhar = [not inteiros for inteiros in resumo.attrs["so_inteiros"]]
    for coluna in ("Mínimo", "Média", "Máximo"):
        pronto[coluna] = [
            _escrever_numero(*numero)
            for numero in zip(resumo[coluna], maiores, com_milhar, strict=True)
        ]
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
    contagem = tirar_casas_de_inteiros(valores.dropna()).astype(str).value_counts()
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
