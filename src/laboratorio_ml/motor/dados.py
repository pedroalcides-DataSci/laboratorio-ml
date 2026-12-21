"""Carrega os dados de exemplo e os CSVs, e sugere como usá-los."""

import csv
import hashlib
import re
from collections import Counter
from io import StringIO

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn import datasets

CLASSIFICACAO = "Classificação"
REGRESSAO = "Regressão"
TIPOS_PROBLEMA = [CLASSIFICACAO, REGRESSAO]

# Nome da coluna a prever de cada exemplo (antes todas se chamavam "alvo", o que
# confundia: parecia uma coluna comum que podia entrar no treino).
NOME_ANTIGO_DO_ALVO = "alvo"
MAXIMO_VALORES_CLASSIFICACAO = 10
MAXIMO_VALORES_COLUNA_TEXTO = 20
CORRELACAO_COPIA_DO_ALVO = 0.98
MINIMO_LINHAS_PARA_SUSPEITAR = 10
# Para descobrir o formato de um CSV, o app olha só o começo do arquivo.
AMOSTRA_CSV_BYTES = 64_000
LINHAS_PARA_DETECTAR = 30
SEPARADORES_POSSIVEIS = (";", ",", "\t")
SEPARADOR_PADRAO = ";"
DECIMAL_PADRAO = ","


class ErroLaboratorio(Exception):
    """Problema esperado, com uma mensagem que pode ser mostrada na tela."""


def _montar_exemplo_classificacao(dados_sklearn, nome_do_alvo: str) -> pd.DataFrame:
    """Junta as colunas e troca os códigos do alvo pelos nomes das classes."""
    tabela = dados_sklearn.data.copy()
    nomes = [str(nome) for nome in dados_sklearn.target_names]
    tabela[nome_do_alvo] = [nomes[codigo] for codigo in dados_sklearn.target]
    return tabela


def _carregar_iris() -> pd.DataFrame:
    return _montar_exemplo_classificacao(datasets.load_iris(as_frame=True), "especie")


def _carregar_vinhos() -> pd.DataFrame:
    return _montar_exemplo_classificacao(
        datasets.load_wine(as_frame=True), "tipo_de_vinho"
    )


def _carregar_demanda_sorvete() -> pd.DataFrame:
    """Vendas diárias de uma sorveteria em 2 anos (dados inventados, sempre os mesmos).

    O calor, o fim de semana, o feriado e a promoção puxam a demanda. O "barulho" das
    vendas cresce junto com a demanda: dias fortes variam mais que dias fracos.
    """
    gerador = np.random.default_rng(42)
    dias = 730
    dia_do_ano = np.arange(dias) % 365
    # Ano no hemisfério sul: o calor máximo cai perto de 15 de janeiro.
    temperatura = 24 + 6 * np.sin(2 * np.pi * (dia_do_ano + 76) / 365)
    temperatura = temperatura + gerador.normal(0, 2, dias)
    fim_de_semana = (np.arange(dias) % 7 >= 5).astype(int)
    feriado = (gerador.random(dias) < 0.03).astype(int)
    promocao = (gerador.random(dias) < 0.2).astype(int)
    chuva_mm = gerador.exponential(8, dias) * (gerador.random(dias) < 0.3)
    preco = 8 - 1.5 * promocao + gerador.normal(0, 0.3, dias)

    esperado = (
        30
        + 7 * np.maximum(temperatura - 18, 0)
        + 45 * fim_de_semana
        + 35 * feriado
        + 40 * promocao
        - 10 * (preco - 7)
        - 1.2 * chuva_mm
    )
    esperado = np.maximum(esperado, 5)
    vendas = esperado + gerador.normal(0, 0.12 * esperado)

    estacoes = np.select(
        [dia_do_ano < 79, dia_do_ano < 171, dia_do_ano < 265, dia_do_ano < 355],
        ["verão", "outono", "inverno", "primavera"],
        default="verão",
    )
    return pd.DataFrame(
        {
            "temperatura": temperatura.round(1),
            "chuva_mm": chuva_mm.round(1),
            "fim_de_semana": fim_de_semana,
            "feriado": feriado,
            "promocao": promocao,
            "preco": preco.round(2),
            "estacao": estacoes,
            "vendas": np.maximum(vendas, 0).round().astype(int),
        }
    )


def _carregar_demanda_lojas() -> pd.DataFrame:
    """Dias de uma loja com demanda "alta" ou "baixa" (dados inventados).

    Tem uma coluna de texto (dia da semana) e alguns números vazios, para treinar a
    preparação dos dados.
    """
    gerador = np.random.default_rng(7)
    linhas = 900
    dias = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
    dia_da_semana = gerador.choice(dias, linhas)
    promocao = (gerador.random(linhas) < 0.25).astype(int)
    preco_relativo = gerador.normal(1.0, 0.12, linhas)  # preço da loja ÷ do concorrente
    clientes_mil = gerador.lognormal(2.0, 0.4, linhas)  # moradores por perto
    concorrente_perto = (gerador.random(linhas) < 0.35).astype(int)
    chuva_mm = gerador.exponential(6, linhas) * (gerador.random(linhas) < 0.3)

    fim_de_semana = np.isin(dia_da_semana, ["sexta", "sábado", "domingo"])
    forca = (
        1.2 * promocao
        - 4 * (preco_relativo - 1)
        + 0.5 * (clientes_mil - clientes_mil.mean()) / clientes_mil.std()
        + 0.9 * fim_de_semana
        - 0.7 * concorrente_perto
        - 0.03 * chuva_mm
        + gerador.normal(0, 0.8, linhas)
    )
    alta = forca > np.quantile(forca, 0.6)  # cerca de 40% dos dias têm demanda alta

    tabela = pd.DataFrame(
        {
            "dia_da_semana": dia_da_semana,
            "promocao": promocao,
            "preco_relativo": preco_relativo.round(2),
            "clientes_mil": clientes_mil.round(1),
            "concorrente_perto": concorrente_perto,
            "chuva_mm": chuva_mm.round(1),
            "demanda": np.where(alta, "alta", "baixa"),
        }
    )
    vazios = gerador.random(linhas) < 0.05  # sensor que às vezes falha
    tabela.loc[vazios, "clientes_mil"] = np.nan
    return tabela


def _carregar_inventados() -> pd.DataFrame:
    """Dados inventados: só as 5 primeiras das 10 colunas influenciam a resposta."""
    valores, alvo = datasets.make_friedman1(n_samples=1000, noise=1.0, random_state=42)
    tabela = pd.DataFrame(
        valores, columns=[f"coluna_{i}" for i in range(1, valores.shape[1] + 1)]
    )
    tabela["resposta"] = alvo
    return tabela


EXEMPLOS = {
    "Iris (espécies de flores)": _carregar_iris,
    "Wine (tipos de vinho)": _carregar_vinhos,
    "Demanda alta ou baixa (dias de uma loja)": _carregar_demanda_lojas,
    "Demanda de sorvete (vendas por dia)": _carregar_demanda_sorvete,
    "Inventados (make_friedman1)": _carregar_inventados,
}

# Exemplos que já existiram: o histórico ainda pode citá-los, mas não dá mais para
# recarregar os dados deles.
EXEMPLOS_APOSENTADOS = (
    "Breast cancer (tumor maligno ou benigno)",
    "Diabetes (avanço da doença)",
)

DESCRICOES = {
    "Iris (espécies de flores)": (
        "Medidas de pétalas e sépalas de 150 flores. Prever a espécie: 3 classes "
        "iguais, o exemplo clássico e fácil."
    ),
    "Wine (tipos de vinho)": (
        "Análise química de 178 vinhos. Prever o tipo (3 classes). Os números têm "
        "escalas bem diferentes: bom para ver o efeito de padronizar."
    ),
    "Demanda alta ou baixa (dias de uma loja)": (
        "900 dias de uma loja (dados inventados). Prever se a demanda foi alta ou "
        "baixa. Tem uma coluna de texto e alguns números vazios."
    ),
    "Demanda de sorvete (vendas por dia)": (
        "730 dias de uma sorveteria (dados inventados). Prever as vendas do dia. "
        "Calor, fim de semana e promoção puxam a demanda, e dias fortes variam mais "
        "que dias fracos."
    ),
    "Inventados (make_friedman1)": (
        "1000 linhas inventadas: só as 5 primeiras colunas influenciam a resposta. Bom "
        "para ver o ranking de importância achar as colunas certas."
    ),
}


def carregar_exemplo(nome: str) -> pd.DataFrame:
    """Devolve a tabela de exemplo. A coluna a prever é sempre a última."""
    return EXEMPLOS[nome]()


def traduzir_nome_antigo_do_alvo(experimento: dict, tabela: pd.DataFrame) -> dict:
    """Devolve o experimento com o nome novo da coluna a prever dos exemplos.

    Experimentos antigos chamavam essa coluna de "alvo". Nos exemplos ela é a última.
    """
    if experimento["dados"] not in EXEMPLOS:
        return experimento
    novo = tabela.columns[-1]
    troca = {NOME_ANTIGO_DO_ALVO: novo}
    return experimento | {
        "alvo": troca.get(experimento["alvo"], experimento["alvo"]),
        "colunas": [troca.get(c, c) for c in experimento["colunas"]],
    }


def _decodificar_texto(conteudo: bytes) -> str:
    """Tenta UTF-8 e depois o padrão do Excel no Windows em português."""
    try:
        return conteudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        return conteudo.decode("cp1252", errors="replace")


def _linhas_da_amostra(conteudo: bytes) -> list[str]:
    """As primeiras linhas com texto do arquivo, para descobrir o formato dele."""
    texto = conteudo[:AMOSTRA_CSV_BYTES].decode("utf-8-sig", errors="ignore")
    linhas = [linha for linha in texto.splitlines() if linha.strip()]
    if len(conteudo) > AMOSTRA_CSV_BYTES:
        linhas = linhas[:-1]  # a última pode ter sido cortada no meio
    return linhas[:LINHAS_PARA_DETECTAR]


def _separar_campos(linha: str, separador: str) -> list[str]:
    """Divide a linha no separador, respeitando textos entre aspas."""
    try:
        return next(csv.reader([linha], delimiter=separador))
    except csv.Error:
        return linha.split(separador)


def detectar_separador_csv(conteudo: bytes) -> str:
    """Descobre se o CSV usa ";", "," ou tabulação.

    Vale o separador que divide mais linhas no mesmo número de colunas (pelo menos 2).
    Se nenhum serve, devolve ";".
    """
    linhas = _linhas_da_amostra(conteudo)
    melhor, melhor_nota = SEPARADOR_PADRAO, (0.0, 0)
    for separador in SEPARADORES_POSSIVEIS:
        contagem = Counter(len(_separar_campos(linha, separador)) for linha in linhas)
        if not contagem:
            break
        colunas, quantas = contagem.most_common(1)[0]
        nota = (quantas / len(linhas), colunas)
        if colunas >= 2 and nota > melhor_nota:  # no empate, fica o primeiro da lista
            melhor, melhor_nota = separador, nota
    return melhor


def detectar_decimal_csv(conteudo: bytes, separador: str) -> str:
    """Descobre se os números têm vírgula ("1,5") ou ponto ("1.5") como decimal.

    Com separador ",", o decimal só pode ser ponto. Sem pistas, devolve ",".
    """
    if separador == ",":
        return "."
    com_virgula = com_ponto = 0
    for linha in _linhas_da_amostra(conteudo):
        for campo in _separar_campos(linha, separador):
            campo = campo.strip()
            if re.fullmatch(r"[-+]?\d+,\d+", campo):
                com_virgula += 1
            elif re.fullmatch(r"[-+]?\d+\.\d+", campo):
                com_ponto += 1
    return "." if com_ponto > com_virgula else DECIMAL_PADRAO


def ler_csv(conteudo: bytes, separador: str, decimal: str) -> pd.DataFrame:
    """Transforma o conteúdo de um CSV em tabela. Gera ErroLaboratorio se não der."""
    if separador == decimal:
        raise ErroLaboratorio(
            "O separador e o símbolo decimal precisam ser diferentes."
        )
    try:
        tabela = pd.read_csv(
            StringIO(_decodificar_texto(conteudo)), sep=separador, decimal=decimal
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as erro:
        raise ErroLaboratorio(
            "Não consegui ler o CSV. Confira se o arquivo não está vazio e se o "
            "separador está certo."
        ) from erro
    if tabela.empty:
        raise ErroLaboratorio("O CSV não tem nenhuma linha de dados.")
    if tabela.shape[1] < 2:
        raise ErroLaboratorio(
            "Só encontrei uma coluna no CSV. O separador provavelmente é outro."
        )
    return tabela


def sugerir_tipo_problema(valores_alvo: pd.Series) -> str:
    """Sugere classificação para texto ou poucos números inteiros diferentes."""
    valores = valores_alvo.dropna()
    if is_bool_dtype(valores) or not is_numeric_dtype(valores):
        return CLASSIFICACAO
    sao_inteiros = (valores % 1 == 0).all()
    if sao_inteiros and valores.nunique() <= MAXIMO_VALORES_CLASSIFICACAO:
        return CLASSIFICACAO
    return REGRESSAO


def _parece_copia_do_alvo(coluna: pd.Series, alvo: pd.Series) -> bool:
    """Diz se a coluna entrega o alvo de bandeja (quase igual a ele, em outra forma)."""
    par = pd.concat([coluna, alvo], axis=1, keys=["coluna", "alvo"]).dropna()
    if len(par) < MINIMO_LINHAS_PARA_SUSPEITAR or par["alvo"].nunique() < 2:
        return False
    if is_numeric_dtype(par["coluna"]) and is_numeric_dtype(par["alvo"]):
        correlacao = par["coluna"].corr(par["alvo"])
        if abs(correlacao) >= CORRELACAO_COPIA_DO_ALVO:
            return True
    # Cada valor da coluna aponta para um único valor do alvo (ex.: "classe" e
    # "classe_codigo"). Só vale para colunas de poucos valores: uma coluna com um valor
    # diferente por linha (como um número de linha) sempre passaria neste teste.
    if par["coluna"].nunique() > min(
        par["alvo"].nunique(), MAXIMO_VALORES_COLUNA_TEXTO
    ):
        return False
    return bool((par.groupby("coluna")["alvo"].nunique() == 1).all())


def achar_colunas_copia_do_alvo(
    tabela: pd.DataFrame, alvo: str, colunas: list[str]
) -> list[str]:
    """Devolve as colunas que parecem uma cópia do alvo (vazamento de informação)."""
    return [
        coluna
        for coluna in colunas
        if coluna != alvo and _parece_copia_do_alvo(tabela[coluna], tabela[alvo])
    ]


def sugerir_colunas(tabela: pd.DataFrame, alvo: str) -> list[str]:
    """Devolve as colunas úteis, sem o alvo, sem cópias dele e sem textos quase únicos."""
    candidatas = [
        coluna
        for coluna in tabela.columns
        if coluna != alvo
        and (
            is_numeric_dtype(tabela[coluna])
            or tabela[coluna].nunique() <= MAXIMO_VALORES_COLUNA_TEXTO
        )
    ]
    copias = achar_colunas_copia_do_alvo(tabela, alvo, candidatas)
    return [coluna for coluna in candidatas if coluna not in copias]


def calcular_impressao_digital(tabela: pd.DataFrame) -> str:
    """Devolve um código curto que muda se os nomes das colunas ou os valores mudarem."""
    resumo = hashlib.sha256("|".join(map(str, tabela.columns)).encode())
    # Mesmos valores dão o mesmo código, venha o CSV com ";" ou ",".
    resumo.update(pd.util.hash_pandas_object(tabela, index=False).to_numpy().tobytes())
    return resumo.hexdigest()[:8]
