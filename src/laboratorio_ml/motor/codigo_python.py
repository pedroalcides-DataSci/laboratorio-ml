"""Escreve um experimento do histórico como um script Python que roda fora do app.

O script usa só pandas, scikit-learn e XGBoost e repete os passos de motor/dados.py (a
leitura), motor/treino.py, motor/preparacao.py e motor/modelos.py. Se um deles mudar, este arquivo muda junto (os
testes rodam o script e comparam as notas).

Tudo o que vem do arquivo da pessoa (nomes de colunas, dos dados, das classes) entra no
script por `_literal`, para um nome estranho nunca virar código.
"""

import math
import unicodedata

from laboratorio_ml.motor import exemplos, modelos, preparacao
from laboratorio_ml.motor.dados import (
    CLASSIFICACAO,
    COLUNA_SEM_NOME,
    DECIMAL_COM_ZERO,
    LINHA_DO_SEPARADOR,
    MARCAS_DE_UTF16,
    NOME_SO_COM_ESPACOS,
    NUMERO_BRASILEIRO,
    PROVA_DE_MILHAR,
    QUEBRA_DE_LINHA_ANTIGA,
    ErroLaboratorio,
)
from laboratorio_ml.motor.treino import TEXTO_VAZIO, divisao_no_tempo

MENSAGEM_SEM_SCRIPT = (
    "Não dá para escrever o código deste experimento: ele usa um modelo, um parâmetro "
    "ou uma escolha que esta versão do laboratório não conhece."
)

LINEARES = {True: "LogisticRegression", False: "Ridge"}


def _literal(valor: object) -> str:
    """O valor escrito como Python. Infinito e "nan" viram None, que existe no script."""
    return repr(_sem_infinitos(valor))


def _sem_infinitos(valor: object) -> object:
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    if isinstance(valor, dict):
        return {chave: _sem_infinitos(item) for chave, item in valor.items()}
    if isinstance(valor, list):
        return [_sem_infinitos(item) for item in valor]
    return valor


def nome_do_arquivo_de_dados(dados: str) -> str:
    """Nome do CSV que o script lê: o do seu arquivo, ou um feito do nome do exemplo."""
    if dados not in exemplos.EXEMPLOS:
        return dados
    curto = dados.split("(")[0].strip().lower()
    sem_acento = unicodedata.normalize("NFKD", curto).encode("ascii", "ignore")
    return sem_acento.decode().replace(" ", "_") + ".csv"


def _cabecalho(experimento: dict) -> list[str]:
    # As duas primeiras linhas são fixas: o Python procura nelas a codificação do
    # arquivo, e um nome de dados não pode cair ali.
    quando = _literal(experimento.get("data_hora", ""))
    sobre = f"# Experimento de {quando}, com os dados {_literal(experimento['dados'])}."
    linhas = [
        "# Script gerado pelo laboratório de ML a partir de um experimento do histórico.",
        "# Ele repete o treino passo a passo, só com pandas, scikit-learn e XGBoost.",
        sobre,
    ]
    versoes = experimento.get("versoes")
    if versoes:
        linhas.append(f"# Versões no dia do treino: {_literal(versoes)}")
    linhas.append(
        "# Não entram aqui: a validação cruzada, a importância das colunas e as réguas."
    )
    return linhas


def _importacoes(experimento: dict) -> list[str]:
    modelo = experimento["modelo"]
    classificacao = experimento["tipo_problema"] == CLASSIFICACAO
    sufixo = "Classifier" if classificacao else "Regressor"
    do_modelo = {
        modelos.REFERENCIA: f"from sklearn.dummy import Dummy{sufixo}",
        modelos.ARVORE_DECISAO: f"from sklearn.tree import DecisionTree{sufixo}",
        modelos.LINEAR: f"from sklearn.linear_model import {LINEARES[classificacao]}",
        modelos.KNN: f"from sklearn.neighbors import KNeighbors{sufixo}",
        modelos.RANDOM_FOREST: f"from sklearn.ensemble import RandomForest{sufixo}",
        modelos.XGBOOST: f"from xgboost import XGB{sufixo}",
    }[modelo]
    escolhas = experimento["preparacao"]
    codificador = {
        "colunas_0_1": "OneHotEncoder",
        "numeros_em_ordem": "OrdinalEncoder",
    }[escolhas["textos"]]
    escala = {
        "nenhuma": None,
        "padronizar": "StandardScaler",
        "zero_a_um": "MinMaxScaler",
    }
    preparadores = sorted(filter(None, [codificador, escala[escolhas["escala"]]]))
    notas = (
        "accuracy_score, f1_score, precision_score, recall_score"
        if classificacao
        else "mean_absolute_error, r2_score, root_mean_squared_error"
    )
    linhas = [
        "import csv",
        "import re",
        "from io import StringIO",
        "from pathlib import Path",
        "",
        "import numpy as np",
        "import pandas as pd",
        "from pandas.api.types import is_bool_dtype, is_numeric_dtype",
        "from sklearn.compose import ColumnTransformer",
        "from sklearn.impute import SimpleImputer",
        f"from sklearn.metrics import {notas}",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.pipeline import Pipeline",
        f"from sklearn.preprocessing import {', '.join(preparadores)}",
        do_modelo,
    ]
    if _usa_pesos_no_xgboost(experimento):
        linhas.append("from sklearn.utils.class_weight import compute_sample_weight")
    return linhas


def _parametros(experimento: dict) -> dict:
    """Os parâmetros guardados, completados com o padrão nos experimentos antigos."""
    return modelos.parametros_padrao(experimento["modelo"]) | experimento["parametros"]


def _peso_das_classes(experimento: dict) -> str | None:
    if experimento["tipo_problema"] != CLASSIFICACAO:
        return None
    escolhido = experimento["parametros"].get(
        "peso_das_classes", modelos.PESO_DAS_CLASSES_PADRAO
    )
    return modelos.PESOS_DAS_CLASSES[escolhido]


def _usa_pesos_no_xgboost(experimento: dict) -> bool:
    return experimento["modelo"] == modelos.XGBOOST and bool(
        _peso_das_classes(experimento)
    )


def _escolhas(experimento: dict) -> list[str]:
    dados = experimento["dados"]
    de_exemplo = dados in exemplos.EXEMPLOS
    separador, decimal = (",", ".") if de_exemplo else (";", ",")
    explicacao = (
        "# Baixe o CSV do exemplo no histórico e deixe na mesma pasta deste script."
        if de_exemplo
        else "# O histórico não guarda como o seu CSV foi lido: confira estas linhas."
    )
    divisao = experimento["divisao"]
    coluna_do_tempo = divisao.get("coluna", "") if divisao_no_tempo(divisao) else ""
    colunas = [c for c in experimento["colunas"] if c != coluna_do_tempo]
    linhas = [
        "# 1. Onde estão os dados e o que foi escolhido",
        explicacao,
        f"CAMINHO_DADOS = {_literal(nome_do_arquivo_de_dados(dados))}",
        f"SEPARADOR = {_literal(separador)}",
        f"DECIMAL = {_literal(decimal)}",
        "",
        f"ALVO = {_literal(experimento['alvo'])}",
        f"COLUNAS = {_literal(colunas)}",
        f"SEMENTE = {_literal(experimento['semente'])}",
        f"TAMANHO_TESTE = {_literal(experimento['tamanho_teste'])}",
    ]
    if coluna_do_tempo:
        linhas.append(f"COLUNA_DO_TEMPO = {_literal(coluna_do_tempo)}")
    linhas.append(f"NOTAS_DO_HISTORICO = {_literal(experimento['notas_teste'])}")
    return linhas


LER_DADOS = f"""
# 2. Ler o arquivo, do mesmo jeito que o laboratório
NUMERO_BRASILEIRO = r"{NUMERO_BRASILEIRO}"
PROVA_DE_MILHAR = r"{PROVA_DE_MILHAR}"
DECIMAL_COM_ZERO = r"{DECIMAL_COM_ZERO}"
QUEBRA_DE_LINHA_ANTIGA = r"{QUEBRA_DE_LINHA_ANTIGA}"
LINHA_DO_SEPARADOR = {LINHA_DO_SEPARADOR!r}  # "sep=;", que só serve ao Excel
MARCAS_DE_UTF16 = {MARCAS_DE_UTF16!r}
COLUNA_SEM_NOME = r"{COLUNA_SEM_NOME}"
NOME_SO_COM_ESPACOS = r"{NOME_SO_COM_ESPACOS}"


def eh_numero(valores):
    return is_numeric_dtype(valores) and not is_bool_dtype(valores)


def tirar_espacos(nomes):
    limpos = [nome.strip() for nome in nomes]
    # "a" e " a" ficariam iguais: nesse caso os dois nomes continuam como estão.
    return [
        nome if limpos.count(limpo) > 1 else limpo
        for nome, limpo in zip(nomes, limpos)
    ]


def tem_milhar(valores):
    # Só se a coluna inteira é de números como 1.234,5 (a data 31.01.2024 não é).
    if is_numeric_dtype(valores):
        return False
    textos = valores.dropna().astype(str).str.strip()
    if textos.empty or not textos.str.fullmatch(NUMERO_BRASILEIRO).all():
        return False
    if textos.str.fullmatch(DECIMAL_COM_ZERO).any():  # 0.500 é decimal, não milhar
        return False
    return textos.str.fullmatch(PROVA_DE_MILHAR).any()


def ler_tabela(texto):
    opcoes = {{"sep": SEPARADOR, "decimal": DECIMAL, "low_memory": False}}
    linhas = filter(None, csv.reader(StringIO(texto), delimiter=SEPARADOR))
    nomes = next(linhas)
    sobra = len(next(linhas)) - len(nomes)
    tabela = pd.read_csv(StringIO(texto), **opcoes)
    if sobra <= 0:
        return tabela
    # Linhas com mais valores do que nomes: o pandas desloca os nomes das colunas.
    if tabela.reset_index(allow_duplicates=True).iloc[:, -sobra:].isna().all(axis=None):
        so_com_nome = range(len(nomes))  # sobravam só separadores no fim das linhas
        return pd.read_csv(
            StringIO(texto), index_col=False, usecols=so_com_nome, **opcoes
        )
    return tabela.reset_index(drop=True)  # a primeira coluna era o nome da linha


def arrumar_colunas_sem_nome(tabela):
    # Separadores sobrando na primeira linha criam colunas sem nome e vazias.
    vazias = [
        nome
        for nome in tabela.columns
        if re.fullmatch(COLUNA_SEM_NOME, str(nome)) and tabela[nome].isna().all()
    ]
    novos = {{}}
    for posicao, nome in enumerate(tabela.columns, start=1):
        if re.fullmatch(NOME_SO_COM_ESPACOS, str(nome)):  # vira "coluna_2"
            novos[nome] = f"coluna_{{posicao}}"
            while novos[nome] in tabela.columns:
                novos[nome] += "_"
    return tabela.drop(columns=vazias).rename(columns=novos)


def ler_dados():
    conteudo = Path(CAMINHO_DADOS).read_bytes()
    try:
        utf16 = conteudo.startswith(MARCAS_DE_UTF16)
        texto = conteudo.decode("utf-16" if utf16 else "utf-8-sig")
    except UnicodeDecodeError:  # o padrão do Excel no Windows em português
        texto = conteudo.decode("cp1252", errors="replace")
    texto = re.sub(QUEBRA_DE_LINHA_ANTIGA, "\\n", texto)
    texto = re.sub(LINHA_DO_SEPARADOR, "", texto)
    tabela = arrumar_colunas_sem_nome(ler_tabela(texto))
    tabela.columns = tirar_espacos([str(nome) for nome in tabela.columns])
    for coluna in tabela.columns:
        if DECIMAL == "," and tem_milhar(tabela[coluna]):
            textos = tabela[coluna].str.strip().str.replace(".", "", regex=False)
            tabela[coluna] = pd.to_numeric(textos.str.replace(",", ".", regex=False))
    return tabela


tabela = ler_dados().replace([np.inf, -np.inf], np.nan)
tabela = tabela.dropna(subset=[ALVO])  # linha sem o alvo não serve para aprender
"""

ORDENAR_PELO_TEMPO = """
# Pôr as linhas em ordem de tempo (a mais antiga primeiro)
def ler_ordem_do_tempo(valores):
    if eh_numero(valores):
        return valores.astype(float)
    lidos = pd.to_datetime(valores, format="ISO8601", errors="coerce", utc=True)
    faltando = lidos.isna() & valores.notna()
    if faltando.any():  # datas no jeito brasileiro, DD/MM/AAAA
        brasileiras = pd.to_datetime(
            valores[faltando], dayfirst=True, format="mixed", errors="coerce", utc=True
        )
        lidos = lidos.where(~faltando, brasileiras)
    return lidos.dt.tz_convert(None)


ordem = ler_ordem_do_tempo(tabela[COLUNA_DO_TEMPO])
tabela = tabela.iloc[np.argsort(ordem.to_numpy(), kind="stable")]
"""

PREPARAR_COLUNAS = f"""
# 3. Separar as colunas de entrada e o alvo
entradas = tabela[COLUNAS].copy()
for coluna in COLUNAS:
    if not eh_numero(entradas[coluna]):
        textos = entradas[coluna].astype(object)
        entradas[coluna] = textos.astype(str).where(textos.notna(), {TEXTO_VAZIO!r})
"""

ALVO_DE_CLASSES = """
valores = tabela[ALVO]
if not eh_numero(valores):
    valores = valores.astype(str)
saidas, classes = pd.factorize(valores, sort=True)  # cada classe vira um número
"""

ALVO_DE_NUMEROS = """
saidas = tabela[ALVO].to_numpy(dtype=float)
"""


def _separar_treino_e_teste(experimento: dict) -> list[str]:
    if divisao_no_tempo(experimento["divisao"]):
        comentario = "# 4. Treino com o começo dos dados, teste com o fim (sem sorteio)"
        opcoes = "shuffle=False"
    else:
        comentario = "# 4. Sortear as linhas de treino e de teste"
        opcoes = "random_state=SEMENTE"
        if experimento["tipo_problema"] == CLASSIFICACAO:
            opcoes += ", stratify=saidas"  # mesma proporção de classes nos dois lados
    return [
        comentario,
        "entradas_treino, entradas_teste, real_treino, real_teste = train_test_split(",
        f"    entradas, saidas, test_size=TAMANHO_TESTE, {opcoes}",
        ")",
    ]


def _preparacao(experimento: dict) -> list[str]:
    escolhas = experimento["preparacao"]
    if escolhas["numeros_vazios"] == "zero":
        preencher = 'strategy="constant", fill_value=0'
    else:
        estrategia = {"mediana": "median", "media": "mean"}[escolhas["numeros_vazios"]]
        preencher = f'strategy="{estrategia}"'
    escala = {
        "nenhuma": '"passthrough"',
        "padronizar": "StandardScaler()",
        "zero_a_um": "MinMaxScaler()",
    }[escolhas["escala"]]
    maximo = preparacao.MAXIMO_CATEGORIAS_POR_COLUNA
    if escolhas["textos"] == "numeros_em_ordem":
        textos = [
            "tratamento_textos = OrdinalEncoder(",
            '    handle_unknown="use_encoded_value",',
            "    unknown_value=-1,",
            f"    max_categories={maximo},",
            ")",
        ]
    else:
        textos = [
            "tratamento_textos = OneHotEncoder(",
            '    handle_unknown="infrequent_if_exist",',
            f"    max_categories={maximo},",
            "    sparse_output=False,",
            ")",
        ]
    return [
        "# 5. Preparar: preencher os vazios, ajustar a escala e transformar os textos",
        "numericas = [c for c in COLUNAS if eh_numero(entradas[c])]",
        "de_texto = [c for c in COLUNAS if c not in numericas]",
        "tratamento_numeros = Pipeline(",
        "    [",
        f'        ("preencher", SimpleImputer({preencher}, keep_empty_features=True)),',
        f'        ("escala", {escala}),',
        "    ]",
        ")",
        *textos,
        "preparacao = ColumnTransformer(",
        "    [",
        '        ("numero", tratamento_numeros, numericas),',
        '        ("texto", tratamento_textos, de_texto),',
        "    ]",
        ")",
    ]


def _argumentos_do_modelo(experimento: dict) -> tuple[str, list[str]]:
    """A classe do modelo e os argumentos dela, como em modelos.criar_modelo."""
    modelo = experimento["modelo"]
    classificacao = experimento["tipo_problema"] == CLASSIFICACAO
    sufixo = "Classifier" if classificacao else "Regressor"
    if modelo == modelos.REFERENCIA:
        estrategia = "most_frequent" if classificacao else "mean"
        return f"Dummy{sufixo}", [f'strategy="{estrategia}"']
    valores = _parametros(experimento)
    peso = _peso_das_classes(experimento)
    pesos = [f"class_weight={_literal(peso)}"] if classificacao else []
    semente = "random_state=SEMENTE"
    if modelo == modelos.ARVORE_DECISAO:
        return f"DecisionTree{sufixo}", [
            f"max_depth={_literal(valores['profundidade_maxima'] or None)}",
            f"min_samples_leaf={_literal(valores['minimo_por_folha'])}",
            semente,
            *pesos,
        ]
    if modelo == modelos.LINEAR:
        forca = f"alpha={_literal(valores['forca_regularizacao'])}"
        extras = ["max_iter=2000", *pesos] if classificacao else []
        return LINEARES[classificacao], [forca, *extras]
    if modelo == modelos.KNN:
        return f"KNeighbors{sufixo}", [
            f"n_neighbors={_literal(valores['vizinhos'])}",
            f"weights={_literal(modelos.PESO_DOS_VIZINHOS[valores['peso']])}",
        ]
    if modelo == modelos.RANDOM_FOREST:
        colunas = modelos.COLUNAS_POR_DIVISAO[valores["colunas_por_divisao"]]
        return f"RandomForest{sufixo}", [
            f"n_estimators={_literal(valores['numero_arvores'])}",
            f"max_depth={_literal(valores['profundidade_maxima'] or None)}",
            f"min_samples_leaf={_literal(valores['minimo_por_folha'])}",
            f"max_features={_literal(colunas)}",
            semente,
            "n_jobs=-1",
            *pesos,
        ]
    return f"XGB{sufixo}", [
        f"n_estimators={_literal(valores['numero_arvores'])}",
        f"max_depth={_literal(valores['profundidade_maxima'])}",
        f"learning_rate={_literal(valores['taxa_aprendizado'])}",
        f"subsample={_literal(valores['fracao_linhas'])}",
        f"reg_lambda={_literal(valores['regularizacao_l2'])}",
        semente,
        "n_jobs=-1",
    ]


def _treinar(experimento: dict) -> list[str]:
    classe, argumentos = _argumentos_do_modelo(experimento)
    linhas = [
        "# 6. Criar o modelo e treinar (a preparação aprende só com o treino)",
        f"modelo = {classe}(",
        *[f"    {argumento}," for argumento in argumentos],
        ")",
        'fluxo = Pipeline([("preparacao", preparacao), ("modelo", modelo)])',
    ]
    if _usa_pesos_no_xgboost(experimento):
        linhas += [
            "# O XGBoost não tem class_weight: o peso da classe rara entra no ajuste.",
            f"pesos = compute_sample_weight({_literal(_peso_das_classes(experimento))}, real_treino)",
            "fluxo.fit(entradas_treino, real_treino, modelo__sample_weight=pesos)",
        ]
    else:
        linhas.append("fluxo.fit(entradas_treino, real_treino)")
    return linhas


NOTAS_DE_CLASSIFICACAO = """
# 7. Notas no teste, ao lado das que o histórico guardou
previsto = fluxo.predict(entradas_teste)
media_das_classes = {"average": "macro", "zero_division": 0}
notas = {
    "Acurácia": accuracy_score(real_teste, previsto),
    "Precisão": precision_score(real_teste, previsto, **media_das_classes),
    "Recall": recall_score(real_teste, previsto, **media_das_classes),
    "F1": f1_score(real_teste, previsto, **media_das_classes),
}
"""

NOTAS_DE_REGRESSAO = """
# 7. Notas no teste, ao lado das que o histórico guardou
previsto = fluxo.predict(entradas_teste)
notas = {
    "MAE": mean_absolute_error(real_teste, previsto),
    "RMSE": root_mean_squared_error(real_teste, previsto),
    "R²": r2_score(real_teste, previsto),
}
"""

MOSTRAR_NOTAS = """
for nome, nota in notas.items():
    antes = NOTAS_DO_HISTORICO.get(nome)
    antes = "não guardada" if antes is None else f"{antes:.6f}"
    print(f"{nome}: {nota:.6f} (no histórico: {antes})")
"""


def _montar(experimento: dict) -> str:
    classificacao = experimento["tipo_problema"] == CLASSIFICACAO
    preparar = LER_DADOS.strip("\n")
    divisao = experimento["divisao"]
    if divisao_no_tempo(divisao) and divisao.get("coluna"):
        preparar += "\n\n" + ORDENAR_PELO_TEMPO.strip("\n")
    alvo = ALVO_DE_CLASSES if classificacao else ALVO_DE_NUMEROS
    notas = NOTAS_DE_CLASSIFICACAO if classificacao else NOTAS_DE_REGRESSAO
    blocos = [
        "\n".join(_cabecalho(experimento)),
        "\n".join(_importacoes(experimento)),
        "\n".join(_escolhas(experimento)),
        preparar,
        PREPARAR_COLUNAS.strip("\n") + "\n" + alvo.rstrip("\n"),
        "\n".join(_separar_treino_e_teste(experimento)),
        "\n".join(_preparacao(experimento)),
        "\n".join(_treinar(experimento)),
        notas.strip("\n") + "\n" + MOSTRAR_NOTAS.rstrip("\n"),
    ]
    return "\n\n".join(blocos) + "\n"


def gerar_script(experimento: dict) -> str:
    """Devolve o script Python que repete o experimento. Gera ErroLaboratorio se não der."""
    try:
        return _montar(experimento)
    except (KeyError, TypeError, ValueError) as erro:
        raise ErroLaboratorio(MENSAGEM_SEM_SCRIPT) from erro
