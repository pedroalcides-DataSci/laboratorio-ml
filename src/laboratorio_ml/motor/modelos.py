"""Define os parâmetros de cada modelo e cria os modelos."""

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

from laboratorio_ml.motor.dados import CLASSIFICACAO, ErroLaboratorio

RANDOM_FOREST = "Random Forest"
XGBOOST = "XGBoost"
ARVORE_DECISAO = "Árvore de decisão"
LINEAR = "Linear (logística ou Ridge)"
KNN = "KNN (vizinhos mais próximos)"
REFERENCIA = "Referência (chute)"

COLUNAS_POR_DIVISAO = {"raiz quadrada": "sqrt", "log2": "log2", "todas": None}
PESO_DOS_VIZINHOS = {"igual": "uniform", "pela distância": "distance"}
# Peso das classes (só na classificação): "balanced" dá mais peso às classes raras.
PESOS_DAS_CLASSES = {
    "Igual para todas": None,
    "Mais peso para a classe rara": "balanced",
}
PESO_DAS_CLASSES_PADRAO = "Igual para todas"
REGRA_PESO_DAS_CLASSES = {
    "rotulo": "Peso das classes",
    "opcoes": list(PESOS_DAS_CLASSES),
    "padrao": PESO_DAS_CLASSES_PADRAO,
    "so_classificacao": True,
}


class XGBClassifierBalanceado(XGBClassifier):
    """XGBClassifier que dá mais peso às classes raras.

    O XGBoost não tem a opção `class_weight` dos outros modelos: o peso entra como
    `sample_weight` no ajuste. Calcular aqui dentro funciona sem mudar o Pipeline, a
    validação cruzada nem a curva de aprendizado (cada ajuste usa as suas classes).
    """

    def fit(self, X, y, **kwargs):
        pesos = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=pesos, **kwargs)


# A tela monta os controles a partir daqui. Parâmetro com "opcoes" vira uma lista;
# os outros viram um controle deslizante entre "minimo" e "maximo". "faixa_da_busca" é
# o intervalo em que o controle da busca de parâmetros começa.
PARAMETROS = {
    RANDOM_FOREST: {
        "numero_arvores": {
            "rotulo": "Número de árvores",
            "minimo": 10,
            "maximo": 500,
            "padrao": 100,
            "passo": 10,
            "faixa_da_busca": (100, 300),
        },
        "profundidade_maxima": {
            "rotulo": "Profundidade máxima (0 = sem limite)",
            "minimo": 0,
            "maximo": 30,
            "padrao": 10,
            "passo": 1,
            "faixa_da_busca": (5, 15),
        },
        "minimo_por_folha": {
            "rotulo": "Mínimo de exemplos por folha",
            "minimo": 1,
            "maximo": 50,
            "padrao": 1,
            "passo": 1,
            "faixa_da_busca": (1, 11),
        },
        "colunas_por_divisao": {
            "rotulo": "Colunas por divisão",
            "opcoes": list(COLUNAS_POR_DIVISAO),
            "padrao": "raiz quadrada",
        },
        "peso_das_classes": REGRA_PESO_DAS_CLASSES,
    },
    XGBOOST: {
        "numero_arvores": {
            "rotulo": "Número de árvores",
            "minimo": 10,
            "maximo": 500,
            "padrao": 100,
            "passo": 10,
            "faixa_da_busca": (100, 300),
        },
        "profundidade_maxima": {
            "rotulo": "Profundidade máxima",
            "minimo": 1,
            "maximo": 15,
            "padrao": 6,
            "passo": 1,
            "faixa_da_busca": (3, 6),
        },
        "taxa_aprendizado": {
            "rotulo": "Taxa de aprendizado",
            "minimo": 0.01,
            "maximo": 1.0,
            "padrao": 0.1,
            "passo": 0.01,
            "faixa_da_busca": (0.05, 0.15),
        },
        "fracao_linhas": {
            "rotulo": "Fração de linhas por árvore",
            "minimo": 0.1,
            "maximo": 1.0,
            "padrao": 1.0,
            "passo": 0.05,
            "faixa_da_busca": (0.6, 1.0),
        },
        "regularizacao_l2": {
            "rotulo": "Regularização L2",
            "minimo": 0.0,
            "maximo": 20.0,
            "padrao": 1.0,
            "passo": 0.5,
            "faixa_da_busca": (1.0, 5.0),
        },
        "peso_das_classes": REGRA_PESO_DAS_CLASSES,
    },
    ARVORE_DECISAO: {
        "profundidade_maxima": {
            "rotulo": "Profundidade máxima (0 = sem limite)",
            "minimo": 0,
            "maximo": 30,
            "padrao": 5,
            "passo": 1,
            "faixa_da_busca": (3, 11),
        },
        "minimo_por_folha": {
            "rotulo": "Mínimo de exemplos por folha",
            "minimo": 1,
            "maximo": 50,
            "padrao": 5,
            "passo": 1,
            "faixa_da_busca": (1, 9),
        },
        "peso_das_classes": REGRA_PESO_DAS_CLASSES,
    },
    LINEAR: {
        "forca_regularizacao": {
            "rotulo": "Força da regularização (maior = modelo mais simples)",
            "opcoes": [0.01, 0.1, 1.0, 10.0, 100.0],
            "padrao": 1.0,
        },
        "peso_das_classes": REGRA_PESO_DAS_CLASSES,
    },
    KNN: {
        "vizinhos": {
            "rotulo": "Número de vizinhos",
            "minimo": 1,
            "maximo": 50,
            "padrao": 5,
            "passo": 1,
            "faixa_da_busca": (3, 15),
        },
        "peso": {
            "rotulo": "Peso dos vizinhos",
            "opcoes": list(PESO_DOS_VIZINHOS),
            "padrao": "igual",
        },
    },
    # Modelo "bobo": chuta sempre a classe mais comum (ou a média). Não tem parâmetros.
    REFERENCIA: {},
}


def parametros_padrao(modelo: str) -> dict:
    """Devolve os valores iniciais de cada parâmetro do modelo."""
    return {nome: regra["padrao"] for nome, regra in PARAMETROS[modelo].items()}


def regras_do_modelo(modelo: str, tipo_problema: str) -> dict:
    """As regras dos parâmetros que valem para o tipo de problema.

    O peso das classes só existe na classificação: na regressão a tela não mostra.
    """
    return {
        nome: regra
        for nome, regra in PARAMETROS[modelo].items()
        if tipo_problema == CLASSIFICACAO or not regra.get("so_classificacao")
    }


def criar_modelo(modelo: str, tipo_problema: str, parametros: dict, semente: int):
    """Cria o modelo ainda sem treino, traduzindo os parâmetros para a biblioteca."""
    classificacao = tipo_problema == CLASSIFICACAO
    # Experimentos antigos não têm esta escolha: valem como "igual para todas".
    peso = PESOS_DAS_CLASSES[
        parametros.get("peso_das_classes", PESO_DAS_CLASSES_PADRAO)
    ]
    pesos = {"class_weight": peso} if classificacao else {}
    if modelo == REFERENCIA:
        if classificacao:
            return DummyClassifier(strategy="most_frequent")
        return DummyRegressor(strategy="mean")
    if modelo == ARVORE_DECISAO:
        classe = DecisionTreeClassifier if classificacao else DecisionTreeRegressor
        return classe(
            max_depth=parametros["profundidade_maxima"] or None,
            min_samples_leaf=parametros["minimo_por_folha"],
            random_state=semente,
            **pesos,
        )
    if modelo == LINEAR:
        forca = parametros["forca_regularizacao"]
        if classificacao:
            return LogisticRegression(alpha=forca, max_iter=2000, **pesos)
        return Ridge(alpha=forca)
    if modelo == KNN:
        classe = KNeighborsClassifier if classificacao else KNeighborsRegressor
        return classe(
            n_neighbors=parametros["vizinhos"],
            weights=PESO_DOS_VIZINHOS[parametros["peso"]],
        )
    if modelo == RANDOM_FOREST:
        classe = RandomForestClassifier if classificacao else RandomForestRegressor
        return classe(
            n_estimators=parametros["numero_arvores"],
            max_depth=parametros["profundidade_maxima"] or None,
            min_samples_leaf=parametros["minimo_por_folha"],
            max_features=COLUNAS_POR_DIVISAO[parametros["colunas_por_divisao"]],
            random_state=semente,
            n_jobs=-1,
            **pesos,
        )
    if modelo == XGBOOST:
        if not classificacao:
            classe = XGBRegressor
        else:
            classe = XGBClassifierBalanceado if peso else XGBClassifier
        return classe(
            n_estimators=parametros["numero_arvores"],
            max_depth=parametros["profundidade_maxima"],
            learning_rate=parametros["taxa_aprendizado"],
            subsample=parametros["fracao_linhas"],
            reg_lambda=parametros["regularizacao_l2"],
            random_state=semente,
            n_jobs=-1,
        )
    # Fica no fim para pegar também o modelo posto em PARAMETROS e esquecido aqui.
    raise ErroLaboratorio(
        f'O modelo "{modelo}" não existe nesta versão do laboratório.'
    )


def validar_parametros(
    modelo: str,
    parametros: dict,
    linhas_treino: int,
    parte: str = "",
    total: str = "",
) -> None:
    """Gera ErroLaboratorio se os parâmetros não cabem na quantidade de dados.

    Na validação cruzada, "parte" diz qual pedaço está treinando e "total" quanto há
    ao todo: sem isso, o número de linhas parece ser o do treino inteiro.
    """
    if modelo == KNN and parametros["vizinhos"] > linhas_treino:
        situacao = f"o treino só tem {linhas_treino} linhas"
        if parte:
            situacao = f"{parte} treina com só {linhas_treino} linhas ({total})"
        raise ErroLaboratorio(
            f"O KNN pede {parametros['vizinhos']} vizinhos, mas {situacao}. "
            "Diminua o número de vizinhos."
        )
