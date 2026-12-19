"""Define os parâmetros de cada modelo e cria os modelos."""

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

from laboratorio_ml.motor.dados import CLASSIFICACAO

RANDOM_FOREST = "Random Forest"
XGBOOST = "XGBoost"
REFERENCIA = "Referência (chute)"

COLUNAS_POR_DIVISAO = {"raiz quadrada": "sqrt", "log2": "log2", "todas": None}

# A tela monta os controles a partir daqui. Parâmetro com "opcoes" vira uma lista;
# os outros viram um controle deslizante entre "minimo" e "maximo".
PARAMETROS = {
    RANDOM_FOREST: {
        "numero_arvores": {
            "rotulo": "Número de árvores",
            "minimo": 10,
            "maximo": 500,
            "padrao": 100,
            "passo": 10,
        },
        "profundidade_maxima": {
            "rotulo": "Profundidade máxima (0 = sem limite)",
            "minimo": 0,
            "maximo": 30,
            "padrao": 0,
            "passo": 1,
        },
        "minimo_por_folha": {
            "rotulo": "Mínimo de exemplos por folha",
            "minimo": 1,
            "maximo": 50,
            "padrao": 1,
            "passo": 1,
        },
        "colunas_por_divisao": {
            "rotulo": "Colunas por divisão",
            "opcoes": list(COLUNAS_POR_DIVISAO),
            "padrao": "raiz quadrada",
        },
    },
    XGBOOST: {
        "numero_arvores": {
            "rotulo": "Número de árvores",
            "minimo": 10,
            "maximo": 500,
            "padrao": 100,
            "passo": 10,
        },
        "profundidade_maxima": {
            "rotulo": "Profundidade máxima",
            "minimo": 1,
            "maximo": 15,
            "padrao": 6,
            "passo": 1,
        },
        "taxa_aprendizado": {
            "rotulo": "Taxa de aprendizado",
            "minimo": 0.01,
            "maximo": 1.0,
            "padrao": 0.3,
            "passo": 0.01,
        },
        "fracao_linhas": {
            "rotulo": "Fração de linhas por árvore",
            "minimo": 0.1,
            "maximo": 1.0,
            "padrao": 1.0,
            "passo": 0.05,
        },
        "regularizacao_l2": {
            "rotulo": "Regularização L2",
            "minimo": 0.0,
            "maximo": 20.0,
            "padrao": 1.0,
            "passo": 0.5,
        },
    },
    # Modelo "bobo": chuta sempre a classe mais comum (ou a média). Não tem parâmetros.
    REFERENCIA: {},
}


def parametros_padrao(modelo: str) -> dict:
    """Devolve os valores iniciais de cada parâmetro do modelo."""
    return {nome: regra["padrao"] for nome, regra in PARAMETROS[modelo].items()}


def criar_modelo(modelo: str, tipo_problema: str, parametros: dict, semente: int):
    """Cria o modelo ainda sem treino, traduzindo os parâmetros para a biblioteca."""
    classificacao = tipo_problema == CLASSIFICACAO
    if modelo == REFERENCIA:
        if classificacao:
            return DummyClassifier(strategy="most_frequent")
        return DummyRegressor(strategy="mean")
    if modelo == RANDOM_FOREST:
        classe = RandomForestClassifier if classificacao else RandomForestRegressor
        return classe(
            n_estimators=parametros["numero_arvores"],
            max_depth=parametros["profundidade_maxima"] or None,
            min_samples_leaf=parametros["minimo_por_folha"],
            max_features=COLUNAS_POR_DIVISAO[parametros["colunas_por_divisao"]],
            random_state=semente,
            n_jobs=-1,
        )
    classe = XGBClassifier if classificacao else XGBRegressor
    return classe(
        n_estimators=parametros["numero_arvores"],
        max_depth=parametros["profundidade_maxima"],
        learning_rate=parametros["taxa_aprendizado"],
        subsample=parametros["fracao_linhas"],
        reg_lambda=parametros["regularizacao_l2"],
        random_state=semente,
        n_jobs=-1,
    )
