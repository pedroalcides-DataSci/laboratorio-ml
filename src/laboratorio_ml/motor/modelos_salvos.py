"""Guarda e usa modelos treinados.

Só abre modelos que o próprio laboratório salvou: um arquivo de modelo executa código
ao ser aberto, por isso o app nunca aceita um arquivo de modelo enviado por alguém.
"""

import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from laboratorio_ml import config
from laboratorio_ml.motor.dados import CLASSIFICACAO, ErroLaboratorio
from laboratorio_ml.motor.preparacao import eh_numerica
from laboratorio_ml.motor.treino import TEXTO_VAZIO, preparar_colunas

COLUNA_PREVISAO = "previsao"
COLUNA_PROBABILIDADE = "probabilidade"
COLUNA_AVISO = "aviso"


def _pasta() -> Path:
    return config.CAMINHO_HISTORICO.parent / config.NOME_PASTA_MODELOS


def _caminho(numero: int) -> Path:
    return _pasta() / f"modelo_{int(numero)}.pkl"


def criar_pacote(
    resultado: dict, escolhas: dict, tabela: pd.DataFrame, nome_dados: str
) -> dict:
    """Junta o modelo treinado com o que é preciso para usá-lo depois."""
    colunas = escolhas["colunas"]
    return {
        "fluxo": resultado["fluxo"],
        "classes": resultado["classes"],
        "colunas": colunas,
        "tipos": {c: "numero" if eh_numerica(tabela[c]) else "texto" for c in colunas},
        "perfil": resultado["perfil"],
        "tipo_problema": escolhas["tipo_problema"],
        "alvo": escolhas["alvo"],
        "modelo": escolhas["modelo"],
        "dados": nome_dados,
        "versao_sklearn": sklearn.__version__,
    }


def salvar_modelo(numero: int, pacote: dict) -> None:
    """Salva o pacote do experimento. Grava num arquivo temporário e troca no fim."""
    _pasta().mkdir(parents=True, exist_ok=True)
    destino = _caminho(numero)
    temporario = destino.with_suffix(".tmp")
    with temporario.open("wb") as arquivo:
        pickle.dump(pacote, arquivo)
    os.replace(temporario, destino)


def existe_modelo(numero: int) -> bool:
    return _caminho(numero).exists()


def tamanho_em_mb(numero: int) -> float:
    """Tamanho do arquivo do modelo em megabytes (0 se não há arquivo)."""
    return marca_do_arquivo(numero)[1] / 1_000_000


def marca_do_arquivo(numero: int) -> tuple[int, int]:
    """Hora de alteração e tamanho do arquivo: muda quando o modelo é salvo de novo.

    Serve de chave para guardar o modelo aberto na memória sem usar uma versão velha.
    Devolve (0, 0) se não há arquivo.
    """
    try:
        info = _caminho(numero).stat()
    except FileNotFoundError:
        return (0, 0)
    return (info.st_mtime_ns, info.st_size)


def numeros_salvos() -> set[int]:
    """Números dos experimentos que têm modelo salvo."""
    if not _pasta().exists():
        return set()
    return {
        int(arquivo.stem.removeprefix("modelo_"))
        for arquivo in _pasta().glob("modelo_*.pkl")
        if arquivo.stem.removeprefix("modelo_").isdigit()
    }


def apagar_modelo(numero: int) -> None:
    """Apaga o modelo salvo do experimento, se houver."""
    _caminho(numero).unlink(missing_ok=True)


def carregar_modelo(numero: int) -> dict:
    """Abre o modelo salvo. "versao_diferente" avisa se o scikit-learn mudou."""
    caminho = _caminho(numero)
    if not caminho.exists():
        raise ErroLaboratorio(f"O experimento Nº {numero} não tem modelo salvo.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # o aviso de versão é tratado abaixo
            with caminho.open("rb") as arquivo:
                pacote = pickle.load(arquivo)
    except Exception as erro:  # arquivo cortado ou de uma versão incompatível
        raise ErroLaboratorio(
            f"Não consegui abrir o modelo salvo do experimento Nº {numero}. Treine "
            "e salve de novo."
        ) from erro
    pacote["versao_diferente"] = pacote.get("versao_sklearn") != sklearn.__version__
    return pacote


def _conferir_colunas(pacote: dict, tabela: pd.DataFrame) -> pd.DataFrame:
    """Confere se o arquivo novo tem as colunas do modelo, com o mesmo tipo."""
    # Modelos antigos podem ter nomes com espaço nas pontas, que a leitura agora tira.
    tabela = tabela.rename(
        columns={
            nome.strip(): nome
            for nome in pacote["colunas"]
            if nome not in tabela.columns and nome.strip() in tabela.columns
        }
    )
    faltando = [c for c in pacote["colunas"] if c not in tabela.columns]
    if faltando:
        raise ErroLaboratorio(
            "Faltam no arquivo estas colunas que o modelo usa: " + ", ".join(faltando)
        )
    entradas = tabela[pacote["colunas"]].replace([np.inf, -np.inf], np.nan)
    for coluna, tipo in pacote["tipos"].items():
        if tipo == "numero" and not eh_numerica(entradas[coluna]):
            raise ErroLaboratorio(
                f'A coluna "{coluna}" era de números no treino, mas no arquivo tem '
                f'texto (por exemplo, "{_primeiro_texto(entradas[coluna])}"). Confira '
                "o símbolo decimal escolhido."
            )
        if tipo == "texto" and eh_numerica(entradas[coluna]):
            # Códigos como 1, 2, 3 que o treino leu como texto: compara como texto.
            entradas[coluna] = entradas[coluna].astype(object)
    return entradas


def _primeiro_texto(valores: pd.Series) -> str:
    """O primeiro valor que não é número (para mostrar de exemplo no erro)."""
    nao_numeros = valores[pd.to_numeric(valores, errors="coerce").isna()].dropna()
    return str(nao_numeros.iloc[0]) if len(nao_numeros) else str(valores.iloc[0])


def _texto_do_numero(valor: float) -> str:
    return f"{valor:g}".replace(".", ",")


def _achar_dados_estranhos(perfil: dict, entradas: pd.DataFrame) -> pd.Series:
    """Uma frase por linha sobre o que está fora do que o modelo viu ("" se nada).

    Categoria nova vira zeros no modelo, e número fora da faixa é extrapolado: nos dois
    casos a previsão sai sem erro, mas com muito menos base.
    """
    avisos: dict[int, list[str]] = {}
    for coluna, regra in perfil.items():
        valores = entradas[coluna]
        if "categorias" in regra:
            fora = ~valores.isin(regra["categorias"])
            frases = valores.map(
                lambda valor, coluna=coluna: (
                    f"{coluna}: vazio (o treino não tinha vazios)"
                    if valor == TEXTO_VAZIO
                    else f'{coluna}: categoria nova "{valor}"'
                )
            )
        elif regra:
            numeros = pd.to_numeric(valores, errors="coerce")
            fora = (numeros < regra["minimo"]) | (numeros > regra["maximo"])
            faixa = (
                f"{_texto_do_numero(regra['minimo'])} a "
                f"{_texto_do_numero(regra['maximo'])}"
            )
            frases = numeros.map(
                lambda valor, coluna=coluna, faixa=faixa: (
                    f"{coluna} = {_texto_do_numero(valor)}, fora do que o modelo viu "
                    f"({faixa})"
                )
            )
        else:
            continue
        for posicao in np.flatnonzero(fora.to_numpy()):
            avisos.setdefault(int(posicao), []).append(frases.iloc[posicao])
    return pd.Series(
        ["; ".join(avisos.get(posicao, [])) for posicao in range(len(entradas))],
        index=entradas.index,
    )


def _calcular_previsao(pacote: dict, entradas: pd.DataFrame) -> tuple:
    """Devolve a previsão e as probabilidades (None na regressão)."""
    fluxo = pacote["fluxo"]
    previsto = fluxo.predict(entradas)
    if pacote["tipo_problema"] == CLASSIFICACAO:
        return previsto, fluxo.predict_proba(entradas)
    return previsto, None


def prever(pacote: dict, tabela: pd.DataFrame) -> pd.DataFrame:
    """Devolve a tabela com a coluna "previsao" (e "probabilidade", na classificação)."""
    if tabela.empty:
        raise ErroLaboratorio("O arquivo não tem nenhuma linha.")
    entradas = preparar_colunas(_conferir_colunas(pacote, tabela))
    try:
        previsto, probabilidades = _calcular_previsao(pacote, entradas)
    except Exception as erro:  # dado estranho ou modelo de outra versão do scikit-learn
        raise ErroLaboratorio(
            "Não consegui fazer a previsão com este arquivo. Confira se as colunas "
            "têm o mesmo tipo de valores do treino (ou treine e salve o modelo de novo)."
        ) from erro
    resultado = tabela.copy()
    # Se o arquivo já tem uma coluna com este nome, a nossa não pode sobrescrevê-la.
    nome = COLUNA_PREVISAO
    while nome in resultado.columns:
        nome += "_modelo"
    if pacote["tipo_problema"] == CLASSIFICACAO:
        classes = np.array(pacote["classes"], dtype=object)
        resultado[nome] = classes[np.asarray(previsto, dtype=int)]
        nome_probabilidade = COLUNA_PROBABILIDADE
        while nome_probabilidade in resultado.columns:
            nome_probabilidade += "_modelo"
        resultado[nome_probabilidade] = probabilidades.max(axis=1).round(4)
    else:
        resultado[nome] = np.asarray(previsto, dtype=float)
    _acrescentar_aviso(resultado, pacote, entradas)
    return resultado


def _acrescentar_aviso(
    resultado: pd.DataFrame, pacote: dict, entradas: pd.DataFrame
) -> None:
    """Põe a coluna de aviso (só se alguma linha tiver) e guarda o nome em attrs."""
    if "perfil" not in pacote:
        return  # modelo salvo antes desta checagem
    avisos = _achar_dados_estranhos(pacote["perfil"], entradas)
    if not (avisos != "").any():
        return
    nome = COLUNA_AVISO
    while nome in resultado.columns:
        nome += "_modelo"
    resultado[nome] = avisos.to_numpy()
    resultado.attrs["coluna_aviso"] = nome
