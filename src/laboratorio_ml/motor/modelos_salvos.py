"""Guarda e usa modelos treinados.

Só abre modelos que o próprio laboratório salvou: um arquivo de modelo executa código
ao ser aberto, por isso o app nunca aceita um arquivo de modelo enviado por alguém.
"""

import hashlib
import os
import pickle
import re
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from laboratorio_ml import config
from laboratorio_ml.motor import versoes
from laboratorio_ml.motor.dados import CLASSIFICACAO, COLUNA_SEM_NOME, ErroLaboratorio
from laboratorio_ml.motor.preparacao import eh_numerica
from laboratorio_ml.motor.treino import TEXTO_VAZIO, preparar_colunas

COLUNA_PREVISAO = "previsao"
COLUNA_PROBABILIDADE = "probabilidade"
COLUNA_AVISO = "aviso"


def _pasta() -> Path:
    return config.CAMINHO_HISTORICO.parent / config.NOME_PASTA_MODELOS


def _caminho(numero: int) -> Path:
    return _pasta() / f"modelo_{int(numero)}.pkl"


def _caminho_da_impressao(numero: int) -> Path:
    """Onde fica a "impressão digital" (SHA-256) do arquivo do modelo."""
    return _caminho(numero).with_suffix(".sha256")


def _versoes_diferentes(pacote: dict) -> list[str]:
    """Lista as bibliotecas que mudaram desde que o modelo foi salvo."""
    # Modelos antigos só têm "versao_sklearn".
    antes = pacote.get("versoes", {}) | {"scikit-learn": pacote.get("versao_sklearn")}
    return versoes.comparar_versoes(antes, versoes.versoes_das_bibliotecas())


def criar_pacote(
    resultado: dict,
    escolhas: dict,
    tabela: pd.DataFrame,
    nome_dados: str,
    data_hora: str,
) -> dict:
    """Junta o modelo treinado com o que é preciso para usá-lo depois.

    A data e hora do experimento diz de quem é o modelo (ver conferir_dono).
    """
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
        "data_hora": data_hora,
        "versao_sklearn": sklearn.__version__,
        "versoes": versoes.versoes_das_bibliotecas(),
    }


def salvar_modelo(numero: int, pacote: dict) -> None:
    """Salva o pacote do experimento. Grava num arquivo temporário e troca no fim."""
    _pasta().mkdir(parents=True, exist_ok=True)
    destino = _caminho(numero)
    temporario = destino.with_suffix(".tmp")
    with temporario.open("wb") as arquivo:
        pickle.dump(pacote, arquivo)
    with temporario.open("rb") as arquivo:
        impressao = hashlib.file_digest(arquivo, "sha256").hexdigest()
    os.replace(temporario, destino)
    _caminho_da_impressao(numero).write_text(impressao, encoding="ascii")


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
    """Apaga o modelo salvo do experimento (e a impressão digital), se houver."""
    _caminho(numero).unlink(missing_ok=True)
    _caminho_da_impressao(numero).unlink(missing_ok=True)


def carregar_modelo(numero: int) -> dict:
    """Abre o modelo salvo, só se o arquivo for o mesmo que o app gravou.

    "versoes_diferentes" lista as bibliotecas que mudaram, e "sem_impressao" marca
    modelos antigos, sem impressão digital para conferir.
    """
    caminho = _caminho(numero)
    if not caminho.exists():
        raise ErroLaboratorio(f"O experimento Nº {numero} não tem modelo salvo.")
    impressao = _caminho_da_impressao(numero)
    try:
        with caminho.open("rb") as arquivo:
            # Confere antes de abrir: abrir um arquivo de modelo executa código.
            if impressao.exists():
                lida = hashlib.file_digest(arquivo, "sha256").hexdigest()
                if lida != impressao.read_text(encoding="ascii").strip():
                    raise ErroLaboratorio(
                        f"Não consegui abrir o modelo salvo do experimento Nº {numero}: "
                        "o arquivo foi alterado fora do app, ou está estragado. Apague "
                        "este modelo, treine e salve de novo."
                    )
                arquivo.seek(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # o aviso de versão é tratado abaixo
                pacote = pickle.load(arquivo)
    except ErroLaboratorio:
        raise
    except Exception as erro:  # arquivo cortado ou de uma versão incompatível
        raise ErroLaboratorio(
            f"Não consegui abrir o modelo salvo do experimento Nº {numero}. Treine "
            "e salve de novo."
        ) from erro
    pacote["sem_impressao"] = not impressao.exists()
    pacote["versoes_diferentes"] = _versoes_diferentes(pacote)
    pacote["versao_diferente"] = bool(pacote["versoes_diferentes"])
    return pacote


def conferir_dono(pacote: dict, experimento: dict) -> None:
    """Gera ErroLaboratorio se o modelo salvo é de outro experimento.

    O arquivo só leva o número, e os números mudam quando um backup é juntado: um modelo
    copiado de outro computador poderia aparecer no experimento errado.
    """
    if pacote.get("data_hora", experimento["data_hora"]) != experimento["data_hora"]:
        raise ErroLaboratorio(
            f"O modelo guardado com o Nº {experimento['id']} é de outro experimento "
            f"({pacote['modelo']}, treinado em {pacote['data_hora'][:16]}). Isso "
            "acontece quando a pasta dos modelos é copiada sem o arquivo historico.db. "
            "A página Documentação, na aba Histórico e Prever, explica como copiar os "
            "dois juntos."
        )


def colunas_de_texto(pacote: dict) -> tuple[str, ...]:
    """As colunas que o treino viu como texto, para ler o arquivo novo do mesmo jeito.

    Sem isto, o código "1" pode ser lido como 1.0 (basta uma célula vazia na coluna) e
    parecer uma categoria nova. Ficam de fora as colunas de verdadeiro/falso, que o
    pandas reconhece sozinho, e os modelos antigos, que não guardaram as categorias.
    """
    verdadeiro_ou_falso = {"True", "False", TEXTO_VAZIO}
    perfil = pacote.get("perfil", {})
    return tuple(
        coluna
        for coluna, tipo in pacote["tipos"].items()
        if tipo == "texto"
        and not set(perfil.get(coluna, {}).get("categorias", [])) <= verdadeiro_ou_falso
    )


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
    # A leitura agora tira as colunas sem nome e vazias, que modelos antigos podem ter.
    vazias_no_treino = {
        coluna: np.nan
        for coluna in pacote["colunas"]
        if re.fullmatch(COLUNA_SEM_NOME, coluna)
        and pacote.get("perfil", {}).get(coluna) == {}
        and coluna not in tabela.columns
    }
    tabela = tabela.assign(**vazias_no_treino)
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


def _texto_do_numero(valor: float, milhar: bool = False) -> str:
    """Escreve o número com vírgula decimal e sem zeros sobrando: 12,5 (e 7, não 7,0).

    Com `milhar`, o ponto separa os milhares: 250.000. Usa 10 algarismos para não cair
    em notação científica (1,5e+06), como as tabelas do app.
    """
    texto = format(valor, f"{',' if milhar else ''}.10g")
    return texto.translate(str.maketrans(",.", ".,"))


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
            origem = valores
            frase = partial(_frase_de_categoria_nova, coluna)
        elif regra:
            origem = pd.to_numeric(valores, errors="coerce")
            fora = (origem < regra["minimo"]) | (origem > regra["maximo"])
            # Mesma regra das tabelas: ponto de milhar só em coluna com casas decimais
            # (uma coluna de inteiros pode ser ano ou código: 2024, não 2.024).
            milhar = bool((origem.dropna() % 1 != 0).any())
            faixa = (
                f"{_texto_do_numero(regra['minimo'], milhar)} a "
                f"{_texto_do_numero(regra['maximo'], milhar)}"
            )
            frase = partial(_frase_de_numero_fora_da_faixa, coluna, faixa, milhar)
        else:
            continue
        # A frase só é montada para as linhas com problema (a maioria costuma estar ok).
        for posicao in np.flatnonzero(fora.to_numpy()):
            avisos.setdefault(int(posicao), []).append(frase(origem.iloc[posicao]))
    textos = np.full(len(entradas), "", dtype=object)
    for posicao, frases in avisos.items():
        textos[posicao] = "; ".join(frases)
    return pd.Series(textos, index=entradas.index)


def _frase_de_categoria_nova(coluna: str, valor: object) -> str:
    if valor == TEXTO_VAZIO:
        return f"{coluna}: vazio (o treino não tinha vazios)"
    return f'{coluna}: categoria nova "{valor}"'


def _frase_de_numero_fora_da_faixa(
    coluna: str, faixa: str, milhar: bool, valor: float
) -> str:
    texto = _texto_do_numero(valor, milhar)
    return f"{coluna} = {texto}, fora do que o modelo viu ({faixa})"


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
    resultado.attrs["coluna_previsao"] = nome
    if pacote["tipo_problema"] == CLASSIFICACAO:
        classes = np.array(pacote["classes"], dtype=object)
        resultado[nome] = classes[np.asarray(previsto, dtype=int)]
        nome_probabilidade = COLUNA_PROBABILIDADE
        while nome_probabilidade in resultado.columns:
            nome_probabilidade += "_modelo"
        resultado[nome_probabilidade] = probabilidades.max(axis=1).round(4)
        resultado.attrs["coluna_probabilidade"] = nome_probabilidade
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
