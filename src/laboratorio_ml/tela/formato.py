"""Como os números aparecem na tela: vírgula decimal e "—" quando falta valor."""

import re

import pandas as pd
import streamlit as st

from laboratorio_ml.motor.guardados import eh_numero_finito
from laboratorio_ml.motor.reguas import escrever_resposta

SEM_VALOR = "—"
# O que o Streamlit lê como formatação: itálico, link, fórmula ($...$), :cor[...] etc.
SINAIS_DE_FORMATACAO = re.compile(r"[\\`*_\[\]<>$~&]|:(?=\S)")
ALGARISMOS_TABELA_LIVRE = 10


def proteger_markdown(texto: str) -> str:
    """Faz um texto com nomes vindos do arquivo aparecer na tela como foi escrito.

    Usar em st.caption, st.warning, st.error e st.table, que leem formatação.
    """
    numa_linha_so = " ".join(texto.split())
    return SINAIS_DE_FORMATACAO.sub(r"\\\g<0>", numa_linha_so)


def formatar_numero(valor: float) -> str:
    """Escreve o número com 3 casas e vírgula: 0,953."""
    # O "z" faz um valor como -0,00001 aparecer como 0,000, e não -0,000.
    return f"{valor:z.3f}".replace(".", ",")


def formatar_diferenca(diferenca: float) -> str:
    """Escreve a diferença com sinal e vírgula: +0,123."""
    return f"{diferenca:+.3f}".replace(".", ",")


def rotular_experimento(experimento: dict) -> str:
    """Escreve "Nº 5" ou, se a pessoa deu um nome, "Nº 5 · Floresta sem limite"."""
    nome = experimento.get("nome", "")
    return f"Nº {experimento['id']} · {nome}" if nome else f"Nº {experimento['id']}"


def descrever_divisao(divisao: dict) -> str:
    """Diz em palavras como treino e teste foram separados (para o Histórico)."""
    modo = divisao.get("modo")
    if modo == "sorteio":
        return "Sorteio"
    if modo == "tempo":
        coluna = divisao.get("coluna", "")
        if coluna:
            return f"Pelo tempo (coluna {coluna})"
        return "Pelo tempo (ordem das linhas)"
    return str(modo)  # backup de outra versão: mostra o que veio


def pluralizar(quantidade: int, singular: str, plural: str) -> str:
    """Junta o número ao texto no singular (só para 1) ou no plural: "2 experimentos"."""
    return f"{quantidade} {singular if quantidade == 1 else plural}"


def formatar_porcentagem(fracao: float) -> str:
    """Escreve uma fração como porcentagem: 0,2 vira 20% e 0,125 vira 12,5%."""
    return f"{fracao * 100:.1f}".rstrip("0").rstrip(".").replace(".", ",") + "%"


def formatar_valor_de_configuracao(valor: object) -> str:
    """Escreve um valor da configuração para mostrar: números decimais com vírgula."""
    if isinstance(valor, float):
        return _formatar_valor_livre(valor)
    return str(valor)


def formatar_duracao(segundos: float) -> str:
    """Escreve um tempo: "0,35 s", "12,4 s" ou "2 min 05 s"."""
    if not eh_numero_finito(segundos):  # só num backup malformado
        return SEM_VALOR
    if segundos < 0.01:
        return "menos de 0,01 s"
    if segundos < 10:
        return f"{segundos:.2f} s".replace(".", ",")
    if segundos < 60:
        return f"{segundos:.1f} s".replace(".", ",")
    minutos, resto = divmod(round(segundos), 60)
    return f"{minutos} min {resto:02d} s"


def ler_regua(reguas: dict, nome: str) -> dict:
    """Uma régua guardada no histórico, ou {} se não há ou está fora do formato.

    Um backup pode trazer qualquer coisa: só passa a régua cujas notas são números.
    """
    regua = reguas.get(nome)
    if not isinstance(regua, dict):
        return {}
    notas = regua.get("notas")
    if not isinstance(notas, dict) or not notas:
        return {}
    if not all(map(eh_numero_finito, notas.values())):
        return {}
    return regua


def descrever_resposta_do_chute(reguas: dict) -> str | None:
    """A resposta do chute já escrita, ou None se ela não foi guardada."""
    chute = reguas.get("chute")
    if not isinstance(chute, dict) or "resposta" not in chute:
        return None
    return escrever_resposta(chute["resposta"])


def escrever_notas(notas: dict[str, float]) -> str:
    """Escreve várias notas numa linha: "MAE 1,200 · R² 0,800"."""
    return " · ".join(f"{nome} {formatar_numero(nota)}" for nome, nota in notas.items())


def descrever_chute_recente(reguas: dict) -> str | None:
    """Frase sobre o chute recente, ou None se este treino não tem um."""
    recente = reguas.get("chute_recente")
    if not recente:
        return None
    return (
        "Como os dados foram separados pelo tempo, há também o chute recente: a média "
        f"só das {recente['linhas']} linhas de treino mais recentes "
        f"({escrever_resposta(recente['resposta'])}). As notas dele estão na tabela de "
        "réguas, mais abaixo."
    )


def formatar_media_e_desvio(nota: dict) -> str:
    """Escreve a nota da validação como 0,912 ± 0,031."""
    return f"{formatar_numero(nota['media'])} ± {formatar_numero(nota['desvio'])}"


def formatar_tamanho(megabytes: float) -> str:
    """Escreve o tamanho de um arquivo: 143,4 MB (ou "menos de 0,1 MB")."""
    if megabytes < 0.05:
        return "menos de 0,1 MB"
    return f"{megabytes:.1f} MB".replace(".", ",")


def _formatar_valor_livre(valor: float, milhar: bool = False) -> str:
    """Número com vírgula e sem zeros sobrando: 12,3456 (e 7, não 7,0000).

    Com `milhar`, o ponto separa os milhares: 6.135,29.
    """
    texto = format(valor, f"{',' if milhar else ''}.{ALGARISMOS_TABELA_LIVRE}g")
    return texto.translate(str.maketrans(",.", ".,"))


def _coluna_tem_casas(valores: pd.Series) -> bool:
    """Diz se algum valor da coluna tem parte decimal (6135,29), e não só inteiros.

    Só essas colunas ganham ponto de milhar: uma coluna de inteiros pode ser um ano
    ou um código (2024, 10234), que não se escreve como 2.024.
    """
    sem_vazios = valores.dropna()
    return bool((sem_vazios % 1 != 0).any())


def _converter_numeros_em_texto(tabela: pd.DataFrame, formatar) -> pd.DataFrame:
    """Troca cada coluna de números com casas por texto, com "—" onde falta valor.

    O Streamlit mostra "None" no lugar de um valor ausente e não deixa trocar isso;
    como texto, dá para escrever "—". Só serve para mostrar: o CSV usa a tabela original.
    """
    pronta = tabela.copy()
    for coluna in pronta.columns:
        if pd.api.types.is_float_dtype(pronta[coluna]):
            pronta[coluna] = [
                SEM_VALOR if pd.isna(valor) else formatar(valor)
                for valor in pronta[coluna]
            ]
        elif pd.api.types.is_object_dtype(pronta[coluna]) or (
            pd.api.types.is_string_dtype(pronta[coluna])
        ):
            pronta[coluna] = pronta[coluna].fillna(SEM_VALOR)
    return pronta


def formatar_tabela_de_notas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Para mostrar na tela: notas com 3 casas e vírgula, e "—" onde não há valor."""
    return _converter_numeros_em_texto(tabela, formatar_numero)


def formatar_tabela_livre(tabela: pd.DataFrame) -> pd.DataFrame:
    """Para tabelas do usuário: vírgula sem cortar casas, e "—" onde não há valor.

    Colunas com casas decimais ganham o ponto de milhar (6.135,29).
    """
    pronta = _converter_numeros_em_texto(tabela, _formatar_valor_livre)
    for coluna in tabela.columns:
        if pd.api.types.is_float_dtype(tabela[coluna]) and _coluna_tem_casas(
            tabela[coluna]
        ):
            pronta[coluna] = [
                SEM_VALOR if pd.isna(v) else _formatar_valor_livre(v, milhar=True)
                for v in tabela[coluna]
            ]
    return pronta


def _casas_da_coluna(valores: pd.Series) -> int:
    """Quantas casas decimais a coluna precisa para não cortar nenhum valor dela."""
    escritos = [_formatar_valor_livre(valor) for valor in valores.dropna()]
    return max((len(e.split(",")[1]) for e in escritos if "," in e), default=0)


def formatar_tabela_com_casas_iguais(tabela: pd.DataFrame) -> pd.DataFrame:
    """Como a tabela livre, mas cada coluna usa as mesmas casas: 3603,40 e 6135,29.

    Serve para os dados do usuário repetidos na tela do Prever, onde valores com
    casas diferentes na mesma coluna ficam desalinhados e difíceis de comparar.
    """
    pronta = formatar_tabela_livre(tabela)
    for coluna in tabela.columns:
        if pd.api.types.is_float_dtype(tabela[coluna]):
            casas = _casas_da_coluna(tabela[coluna])
            milhar = "," if casas > 0 else ""
            pronta[coluna] = [
                SEM_VALOR
                if pd.isna(valor)
                else f"{valor:{milhar}.{casas}f}".translate(str.maketrans(",.", ".,"))
                for valor in tabela[coluna]
            ]
    return pronta


def alinhar_numeros_a_direita(
    tabela: pd.DataFrame,
    colunas_extras: tuple[str, ...] = (),
    largura: str | None = None,
) -> dict:
    """Configuração de colunas para `st.dataframe`: números escritos como texto à direita.

    Os números viram texto para ganhar vírgula e "—", e texto fica à esquerda; esta
    configuração devolve o alinhamento de número. `tabela` é a original (com números).
    `largura` ("small", "medium" ou "large") vale para essas colunas.
    """
    nomes = [c for c in tabela.columns if pd.api.types.is_float_dtype(tabela[c])]
    return {
        nome: st.column_config.TextColumn(alignment="right", width=largura)
        for nome in [*nomes, *colunas_extras]
    }
