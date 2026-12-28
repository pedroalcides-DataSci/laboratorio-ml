"""Lê os CSVs, descobre o formato deles e sugere como usar as colunas."""

import csv
import hashlib
import re
import unicodedata
from collections import Counter
from io import StringIO

import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_float_dtype,
    is_numeric_dtype,
    is_object_dtype,
)

CLASSIFICACAO = "Classificação"
REGRESSAO = "Regressão"
TIPOS_PROBLEMA = [CLASSIFICACAO, REGRESSAO]

MAXIMO_VALORES_CLASSIFICACAO = 10
MAXIMO_VALORES_COLUNA_TEXTO = 20
CORRELACAO_COPIA_DO_ALVO = 0.98
MINIMO_LINHAS_PARA_SUSPEITAR = 10
# Cópia "com ruído": cada valor da coluna aponta para uma classe em pelo menos isto das linhas.
PUREZA_COPIA_DO_ALVO = 0.98
# Vazio que entrega a classe: um grupo (vazias ou preenchidas) quase só de uma classe.
PUREZA_VAZIO_QUE_ENTREGA = 0.95
MAXIMO_PESO_DA_CLASSE_NO_TOTAL = 0.8
# Avisa de linhas idênticas quando elas passam desta fração das linhas.
LIMITE_LINHAS_REPETIDAS = 0.05
NOMES_DE_IDENTIFICADOR = {
    "id",
    "codigo",
    "cod",
    "cpf",
    "cnpj",
    "matricula",
    "protocolo",
}
# Para descobrir o formato de um CSV, o app olha só o começo do arquivo.
AMOSTRA_CSV_BYTES = 64_000
LINHAS_PARA_DETECTAR = 30
SEPARADORES_POSSIVEIS = (";", ",", "\t")
SEPARADOR_PADRAO = ";"
DECIMAL_PADRAO = ","
# Textos que o pandas lê como célula vazia sem avisar (o vazio de verdade não conta).
TEXTOS_QUE_VIRAM_VAZIO = (
    "NA", "N/A", "n/a", "#N/A", "<NA>", "None", "NULL", "null", "NaN", "nan",
)  # fmt: skip
# Números no padrão brasileiro: "1.234,5". Sozinho, "1.234" é ambíguo (milhar ou decimal).
NUMERO_BRASILEIRO = r"[-+]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?"
# "1.500": com vírgula como decimal só pode ser milhar. Não começa com 0 ("0.500" é decimal).
MILHAR_SEM_VIRGULA = r"[-+]?[1-9]\d{0,2}\.\d{3}"
MILHAR_AMERICANO = r"[-+]?[1-9]\d{0,2}(?:,\d{3})+"
PROVA_DE_MILHAR = (
    r"[-+]?\d{1,3}(?:(?:\.\d{3})+,\d+|(?:\.\d{3}){2,})|" + MILHAR_SEM_VIRGULA
)
DECIMAL_COM_ZERO = r"[-+]?0\.\d+"
# Quebra de linha dos Macs antigos ("\r" sozinho): o pandas entende, o csv do Python não.
QUEBRA_DE_LINHA_ANTIGA = r"\r(?!\n)"
# Primeira linha "sep=;", que alguns programas gravam só para o Excel: não é cabeçalho.
LINHA_DO_SEPARADOR = r"\A\"?[sS][eE][pP]=.\"?[;,\t]*\r?\n"
# Como o pandas chama as colunas com o título em branco (ou só com espaços).
NOME_SO_COM_ESPACOS = r"\s+(?:\.\d+)?"
COLUNA_SEM_NOME = r"Unnamed: \d+|" + NOME_SO_COM_ESPACOS
# O começo de um arquivo UTF-16, como o "Texto Unicode" do Excel.
MARCAS_DE_UTF16 = (b"\xff\xfe", b"\xfe\xff")
# O começo dos arquivos do Excel (.xlsx, que é um .zip, e .xls).
MARCAS_DE_PLANILHA = (b"PK\x03\x04", b"\xd0\xcf\x11\xe0")
MARCA_DE_PDF = b"%PDF"
MAIOR_INTEIRO_EXATO = 2**53  # acima disto, um número com casas perde algarismos
MAIOR_EXEMPLO_DE_TEXTO = 30  # letras mostradas de um valor do arquivo
# O limite do Python (131 mil letras por célula) recusaria textos que o pandas lê.
csv.field_size_limit(2**31 - 1)


class ErroLaboratorio(Exception):
    """Problema esperado, com uma mensagem que pode ser mostrada na tela."""


def _decodificar_texto(conteudo: bytes) -> str:
    """Tenta UTF-8 e depois o padrão do Excel no Windows em português.

    UTF-16 só se o arquivo começa com a marca dele. Tira também o que não é da tabela.
    """
    try:
        if conteudo.startswith(MARCAS_DE_UTF16):
            texto = conteudo.decode("utf-16", errors="replace")
        else:
            texto = conteudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = conteudo.decode("cp1252", errors="replace")
    texto = re.sub(QUEBRA_DE_LINHA_ANTIGA, "\n", texto)
    return re.sub(LINHA_DO_SEPARADOR, "", texto)


def _linhas_da_amostra(conteudo: bytes) -> list[str]:
    """As primeiras linhas com texto do arquivo, para descobrir o formato dele."""
    texto = _decodificar_texto(conteudo[:AMOSTRA_CSV_BYTES])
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

    Sem pistas, devolve ",". Um número como "1.500" (3 algarismos depois do ponto) não
    conta como pista de ponto: num CSV com ";" ele quase sempre é 1500 com ponto de
    milhar. Com separador ",", é ponto, a não ser que haja números entre aspas ("0,5").
    """
    padrao = "." if separador == "," else DECIMAL_PADRAO
    com_virgula = com_ponto = 0
    for linha in _linhas_da_amostra(conteudo):
        for campo in _separar_campos(linha, separador):
            campo = campo.strip()
            if separador == "," and re.fullmatch(MILHAR_AMERICANO, campo):
                continue  # "1,234" entre aspas também é ambíguo
            if re.fullmatch(r"[-+]?\d+,\d+", campo) or re.fullmatch(
                r"[-+]?\d{1,3}(\.\d{3})+,\d+", campo
            ):
                com_virgula += 1
            elif re.fullmatch(MILHAR_SEM_VIRGULA, campo):
                continue  # ambíguo: não vota
            elif re.fullmatch(r"[-+]?\d+\.\d+", campo):
                com_ponto += 1
    if com_ponto == com_virgula:
        return padrao
    return "." if com_ponto > com_virgula else ","


def _tem_numeros_com_milhar(valores: pd.Series) -> bool:
    """Diz se a coluna de texto é de números como "1.234,5" (milhar com ponto)."""
    if is_numeric_dtype(valores) or is_bool_dtype(valores):
        return False
    textos = valores.dropna().astype(str).str.strip()
    if textos.empty or not textos.str.fullmatch(NUMERO_BRASILEIRO).all():
        return False
    if textos.str.fullmatch(DECIMAL_COM_ZERO).any():  # "0.500" é decimal, não milhar
        return False
    return bool(textos.str.fullmatch(PROVA_DE_MILHAR).any())


def _converter_numeros_com_milhar(
    tabela: pd.DataFrame, colunas_de_texto: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Transforma colunas como "1.234,5" em números (o pandas as deixa como texto).

    Não usamos a opção thousands="." do pandas: ela troca "1.5" por 15 sem avisar.
    """
    for coluna in tabela.columns:
        if coluna in colunas_de_texto:
            continue
        if _tem_numeros_com_milhar(tabela[coluna]):
            textos = tabela[coluna].str.strip().str.replace(".", "", regex=False)
            tabela[coluna] = pd.to_numeric(textos.str.replace(",", ".", regex=False))
    return tabela


def _nomes_sem_espacos_nas_pontas(nomes: list[str]) -> list[str]:
    """Tira os espaços das pontas, menos quando isso faria dois nomes iguais."""
    limpos = [nome.strip() for nome in nomes]
    repetidos = {nome for nome, vezes in Counter(limpos).items() if vezes > 1}
    return [
        original if limpo in repetidos else limpo
        for original, limpo in zip(nomes, limpos, strict=True)
    ]


def _ler_nomes_e_sobra(texto: str, separador: str) -> tuple[list[str], int]:
    """Os nomes do cabeçalho e quantos valores a primeira linha de dados tem a mais."""
    linhas = (linha for linha in csv.reader(StringIO(texto), delimiter=separador))
    linhas = filter(None, linhas)  # pula as linhas em branco
    nomes = next(linhas, [])
    primeira = next(linhas, nomes)
    return nomes, len(primeira) - len(nomes)


def _ler_tabela(texto: str, separador: str, **opcoes) -> tuple[pd.DataFrame, list[str]]:
    """Lê a tabela e conserta as linhas com mais valores do que nomes de colunas.

    Sem o conserto, o pandas usa a primeira coluna como número da linha e todos os nomes
    ficam trocados, sem avisar. Devolve a tabela e as frases sobre o que mudou.
    """
    # low_memory=False: em pedaços, uma coluna de um arquivo grande podia ficar metade
    # número e metade texto, e a conversão do ponto de milhar perdia a metade número.
    opcoes = {"sep": separador, "low_memory": False} | opcoes
    nomes, sobra = _ler_nomes_e_sobra(texto, separador)
    tabela = pd.read_csv(StringIO(texto), **opcoes)
    if sobra <= 0:
        return tabela, []
    a_mais = tabela.reset_index(allow_duplicates=True).iloc[:, -sobra:]
    if (a_mais.isna() | (a_mais == "")).all(axis=None):
        tabela = pd.read_csv(
            StringIO(texto), index_col=False, usecols=range(len(nomes)), **opcoes
        )
        return tabela, ["Ignorei os separadores que sobravam no fim das linhas."]
    if sobra == 1 and tabela.index.is_unique and tabela.index.notna().all():
        # O programa R grava assim: a primeira coluna é o nome da linha, sem título.
        mudanca = (
            "A primeira coluna do arquivo não tem nome no cabeçalho: entendi que ela é "
            "o nome de cada linha, e ela ficou de fora. Se não for isso, corrija o "
            "cabeçalho."
        )
        return tabela.reset_index(drop=True), [mudanca]
    raise ErroLaboratorio(
        f"A primeira linha do arquivo tem {len(nomes)} nomes de colunas, mas a linha "
        f"seguinte tem {len(nomes) + sobra} valores. Confira se o arquivo começa com os "
        "nomes das colunas (sem um título antes) e se não falta nenhum nome."
    )


def _nomear_so_com_espacos(nomes: list[str]) -> list[str]:
    """Troca os nomes que só têm espaços pela posição da coluna: "coluna_2"."""
    novos = []
    for posicao, nome in enumerate(nomes, start=1):
        if re.fullmatch(NOME_SO_COM_ESPACOS, nome):
            nome = f"coluna_{posicao}"
            while nome in nomes:  # o arquivo já tem uma coluna com este nome
                nome += "_"
        novos.append(nome)
    return novos


def _arrumar_colunas_sem_nome(
    tabela: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Tira as colunas sem nome e sem valores, que sobram de separadores no cabeçalho.

    As que têm valores e só espaços no nome ganham um nome. Devolve a tabela e as frases
    sobre o que mudou.
    """
    sobrando = []
    for posicao, nome in enumerate(tabela.columns):
        valores = tabela.iloc[:, posicao]
        vazios = valores.isna() | valores.isin(("", *TEXTOS_QUE_VIRAM_VAZIO))
        if re.fullmatch(COLUNA_SEM_NOME, str(nome)) and vazios.all():
            sobrando.append(nome)
    antigos = [str(nome) for nome in tabela.columns]
    novos = dict(zip(antigos, _nomear_so_com_espacos(antigos), strict=True))
    mudancas = [
        f'Uma coluna tinha só espaços no nome: ela virou "{novo}".'
        for antigo, novo in novos.items()
        if novo != antigo and antigo not in sobrando
    ]
    if sobrando:
        mudancas.append(
            f"Tirei {len(sobrando)} coluna(s) sem nome e sem nenhum valor (separadores "
            "sobrando no fim da primeira linha)."
        )
    return tabela.drop(columns=sobrando).rename(columns=novos), mudancas


def _tipos_das_colunas_de_texto(
    texto: str, separador: str, colunas_de_texto: tuple[str, ...]
) -> dict[str, type]:
    """Diz ao pandas quais colunas do arquivo ler como texto, do jeito que estão."""
    if not colunas_de_texto:
        return {}
    procuradas = {nome.strip() for nome in colunas_de_texto}
    nomes = list(pd.read_csv(StringIO(texto), sep=separador, nrows=0).columns)
    return {
        nome: str
        for nome, final in zip(nomes, _nomear_so_com_espacos(nomes), strict=True)
        if final.strip() in procuradas
    }


def _conferir_que_e_texto(conteudo: bytes) -> None:
    """Gera ErroLaboratorio se o arquivo é de outro tipo, só com o nome trocado."""
    if conteudo.startswith(MARCAS_DE_PLANILHA):
        raise ErroLaboratorio(
            "Este arquivo é uma planilha do Excel (ou um .zip), e não um CSV. Abra-o no "
            "Excel, use Salvar como e escolha o tipo CSV."
        )
    # Um texto não tem o caractere de código zero; imagens e programas têm.
    if conteudo.startswith(MARCA_DE_PDF) or "\0" in _decodificar_texto(conteudo):
        raise ErroLaboratorio(
            "Este arquivo não parece ser um CSV: o conteúdo dele não é texto. Salve os "
            "dados de novo como CSV (UTF-8) no programa de onde eles vieram."
        )


def _achar_inteiros_gigantes(tabela: pd.DataFrame) -> tuple[str, ...]:
    """Colunas com inteiros de 20 algarismos ou mais, como a chave de uma nota fiscal.

    Eles não cabem nos números do pandas, e a tela não sabe mostrá-los.
    """
    return tuple(
        str(coluna)
        for coluna, valores in tabela.items()
        if is_object_dtype(valores) and infer_dtype(valores) == "integer"
    )


def ler_csv(
    conteudo: bytes,
    separador: str,
    decimal: str,
    colunas_de_texto: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Transforma o conteúdo de um CSV em tabela. Gera ErroLaboratorio se não der.

    As colunas_de_texto ficam como estão escritas: "01" não vira 1.
    """
    # Os dois só podem ser vírgula se os números estão entre aspas: "0,5".
    entre_aspas = detectar_decimal_csv(conteudo, separador) == decimal
    if separador == decimal and not entre_aspas:
        raise ErroLaboratorio(
            "O separador e o símbolo decimal precisam ser diferentes."
        )
    _conferir_que_e_texto(conteudo)
    try:
        texto = _decodificar_texto(conteudo)
        tipos = _tipos_das_colunas_de_texto(texto, separador, colunas_de_texto)
        tabela, _ = _ler_tabela(texto, separador, decimal=decimal, dtype=tipos)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, csv.Error) as erro:
        raise ErroLaboratorio(
            "Não consegui ler o CSV. Confira se o arquivo não está vazio e se o "
            "separador está certo."
        ) from erro
    if tabela.empty:
        raise ErroLaboratorio("O CSV não tem nenhuma linha de dados.")
    tabela, _ = _arrumar_colunas_sem_nome(tabela)
    if tabela.shape[1] < 2:
        raise ErroLaboratorio(
            "Só encontrei uma coluna no CSV. O separador provavelmente é outro."
        )
    gigantes = _achar_inteiros_gigantes(tabela)
    if gigantes:  # são códigos, e não quantidades: lê de novo, agora como texto
        return ler_csv(conteudo, separador, decimal, (*colunas_de_texto, *gigantes))
    tabela.columns = _nomes_sem_espacos_nas_pontas([str(c) for c in tabela.columns])
    if decimal == ",":
        tabela = _converter_numeros_com_milhar(tabela, colunas_de_texto)
    return tabela


def _contar_linhas_engolidas(como_texto: pd.DataFrame, separador: str) -> int:
    """Quantas linhas do arquivo foram parar dentro de uma célula só.

    Acontece com aspas que abrem e não fecham: o leitor junta tudo até a próxima aspa.
    A célula fica com quebras de linha e, para cada uma, os separadores de uma linha
    inteira. Um texto comum de várias linhas não costuma ter tantos.
    """
    por_linha = como_texto.shape[1] - 1
    engolidas = 0
    for coluna in como_texto.columns:
        celulas = como_texto[coluna]
        celulas = celulas[celulas.str.contains("\n", regex=False)]
        quebras = celulas.str.count("\n")
        separadores = celulas.str.count(re.escape(separador))
        engolidas += int(quebras[separadores >= quebras * por_linha].sum())
    return engolidas


def listar_mudancas_da_leitura(
    conteudo: bytes,
    separador: str,
    decimal: str,
    colunas_de_texto: tuple[str, ...] = (),
) -> list[str]:
    """Frases sobre o que a leitura mudou no arquivo, para a pessoa não ser surpreendida."""
    texto = _decodificar_texto(conteudo)
    nomes, _ = _ler_nomes_e_sobra(texto, separador)
    como_texto, mudancas = _ler_tabela(
        texto, separador, dtype=str, keep_default_na=False
    )
    como_texto, sem_nome = _arrumar_colunas_sem_nome(como_texto)
    mudancas += sem_nome

    engolidas = _contar_linhas_engolidas(como_texto, separador)
    if engolidas:
        mudancas.append(
            f"Cuidado: {engolidas} linha(s) do arquivo parecem ter ido parar dentro de "
            "uma célula só, e não contam como linhas da tabela. Isso acontece quando "
            'uma aspa (") abre e não fecha: procure por ela no arquivo.'
        )

    vazios = como_texto.isin(TEXTOS_QUE_VIRAM_VAZIO).sum()
    vazios = vazios[vazios > 0]
    if len(vazios):
        lista = ", ".join(
            f"{nome.strip()} ({quantos})" for nome, quantos in vazios.items()
        )
        mudancas.append(
            f'Textos como "NA" ou "None" foram lidos como célula vazia: {lista}.'
        )

    for nome, vezes in Counter(nomes).items():
        if vezes > 1 and nome.strip():
            mudancas.append(
                f'A coluna "{nome}" aparece {vezes} vezes: as repetidas ganharam ".1" '
                "(e assim por diante) no nome."
            )

    com_espaco = [nome for nome in nomes if nome.strip() not in ("", nome)]
    if com_espaco:
        lista = ", ".join(f'"{nome.strip()}"' for nome in com_espaco)
        mudancas.append(f"Tirei os espaços do começo e do fim destes nomes: {lista}.")

    if decimal == ",":
        convertidas = [
            coluna.strip()
            for coluna in como_texto.columns
            if coluna.strip() not in colunas_de_texto
            and _tem_numeros_com_milhar(como_texto[coluna].replace("", None))
        ]
        if convertidas:
            mudancas.append(
                'Números com ponto de milhar (como "1.234,5") foram lidos como números: '
                f"{', '.join(convertidas)}."
            )
    return mudancas


def tirar_casas_de_inteiros(valores: pd.Series) -> pd.Series:
    """Classes 0 e 1 que o pandas guarda como 0.0 e 1.0 (há vazios) voltam a ser 0 e 1."""
    if not is_float_dtype(valores):
        return valores
    numeros = valores.dropna()
    if (numeros % 1 != 0).any() or (numeros.abs() > MAIOR_INTEIRO_EXATO).any():
        return valores
    return valores.astype("Int64")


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
    if par["alvo"].nunique() > MAXIMO_VALORES_CLASSIFICACAO:
        return bool((par.groupby("coluna")["alvo"].nunique() == 1).all())
    # Com poucas classes, aceita um pouco de ruído (a cópia com alguns erros).
    acertos = pd.crosstab(par["coluna"], par["alvo"]).max(axis=1).sum()
    return bool(acertos / len(par) >= PUREZA_COPIA_DO_ALVO)


def _vazio_entrega_o_alvo(coluna: pd.Series, alvo: pd.Series) -> bool:
    """Diz se estar vazia (ou preenchida) já revela a classe do alvo.

    Exemplo: "motivo_do_cancelamento" só existe para quem cancelou. O modelo acerta
    sem aprender nada, e na hora de prever a coluna ainda não existiria.
    """
    if sugerir_tipo_problema(alvo) != CLASSIFICACAO:
        return False
    vazia = coluna.isna()
    if not vazia.any() or vazia.all():
        return False
    conhecido = alvo.notna()
    peso_no_total = alvo[conhecido].value_counts(normalize=True)
    for grupo in (vazia, ~vazia):
        classes = alvo[grupo & conhecido].value_counts(normalize=True)
        if classes.empty or grupo.sum() < MINIMO_LINHAS_PARA_SUSPEITAR:
            continue
        dominante = classes.index[0]
        if (
            classes.iloc[0] >= PUREZA_VAZIO_QUE_ENTREGA
            and peso_no_total[dominante] <= MAXIMO_PESO_DA_CLASSE_NO_TOTAL
        ):
            return True
    return False


def _sem_acento_em_minusculas(texto: str) -> str:
    """Tira os acentos e põe em minúsculas, para comparar nomes de colunas."""
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore")
    return sem_acento.decode().lower()


def _parece_identificador(coluna: pd.Series) -> bool:
    """Diz se a coluna é um número de identificação (cada linha tem o seu).

    Vale para inteiros em sequência (1, 2, 3... em qualquer ordem) e para colunas de
    valores todos diferentes com nome de identificação (id, codigo, cpf...).
    """
    valores = coluna.dropna()
    if len(valores) < MINIMO_LINHAS_PARA_SUSPEITAR or is_bool_dtype(valores):
        return False
    if valores.nunique() != len(valores):
        return False
    palavras = set(re.split(r"[^a-z0-9]+", _sem_acento_em_minusculas(str(coluna.name))))
    if palavras & NOMES_DE_IDENTIFICADOR:
        return True
    if not is_numeric_dtype(valores) or not (valores % 1 == 0).all():
        return False
    return bool(valores.max() - valores.min() + 1 == len(valores))


def achar_colunas_copia_do_alvo(
    tabela: pd.DataFrame, alvo: str, colunas: list[str]
) -> list[str]:
    """Devolve as colunas que parecem uma cópia do alvo (vazamento de informação)."""
    return [
        coluna
        for coluna in colunas
        if coluna != alvo and _parece_copia_do_alvo(tabela[coluna], tabela[alvo])
    ]


def achar_colunas_com_vazio_suspeito(
    tabela: pd.DataFrame, alvo: str, colunas: list[str]
) -> list[str]:
    """Devolve as colunas cujo vazio (ou preenchimento) revela a classe do alvo."""
    return [
        coluna
        for coluna in colunas
        if coluna != alvo and _vazio_entrega_o_alvo(tabela[coluna], tabela[alvo])
    ]


def achar_colunas_identificador(tabela: pd.DataFrame, colunas: list[str]) -> list[str]:
    """Devolve as colunas que parecem um número de identificação."""
    return [coluna for coluna in colunas if _parece_identificador(tabela[coluna])]


def contar_linhas_repetidas(tabela: pd.DataFrame) -> int:
    """Conta as linhas idênticas a outra (em todas as colunas do arquivo).

    Linhas iguais podem cair no treino e no teste ao mesmo tempo, e o modelo
    "acerta" o teste só por já ter visto a linha.
    """
    return int(tabela.duplicated().sum())


def _achar_colunas_candidatas(tabela: pd.DataFrame, alvo: str) -> list[str]:
    """Colunas que podem entrar no modelo: números, ou textos com poucos valores."""
    return [
        coluna
        for coluna in tabela.columns
        if coluna != alvo
        and (
            is_numeric_dtype(tabela[coluna])
            or tabela[coluna].nunique() <= MAXIMO_VALORES_COLUNA_TEXTO
        )
    ]


def _exemplo_de_texto(valores: pd.Series) -> str:
    """O primeiro valor que não é um número (ou o primeiro de todos), encurtado."""
    textos = valores.dropna().astype(str).str.strip()
    parece_numero = textos.str.fullmatch(rf"{NUMERO_BRASILEIRO}|[-+]?\d+\.\d+")
    outros = textos[~parece_numero]
    exemplo = (outros if len(outros) else textos).iloc[0]
    if len(exemplo) <= MAIOR_EXEMPLO_DE_TEXTO:
        return exemplo
    return exemplo[:MAIOR_EXEMPLO_DE_TEXTO] + "…"


def sugerir_colunas(tabela: pd.DataFrame, alvo: str) -> list[str]:
    """Devolve as colunas úteis, sem o alvo, sem cópias dele e sem identificadores."""
    return analisar_colunas(tabela, alvo)["sugeridas"]


def analisar_colunas(tabela: pd.DataFrame, alvo: str) -> dict:
    """Roda os detectores uma vez só e junta o que a tela de treino precisa saber.

    Devolve as colunas "copia" do alvo, com "vazio" que entrega o alvo e de
    "identificador", as "sugeridas" (as úteis) e quantas linhas "repetidas" há. As
    "variadas" são os textos com valores demais, cada um com um exemplo do que tem.
    """
    todas = [coluna for coluna in tabela.columns if coluna != alvo]
    copia = achar_colunas_copia_do_alvo(tabela, alvo, todas)
    vazio = achar_colunas_com_vazio_suspeito(tabela, alvo, todas)
    identificador = achar_colunas_identificador(tabela, todas)
    suspeitas = {*copia, *vazio, *identificador}
    candidatas = _achar_colunas_candidatas(tabela, alvo)
    sugeridas = [coluna for coluna in candidatas if coluna not in suspeitas]
    variadas = {
        coluna: _exemplo_de_texto(tabela[coluna])
        for coluna in todas
        if coluna not in candidatas and coluna not in suspeitas
    }
    return {
        "copia": copia,
        "vazio": vazio,
        "identificador": identificador,
        "sugeridas": sugeridas,
        "variadas": variadas,
        "repetidas": contar_linhas_repetidas(tabela),
    }


def calcular_impressao_digital(tabela: pd.DataFrame) -> str:
    """Devolve um código curto que muda se os nomes das colunas ou os valores mudarem."""
    resumo = hashlib.sha256("|".join(map(str, tabela.columns)).encode())
    # Mesmos valores dão o mesmo código, venha o CSV com ";" ou ",".
    resumo.update(pd.util.hash_pandas_object(tabela, index=False).to_numpy().tobytes())
    return resumo.hexdigest()[:8]
