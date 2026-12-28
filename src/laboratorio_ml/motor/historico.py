"""Salva e lista os experimentos em um banco SQLite (um arquivo só)."""

import json
import sqlite3
from contextlib import closing, suppress
from datetime import datetime

from laboratorio_ml import config
from laboratorio_ml.motor import guardados, versoes
from laboratorio_ml.motor.dados import ErroLaboratorio

# Estas colunas guardam listas e dicionários, por isso são salvas como texto JSON.
# As colunas novas (ver COLUNAS_NOVAS) que guardarem JSON também entram aqui.
COLUNAS_JSON = [
    "colunas",
    "parametros",
    "notas_treino",
    "notas_teste",
    "notas_referencia",
    "validacao",
    "preparacao",
    "etiquetas",
    "divisao",
    "versoes",
    "matriz_confusao",
    "importancia",
    "reguas",
]

# Colunas adicionadas depois da primeira versão: nome → definição no SQLite.
# O valor padrão deixa os experimentos antigos válidos, sem perder nada.
COLUNAS_NOVAS: dict[str, str] = {
    # Código curto dos dados usados (ver dados.calcular_impressao_digital).
    "impressao_digital": "TEXT NOT NULL DEFAULT ''",
    # Notas do modelo de chute na mesma divisão (vazio nos experimentos antigos).
    "notas_referencia": "TEXT NOT NULL DEFAULT '{}'",
    # Média e desvio da validação cruzada (vazio se não foi feita).
    "validacao": "TEXT NOT NULL DEFAULT '{}'",
    # Escolhas de preparação dos dados (vazio nos experimentos antigos).
    "preparacao": "TEXT NOT NULL DEFAULT '{}'",
    # Número da busca de parâmetros a que o experimento pertence (0 = treino único).
    "grupo_busca": "INTEGER NOT NULL DEFAULT 0",
    # Anotação livre, etiquetas (lista em JSON) e favorito (0 ou 1) feitos pela pessoa.
    "anotacao": "TEXT NOT NULL DEFAULT ''",
    "etiquetas": "TEXT NOT NULL DEFAULT '[]'",
    "favorito": "INTEGER NOT NULL DEFAULT 0",
    # Nome escolhido pela pessoa para o experimento (vazio = só o número).
    "nome": "TEXT NOT NULL DEFAULT ''",
    # Como treino e teste foram separados: sorteio ou tempo (vazio = sorteio, como antes).
    "divisao": "TEXT NOT NULL DEFAULT '{}'",
    # Versões do app e das bibliotecas no dia do treino (vazio = não guardado).
    "versoes": "TEXT NOT NULL DEFAULT '{}'",
    # Quanto tempo o ajuste do modelo levou (0 = não guardado).
    "segundos_treino": "REAL NOT NULL DEFAULT 0",
    # Matriz de confusão e importância das colunas, para rever sem treinar (vazio = não
    # guardado; ver motor/guardados.py).
    "matriz_confusao": "TEXT NOT NULL DEFAULT '{}'",
    "importancia": "TEXT NOT NULL DEFAULT '{}'",
    # Respostas simples para comparar com o modelo (ver motor/reguas.py).
    "reguas": "TEXT NOT NULL DEFAULT '{}'",
}

# O que todo experimento tem desde a 0.7.6. Se um destes está vazio, ele foi feito numa
# versão mais antiga, que o app não mostra mais (mas também não apaga).
CAMPOS_DESDE_A_076 = [
    "impressao_digital",
    "notas_referencia",
    "preparacao",
    "divisao",
    "versoes",
    "reguas",
]

TAMANHO_MAXIMO_DO_NOME = 60

# O que todo treino mede. Se faltar um destes, montar_registro dá erro em vez de salvar
# o campo em branco.
CAMPOS_MEDIDOS = [
    "notas_treino",
    "notas_teste",
    "notas_referencia",
    "validacao",
    "segundos_treino",
    "reguas",
    "matriz_confusao",
]

COLUNAS_BASE = [
    "data_hora",
    "dados",
    "linhas",
    "colunas",
    "alvo",
    "tipo_problema",
    "modelo",
    "parametros",
    "tamanho_teste",
    "semente",
    "notas_treino",
    "notas_teste",
]

CRIAR_TABELA = """
CREATE TABLE IF NOT EXISTS experimentos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    data_hora TEXT NOT NULL,
    dados TEXT NOT NULL,
    linhas INTEGER NOT NULL,
    colunas TEXT NOT NULL,
    alvo TEXT NOT NULL,
    tipo_problema TEXT NOT NULL,
    modelo TEXT NOT NULL,
    parametros TEXT NOT NULL,
    tamanho_teste REAL NOT NULL,
    semente INTEGER NOT NULL,
    notas_treino TEXT NOT NULL,
    notas_teste TEXT NOT NULL
)
"""


def _listar_colunas_existentes(conexao: sqlite3.Connection) -> set[str]:
    return {
        linha["name"] for linha in conexao.execute("PRAGMA table_info(experimentos)")
    }


def _atualizar_tabela(conexao: sqlite3.Connection) -> None:
    """Adiciona ao banco antigo as colunas novas que ainda não existem.

    Com duas abas abertas ao mesmo tempo, as duas veriam a coluna faltando e as duas
    tentariam criá-la (erro "duplicate column name"). Por isso, quando falta coluna,
    a atualização acontece dentro de uma trava de escrita (BEGIN IMMEDIATE) e a lista
    de colunas é lida de novo já com a trava: só a primeira aba atualiza.
    """
    if COLUNAS_NOVAS.keys() <= _listar_colunas_existentes(conexao):
        return
    conexao.execute("BEGIN IMMEDIATE")
    try:
        existentes = _listar_colunas_existentes(conexao)
        for nome, definicao in COLUNAS_NOVAS.items():
            if nome not in existentes:
                conexao.execute(
                    f"ALTER TABLE experimentos ADD COLUMN {nome} {definicao}"
                )
        conexao.commit()
    except BaseException:
        conexao.rollback()
        raise


def _tabela_existe(conexao: sqlite3.Connection) -> bool:
    achado = conexao.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'experimentos'"
    ).fetchone()
    return achado is not None


def _separar_modelos_sem_historico() -> None:
    """Banco novo: guarda em outra pasta os modelos que vieram de outro histórico.

    Sem isto, o experimento Nº 1 novo "herdaria" o modelo salvo do Nº 1 antigo. Nada é
    apagado: quem copiou os modelos sem o historico.db ainda pode trazê-los de volta.
    """
    pasta = config.CAMINHO_HISTORICO.parent / config.NOME_PASTA_MODELOS
    if not any(pasta.glob("modelo_*.pkl")):
        return
    momento = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    # Outra aba pode ter mudado a pasta antes, ou o Windows pode estar usando um arquivo.
    # Mesmo assim a página Prever recusa o modelo que não é do experimento.
    with suppress(OSError):
        pasta.rename(pasta.with_name(f"{pasta.name}_sem_historico_{momento}"))


def _abrir_banco() -> sqlite3.Connection:
    """Abre o banco e cria ou atualiza a pasta e a tabela quando preciso."""
    config.CAMINHO_HISTORICO.parent.mkdir(parents=True, exist_ok=True)
    conexao = sqlite3.connect(config.CAMINHO_HISTORICO)
    try:
        conexao.row_factory = sqlite3.Row
        # Zera o que for apagado: sem isto o texto continuaria dentro do arquivo.
        conexao.execute("PRAGMA secure_delete = ON")
        if not _tabela_existe(conexao):
            _separar_modelos_sem_historico()
        conexao.execute(CRIAR_TABELA)
        _atualizar_tabela(conexao)
    except BaseException:
        # Sem isto o arquivo ficaria preso no Windows até o Python limpar a memória.
        conexao.close()
        raise
    return conexao


def _montar_insercao(colunas: list[str]) -> str:
    """Monta o comando de salvar só com as colunas recebidas (as outras ficam no padrão)."""
    conhecidas = {*COLUNAS_BASE, *COLUNAS_NOVAS}
    desconhecidas = set(colunas) - conhecidas
    if desconhecidas:
        raise ValueError(f"Colunas desconhecidas no histórico: {sorted(desconhecidas)}")
    nomes = ", ".join(colunas)
    valores = ", ".join(f":{coluna}" for coluna in colunas)
    return f"INSERT INTO experimentos ({nomes}) VALUES ({valores})"


def limpar_nome(nome: str) -> str:
    """Arruma o nome escolhido: sem espaços sobrando e com no máximo 60 letras."""
    return " ".join(nome.split())[:TAMANHO_MAXIMO_DO_NOME].strip()


def montar_registro(
    escolhas: dict,
    medidas: dict,
    *,
    dados: str,
    impressao_digital: str,
    linhas: int,
    nome: str,
    grupo_busca: int,
    importancia: dict,
) -> dict:
    """Junta tudo o que o histórico guarda de um treino ou de uma tentativa da busca.

    As medidas já chegam prontas para guardar: a matriz de confusão e a importância são
    dicionários (ver motor/guardados.py). Nada tem valor padrão, para ninguém esquecer.
    """
    return {
        **escolhas,
        **{campo: medidas[campo] for campo in CAMPOS_MEDIDOS},
        "dados": dados,
        "impressao_digital": impressao_digital,
        "linhas": linhas,
        "nome": nome,
        "grupo_busca": grupo_busca,
        "importancia": importancia,
    }


def salvar_experimento(experimento: dict) -> int:
    """Salva um experimento com a data e hora de agora. Devolve o número dele."""
    linha = {
        **experimento,
        "data_hora": datetime.now().isoformat(sep=" ", timespec="seconds"),
    }
    linha.setdefault("versoes", versoes.versoes_atuais())
    if "nome" in linha:
        linha["nome"] = limpar_nome(linha["nome"])
    for coluna in COLUNAS_JSON:
        if coluna in linha:
            linha[coluna] = json.dumps(linha[coluna], ensure_ascii=False)
    with closing(_abrir_banco()) as conexao, conexao:
        return conexao.execute(_montar_insercao(list(linha)), linha).lastrowid


def _sao_notas(conteudo: object) -> bool:
    """{"F1": 0.9}. O NaN conta como número: o R² de um teste de uma linha é assim."""
    return isinstance(conteudo, dict) and all(
        type(nota) in (int, float) for nota in conteudo.values()
    )


def _sao_escolhas(conteudo: dict) -> bool:
    """Cada escolha (parâmetro, preparação, divisão) é um valor só, e não uma lista."""
    return not any(isinstance(valor, dict | list) for valor in conteudo.values())


def _eh_validacao(conteudo: dict) -> bool:
    """Cada nota da validação (do modelo ou do chute) precisa de média e desvio."""
    for grupo in ("notas_modelo", "notas_referencia"):
        notas = conteudo.get(grupo, {})
        if not isinstance(notas, dict):
            return False
        for nota in notas.values():
            if not _sao_notas(nota) or not {"media", "desvio"} <= set(nota):
                return False
    outros = {n: v for n, v in conteudo.items() if not n.startswith("notas_")}
    return _sao_escolhas(outros)


def _colunas_com_formato_errado(experimento: dict) -> list[str]:
    """Colunas que derrubariam a página (só acontece com um backup adulterado)."""
    erradas = [
        coluna
        for coluna in ("parametros", "preparacao", "divisao")
        if not _sao_escolhas(experimento.get(coluna, {}))
    ]
    notas_teste = experimento.get("notas_teste", {})
    if not _sao_notas(notas_teste):
        erradas.append("notas_teste")
        notas_teste = {}
    notas_treino = experimento.get("notas_treino", {})
    if not _sao_notas(notas_treino) or not set(notas_teste) <= set(notas_treino):
        erradas += ["notas_treino", "notas_teste"]
    if not _sao_notas(experimento.get("notas_referencia", {})):
        erradas.append("notas_referencia")
    if not _eh_validacao(experimento.get("validacao", {})):
        erradas.append("validacao")
    return erradas


def _eh_de_versao_antiga(linha: sqlite3.Row | dict) -> bool:
    """Diz se o experimento, como está no banco, é de antes da 0.7.6."""
    return any(linha[campo] in ("", "{}") for campo in CAMPOS_DESDE_A_076)


def _abrir_experimento(linha: sqlite3.Row) -> dict:
    """Transforma uma linha do banco em experimento (os campos JSON viram listas)."""
    experimento = dict(linha)
    for coluna in COLUNAS_JSON:
        if coluna in experimento:
            experimento[coluna] = json.loads(experimento[coluna])
    # Um backup adulterado, importado numa versão antiga, aparece sem esses dados.
    for coluna in _colunas_com_formato_errado(experimento):
        experimento[coluna] = {}
    return experimento


def _ler_linhas() -> list[sqlite3.Row]:
    with closing(_abrir_banco()) as conexao:
        return conexao.execute("SELECT * FROM experimentos ORDER BY id DESC").fetchall()


def listar_experimentos() -> list[dict]:
    """Devolve os experimentos, do mais novo para o mais antigo (sem os de antes da 0.7.6)."""
    return [
        _abrir_experimento(linha)
        for linha in _ler_linhas()
        if not _eh_de_versao_antiga(linha)
    ]


def contar_de_versoes_antigas() -> int:
    """Quantos experimentos estão no arquivo, mas são antigos demais para mostrar."""
    return sum(map(_eh_de_versao_antiga, _ler_linhas()))


def buscar_experimento(numero: int) -> dict | None:
    """Devolve um experimento pelo número, ou None se ele não existe (mais)."""
    with closing(_abrir_banco()) as conexao:
        linha = conexao.execute(
            "SELECT * FROM experimentos WHERE id = ?", (numero,)
        ).fetchone()
    return None if linha is None else _abrir_experimento(linha)


def proximo_grupo_busca() -> int:
    """Devolve o número da próxima busca de parâmetros (1, 2, 3...)."""
    with closing(_abrir_banco()) as conexao:
        maior = conexao.execute("SELECT MAX(grupo_busca) FROM experimentos").fetchone()[
            0
        ]
    return (maior or 0) + 1


def atualizar_anotacoes(
    numero: int, anotacao: str, etiquetas: list[str], favorito: bool
) -> None:
    """Guarda a anotação, as etiquetas e o favorito de um experimento."""
    etiquetas_limpas = list(dict.fromkeys(e.strip() for e in etiquetas if e.strip()))
    with closing(_abrir_banco()) as conexao, conexao:
        conexao.execute(
            "UPDATE experimentos SET anotacao = ?, etiquetas = ?, favorito = ? "
            "WHERE id = ?",
            (
                anotacao.strip(),
                json.dumps(etiquetas_limpas, ensure_ascii=False),
                int(favorito),
                numero,
            ),
        )


def atualizar_nome(numero: int, nome: str) -> None:
    """Guarda o nome que a pessoa deu ao experimento (vazio tira o nome)."""
    with closing(_abrir_banco()) as conexao, conexao:
        conexao.execute(
            "UPDATE experimentos SET nome = ? WHERE id = ?",
            (limpar_nome(nome), numero),
        )


def apagar_experimentos(numeros: list[int]) -> int:
    """Apaga vários experimentos de uma vez (tudo ou nada). Devolve quantos existiam."""
    with closing(_abrir_banco()) as conexao, conexao:
        apagados = 0
        for numero in dict.fromkeys(numeros):
            apagados += conexao.execute(
                "DELETE FROM experimentos WHERE id = ?", (numero,)
            ).rowcount
    return apagados


def apagar_experimento(numero: int) -> bool:
    """Apaga um experimento do histórico. Devolve False se o número não existe."""
    return apagar_experimentos([numero]) > 0


CABECALHO_SQLITE = b"SQLite format 3\x00"
# Letras do valor padrão de uma coluna. Os do app têm no máximo 4.
TAMANHO_MAXIMO_DO_PADRAO = 20
MENSAGEM_BACKUP_INVALIDO = (
    "Este arquivo não parece um backup do histórico do laboratório (.db com a tabela "
    "de experimentos)."
)


def exportar_banco() -> bytes:
    """Devolve o arquivo inteiro do histórico, para guardar como backup.

    A cópia é refeita (VACUUM) antes de sair: sem isto ela levaria os restos do que foi
    apagado antes. O arquivo original não é mexido.
    """
    copia_na_memoria = closing(sqlite3.connect(":memory:"))
    with closing(_abrir_banco()) as conexao, copia_na_memoria as copia:
        conexao.backup(copia)
        copia.execute("VACUUM")
        return copia.serialize()


def _coluna_incha_o_historico(coluna: sqlite3.Row) -> bool:
    """Diz se a coluna ocupa pouco no backup e muito depois de juntada.

    Uma coluna calculada guarda só a fórmula, e um valor padrão é guardado uma vez só:
    os dois são repetidos por inteiro em cada linha lida. O app nunca cria a primeira, e
    os padrões dele são curtos ('{}').
    """
    padrao = str(coluna["dflt_value"] or "")
    return coluna["hidden"] != 0 or len(padrao) > TAMANHO_MAXIMO_DO_PADRAO


def _abrir_backup(conteudo: bytes) -> sqlite3.Connection:
    """Abre um backup na memória (sem gravar nada em disco) e confere a tabela."""
    if not conteudo.startswith(CABECALHO_SQLITE):
        raise ErroLaboratorio(MENSAGEM_BACKUP_INVALIDO)
    origem = sqlite3.connect(":memory:")
    origem.row_factory = sqlite3.Row
    try:
        origem.deserialize(conteudo)
        # O table_xinfo mostra também as colunas calculadas, que o table_info esconde.
        colunas = origem.execute("PRAGMA table_xinfo(experimentos)").fetchall()
        # Só uma tabela de verdade: consulta salva (VIEW) e tabela virtual não
        # ocupam páginas no arquivo (rootpage 0) e podem inventar linhas sem fim.
        tabela = origem.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'experimentos' AND rootpage > 0"
        ).fetchone()
    except sqlite3.DatabaseError as erro:
        origem.close()
        raise ErroLaboratorio(MENSAGEM_BACKUP_INVALIDO) from erro
    nomes = {coluna["name"] for coluna in colunas}
    if (
        tabela is None
        or not set(COLUNAS_BASE) <= nomes
        or any(map(_coluna_incha_o_historico, colunas))
    ):
        origem.close()
        raise ErroLaboratorio(MENSAGEM_BACKUP_INVALIDO)
    return origem


def _chave_de_duplicata(linha: dict) -> tuple:
    """O que identifica um experimento: quando, onde, com o quê e que nota tirou."""
    return tuple(
        linha[campo]
        for campo in (
            "data_hora",
            "dados",
            "modelo",
            "parametros",
            "semente",
            "notas_teste",
        )
    )


# O formato que cada coluna JSON precisa ter depois de aberta (as outras são dicionários).
FORMATO_JSON = {"colunas": list, "etiquetas": list}
COLUNAS_NUMERICAS = [
    "linhas",
    "tamanho_teste",
    "semente",
    "grupo_busca",
    "favorito",
    "segundos_treino",
]


# Gráficos guardados: se há conteúdo, precisa dar para montar o gráfico de volta.
LEITORES_DE_GRAFICO = {
    "matriz_confusao": guardados.dicionario_para_matriz,
    "importancia": guardados.dicionario_para_importancia,
}


def _tem_valor_impossivel(conteudo: object) -> bool:
    """Procura, em qualquer nível, um inteiro que não cabe em conta ou um texto que a
    tela não consegue escrever."""
    if isinstance(conteudo, dict):
        return any(map(_tem_valor_impossivel, [*conteudo, *conteudo.values()]))
    if isinstance(conteudo, list):
        return any(map(_tem_valor_impossivel, conteudo))
    if isinstance(conteudo, str):
        conteudo.encode()  # meio caractere ("\ud800") dá ValueError aqui
        return False
    return type(conteudo) is int and not guardados.eh_numero_finito(conteudo)


def _json_valido(linha: dict) -> bool:
    """Confere se uma linha do backup tem o formato certo (JSON do tipo esperado)."""
    # O SQLite aceita bytes em coluna de texto, e a página quebraria ao ordenar.
    textos = [v for c, v in linha.items() if c not in COLUNAS_NUMERICAS]
    if not all(isinstance(texto, str) for texto in textos):
        return False
    try:
        abertas = {c: json.loads(linha[c]) for c in COLUNAS_JSON if c in linha}
        for coluna in COLUNAS_JSON:
            if coluna not in linha:
                continue
            conteudo = abertas[coluna]
            if not isinstance(conteudo, FORMATO_JSON.get(coluna, dict)):
                return False
            if coluna in FORMATO_JSON and not all(isinstance(i, str) for i in conteudo):
                return False
            if _tem_valor_impossivel(conteudo):
                return False
            ler_grafico = LEITORES_DE_GRAFICO.get(coluna)
            if ler_grafico and conteudo and ler_grafico(conteudo) is None:
                return False
        if _colunas_com_formato_errado(abertas):
            return False
    except TypeError, ValueError, RecursionError:  # este: aninhado demais
        return False
    # Um número fora do lugar também quebraria a página do histórico.
    return all(
        guardados.eh_numero_finito(linha[c]) for c in COLUNAS_NUMERICAS if c in linha
    )


def importar_banco(conteudo: bytes) -> dict[str, int]:
    """Junta os experimentos de um backup ao histórico, pulando os que já existem.

    Nunca apaga nem troca nada do histórico atual. Os números dos experimentos (e das
    buscas) são refeitos, para não bater com os que já existem. Devolve quantos foram
    "novos", quantos eram "repetidos", quantos são "antigos" (de antes da 0.7.6) e
    quantos foram "ignorados" (dados quebrados).
    """
    origem = _abrir_backup(conteudo)
    conhecidas = [*COLUNAS_BASE, *COLUNAS_NOVAS]
    resultado = {"novos": 0, "repetidos": 0, "antigos": 0, "ignorados": 0}
    with closing(origem):
        try:
            linhas_do_backup = [
                dict(linha)
                for linha in origem.execute("SELECT * FROM experimentos ORDER BY id")
            ]
        except sqlite3.DatabaseError as erro:  # texto ilegível ou arquivo estragado
            raise ErroLaboratorio(MENSAGEM_BACKUP_INVALIDO) from erro
    with closing(_abrir_banco()) as destino, destino:
        existentes = {
            _chave_de_duplicata(dict(linha))
            for linha in destino.execute("SELECT * FROM experimentos")
        }
        proxima_busca = (
            destino.execute("SELECT MAX(grupo_busca) FROM experimentos").fetchone()[0]
            or 0
        ) + 1
        novas_buscas: dict[int, int] = {}
        for bruta in linhas_do_backup:
            linha = {c: bruta[c] for c in conhecidas if c in bruta}
            faltando = dict.fromkeys(CAMPOS_DESDE_A_076, "")
            if _eh_de_versao_antiga(faltando | linha):
                resultado["antigos"] += 1
                continue
            if not _json_valido(linha):
                resultado["ignorados"] += 1
                continue
            if _chave_de_duplicata(linha) in existentes:
                resultado["repetidos"] += 1
                continue
            grupo = linha.get("grupo_busca") or 0
            if grupo:
                if grupo not in novas_buscas:
                    novas_buscas[grupo] = proxima_busca
                    proxima_busca += 1
                linha["grupo_busca"] = novas_buscas[grupo]
            try:
                destino.execute(_montar_insercao(list(linha)), linha)
            except sqlite3.DatabaseError:  # valor que o banco não aceita (campo nulo)
                resultado["ignorados"] += 1
                continue
            existentes.add(_chave_de_duplicata(linha))
            resultado["novos"] += 1
    return resultado
