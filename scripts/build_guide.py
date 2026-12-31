"""Gera o GUIDE.html (a página de manutenção) a partir do ARCHITECTURE.md.

Uso: uv run python scripts/build_guide.py

Usa só a biblioteca padrão. O leitor de Markdown entende apenas o que o guia precisa:
títulos até ###, parágrafos, listas, listas de tarefas, tabelas, blocos de código
(inclusive um diagrama Mermaid simples) e avisos como "> [!WARNING]". O resto gera erro
com o número da linha, para nada sair errado em silêncio.
"""

import hashlib
import html
import re
import sys
import tomllib
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_FONTE = RAIZ / "ARCHITECTURE.md"
CAMINHO_SAIDA = RAIZ / "GUIDE.html"
# As cores da página são as do tema do app.
CAMINHO_TEMA = RAIZ / ".streamlit" / "config.toml"

# Versão exata, com o código de integridade: o navegador recusa o arquivo se ele mudar.
# Para atualizar, troque os dois juntos.
URL_DO_MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@13.0.0/dist/mermaid.min.js"
INTEGRIDADE_DO_MERMAID = (
    "sha384-TxQHtmX41zT7+Usuq2Lc2q3Scx8O5jnvSSzQp9Gc4i6ikEsihcZ8gi3eLehP3b5F"
)

# Nome da cor na página → nome no tema do app.
CORES = {
    "fundo": "backgroundColor",
    "fundo2": "secondaryBackgroundColor",
    "texto": "textColor",
    "principal": "primaryColor",
    "borda": "borderColor",
    "link": "linkColor",
    "codigo-fundo": "codeBackgroundColor",
    "codigo-texto": "codeTextColor",
    "cabecalho": "dataframeHeaderBackgroundColor",
    "atencao-fundo": "yellowBackgroundColor",
    "atencao-texto": "yellowTextColor",
    "cuidado-fundo": "redBackgroundColor",
    "cuidado-texto": "redTextColor",
    "dica-fundo": "greenBackgroundColor",
    "dica-texto": "greenTextColor",
    "nota-fundo": "blueBackgroundColor",
    "nota-texto": "blueTextColor",
}
# Tipo do aviso no Markdown → (classe na página, palavra mostrada).
AVISOS = {
    "WARNING": ("atencao", "Atenção"),
    "CAUTION": ("cuidado", "Cuidado"),
    "TIP": ("dica", "Dica"),
    "NOTE": ("nota", "Nota"),
}

TITULO = re.compile(r"(#{1,3}) (\S.*)")
ITEM_DE_LISTA = re.compile(r"(- \[[ xX]\] |- |\d+\. )(\S.*)")
INICIO_DE_AVISO = re.compile(r"> \[!(WARNING|CAUTION|TIP|NOTE)\]\s*")
SEPARADOR_DE_TABELA = re.compile(r"\|(\s*:?-+:?\s*\|)+")
# Começos de linha que o Markdown entende, mas este leitor não.
NAO_SUPORTADO = re.compile(r"\s|\+ |\* |!\[|---|___|<")
NO_DO_DIAGRAMA = re.compile(
    r'(\w+)(?:\[\(|\(\[|\[|\{|\()"([^"]+)"(?:\)\]|\]\)|\]|\}|\))'
)
SETA_DO_DIAGRAMA = re.compile(r"(\w+) (?:-->|-\.->)(?:\|([^|]+)\|)? (\w+)")


class ErroDoGuia(Exception):
    """Algo no ARCHITECTURE.md que o script não sabe transformar em página."""


def _erro(numero: int, motivo: str) -> ErroDoGuia:
    return ErroDoGuia(f"ARCHITECTURE.md, linha {numero}: {motivo}")


# --- Leitura do Markdown: linhas (número, texto) viram uma lista de blocos ---


def _ler_codigo(linhas: list, posicao: int) -> tuple[dict, int]:
    numero, abertura = linhas[posicao]
    for fim in range(posicao + 1, len(linhas)):
        if linhas[fim][1].strip() == "```":
            texto = "\n".join(linha for _, linha in linhas[posicao + 1 : fim])
            linguagem = abertura[3:].strip()
            bloco = {"tipo": "codigo", "linha": numero, "linguagem": linguagem}
            return bloco | {"texto": texto}, fim + 1
    raise _erro(numero, "bloco de código sem o ``` que o fecha.")


def _ler_titulo(linhas: list, posicao: int) -> tuple[dict, int]:
    numero, linha = linhas[posicao]
    achado = TITULO.fullmatch(linha.rstrip())
    if not achado:
        raise _erro(numero, "título não suportado (use #, ## ou ###).")
    bloco = {"tipo": "titulo", "linha": numero, "nivel": len(achado[1])}
    return bloco | {"texto": achado[2]}, posicao + 1


def _juntar_enquanto(linhas: list, posicao: int, continua) -> list:
    """As linhas seguidas, a partir de "posicao", em que "continua" é verdadeiro."""
    fim = posicao
    while fim < len(linhas) and continua(linhas[fim][1]):
        fim += 1
    return linhas[posicao:fim]


def _separar_celulas(linha: str) -> list[str]:
    return [celula.strip() for celula in linha.strip()[1:-1].split("|")]


def _ler_tabela(linhas: list, posicao: int) -> tuple[dict, int]:
    numero = linhas[posicao][0]
    trecho = _juntar_enquanto(linhas, posicao, lambda t: t.startswith("|"))
    if len(trecho) < 2 or not SEPARADOR_DE_TABELA.fullmatch(trecho[1][1].strip()):
        raise _erro(numero, "tabela sem a linha |---| depois do cabeçalho.")
    cabecalho = _separar_celulas(trecho[0][1])
    corpo = []
    for numero_da_linha, linha in trecho[2:]:
        celulas = _separar_celulas(linha)
        if not linha.rstrip().endswith("|") or len(celulas) != len(cabecalho):
            raise _erro(numero_da_linha, "linha da tabela com colunas a mais ou menos.")
        corpo.append((numero_da_linha, celulas))
    bloco = {"tipo": "tabela", "linha": numero, "cabecalho": cabecalho, "corpo": corpo}
    return bloco, posicao + len(trecho)


def _ler_aviso(linhas: list, posicao: int) -> tuple[dict, int]:
    numero, abertura = linhas[posicao]
    achado = INICIO_DE_AVISO.fullmatch(abertura)
    if not achado:
        raise _erro(numero, "citação não suportada (use > [!WARNING], CAUTION...).")
    trecho = _juntar_enquanto(linhas, posicao, lambda t: t.startswith(">"))
    dentro = [(n, texto[1:].removeprefix(" ")) for n, texto in trecho[1:]]
    bloco = {"tipo": "aviso", "linha": numero, "classe": achado[1]}
    return bloco | {"blocos": ler_blocos(dentro)}, posicao + len(trecho)


def _tipo_de_lista(marca: str) -> str:
    if marca.startswith("- ["):
        return "tarefas"
    return "ul" if marca == "- " else "ol"


def _ler_lista(linhas: list, posicao: int) -> tuple[dict, int]:
    numero, primeira = linhas[posicao]
    tipo = _tipo_de_lista(ITEM_DE_LISTA.fullmatch(primeira)[1])

    def do_mesmo_tipo(texto: str) -> bool:
        achado = ITEM_DE_LISTA.fullmatch(texto)
        return bool(achado) and _tipo_de_lista(achado[1]) == tipo

    trecho = _juntar_enquanto(linhas, posicao, do_mesmo_tipo)
    itens = [(n, ITEM_DE_LISTA.fullmatch(texto)[2]) for n, texto in trecho]
    bloco = {"tipo": tipo, "linha": numero, "itens": itens}
    return bloco, posicao + len(trecho)


def _continua_paragrafo(texto: str) -> bool:
    outro_bloco = texto.startswith(("```", "#", "|", ">")) or ITEM_DE_LISTA.match(texto)
    return bool(texto.strip()) and not outro_bloco


def _ler_paragrafo(linhas: list, posicao: int) -> tuple[dict, int]:
    numero = linhas[posicao][0]
    trecho = _juntar_enquanto(linhas, posicao, _continua_paragrafo)
    for numero_da_linha, texto in trecho:
        if NAO_SUPORTADO.match(texto):
            raise _erro(numero_da_linha, "formato não suportado por este leitor.")
    texto = " ".join(linha.strip() for _, linha in trecho)
    bloco = {"tipo": "paragrafo", "linha": numero, "texto": texto}
    return bloco, posicao + len(trecho)


def _escolher_leitor(linha: str):
    comecos = {"```": _ler_codigo, "#": _ler_titulo, "|": _ler_tabela, ">": _ler_aviso}
    for comeco, leitor in comecos.items():
        if linha.startswith(comeco):
            return leitor
    return _ler_lista if ITEM_DE_LISTA.fullmatch(linha) else _ler_paragrafo


def ler_blocos(linhas: list) -> list[dict]:
    """Transforma linhas numeradas de Markdown em uma lista de blocos."""
    blocos = []
    posicao = 0
    while posicao < len(linhas):
        linha = linhas[posicao][1]
        if not linha.strip():
            posicao += 1
            continue
        bloco, posicao = _escolher_leitor(linha)(linhas, posicao)
        blocos.append(bloco)
    return blocos


# --- Texto dentro dos blocos ---


def _criar_link(achado: re.Match, numero: int) -> str:
    texto, destino = achado[1], achado[2]
    seguro = destino.startswith(("#", "https://")) or ":" not in destino
    if not seguro:
        raise _erro(numero, f"link não permitido: {html.unescape(destino)}")
    return f'<a href="{destino}">{texto}</a>'


def formatar_texto(texto: str, numero: int) -> str:
    """Converte `código`, **negrito** e [links](destino) em HTML, escapando o resto."""
    codigos = []

    def guardar(achado: re.Match) -> str:
        codigos.append(f"<code>{html.escape(achado[1])}</code>")
        return f"\x00{len(codigos) - 1}\x00"

    saida = re.sub(r"`([^`]+)`", guardar, texto)
    if "`" in saida:
        raise _erro(numero, "crase (`) sem par.")
    saida = html.escape(saida)
    saida = re.sub(
        r"\[([^\]]+)\]\(([^)\s]+)\)", lambda a: _criar_link(a, numero), saida
    )
    saida = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", saida)
    if "*" in saida:
        raise _erro(numero, "asterisco solto (itálico não é suportado).")
    return re.sub(r"\x00(\d+)\x00", lambda a: codigos[int(a[1])], saida)


def _texto_puro(texto: str) -> str:
    """O texto sem as marcas do Markdown, para o menu e para os endereços."""
    sem_links = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", texto)
    return sem_links.replace("`", "").replace("**", "")


def _criar_endereco(texto: str, usados: set[str]) -> str:
    """Um nome curto, sem acento e sem repetição, para o link do menu."""
    sem_acento = unicodedata.normalize("NFKD", _texto_puro(texto))
    sem_acento = sem_acento.encode("ascii", "ignore").decode().lower()
    base = re.sub(r"[^a-z0-9]+", "-", sem_acento).strip("-") or "secao"
    endereco, contador = base, 1
    while endereco in usados:
        contador += 1
        endereco = f"{base}-{contador}"
    usados.add(endereco)
    return endereco


# --- Blocos em HTML ---


def _montar_tabela(bloco: dict) -> str:
    topo = "".join(
        f"<th>{formatar_texto(celula, bloco['linha'])}</th>"
        for celula in bloco["cabecalho"]
    )
    corpo = "".join(
        "<tr>"
        + "".join(f"<td>{formatar_texto(celula, n)}</td>" for celula in celulas)
        + "</tr>\n"
        for n, celulas in bloco["corpo"]
    )
    return f"<table><thead><tr>{topo}</tr></thead>\n<tbody>\n{corpo}</tbody></table>"


def _montar_lista(bloco: dict) -> str:
    etiqueta = bloco["tipo"]
    itens = "".join(
        f"<li>{formatar_texto(texto, n)}</li>\n" for n, texto in bloco["itens"]
    )
    return f"<{etiqueta}>\n{itens}</{etiqueta}>"


def _montar_tarefas(bloco: dict) -> str:
    """Checklist: a chave vem do texto, para a marcação seguir o item certo."""
    itens = []
    for numero, texto in bloco["itens"]:
        chave = hashlib.sha256(texto.encode()).hexdigest()[:12]
        itens.append(
            f'<li><label><input type="checkbox" data-chave="{chave}">'
            f"<span>{formatar_texto(texto, numero)}</span></label></li>\n"
        )
    botao = '<button type="button" class="limpar">Limpar marcações</button>'
    return f'<div><ul class="tarefas">\n{"".join(itens)}</ul>{botao}</div>'


def _ler_diagrama(bloco: dict) -> list[tuple[str, str, str]]:
    """As setas do diagrama como (de onde, rótulo, para onde), com os textos das caixas."""
    linhas = bloco["texto"].split("\n")
    if not linhas[0].startswith("flowchart "):
        raise _erro(bloco["linha"], "o diagrama precisa começar com flowchart.")
    caixas, setas = {}, []
    for posicao, linha in enumerate(linhas[1:], start=2):
        linha = linha.strip()
        if caixa := NO_DO_DIAGRAMA.fullmatch(linha):
            caixas[caixa[1]] = caixa[2]
        elif seta := SETA_DO_DIAGRAMA.fullmatch(linha):
            de, rotulo, para = seta.groups()
            if de not in caixas or para not in caixas:
                raise _erro(bloco["linha"] + posicao, "seta para caixa não declarada.")
            setas.append((caixas[de], rotulo or "", caixas[para]))
        elif linha:
            raise _erro(bloco["linha"] + posicao, "linha de diagrama não suportada.")
    return setas


def _montar_diagrama(bloco: dict) -> str:
    """O desenho (feito no navegador) e uma lista legível para quando não há internet."""
    itens = ""
    for de, rotulo, para in _ler_diagrama(bloco):
        extra = f" <em>({html.escape(rotulo)})</em>" if rotulo else ""
        itens += f"<li>{html.escape(de)} → {html.escape(para)}{extra}</li>\n"
    return (
        '<figure class="diagrama">\n<div class="desenho" hidden></div>\n'
        '<div class="alternativa"><p>Sem o desenho (falta de internet), o mesmo fluxo '
        f"em lista:</p>\n<ul>\n{itens}</ul></div>\n"
        "<details><summary>Ver o código do diagrama</summary>"
        f'<pre><code class="fonte">{html.escape(bloco["texto"])}</code></pre>'
        "</details>\n</figure>"
    )


def _montar_codigo(bloco: dict) -> str:
    if bloco["linguagem"] == "mermaid":
        return _montar_diagrama(bloco)
    return (
        '<div class="codigo"><button type="button" class="copiar">Copiar</button>'
        f"<pre><code>{html.escape(bloco['texto'])}</code></pre></div>"
    )


def _montar_aviso(bloco: dict) -> str:
    classe, palavra = AVISOS[bloco["classe"]]
    dentro = "\n".join(montar_bloco(filho) for filho in bloco["blocos"])
    return (
        f'<div class="aviso {classe}"><p class="rotulo">{palavra}</p>\n{dentro}\n</div>'
    )


def montar_bloco(bloco: dict) -> str:
    """O HTML de um bloco que não é título."""
    if bloco["tipo"] == "paragrafo":
        return f"<p>{formatar_texto(bloco['texto'], bloco['linha'])}</p>"
    montadores = {
        "tabela": _montar_tabela,
        "ul": _montar_lista,
        "ol": _montar_lista,
        "tarefas": _montar_tarefas,
        "codigo": _montar_codigo,
        "aviso": _montar_aviso,
    }
    if bloco["tipo"] not in montadores:
        raise _erro(bloco["linha"], "título dentro de um aviso não é suportado.")
    return montadores[bloco["tipo"]](bloco)


# --- A página inteira ---


def _separar_secoes(blocos: list[dict]) -> tuple[dict, list, list[dict]]:
    """Separa o título, a introdução e as seções (##), cada uma com as partes (###)."""
    if not blocos or blocos[0]["tipo"] != "titulo" or blocos[0]["nivel"] != 1:
        raise _erro(1, "o arquivo precisa começar com o título (# ...).")
    introducao, secoes = [], []
    for bloco in blocos[1:]:
        nivel = bloco.get("nivel")
        if nivel == 1:
            raise _erro(bloco["linha"], "só pode haver um título com um #.")
        if nivel == 2:
            secoes.append({"titulo": bloco, "blocos": [], "partes": []})
        elif nivel == 3:
            if not secoes:
                raise _erro(bloco["linha"], "### antes do primeiro ##.")
            secoes[-1]["partes"].append({"titulo": bloco, "blocos": []})
        elif not secoes:
            introducao.append(bloco)
        else:
            destino = secoes[-1]["partes"] or [secoes[-1]]
            destino[-1]["blocos"].append(bloco)
    return blocos[0], introducao, secoes


def _montar_parte(parte: dict, usados: set[str], menu: list) -> str:
    """Uma parte (###). Receita com checklist aparece inteira na busca."""
    titulo = parte["titulo"]
    endereco = _criar_endereco(titulo["texto"], usados)
    menu.append((3, endereco, _texto_puro(titulo["texto"])))
    inteiro = (
        " data-inteiro" if any(b["tipo"] == "tarefas" for b in parte["blocos"]) else ""
    )
    corpo = "\n".join(montar_bloco(bloco) for bloco in parte["blocos"])
    return (
        f'<div class="parte" id="{endereco}"{inteiro}>\n'
        f"<h3>{formatar_texto(titulo['texto'], titulo['linha'])}</h3>\n{corpo}\n</div>"
    )


def _montar_secoes(secoes: list[dict]) -> tuple[str, list[tuple[int, str, str]]]:
    """O HTML das seções e os itens do menu: (nível, endereço, nome)."""
    usados, menu, saida = set(), [], []
    for secao in secoes:
        titulo = secao["titulo"]
        endereco = _criar_endereco(titulo["texto"], usados)
        menu.append((2, endereco, _texto_puro(titulo["texto"])))
        corpo = [montar_bloco(bloco) for bloco in secao["blocos"]]
        corpo += [_montar_parte(parte, usados, menu) for parte in secao["partes"]]
        saida.append(
            f'<section id="{endereco}">\n'
            f"<h2>{formatar_texto(titulo['texto'], titulo['linha'])}</h2>\n"
            + "\n".join(corpo)
            + "\n</section>"
        )
    return "\n".join(saida), menu


def montar_cores(tema: dict) -> str:
    """As variáveis de cor do CSS, uma lista para o tema claro e outra para o escuro."""
    saida = ""
    for seletor, nome in ((":root", "light"), (':root[data-tema="escuro"]', "dark")):
        cores = tema["theme"][nome]
        linhas = "".join(f"  --{n}: {cores[chave]};\n" for n, chave in CORES.items())
        saida += f"{seletor} {{\n{linhas}}}\n"
    return saida


ESTILO = """
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html { scroll-behavior: smooth; }
body {
  margin: 0; background: var(--fundo); color: var(--texto); line-height: 1.6;
  font-family: "Source Sans 3", "Segoe UI", system-ui, sans-serif;
}
h1, h2, h3 { font-family: "Source Serif 4", Georgia, serif; line-height: 1.25; }
h2 { margin: 2.5rem 0 1rem; border-bottom: 1px solid var(--borda); padding-bottom: .3rem; }
h2, h3, .parte, section { scroll-margin-top: 76px; }
a { color: var(--link); }
header {
  position: fixed; inset: 0 0 auto 0; height: 60px; z-index: 2; display: flex;
  align-items: center; gap: 1rem; padding: 0 1rem; background: var(--fundo2);
  border-bottom: 1px solid var(--borda);
}
header strong { white-space: nowrap; }
input[type="search"] {
  flex: 1; max-width: 32rem; padding: .45rem .7rem; font: inherit; color: var(--texto);
  background: var(--fundo); border: 1px solid var(--borda); border-radius: .4rem;
}
#contagem { font-size: .9rem; white-space: nowrap; }
button {
  font: inherit; font-size: .9rem; padding: .3rem .8rem; cursor: pointer;
  color: var(--texto); background: var(--fundo); border: 1px solid var(--borda);
  border-radius: .4rem;
}
button:hover { border-color: var(--principal); }
:focus-visible { outline: 2px solid var(--principal); outline-offset: 2px; }
#tema { margin-left: auto; white-space: nowrap; }
nav {
  position: fixed; top: 60px; bottom: 0; left: 0; width: 270px; overflow-y: auto;
  padding: 1rem .75rem; background: var(--fundo2); border-right: 1px solid var(--borda);
}
nav a {
  display: block; padding: .25rem .6rem; color: var(--texto); text-decoration: none;
  border-left: 3px solid transparent;
}
nav a.nivel3 { padding-left: 1.6rem; font-size: .92rem; }
nav a:hover { text-decoration: underline; }
nav a.atual { border-left-color: var(--principal); background: var(--fundo); font-weight: 600; }
main { margin-left: 270px; padding: 76px 2rem 40vh; max-width: 70rem; }
code {
  font-family: "Source Code Pro", Consolas, monospace; font-size: .9em;
  color: var(--codigo-texto); background: var(--codigo-fundo); padding: .05rem .3rem;
  border-radius: .25rem; overflow-wrap: anywhere;
}
table {
  width: 100%; border-collapse: separate; border-spacing: 0; margin: 1rem 0;
  border: 1px solid var(--borda); border-radius: .4rem;
}
th, td { padding: .6rem .8rem; text-align: left; vertical-align: top; }
th { position: sticky; top: 60px; background: var(--cabecalho); }
td { border-top: 1px solid var(--borda); }
.codigo { position: relative; margin: 1rem 0; }
.codigo pre {
  margin: 0; padding: .9rem 6rem .9rem 1rem; overflow-x: auto;
  background: var(--codigo-fundo); border: 1px solid var(--borda);
  border-left: 4px solid var(--principal); border-radius: .4rem;
}
pre code { padding: 0; background: none; overflow-wrap: normal; }
.copiar { position: absolute; top: .5rem; right: .5rem; }
.aviso {
  margin: 1rem 0; padding: .7rem 1rem; border-radius: .4rem; border-left: 5px solid;
}
.aviso p, .aviso ul { margin: .25rem 0; }
.rotulo { font-weight: 700; }
.atencao { background: var(--atencao-fundo); color: var(--atencao-texto); }
.cuidado { background: var(--cuidado-fundo); color: var(--cuidado-texto); }
.dica { background: var(--dica-fundo); color: var(--dica-texto); }
.nota { background: var(--nota-fundo); color: var(--nota-texto); }
ul.tarefas { list-style: none; padding: 0; counter-reset: passo; }
.tarefas li { counter-increment: passo; margin: .35rem 0; }
.tarefas label { display: flex; gap: .6rem; align-items: baseline; cursor: pointer; }
.tarefas label::before { content: counter(passo) "."; min-width: 1.6rem; text-align: right; }
.tarefas input { accent-color: var(--principal); }
.tarefas input:checked + span { text-decoration: line-through; opacity: .65; }
.diagrama { margin: 1rem 0; }
.desenho { overflow-x: auto; text-align: center; }
.desenho svg { max-width: 100%; height: auto; }
details { font-size: .9rem; }
details pre { overflow-x: auto; }
footer { margin-top: 3rem; font-size: .9rem; border-top: 1px solid var(--borda); }
@media (max-width: 900px) {
  header strong, #contagem { display: none; }
  nav { position: static; width: auto; margin-top: 60px; max-height: 40vh; }
  main { margin-left: 0; padding: 1rem 1rem 40vh; }
  table { display: block; overflow-x: auto; }
  th { position: static; }
}
"""

# Roda no começo da página, para o tema escuro não "piscar" claro ao abrir.
TEMA_INICIAL = """
let temaSalvo = null;
try { temaSalvo = localStorage.getItem("guia-tema"); } catch (erro) {}
const escuroNoWindows = matchMedia("(prefers-color-scheme: dark)").matches;
document.documentElement.dataset.tema = temaSalvo || (escuroNoWindows ? "escuro" : "claro");
"""

CODIGO_DA_PAGINA = r"""
const raiz = document.documentElement;
const todos = (seletor, onde = document) => Array.from(onde.querySelectorAll(seletor));

// O navegador pode proibir o armazenamento: a página funciona igual, sem lembrar.
function lembrar(chave, valor) {
  try { localStorage.setItem(chave, valor); } catch (erro) {}
}
function recordar(chave) {
  try { return localStorage.getItem(chave); } catch (erro) { return null; }
}

function normalizar(texto) {
  // Sem acento e sem hífen: "preprocessamento" acha "pré-processamento".
  return texto.normalize("NFD").replace(/[\u0300-\u036f-]/g, "").toLowerCase();
}

function mostrarTudo(elemento) {
  elemento.hidden = false;
  todos("[hidden]", elemento)
    .filter((filho) => filho.matches("tr, section > *, .parte > *"))
    .forEach((filho) => (filho.hidden = false));
}

// Em tabela, o filtro é por linha; no resto, o bloco inteiro aparece ou some.
function filtrarElemento(elemento, combina) {
  if (elemento.tagName !== "TABLE") {
    elemento.hidden = !combina(elemento);
    return !elemento.hidden;
  }
  const linhas = todos("tbody tr", elemento);
  linhas.forEach((linha) => (linha.hidden = !combina(linha)));
  elemento.hidden = linhas.every((linha) => linha.hidden);
  return !elemento.hidden;
}

function filtrarParte(parte, combina) {
  const titulo = parte.querySelector("h3");
  if (combina(titulo) || (parte.hasAttribute("data-inteiro") && combina(parte))) {
    mostrarTudo(parte);
    return true;
  }
  const filhos = Array.from(parte.children).filter((filho) => filho !== titulo);
  const algum = parte.hasAttribute("data-inteiro")
    ? false
    : filhos.map((filho) => filtrarElemento(filho, combina)).includes(true);
  parte.hidden = !algum;
  titulo.hidden = false;
  return algum;
}

function filtrarSecao(secao, combina) {
  const titulo = secao.querySelector("h2");
  if (combina(titulo)) {
    mostrarTudo(secao);
    return true;
  }
  const filhos = Array.from(secao.children).filter((filho) => filho !== titulo);
  const visiveis = filhos.map((filho) =>
    filho.classList.contains("parte")
      ? filtrarParte(filho, combina)
      : filtrarElemento(filho, combina)
  );
  secao.hidden = !visiveis.includes(true);
  return !secao.hidden;
}

function filtrar(busca) {
  const termos = normalizar(busca).split(/\s+/).filter(Boolean);
  const combina = (elemento) => {
    const texto = normalizar(elemento.textContent);
    return termos.every((termo) => texto.includes(termo));
  };
  const secoes = todos("main section");
  const quantas = secoes.map((secao) => filtrarSecao(secao, combina)).filter(Boolean).length;
  document.getElementById("introducao").hidden = termos.length > 0;
  todos("nav a").forEach((link) => {
    const alvo = document.getElementById(link.hash.slice(1));
    link.hidden = Boolean(alvo.closest("[hidden]"));
  });
  const contagem = !termos.length ? "" : quantas ? `${quantas} seção(ões)` : "Nada encontrado";
  document.getElementById("contagem").textContent = contagem;
  marcarSecaoAtual();
}

function marcarSecaoAtual() {
  const links = todos("nav a").filter((link) => !link.hidden);
  const noFim = innerHeight + scrollY >= document.body.scrollHeight - 4;
  let atual = links[0];
  links.forEach((link) => {
    const topo = document.getElementById(link.hash.slice(1)).getBoundingClientRect().top;
    if (topo <= 90 || (noFim && topo < innerHeight)) atual = link;
  });
  todos("nav a").forEach((link) => link.classList.toggle("atual", link === atual));
}

function copiarDoJeitoAntigo(texto) {
  const caixa = document.createElement("textarea");
  caixa.value = texto;
  document.body.appendChild(caixa);
  caixa.select();
  const deu = document.execCommand("copy");
  caixa.remove();
  return deu;
}

async function copiar(botao) {
  const texto = botao.parentElement.querySelector("code").textContent;
  let deu = true;
  try {
    await navigator.clipboard.writeText(texto);
  } catch (erro) {
    deu = copiarDoJeitoAntigo(texto);
  }
  botao.textContent = deu ? "Copiado!" : "Selecione e copie";
  setTimeout(() => (botao.textContent = "Copiar"), 1500);
}

function ligarTarefas() {
  todos(".tarefas input").forEach((caixa) => {
    const chave = `guia-tarefa-${caixa.dataset.chave}`;
    caixa.checked = recordar(chave) === "1";
    caixa.addEventListener("change", () => lembrar(chave, caixa.checked ? "1" : "0"));
  });
  todos(".limpar").forEach((botao) =>
    botao.addEventListener("click", () =>
      todos("input", botao.parentElement).forEach((caixa) => {
        caixa.checked = false;
        lembrar(`guia-tarefa-${caixa.dataset.chave}`, "0");
      })
    )
  );
}

function coresDoDiagrama() {
  const cor = (nome) => getComputedStyle(raiz).getPropertyValue(`--${nome}`).trim();
  return {
    darkMode: raiz.dataset.tema === "escuro",
    background: cor("fundo"),
    primaryColor: cor("fundo2"),
    primaryTextColor: cor("texto"),
    primaryBorderColor: cor("principal"),
    lineColor: cor("texto"),
    textColor: cor("texto"),
    edgeLabelBackground: cor("fundo"),
    fontFamily: "Segoe UI, system-ui, sans-serif",
  };
}

let desenhos = 0;
async function desenharDiagramas() {
  if (!window.mermaid) return;
  mermaid.initialize({ startOnLoad: false, theme: "base", themeVariables: coresDoDiagrama() });
  for (const figura of todos(".diagrama")) {
    try {
      const fonte = figura.querySelector(".fonte").textContent;
      const { svg } = await mermaid.render(`desenho-${++desenhos}`, fonte);
      const area = figura.querySelector(".desenho");
      area.innerHTML = svg;
      area.hidden = false;
      figura.querySelector(".alternativa").hidden = true;
    } catch (erro) {
      console.warn("Não consegui desenhar o diagrama", erro);
    }
  }
}

// Carregado depois da página: sem internet, fica a lista e nada trava.
function carregarMermaid() {
  if (!document.querySelector(".diagrama")) return;
  const programa = document.createElement("script");
  programa.integrity = document.body.dataset.integridade;
  programa.crossOrigin = "anonymous";
  programa.onload = desenharDiagramas;
  programa.src = document.body.dataset.mermaid;
  document.head.appendChild(programa);
}

function atualizarBotaoDeTema() {
  const escuro = raiz.dataset.tema === "escuro";
  document.getElementById("tema").textContent = escuro ? "Tema claro" : "Tema escuro";
}

document.getElementById("tema").addEventListener("click", () => {
  raiz.dataset.tema = raiz.dataset.tema === "escuro" ? "claro" : "escuro";
  lembrar("guia-tema", raiz.dataset.tema);
  atualizarBotaoDeTema();
  desenharDiagramas();
});
const campo = document.getElementById("busca");
campo.addEventListener("input", () => filtrar(campo.value));
campo.addEventListener("keydown", (tecla) => {
  if (tecla.key === "Escape") {
    campo.value = "";
    filtrar("");
  }
});
todos(".copiar").forEach((botao) => botao.addEventListener("click", () => copiar(botao)));
addEventListener("scroll", marcarSecaoAtual, { passive: true });
ligarTarefas();
atualizarBotaoDeTema();
filtrar(campo.value);
carregarMermaid();
"""


def montar_pagina(markdown: str, tema: dict) -> str:
    """Devolve o GUIDE.html inteiro a partir do texto do ARCHITECTURE.md."""
    linhas = list(enumerate(markdown.splitlines(), start=1))
    titulo, introducao, secoes = _separar_secoes(ler_blocos(linhas))
    corpo, menu = _montar_secoes(secoes)
    nome = html.escape(_texto_puro(titulo["texto"]))
    links = "\n".join(
        f'<a class="nivel{nivel}" href="#{endereco}">{html.escape(texto)}</a>'
        for nivel, endereco, texto in menu
    )
    abertura = "\n".join(montar_bloco(bloco) for bloco in introducao)
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<!-- Gerada de ARCHITECTURE.md por scripts/build_guide.py. Não edite na mão. -->
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{nome}</title>
<style>
{montar_cores(tema)}{ESTILO}</style>
<script>{TEMA_INICIAL}</script>
</head>
<body data-mermaid="{URL_DO_MERMAID}" data-integridade="{INTEGRIDADE_DO_MERMAID}">
<header>
<strong>Laboratório de ML</strong>
<input type="search" id="busca" placeholder="Buscar: modelo, erro, dados..." aria-label="Buscar no guia" autocomplete="off">
<span id="contagem" role="status"></span>
<button type="button" id="tema">Tema</button>
</header>
<nav aria-label="Sumário">
{links}
</nav>
<main>
<div id="introducao">
<h1>{formatar_texto(titulo["texto"], titulo["linha"])}</h1>
{abertura}
</div>
{corpo}
<footer><p>Página gerada de <code>ARCHITECTURE.md</code>. Mude lá e gere de novo.</p></footer>
</main>
<script>{CODIGO_DA_PAGINA}</script>
</body>
</html>
"""


def montar_guia() -> str:
    """A página como ela deve estar agora, com o guia e o tema do projeto."""
    tema = tomllib.loads(CAMINHO_TEMA.read_text(encoding="utf-8"))
    return montar_pagina(CAMINHO_FONTE.read_text(encoding="utf-8"), tema)


def main() -> None:
    try:
        pagina = montar_guia()
    except ErroDoGuia as erro:
        sys.exit(str(erro))
    CAMINHO_SAIDA.write_text(pagina, encoding="utf-8", newline="\n")
    tamanho = CAMINHO_SAIDA.stat().st_size / 1000
    print(f"{CAMINHO_SAIDA.name} gerado ({tamanho:.0f} KB).")


if __name__ == "__main__":
    main()
