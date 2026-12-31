"""O guia de manutenção: a página está em dia e só cita o que existe no projeto."""

import importlib.util
import re
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
PACOTE = RAIZ / "src" / "laboratorio_ml"


def carregar_script():
    """scripts/ não é um pacote: o teste abre o arquivo pelo caminho."""
    caminho = RAIZ / "scripts" / "build_guide.py"
    especificacao = importlib.util.spec_from_file_location("build_guide", caminho)
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    return modulo


guia = carregar_script()
TEXTO = guia.CAMINHO_FONTE.read_text(encoding="utf-8")
TEMA = {
    "theme": {
        nome: dict.fromkeys(guia.CORES.values(), "#000000")
        for nome in ("light", "dark")
    }
}
# Terminações que mostram que uma palavra é um arquivo do projeto.
TERMINACOES = (".py", ".md", ".toml", ".yml", ".yaml", ".bat", ".lock", ".html", "/")
# Criados quando o app roda: não existem em uma cópia nova do projeto.
SO_NASCE_NO_USO = "dados/"


def trechos_de_codigo() -> list[str]:
    """O que está entre crases e dentro dos blocos de código do guia."""
    blocos = re.findall(r"^```\w*\n(.*?)^```", TEXTO, re.MULTILINE | re.DOTALL)
    sem_blocos = re.sub(r"^```.*?^```", "", TEXTO, flags=re.MULTILINE | re.DOTALL)
    return re.findall(r"`([^`\n]+)`", sem_blocos) + blocos


def codigo_do_projeto() -> str:
    arquivos = [*PACOTE.rglob("*.py"), *(RAIZ / "scripts").glob("*.py")]
    return "\n".join(a.read_text(encoding="utf-8") for a in arquivos)


def existe_no_projeto(caminho: str) -> bool:
    if (RAIZ / caminho).exists() or (PACOTE / caminho).exists():
        return True
    pastas = ("src", "tests", "docs", "scripts")
    return "/" not in caminho and any(
        any((RAIZ / pasta).rglob(caminho)) for pasta in pastas
    )


def test_a_pagina_esta_em_dia_com_o_guia_e_o_tema():
    atual = guia.CAMINHO_SAIDA.read_text(encoding="utf-8")
    assert atual == guia.montar_guia(), "rode: uv run python scripts/build_guide.py"


def test_todo_arquivo_citado_no_guia_existe():
    palavras = {p.strip('."') for t in trechos_de_codigo() for p in t.split()}
    palavras |= {".python-version", ".streamlit/config.toml"} & set(TEXTO.split("`"))
    citados = {
        p for p in palavras if p.endswith(TERMINACOES) and "*" not in p and len(p) > 4
    }
    assert len(citados) > 30, "a busca por arquivos citados parou de funcionar"
    faltando = sorted(
        c
        for c in citados
        if not c.startswith(SO_NASCE_NO_USO)
        and not existe_no_projeto(c)
        and not existe_no_projeto(f".{c}")
    )
    assert not faltando, f"citados no ARCHITECTURE.md e não existem: {faltando}"


def test_toda_funcao_citada_no_guia_existe():
    citadas = set(re.findall(r"\b(\w+)\(\)", TEXTO))
    assert len(citadas) > 30, "a busca por funções citadas parou de funcionar"
    codigo = codigo_do_projeto()
    faltando = sorted(n for n in citadas if not re.search(rf"\bdef {n}\(", codigo))
    assert not faltando, f"funções que não existem: {faltando}"


def test_toda_constante_e_classe_citada_no_guia_existe():
    trechos = set(trechos_de_codigo())
    constantes = {
        t for t in trechos if re.fullmatch(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)+|[A-Z]{6,}", t)
    }
    classes = {t for t in trechos if re.fullmatch(r"(?:[A-Z][a-z]+){2,}", t)}
    assert len(constantes) > 10
    codigo = codigo_do_projeto()
    faltando = sorted(
        n for n in constantes if not re.search(rf"^{n}\b\s*[:=]", codigo, re.MULTILINE)
    )
    faltando += sorted(n for n in classes if not re.search(rf"\bclass {n}\b", codigo))
    assert not faltando, f"nomes que não existem: {faltando}"


def test_a_pagina_tem_menu_tarefas_avisos_e_botao_de_copiar():
    texto = (
        "# Guia\n\n## Seção é aqui\n\n> [!CAUTION]\n> Não apague.\n\n### Receita\n\n"
        "- [ ] Um passo com `codigo()`\n\n```powershell\nuv run pytest\n```\n"
    )
    pagina = guia.montar_pagina(texto, TEMA)
    assert '<a class="nivel2" href="#secao-e-aqui">' in pagina
    assert '<div class="parte" id="receita" data-inteiro>' in pagina
    assert '<div class="aviso cuidado">' in pagina
    assert 'type="checkbox"' in pagina and "<code>codigo()</code>" in pagina
    assert 'class="copiar">Copiar</button><pre><code>uv run pytest</code>' in pagina


def test_texto_do_guia_nunca_vira_html():
    texto = "# <b>\n\n## A & B\n\nUm <script>x</script> e `<i>`.\n"
    with pytest.raises(guia.ErroDoGuia):
        guia.montar_pagina(texto.replace("Um ", "<p> "), TEMA)
    pagina = guia.montar_pagina(texto, TEMA)
    assert "<script>x</script>" not in pagina and "<i>" not in pagina
    assert "&lt;script&gt;x&lt;/script&gt;" in pagina and "A &amp; B" in pagina


@pytest.mark.parametrize(
    "trecho",
    [
        "#### Fundo demais",
        "> citação sem tipo",
        "| a | b |\n| c | d |",
        "| a | b |\n|---|---|\n| só uma |",
        "```\nsem fim",
        "texto com `crase sem par",
        "texto *em itálico*",
        "- item\n  - recuado",
        "![imagem](a.png)",
        "[clique](javascript:alert)",
        "```mermaid\nflowchart TD\n    a --> b\n```",
    ],
)
def test_o_que_o_leitor_nao_entende_gera_erro_com_a_linha(trecho):
    with pytest.raises(guia.ErroDoGuia, match=r"linha \d+"):
        guia.montar_pagina(f"# Guia\n\n## Parte\n\n{trecho}\n", TEMA)


def test_diagrama_vira_lista_legivel_sem_internet():
    texto = (
        "# Guia\n\n## Fluxo\n\n```mermaid\nflowchart TD\n"
        '    a["Entrada"]\n    b[("Banco")]\n    a -->|grava| b\n```\n'
    )
    pagina = guia.montar_pagina(texto, TEMA)
    assert "<li>Entrada → Banco <em>(grava)</em></li>" in pagina
