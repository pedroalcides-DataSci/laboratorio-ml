import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from laboratorio_ml import config
from laboratorio_ml.motor import (
    busca,
    dados,
    exemplos,
    exploracao,
    guardados,
    modelos,
    preparacao,
    treino,
    validacao,
)
from laboratorio_ml.tela import graficos, pagina_documentacao


@pytest.fixture(scope="module")
def texto_dos_docs() -> str:
    return "\n".join(texto for _, texto in textos_de_todas_as_telas())


def textos_de_todas_as_telas() -> list[tuple[str, str]]:
    return pagina_documentacao.listar_secoes() + pagina_documentacao.listar_fichas()


def pagina_de_documentacao() -> AppTest:
    def pagina():
        from laboratorio_ml.tela import pagina_documentacao

        pagina_documentacao.mostrar()

    return AppTest.from_function(pagina, default_timeout=30).run()


def test_ha_dez_secoes_em_ordem_e_cada_uma_tem_titulo():
    secoes = pagina_documentacao.listar_secoes()
    arquivos = sorted(p.name for p in config.CAMINHO_DOCS.glob("*.md"))
    assert len(secoes) == 10
    assert arquivos == sorted(arquivos) and arquivos[0].startswith("01_")
    assert all(texto.startswith("# ") for _, texto in secoes)
    assert [titulo for titulo, _ in secoes][:3] == [
        "Comece aqui",
        "Exemplos e roteiros",
        "Treinar",
    ]


def test_pagina_abre_sem_erro_e_mostra_uma_aba_por_secao():
    def pagina():
        from laboratorio_ml.tela import pagina_documentacao

        pagina_documentacao.mostrar()

    app = AppTest.from_function(pagina, default_timeout=30).run()
    assert not app.exception
    assert len(app.tabs) == 10


def test_documentacao_e_a_ultima_pagina_do_menu():
    def pagina():
        import streamlit as st

        from laboratorio_ml.tela import navegacao

        st.session_state["caminhos"] = [p.url_path for p in navegacao.criar_paginas()]

    app = AppTest.from_function(pagina, default_timeout=30).run()
    assert app.session_state["caminhos"][-1] == "documentacao"


def test_todo_parametro_de_modelo_esta_documentado(texto_dos_docs):
    for modelo, parametros in modelos.PARAMETROS.items():
        assert modelo in texto_dos_docs, modelo
        for regra in parametros.values():
            rotulo = regra["rotulo"].split(" (")[0]
            assert rotulo in texto_dos_docs, (modelo, rotulo)
            for opcao in regra.get("opcoes", []):
                if isinstance(opcao, str):
                    assert opcao in texto_dos_docs, (modelo, opcao)


def test_toda_opcao_de_preparacao_esta_documentada(texto_dos_docs):
    for campo, regra in preparacao.OPCOES.items():
        assert regra["rotulo"] in texto_dos_docs, campo
        for texto in regra["valores"].values():
            assert texto in texto_dos_docs, texto


def test_toda_nota_e_todo_exemplo_estao_documentados(texto_dos_docs):
    for notas in treino.METRICAS.values():
        for nota in notas:
            assert nota in texto_dos_docs, nota
    for exemplo in exemplos.EXEMPLOS:
        assert exemplo in texto_dos_docs, exemplo


def test_numeros_citados_na_documentacao_batem_com_o_codigo(texto_dos_docs):
    assert f"limite é de **{busca.LIMITE_COMBINACOES} combinações**" in texto_dos_docs
    assert f"validação cruzada de {busca.DOBRAS_BUSCA} dobras" in texto_dos_docs
    assert f"Divide os dados em {validacao.DOBRAS_PADRAO} partes" in texto_dos_docs
    faixa = (config.TAMANHO_TESTE_MINIMO, config.TAMANHO_TESTE_MAXIMO)
    esperado = "0,10 a 0,40"
    assert faixa == (0.1, 0.4) and esperado in texto_dos_docs
    assert (
        f"mais de {dados.MAXIMO_VALORES_COLUNA_TEXTO} valores diferentes"
        in texto_dos_docs
    )
    assert f"{treino.MINIMO_LINHAS} linhas com alvo" in texto_dos_docs
    assert f"{treino.MAXIMO_LINHAS_IMPORTANCIA:,}".replace(",", ".") in texto_dos_docs
    assert (
        f"até **{preparacao.MAXIMO_CATEGORIAS_POR_COLUNA} categorias**"
        in texto_dos_docs
    )


def test_os_arquivos_nao_deixam_marcas_de_trabalho_pendente():
    for _, texto in textos_de_todas_as_telas():
        assert not re.search(r"\b(TODO|FIXME|XXX)\b", texto)


def test_pasta_sem_documentacao_mostra_erro_claro(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_DOCS", tmp_path / "nao_existe")

    def pagina():
        from laboratorio_ml.tela import pagina_documentacao

        pagina_documentacao.mostrar()

    app = AppTest.from_function(pagina, default_timeout=30).run()
    assert not app.exception
    assert "Não encontrei" in app.error[0].value


def test_subtitulos_descem_um_nivel_e_o_titulo_sai():
    texto = "# Título\n\nIntro\n\n## Parte\n\n### Sub\n"
    saida = pagina_documentacao._preparar_para_a_aba(texto)
    assert "# Título" not in saida
    assert "### Parte" in saida and "#### Sub" in saida


def test_documentacao_explica_a_matriz_de_confusao(texto_dos_docs):
    assert "## Matriz de confusão" in texto_dos_docs
    assert "fração da linha" in texto_dos_docs


def test_documentacao_usa_sobreajuste_e_subajuste_com_o_termo_em_ingles(texto_dos_docs):
    # O app fala "sobreajuste": a Documentação não pode usar só "overfitting" solto.
    sem_parenteses = re.sub(
        r"\(\*?(over|under)fitting\*?\)|\*(over|under)fitting\*",
        "",
        texto_dos_docs,
        flags=re.IGNORECASE,
    )
    assert "overfitting" not in sem_parenteses.lower()
    assert "underfitting" not in sem_parenteses.lower()
    assert "sobreajuste" in texto_dos_docs.lower()


def test_documentacao_explica_o_nome_do_experimento(texto_dos_docs):
    assert "Nome do experimento" in texto_dos_docs


def test_documentacao_diz_onde_trocar_o_tema(texto_dos_docs):
    assert "Tema claro ou escuro" in texto_dos_docs


def test_documentacao_explica_a_separacao_pelo_tempo(texto_dos_docs):
    assert "### Separar pelo tempo" in texto_dos_docs
    assert "janelas no tempo" in texto_dos_docs
    assert "31/12/2024" in texto_dos_docs


def test_documentacao_do_tema_cita_so_o_que_existe_no_menu():
    raiz = Path(__file__).parent.parent
    for arquivo in ("README.md", "docs/01_comece_aqui.md"):
        texto = (raiz / arquivo).read_text(encoding="utf-8")
        assert "Settings" not in texto and "system setting" not in texto
        assert "**System**" in texto and "**Light**" in texto


def test_documentacao_avisa_que_o_historico_guarda_valores_do_csv():
    raiz = Path(__file__).parent.parent
    for arquivo in ("README.md", "docs/06_historico_e_prever.md"):
        assert "bairro é Jardins?" in (raiz / arquivo).read_text(encoding="utf-8")


def test_guia_de_instalacao_ensina_os_dois_cliques_antes_do_terminal():
    raiz = Path(__file__).parent.parent
    texto = (raiz / "README.md").read_text(encoding="utf-8")
    (arquivo,) = raiz.glob("*.bat")
    ordem = [
        "winget install --id=astral-sh.uv -e",
        "**Download ZIP**",
        f"**dois cliques** em `{arquivo.name}`",
        "**Copiar como caminho**",
        "uv run laboratorio-ml",
        "Invoke-WebRequest",
    ]
    posicoes = [texto.index(trecho) for trecho in ordem]
    assert posicoes == sorted(posicoes)


def ficha_do_modelo(modelo: str) -> str:
    fichas = [
        texto
        for titulo, texto in pagina_documentacao.listar_fichas()
        if modelo.startswith(titulo)
    ]
    assert len(fichas) == 1, modelo
    return fichas[0]


def test_cada_modelo_menos_o_chute_tem_a_sua_ficha_com_artigos():
    com_ficha = [m for m in modelos.PARAMETROS if m != modelos.REFERENCIA]
    assert len(pagina_documentacao.listar_fichas()) == len(com_ficha)
    for modelo in com_ficha:
        ficha = ficha_do_modelo(modelo)
        assert "## Para estudar" in ficha and "https://" in ficha, modelo
        for regra in modelos.PARAMETROS[modelo].values():
            assert f"**{regra['rotulo'].split(' (')[0]}**" in ficha, modelo


def numero(texto: str) -> float:
    return float(texto.replace(",", "."))


def test_os_numeros_das_tabelas_das_fichas_sao_os_do_codigo():
    # Mudar um padrão ou uma faixa no código e esquecer a tabela ensinaria errado.
    for modelo, parametros in modelos.PARAMETROS.items():
        for regra in parametros.values():
            if "minimo" not in regra:
                continue
            rotulo = regra["rotulo"].removesuffix(" (0 = sem limite)")
            linha = re.search(
                rf"^\| \*\*{rotulo}\*\* \|.*\| ([\d,]+) a ([\d,]+) "
                rf"\| ([\d,]+) a ([\d,]+) \(([\d,]+)\) \|$",
                ficha_do_modelo(modelo),
                re.MULTILINE,
            )
            assert linha, (modelo, rotulo)
            assert [numero(t) for t in linha.groups()] == [
                *regra["faixa_da_busca"],
                regra["minimo"],
                regra["maximo"],
                regra["padrao"],
            ], (modelo, rotulo)


def test_o_botao_do_modelo_mostra_a_ficha_dele():
    app = pagina_de_documentacao()
    assert app.session_state["ficha_do_modelo"] == pagina_documentacao.VISAO_GERAL
    for titulo, _ in pagina_documentacao.listar_fichas():
        app.session_state["ficha_do_modelo"] = titulo
        app.run()
        assert not app.exception
        assert titulo in [s.value for s in app.subheader]
        assert any("Para estudar" in m.value for m in app.markdown)


def test_a_aba_dos_modelos_existe_com_o_titulo_que_a_tela_procura():
    titulos = [titulo for titulo, _ in pagina_documentacao.listar_secoes()]
    assert pagina_documentacao.ABA_DOS_MODELOS in titulos


def texto_das_limitacoes() -> str:
    return dict(pagina_documentacao.listar_secoes())["Limitações"]


def test_a_aba_de_limitacoes_avisa_o_que_se_perde_ao_trocar_de_pagina():
    texto = texto_das_limitacoes()
    assert "Trocar de página" in texto and "Os controles mudaram" in texto
    assert "F5" in texto and "Documentação em nova aba" in texto


def test_os_numeros_das_limitacoes_sao_os_do_codigo():
    texto = texto_das_limitacoes()
    assert f"{busca.LIMITE_COMBINACOES} combinações" in texto
    assert f"mais de {dados.MAXIMO_VALORES_COLUNA_TEXTO} valores" in texto
    assert f"até {exploracao.MAXIMO_COLUNAS_CORRELACAO} colunas" in texto
    assert f"{graficos.MAXIMO_COLUNAS_NO_GRAFICO} valores mais comuns" in texto
    assert f"até {guardados.MAXIMO_CLASSES_GUARDADAS} classes" in texto
