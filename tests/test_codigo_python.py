"""O script gerado roda de verdade e dá as mesmas notas do app."""

import runpy

import numpy as np
import pandas as pd
import pytest

from laboratorio_ml import config
from laboratorio_ml.motor import codigo_python, historico, modelos, preparacao, treino
from laboratorio_ml.motor.dados import (
    CLASSIFICACAO,
    REGRESSAO,
    ErroLaboratorio,
    ler_csv,
)
from tests.apoio import exemplo_com_alvo

CALOTE = "Calote no crédito (pedidos de empréstimo)"
IMOVEIS = "Preço de imóveis (anúncios de venda)"
EXEMPLO_DO_TIPO = {CLASSIFICACAO: CALOTE, REGRESSAO: IMOVEIS}


@pytest.fixture(autouse=True)
def usar_banco_temporario(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "historico.db")
    monkeypatch.chdir(tmp_path)


def treinar_e_guardar(tabela, tipo, modelo, dados, parametros=None, **mudancas):
    """Treina como a tela faz e devolve o experimento lido do histórico."""
    escolhas = {
        "alvo": "alvo",
        "colunas": [c for c in tabela.columns if c not in ("alvo", "data")],
        "tipo_problema": tipo,
        "modelo": modelo,
        "parametros": modelos.parametros_padrao(modelo) | (parametros or {}),
        "tamanho_teste": 0.2,
        "semente": 7,
        "preparacao": preparacao.PADRAO_NOVO,
        "divisao": {"modo": "sorteio", "coluna": ""},
    } | mudancas
    resultado = treino.treinar_modelo(tabela, **escolhas)
    historico.salvar_experimento(
        escolhas
        | {
            "dados": dados,
            "linhas": resultado["linhas_usadas"],
            "notas_treino": resultado["notas_treino"],
            "notas_teste": resultado["notas_teste"],
            "notas_referencia": resultado["notas_referencia"],
            "reguas": resultado["reguas"],
            "impressao_digital": "aaaaaaaa",
        }
    )
    return historico.listar_experimentos()[0]


def rodar(experimento, tabela, tmp_path, ajustes=None, **formato):
    """Grava o CSV e o script numa pasta vazia, roda o script e devolve o que ele fez."""
    script = codigo_python.gerar_script(experimento)
    for antigo, novo in (ajustes or {}).items():
        assert antigo in script
        script = script.replace(antigo, novo)
    nome = codigo_python.nome_do_arquivo_de_dados(experimento["dados"])
    tabela.to_csv(tmp_path / nome, index=False, **formato)
    (tmp_path / "script.py").write_text(script, encoding="utf-8")
    return runpy.run_path(str(tmp_path / "script.py"))


def conferir_notas(feito, experimento):
    assert feito["notas"] == pytest.approx(experimento["notas_teste"], abs=1e-9)


@pytest.mark.parametrize("modo", ["sorteio", "tempo"])
@pytest.mark.parametrize("tipo", [CLASSIFICACAO, REGRESSAO])
@pytest.mark.parametrize("modelo", list(modelos.PARAMETROS))
def test_script_da_as_mesmas_notas_do_app(tmp_path, modelo, tipo, modo):
    dados = EXEMPLO_DO_TIPO[tipo]
    tabela = exemplo_com_alvo(dados)
    experimento = treinar_e_guardar(
        tabela, tipo, modelo, dados, divisao={"modo": modo, "coluna": ""}
    )
    conferir_notas(rodar(experimento, tabela, tmp_path), experimento)


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        (campo, valor)
        for campo, regra in preparacao.OPCOES.items()
        for valor in regra["valores"]
    ],
)
def test_script_repete_cada_opcao_de_preparacao(tmp_path, campo, valor):
    tabela = exemplo_com_alvo(IMOVEIS)
    experimento = treinar_e_guardar(
        tabela,
        REGRESSAO,
        modelos.KNN,
        IMOVEIS,
        preparacao=preparacao.PADRAO_NOVO | {campo: valor},
    )
    conferir_notas(rodar(experimento, tabela, tmp_path), experimento)


@pytest.mark.parametrize(
    "modelo", [modelos.XGBOOST, modelos.RANDOM_FOREST, modelos.LINEAR]
)
def test_script_repete_o_peso_para_a_classe_rara(tmp_path, modelo):
    tabela = exemplo_com_alvo(CALOTE)
    experimento = treinar_e_guardar(
        tabela,
        CLASSIFICACAO,
        modelo,
        CALOTE,
        {"peso_das_classes": "Mais peso para a classe rara"},
    )
    conferir_notas(rodar(experimento, tabela, tmp_path), experimento)


def valores_fora_do_padrao(regra):
    """O mínimo e o máximo do controle (ou cada opção da lista), menos o padrão."""
    valores = regra.get("opcoes") or [regra["minimo"], regra["maximo"]]
    return [valor for valor in valores if valor != regra["padrao"]]


def parametros_diferentes(um, outro):
    """Os nomes dos parâmetros em que dois modelos diferem.

    Compara como texto porque o XGBoost usa "nan", que é diferente dele mesmo.
    """
    de_um, de_outro = um.get_params(), outro.get_params()
    return [
        nome
        for nome in sorted(de_um | de_outro)
        if str(de_um.get(nome)) != str(de_outro.get(nome))
    ]


@pytest.mark.parametrize(
    ("modelo", "tipo", "nome", "valor"),
    [
        (modelo, tipo, nome, valor)
        for modelo in modelos.PARAMETROS
        for tipo in (CLASSIFICACAO, REGRESSAO)
        for nome, regra in modelos.regras_do_modelo(modelo, tipo).items()
        for valor in valores_fora_do_padrao(regra)
    ],
)
def test_cada_parametro_muda_o_modelo_do_app_e_o_do_script(
    tmp_path, modelo, tipo, nome, valor
):
    padrao = modelos.parametros_padrao(modelo)
    mudados = padrao | {nome: valor}
    do_app = modelos.criar_modelo(modelo, tipo, mudados, 7)
    sem_mudar = modelos.criar_modelo(modelo, tipo, padrao, 7)
    # O peso das classes do XGBoost muda a classe do modelo, e não um parâmetro.
    mudou = type(do_app) is not type(sem_mudar) or parametros_diferentes(
        do_app, sem_mudar
    )
    assert mudou, f'criar_modelo ignora o parâmetro "{nome}"'

    dados = EXEMPLO_DO_TIPO[tipo]
    tabela = exemplo_com_alvo(dados).head(200)
    experimento = {
        "dados": dados,
        "alvo": "alvo",
        "colunas": [c for c in tabela.columns if c != "alvo"],
        "tipo_problema": tipo,
        "modelo": modelo,
        "parametros": mudados,
        "tamanho_teste": 0.2,
        "semente": 7,
        "preparacao": preparacao.PADRAO_NOVO,
        "divisao": {"modo": "sorteio"},
        "versoes": {},
        "notas_teste": {},
    }
    feito = rodar(experimento, tabela, tmp_path)
    do_script = feito["modelo"]
    diferentes = parametros_diferentes(do_app, do_script)
    assert not diferentes, f"o script e o app usam valores diferentes em {diferentes}"
    # O XGBoost não tem class_weight: o app usa uma classe própria, e o script passa os
    # pesos na hora de treinar.
    com_pesos = isinstance(do_app, modelos.XGBClassifierBalanceado)
    assert ("pesos" in feito) == com_pesos
    if not com_pesos:
        assert type(do_script) is type(do_app)


def tabela_de_vendas():
    """Datas fora de ordem, no jeito brasileiro, com vírgula decimal e textos vazios."""
    gerador = np.random.default_rng(3)
    dias = pd.date_range("2024-01-01", periods=120).strftime("%d/%m/%Y")
    preco = gerador.uniform(5, 20, 120).round(2)
    cidade = gerador.choice(["Recife", "Olinda", None], 120)
    tabela = pd.DataFrame({"data": dias, "preço": preco, "cidade": cidade})
    tabela["alvo"] = (preco * 3 + np.arange(120) * 0.5).round(2)
    return tabela.sample(frac=1, random_state=1)


def test_script_ordena_pela_data_e_le_csv_brasileiro(tmp_path):
    tabela = tabela_de_vendas()
    experimento = treinar_e_guardar(
        tabela,
        REGRESSAO,
        modelos.ARVORE_DECISAO,
        "vendas.csv",
        divisao={"modo": "tempo", "coluna": "data"},
    )
    feito = rodar(
        experimento, tabela, tmp_path, sep=";", decimal=",", encoding="cp1252"
    )
    conferir_notas(feito, experimento)


def test_nomes_estranhos_viram_texto_e_nunca_codigo(tmp_path):
    ruim = 'a"\'\n__import__("os").mkdir("invadido") #'
    tabela = pd.DataFrame({ruim: range(60), "alvo": [f"{ruim}", "b"] * 30})
    experimento = treinar_e_guardar(
        tabela, CLASSIFICACAO, modelos.ARVORE_DECISAO, "coding: rot13\n" + ruim + ".csv"
    )
    script = codigo_python.gerar_script(experimento)
    assert "rot13" not in "".join(script.splitlines()[:2])
    # O nome do arquivo tem caracteres que o Windows não aceita: troca só para o teste.
    nome = repr(experimento["dados"])
    feito = rodar(
        experimento | {"dados": "ruim.csv"},
        tabela,
        tmp_path,
        {"SEPARADOR = ';'": "SEPARADOR = ','", "DECIMAL = ','": "DECIMAL = '.'"},
    )
    assert nome not in script.splitlines()[0]
    assert feito["COLUNAS"] == [ruim]
    assert not (tmp_path / "invadido").exists()


def test_notas_sem_numero_nao_quebram_o_script():
    tabela = exemplo_com_alvo(IMOVEIS)
    experimento = treinar_e_guardar(tabela, REGRESSAO, modelos.REFERENCIA, IMOVEIS)
    experimento["notas_teste"] = {"R²": float("nan"), "MAE": float("inf")}
    script = codigo_python.gerar_script(experimento)
    assert "NOTAS_DO_HISTORICO = {'R²': None, 'MAE': None}" in script


@pytest.mark.parametrize(
    "mudanca",
    [
        {"modelo": "Rede neural"},
        {"preparacao": {"textos": "magia"}},
        {"parametros": {"colunas_por_divisao": "metade"}},
    ],
)
def test_escolha_desconhecida_gera_mensagem_clara(mudanca):
    tabela = exemplo_com_alvo(IMOVEIS)
    experimento = treinar_e_guardar(tabela, REGRESSAO, modelos.RANDOM_FOREST, IMOVEIS)
    with pytest.raises(ErroLaboratorio, match="Não dá para escrever o código"):
        codigo_python.gerar_script(experimento | mudanca)


def rodar_com_o_arquivo(experimento, conteudo, tmp_path):
    """Roda o script com os bytes do arquivo enviado ao app, sem passar pelo pandas."""
    (tmp_path / experimento["dados"]).write_bytes(conteudo)
    (tmp_path / "script.py").write_text(
        codigo_python.gerar_script(experimento), encoding="utf-8"
    )
    return runpy.run_path(str(tmp_path / "script.py"))


def test_script_le_o_ponto_de_milhar_como_o_app_e_nao_estraga_as_datas(tmp_path):
    azar = np.random.default_rng(5)
    dias = pd.date_range("2024-01-01", periods=90)
    linhas = []
    for posicao, dia in enumerate(dias):
        preco = azar.uniform(900, 9000)
        valores = [preco, preco * 3 + posicao * 40]
        escritos = [
            f"{valor:,.2f}".translate(str.maketrans(",.", ".,")) for valor in valores
        ]
        linhas.append(f"{dia:%d.%m.%Y};{escritos[0]};{azar.integers(9)};{escritos[1]}")
    azar.shuffle(linhas)
    conteudo = "\n".join(["data;preço;andar;alvo", *linhas]).encode("cp1252")
    experimento = treinar_e_guardar(
        ler_csv(conteudo, ";", ","),
        REGRESSAO,
        modelos.ARVORE_DECISAO,
        "vendas.csv",
        divisao={"modo": "tempo", "coluna": "data"},
    )
    feito = rodar_com_o_arquivo(experimento, conteudo, tmp_path)
    conferir_notas(feito, experimento)
    assert feito["tabela"]["data"].iloc[0] == "01.01.2024"
    assert feito["numericas"] == ["preço", "andar"]


@pytest.mark.parametrize(
    "conteudo",
    [
        ("a; a;alvo\n" + "1;x;sim\n2;y;não\n3;x;sim\n" * 20).encode("utf-8"),
        b"a;cidade;alvo\n" + b"1;S\x81o;sim\n2;Bel\xe9m;n\xe3o\n3;Rio;sim\n" * 20,
        b"a;cidade;alvo\n" + b"1;x;sim;\n2;y;nao;\n3;x;sim;\n" * 20,
        b"a;cidade;alvo;\n" + b"1;x;sim;\n2;y;nao;\n3;x;sim;\n" * 20,
        b"a; ;alvo;\n" + b"1;x;sim;\n2;y;nao;\n3;x;sim;\n" * 20,
        ("sep=;\na;cidade;alvo\n" + "1;São;sim\n2;y;nao\n" * 30).encode("utf-16"),
        b"a;cidade;alvo\r" + b"1;x;sim\r2;y;nao\r3;x;sim\r" * 20,
        b"a;alvo\n"
        + b"".join(b"l%d;%d;%s\n" % (i, i % 3, b"sn"[i % 2 :][:1]) for i in range(60)),
    ],
    ids=[
        "nomes-iguais-sem-o-espaço",
        "byte-sem-letra",
        "separador-sobrando",
        "separador-sobrando-no-cabecalho",
        "nome-so-com-espaco",
        "utf16-com-linha-do-separador",
        "quebra-de-linha-antiga",
        "nome-da-linha-sem-titulo",
    ],
)
def test_script_le_os_mesmos_arquivos_que_o_app(tmp_path, conteudo):
    tabela = ler_csv(conteudo, ";", ",")
    experimento = treinar_e_guardar(
        tabela, CLASSIFICACAO, modelos.ARVORE_DECISAO, "estranho.csv"
    )
    feito = rodar_com_o_arquivo(experimento, conteudo, tmp_path)
    conferir_notas(feito, experimento)
    pd.testing.assert_frame_equal(feito["tabela"], tabela)


def test_script_limpa_um_csv_baguncado_como_o_app(tmp_path):
    azar = np.random.default_rng(8)
    linhas = []
    for posicao in range(120):
        peso = "inf" if posicao % 17 == 0 else f"{azar.normal():.3f}".replace(".", ",")
        ativo = azar.choice(["True", "False"])
        alvo = "" if posicao % 11 == 0 else azar.choice(["sim", "não"])
        linhas.append(f"{peso};{ativo};{alvo}")
    conteudo = "\n".join([" peso ;ativo ; alvo", *linhas]).encode("utf-8")
    tabela = ler_csv(conteudo, ";", ",")
    assert np.isinf(tabela["peso"]).any() and tabela["alvo"].isna().any()
    experimento = treinar_e_guardar(tabela, CLASSIFICACAO, modelos.KNN, "sujo.csv")
    feito = rodar_com_o_arquivo(experimento, conteudo, tmp_path)
    conferir_notas(feito, experimento)
    assert len(feito["entradas"]) == experimento["linhas"] < 120
    assert feito["de_texto"] == ["ativo"]  # verdadeiro/falso conta como texto


def test_script_usa_o_padrao_do_parametro_que_nao_foi_guardado(tmp_path):
    tabela = exemplo_com_alvo(CALOTE)
    experimento = treinar_e_guardar(
        tabela, CLASSIFICACAO, modelos.RANDOM_FOREST, CALOTE
    )
    antigo = experimento | {"parametros": {"numero_arvores": 100}}
    conferir_notas(rodar(antigo, tabela, tmp_path), experimento)
