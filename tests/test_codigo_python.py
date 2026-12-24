"""O script gerado roda de verdade e dá as mesmas notas do app."""

import runpy

import numpy as np
import pandas as pd
import pytest

from laboratorio_ml import config
from laboratorio_ml.motor import codigo_python, historico, modelos, preparacao, treino
from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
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
