import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import exploracao


def test_resumo_mostra_tipo_vazios_e_estatisticas():
    tabela = pd.DataFrame(
        {
            "idade": [10.0, 20.0, 30.0, np.nan],
            "cidade": ["A", "B", "A", None],
            "ativo": [True, False, True, True],
        }
    )
    resumo = exploracao.resumir_colunas(tabela).set_index("Coluna")
    assert resumo.loc["idade", "Tipo"] == "número"
    assert resumo.loc["idade", "% vazios"] == 25.0
    assert resumo.loc["idade", ["Mínimo", "Média", "Máximo"]].tolist() == [10, 20, 30]
    assert resumo.loc["cidade", "Tipo"] == "texto"
    assert resumo.loc["cidade", "Valores diferentes"] == 2
    assert pd.isna(resumo.loc["cidade", "Média"])
    assert resumo.loc["ativo", "Tipo"] == "verdadeiro/falso"
    assert pd.isna(resumo.loc["ativo", "Mínimo"])


def test_resumo_para_a_tela_usa_virgula_e_traco_no_lugar_de_none():
    tabela = pd.DataFrame({"idade": [10.0, 20.5, 31.0], "cidade": ["A", "B", "A"]})
    pronto = exploracao.formatar_resumo(exploracao.resumir_colunas(tabela))
    pronto = pronto.set_index("Coluna")
    assert pronto.loc["idade", "Média"] == "20,5"
    assert pronto.loc["cidade", ["Mínimo", "Média", "Máximo"]].tolist() == ["—"] * 3
    assert "None" not in pronto.to_string()


def test_resumo_para_a_tela_usa_milhar_e_tira_zeros_sobrando():
    tabela = pd.DataFrame(
        {"preco": [179100.0, 4502.13, 1000.0], "taxa": [0.04, 0.5, 5.0]}
    )
    pronto = exploracao.formatar_resumo(exploracao.resumir_colunas(tabela))
    pronto = pronto.set_index("Coluna")
    assert pronto.loc["preco", "Máximo"] == "179.100"
    assert pronto.loc["preco", "Mínimo"] == "1.000"
    assert pronto.loc["preco", "Média"] == "61.534,043"
    assert pronto.loc["taxa", "Mínimo"] == "0,04"
    assert pronto.loc["taxa", "Máximo"] == "5"


def test_resumo_para_a_tela_mostra_vazios_sempre_com_uma_casa_e_virgula():
    tabela = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
    pronto = exploracao.formatar_resumo(exploracao.resumir_colunas(tabela))
    pronto = pronto.set_index("Coluna")
    assert pronto.loc["a", "% vazios"] == "25,0"
    assert pronto.loc["b", "% vazios"] == "0,0"


def test_correlacao_perfeita_e_inversa():
    x = np.arange(10.0)
    tabela = pd.DataFrame({"x": x, "dobro": x * 2, "oposto": -x, "texto": ["a"] * 10})
    correlacao = exploracao.calcular_correlacao(tabela)
    assert correlacao.columns.tolist() == ["x", "dobro", "oposto"]
    assert correlacao.loc["x", "dobro"] == pytest.approx(1)
    assert correlacao.loc["x", "oposto"] == pytest.approx(-1)


def test_correlacao_ignora_verdadeiro_falso_e_precisa_de_duas_colunas():
    tabela = pd.DataFrame({"x": [1.0, 2.0, 3.0], "ativo": [True, False, True]})
    assert exploracao.calcular_correlacao(tabela).empty


def test_correlacao_limita_o_numero_de_colunas(monkeypatch):
    monkeypatch.setattr(exploracao, "MAXIMO_COLUNAS_CORRELACAO", 3)
    tabela = pd.DataFrame(np.random.default_rng(0).normal(size=(20, 6)))
    tabela.columns = [f"c{i}" for i in range(6)]
    assert exploracao.calcular_correlacao(tabela).shape == (3, 3)


def test_contagem_de_classes_ignora_vazios_e_ordena_da_mais_comum():
    contagem = exploracao.contar_classes(pd.Series(["b", "a", "a", None, "a", "b"]))
    assert contagem["Classe"].tolist() == ["a", "b"]
    assert contagem["Exemplos"].tolist() == [3, 2]
    assert contagem["Proporção"].tolist() == pytest.approx([0.6, 0.4])


def test_classes_numericas_viram_texto_para_o_grafico():
    contagem = exploracao.contar_classes(pd.Series([1, 1, 2]))
    assert contagem["Classe"].tolist() == ["1", "2"]
    com_vazio = exploracao.contar_classes(pd.Series([1, 1, 2, None]))
    assert com_vazio["Classe"].tolist() == ["1", "2"]  # e não "1.0" e "2.0"
    quebrados = exploracao.contar_classes(pd.Series([1.5, 1.5, 2, None]))
    assert quebrados["Classe"].tolist() == ["1.5", "2.0"]


@pytest.mark.parametrize(
    ("valores", "desbalanceado"),
    [
        (["a"] * 50 + ["b"] * 50, False),
        (["a"] * 70 + ["b"] * 30, False),
        (["a"] * 75 + ["b"] * 25, True),
        (["a"] * 95 + ["b"] * 5, True),
        # 10 classes equilibradas: cada uma tem só 10%, mas não há desigualdade.
        ([str(i) for i in range(10)] * 10, False),
    ],
)
def test_aviso_de_classes_desiguais_so_quando_ha_desigualdade(valores, desbalanceado):
    contagem = exploracao.contar_classes(pd.Series(valores))
    razao = exploracao.medir_desbalanceamento(contagem)
    assert (razao >= exploracao.LIMITE_DESBALANCEAMENTO) is desbalanceado


def test_uma_classe_so_nao_e_desbalanceada():
    contagem = exploracao.contar_classes(pd.Series(["a"] * 5))
    assert exploracao.medir_desbalanceamento(contagem) == 1.0


def test_resumo_para_a_tela_mostra_numeros_pequenos_e_nunca_menos_zero():
    tabela = pd.DataFrame(
        {
            "residuo": [0.0000628, -0.0000312, 0.00001],
            "simetrica": [-0.1, 0.3, -0.2],  # a média é só sobra de arredondamento
            "misturada": [0.0004, 2.0, 5.0],
        }
    )
    pronto = exploracao.formatar_resumo(exploracao.resumir_colunas(tabela))
    pronto = pronto.set_index("Coluna")[["Mínimo", "Média", "Máximo"]]
    assert pronto.loc["residuo"].tolist() == ["-0,0000312", "0,0000139", "0,0000628"]
    assert pronto.loc["simetrica", "Média"] == "0"
    assert pronto.loc["misturada", "Mínimo"] == "0,0004"


def test_infinito_na_coluna_nao_zera_os_outros_numeros_do_resumo():
    tabela = pd.DataFrame({"a": [5.0, 7.0, np.inf]})
    pronto = exploracao.formatar_resumo(exploracao.resumir_colunas(tabela))
    assert pronto.loc[0, "Mínimo"] == "5"


def test_resumo_para_a_tela_nao_poe_milhar_em_coluna_de_inteiros():
    tabela = pd.DataFrame(
        {
            "ano": [2019, 2020, 2022],
            "ano_com_vazio": [2019.0, None, float("inf")],
            "preco": [2019.0, 2020.5, 2022.0],
        }
    )
    pronto = exploracao.formatar_resumo(exploracao.resumir_colunas(tabela))
    assert pronto["Mínimo"].tolist() == ["2019", "2019", "2.019"]
    assert pronto["Média"].iloc[0] == "2020,333"
    assert pronto["Máximo"].iloc[2] == "2.022"
