import pandas as pd
import pytest

from laboratorio_ml.motor import dados


@pytest.mark.parametrize("nome", dados.EXEMPLOS)
def test_carregar_exemplo_tem_alvo_e_tipo_certo(nome):
    tabela = dados.carregar_exemplo(nome)
    esperado = (
        dados.REGRESSAO
        if nome.startswith(("Diabetes", "Inventados"))
        else dados.CLASSIFICACAO
    )
    assert len(tabela) > 100
    assert dados.sugerir_tipo_problema(tabela["alvo"]) == esperado


def test_ler_csv_brasileiro():
    conteudo = "cidade;preço\nSão Paulo;1,5\nBelém;2,5\n".encode("cp1252")
    tabela = dados.ler_csv(conteudo, ";", ",")
    assert tabela["preço"].tolist() == [1.5, 2.5]
    assert tabela["cidade"].tolist() == ["São Paulo", "Belém"]


def test_ler_csv_com_marca_do_excel_no_inicio():
    tabela = dados.ler_csv("a,b\n1,2\n".encode("utf-8-sig"), ",", ".")
    assert tabela.columns.tolist() == ["a", "b"]


@pytest.mark.parametrize(
    ("conteudo", "separador", "decimal"),
    [
        (b"", ",", "."),
        (b"a,b\n", ",", "."),
        (b"a;b\n1;2\n", ",", "."),
        (b"a,b\n1,2\n1,2,3,4\n", ",", "."),
        (b"a,b\n1,2\n", ",", ","),
    ],
    ids=["vazio", "so_cabecalho", "separador_errado", "linha_torta", "simbolos_iguais"],
)
def test_ler_csv_com_problema_gera_erro_claro(conteudo, separador, decimal):
    with pytest.raises(dados.ErroLaboratorio):
        dados.ler_csv(conteudo, separador, decimal)


@pytest.mark.parametrize(
    ("valores", "esperado"),
    [
        (["sim", "não", None], dados.CLASSIFICACAO),
        ([True, False, True], dados.CLASSIFICACAO),
        ([0, 1, None], dados.CLASSIFICACAO),
        (list(range(50)), dados.REGRESSAO),
        ([1.5, 2.5, 1.5], dados.REGRESSAO),
    ],
)
def test_sugerir_tipo_problema(valores, esperado):
    assert dados.sugerir_tipo_problema(pd.Series(valores)) == esperado


def test_sugerir_colunas_ignora_alvo_e_textos_quase_unicos():
    tabela = pd.DataFrame(
        {
            "nome": [f"pessoa {i}" for i in range(50)],
            "cidade": ["A", "B"] * 25,
            "idade": range(50),
            "alvo": [0, 1] * 25,
        }
    )
    assert dados.sugerir_colunas(tabela, "alvo") == ["cidade", "idade"]


def test_impressao_digital_nao_depende_do_separador_do_csv():
    tabela_a = dados.ler_csv(b"x;y\n1,5;a\n2,5;b", ";", ",")
    tabela_b = dados.ler_csv(b"x,y\n1.5,a\n2.5,b", ",", ".")
    assert dados.calcular_impressao_digital(tabela_a) == (
        dados.calcular_impressao_digital(tabela_b)
    )


def test_impressao_digital_muda_quando_um_valor_muda():
    tabela = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    alterada = tabela.assign(x=[1, 2, 4])
    renomeada = tabela.rename(columns={"x": "z"})
    codigo = dados.calcular_impressao_digital(tabela)
    assert len(codigo) == 8
    assert codigo != dados.calcular_impressao_digital(alterada)
    assert codigo != dados.calcular_impressao_digital(renomeada)
