import numpy as np
import pandas as pd

from laboratorio_ml.tela import exportacao


def test_valores_que_o_excel_leria_como_formula_ganham_apostrofo():
    tabela = pd.DataFrame({"texto": ["=1+1", "+2", "-3 anos", "@soma", "ok", "a=b"]})
    protegida = exportacao.neutralizar_formulas(tabela)
    assert protegida["texto"].tolist() == [
        "'=1+1",
        "'+2",
        "'-3 anos",
        "'@soma",
        "ok",
        "a=b",
    ]


def test_tabulacao_e_retorno_de_linha_no_comeco_tambem_sao_protegidos():
    tabela = pd.DataFrame({"texto": ["\t=1+1", "\r=2+2", "com\ttab"]})
    protegida = exportacao.neutralizar_formulas(tabela)
    assert protegida["texto"].tolist() == ["'\t=1+1", "'\r=2+2", "com\ttab"]


def test_nomes_de_coluna_tambem_sao_protegidos():
    tabela = pd.DataFrame({'=HYPERLINK("http://x")': [1], "preco": [2], "-saldo": [3]})
    protegida = exportacao.neutralizar_formulas(tabela)
    assert list(protegida.columns) == ['\'=HYPERLINK("http://x")', "preco", "'-saldo"]


def test_numeros_negativos_nao_viram_texto_e_a_tabela_original_nao_muda():
    tabela = pd.DataFrame({"n": [-1.5, 2.0], "t": ["=a", "b"], "i": [-1, 5]})
    protegida = exportacao.neutralizar_formulas(tabela)
    assert protegida["n"].tolist() == [-1.5, 2.0]
    assert protegida["i"].tolist() == [-1, 5]
    assert tabela["t"].tolist() == ["=a", "b"]  # a original continua igual


def test_coluna_com_tipos_misturados_e_vazios_nao_quebra():
    tabela = pd.DataFrame(
        {"misto": pd.Series(["=x", 3, None, np.nan, "ok"], dtype=object)}
    )
    protegida = exportacao.neutralizar_formulas(tabela)
    assert protegida["misto"].tolist()[0] == "'=x"
    assert protegida["misto"].tolist()[1] == 3
    assert protegida["misto"].tolist()[4] == "ok"


def test_nomes_de_coluna_repetidos_nao_quebram():
    tabela = pd.DataFrame([["=a", "b"]], columns=["x", "x"])
    protegida = exportacao.neutralizar_formulas(tabela)
    assert protegida.iloc[0].tolist() == ["'=a", "b"]


def test_csv_para_excel_sai_protegido_no_cabecalho_e_nos_valores():
    tabela = pd.DataFrame({"=cabecalho": ["=1+1", "normal"], "n": [1.5, 2.0]})
    texto = exportacao.montar_csv_para_excel(tabela).decode("utf-8-sig")
    linhas = texto.splitlines()
    assert linhas[0] == "'=cabecalho;n"
    assert linhas[1] == "'=1+1;1,5"
    assert linhas[2] == "normal;2,0"


def test_byte_nulo_antes_da_formula_tambem_e_protegido():
    # O Excel ignora o byte nulo (não aparece na tela) e calculava o que vinha depois.
    tabela = pd.DataFrame({"\0=coluna": ["\0=1+1", "\0\0+2", "ok"]})
    protegida = exportacao.neutralizar_formulas(tabela)
    assert list(protegida.columns) == ["'\0=coluna"]
    assert protegida.iloc[:, 0].tolist() == ["'\0=1+1", "'\0\0+2", "ok"]
