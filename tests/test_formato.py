import numpy as np
import pandas as pd

from laboratorio_ml.tela import formato


def test_formatar_numero_usa_tres_casas_e_virgula():
    assert formato.formatar_numero(0.95312) == "0,953"
    assert formato.formatar_numero(2) == "2,000"


def test_formatar_diferenca_mostra_o_sinal():
    assert formato.formatar_diferenca(0.1234) == "+0,123"
    assert formato.formatar_diferenca(-0.5) == "-0,500"


def test_formatar_media_e_desvio():
    nota = {"media": 0.912, "desvio": 0.0312}
    assert formato.formatar_media_e_desvio(nota) == "0,912 ± 0,031"


def test_formatar_tamanho_usa_virgula_e_nao_mostra_zero():
    assert formato.formatar_tamanho(143.43) == "143,4 MB"
    assert formato.formatar_tamanho(0.5) == "0,5 MB"
    assert formato.formatar_tamanho(0.02) == "menos de 0,1 MB"
    assert formato.formatar_tamanho(0) == "menos de 0,1 MB"


def test_tabela_de_notas_usa_virgula_e_traco_no_lugar_de_vazio():
    tabela = pd.DataFrame(
        {"Nº": [1, 2], "Nota": [0.95312, np.nan], "Texto": ["a", None]}
    )
    html = formato.estilizar_tabela_de_notas(tabela).to_html()
    assert "0,953" in html
    assert formato.SEM_VALOR in html
    assert "nan" not in html.lower()
    assert "None" not in html


def test_tabela_livre_nao_corta_casas_nem_deixa_zero_sobrando():
    tabela = pd.DataFrame({"preco": [12.3456, 7.0, np.nan], "cidade": ["A", "B", None]})
    html = formato.estilizar_tabela_livre(tabela).to_html()
    assert "12,3456" in html
    assert ">7<" in html  # 7.0 vira "7", sem zeros sobrando
    assert "7,0" not in html
    assert formato.SEM_VALOR in html
    assert "nan" not in html.lower()
    assert "None" not in html
