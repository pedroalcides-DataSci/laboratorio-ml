import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor.reguas import escrever_resposta
from laboratorio_ml.tela import formato


def test_formatar_numero_usa_tres_casas_e_virgula():
    assert formato.formatar_numero(0.95312) == "0,953"
    assert formato.formatar_numero(2) == "2,000"


def test_formatar_diferenca_mostra_o_sinal():
    assert formato.formatar_diferenca(0.1234) == "+0,123"
    assert formato.formatar_diferenca(-0.5) == "-0,500"


def test_formatar_porcentagem_tira_zeros_e_usa_virgula():
    assert formato.formatar_porcentagem(0.2) == "20%"
    assert formato.formatar_porcentagem(0.125) == "12,5%"
    assert formato.formatar_porcentagem(0.1) == "10%"


def test_formatar_valor_de_configuracao_so_mexe_nos_decimais():
    assert formato.formatar_valor_de_configuracao(0.25) == "0,25"
    assert formato.formatar_valor_de_configuracao(100) == "100"
    assert formato.formatar_valor_de_configuracao("raiz quadrada") == "raiz quadrada"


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
        {"Nº": [1, 2], "Nota": [0.95312, np.nan], "Texto": ["a", "b"]}
    )
    pronta = formato.formatar_tabela_de_notas(tabela)
    assert pronta["Nota"].tolist() == ["0,953", formato.SEM_VALOR]
    assert pronta["Nº"].tolist() == [1, 2]  # inteiros e textos ficam como estão
    assert pronta["Texto"].tolist() == ["a", "b"]
    assert tabela["Nota"].isna().tolist() == [False, True]  # a original não muda


def test_tabela_livre_nao_corta_casas_nem_deixa_zero_sobrando():
    tabela = pd.DataFrame({"preco": [12.3456, 7.0, np.nan], "cidade": ["A", "B", None]})
    pronta = formato.formatar_tabela_livre(tabela)
    assert pronta["preco"].tolist() == ["12,3456", "7", formato.SEM_VALOR]
    assert pronta["cidade"].tolist() == ["A", "B", formato.SEM_VALOR]


def test_alinhar_numeros_a_direita_pega_so_as_colunas_com_casas():
    tabela = pd.DataFrame({"nota": [0.5, 1.5], "n": [1, 2], "texto": ["a", "b"]})
    configuracao = formato.alinhar_numeros_a_direita(tabela, colunas_extras=("aviso",))
    assert set(configuracao) == {"nota", "aviso"}
    assert configuracao["nota"]["alignment"] == "right"


def test_tabela_com_casas_iguais_usa_as_mesmas_casas_em_cada_coluna():
    tabela = pd.DataFrame(
        {
            "renda": [6135.29, 3603.4, np.nan],
            "idade": [32, 56, 45],
            "taxa": [1.0, 2.0, 3.0],
        }
    )
    pronta = formato.formatar_tabela_com_casas_iguais(tabela)
    assert pronta["renda"].tolist() == ["6.135,29", "3.603,40", formato.SEM_VALOR]
    assert pronta["taxa"].tolist() == ["1", "2", "3"]  # sem casas, sem ",0" sobrando
    assert pronta["idade"].tolist() == [32, 56, 45]  # inteiros ficam como estão


def test_tabela_livre_poe_milhar_so_em_colunas_com_casas_decimais():
    tabela = pd.DataFrame(
        {
            "renda": [6135.29, 250000.5, np.nan],
            "ano": [2024.0, 2025.0, np.nan],  # inteiros: não pode virar "2.024"
        }
    )
    pronta = formato.formatar_tabela_livre(tabela)
    assert pronta["renda"].tolist() == ["6.135,29", "250.000,5", formato.SEM_VALOR]
    assert pronta["ano"].tolist() == ["2024", "2025", formato.SEM_VALOR]


def test_tabela_com_casas_iguais_tambem_poe_milhar_so_com_casas():
    tabela = pd.DataFrame({"renda": [6135.29, 250000.0], "codigo": [10234.0, 10235.0]})
    pronta = formato.formatar_tabela_com_casas_iguais(tabela)
    assert pronta["renda"].tolist() == ["6.135,29", "250.000,00"]
    assert pronta["codigo"].tolist() == ["10234", "10235"]


@pytest.mark.parametrize(
    ("segundos", "texto"),
    [
        (0.001, "menos de 0,01 s"),
        (0.354, "0,35 s"),
        (12.44, "12,4 s"),
        (125.2, "2 min 05 s"),
    ],
)
def test_formatar_duracao(segundos, texto):
    assert formato.formatar_duracao(segundos) == texto


@pytest.mark.parametrize(
    ("resposta", "texto"),
    [
        ("não", '"não"'),
        (1234567.84, "1.234.567,8"),
        (25.3456, "25,35"),
        (0.5, "0,5"),
        (0.00003417, "0,00003417"),
        (-0.0, "0"),
    ],
)
def test_formatar_resposta_de_uma_regua(resposta, texto):
    assert escrever_resposta(resposta) == texto


def test_formatar_numero_quase_zero_nao_mostra_menos_zero():
    assert formato.formatar_numero(-0.00001) == "0,000"


@pytest.mark.parametrize(
    ("nome", "protegido"),
    [
        ("_baixo_ [ver](x)", r"\_baixo\_ \[ver\](x)"),
        ("R$ 1.000 a R$ 2.000", r"R\$ 1.000 a R\$ 2.000"),
        (":red[a] 10:30", r"\:red\[a\] 10\:30"),
        ("linha\n# título", "linha # título"),
        ("não: sim (30%)", "não: sim (30%)"),
    ],
)
def test_proteger_markdown_escapa_so_o_que_vira_formatacao(nome, protegido):
    assert formato.proteger_markdown(nome) == protegido
