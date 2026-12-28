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


def test_notas_grandes_tem_ponto_de_milhar():
    assert formato.formatar_numero(31068423.303) == "31.068.423,303"
    assert formato.formatar_diferenca(-1234.5) == "-1.234,500"


@pytest.mark.parametrize(
    ("nome", "chute", "casas"),
    [
        ("MAE", 5.2, 3),
        ("MAE", 0.0, 3),
        ("MAE", None, 3),
        ("RMSE", 0.0000412, 7),
        ("MAE", 1e-300, 20),
        ("R²", -0.00001, 3),
        ("F1", 0.01, 3),
    ],
)
def test_casas_da_nota_so_crescem_no_erro_de_um_alvo_muito_pequeno(nome, chute, casas):
    assert formato.casas_da_nota(nome, chute) == casas


def test_tabela_livre_escreve_numero_pequeno_por_extenso():
    tabela = pd.DataFrame({"peso": [0.00003417, 0.5, -0.000002]})
    pronta = formato.formatar_tabela_livre(tabela)["peso"].tolist()
    assert pronta == ["0,00003417", "0,5", "-0,000002"]


def test_tabela_de_notas_arredondadas_mostra_as_casas_que_cada_nota_tem():
    tabela = pd.DataFrame({"MAE": [0.0000341, 5.2, 1234.5, None]})
    pronta = formato.formatar_tabela_de_notas_arredondadas(tabela)["MAE"].tolist()
    assert pronta == ["0,0000341", "5,200", "1.234,500", "—"]


def test_real_e_previsto_tem_ponto_de_milhar_e_poucas_casas():
    tabela = pd.DataFrame(
        {"Real": [1200.0, 417.0], "Previsto": np.float32([1417.2150202, -0.00001])}
    )
    pronta = formato.formatar_real_e_previsto(tabela)
    assert pronta["Real"].tolist() == ["1.200", "417"]
    assert pronta["Previsto"].tolist() == ["1.417,215", "0,000"]


def test_previsoes_muito_pequenas_nao_viram_zero():
    previsto = pd.Series([0.0000312345, 0.000021])
    assert formato.formatar_previsoes(previsto) == ["0,0000312", "0,0000210"]
