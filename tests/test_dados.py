import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import dados, modelos, treino


@pytest.mark.parametrize("nome", dados.EXEMPLOS)
def test_carregar_exemplo_tem_alvo_e_tipo_certo(nome):
    tabela = dados.carregar_exemplo(nome)
    esperado = (
        dados.REGRESSAO
        if nome.startswith(("Demanda de sorvete", "Inventados"))
        else dados.CLASSIFICACAO
    )
    assert len(tabela) > 100
    assert dados.sugerir_tipo_problema(tabela.iloc[:, -1]) == esperado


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
        (b"a;b\n1,5;2\n2,5;3\n", ";", ","),
        (b"a,b\n1.5,2\n2.5,3\n", ",", "."),
        (b"a;b\n1.5;2.5\n3.5;4\n", ";", "."),
        (b"a\tb\n1,5\t2\n2,5\t3\n", "\t", ","),
        (b"a;b\n1;2\n3;4\n", ";", ","),  # sem números quebrados: decimal sem pistas
        (b'"nome, sobrenome";idade\n"Silva, Ana";30\n', ";", ","),
        (b"nome;idade\nAna, Lima;30\nBia;25\n", ";", ","),  # vírgula só em um texto
        ("região;preço\nSul;1,5\n".encode("cp1252"), ";", ","),
        (b"a\n1\n2\n", ";", ","),  # uma coluna só: cai no padrão
        (b"", ";", ","),
    ],
    ids=[
        "ponto_e_virgula",
        "virgula",
        "ponto_e_virgula_com_ponto_decimal",
        "tabulacao",
        "sem_decimais",
        "virgula_dentro_de_aspas",
        "virgula_so_em_um_texto",
        "cp1252",
        "uma_coluna",
        "vazio",
    ],
)
def test_detectar_formato_do_csv(conteudo, separador, decimal):
    achado = dados.detectar_separador_csv(conteudo)
    assert achado == separador
    assert dados.detectar_decimal_csv(conteudo, achado) == decimal


def test_detectar_formato_olha_so_o_comeco_de_um_arquivo_grande():
    conteudo = ("x;y\n" + "1,5;2\n" * 30_000).encode()
    assert len(conteudo) > dados.AMOSTRA_CSV_BYTES
    assert dados.detectar_separador_csv(conteudo) == ";"
    assert dados.detectar_decimal_csv(conteudo, ";") == ","


def test_com_separador_virgula_o_decimal_so_pode_ser_ponto():
    assert dados.detectar_decimal_csv(b"a,b\n1,5,2\n", ",") == "."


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
            "cidade": ["A", "B", "C", "D", "E"] * 10,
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


@pytest.mark.parametrize("nome", dados.EXEMPLOS)
def test_todo_exemplo_tem_descricao_e_alvo_na_ultima_coluna(nome):
    tabela = dados.carregar_exemplo(nome)
    assert dados.DESCRICOES[nome]
    assert tabela.columns[-1] not in {"alvo", "target"}  # nome que diz o que é
    assert tabela.iloc[:, -1].notna().all()
    assert set(dados.DESCRICOES) == set(dados.EXEMPLOS)


@pytest.mark.parametrize("nome", dados.EXEMPLOS)
def test_exemplo_e_sempre_o_mesmo_para_o_historico_reconhecer(nome):
    primeiro = dados.calcular_impressao_digital(dados.carregar_exemplo(nome))
    assert dados.calcular_impressao_digital(dados.carregar_exemplo(nome)) == primeiro


@pytest.mark.parametrize("nome", dados.EXEMPLOS)
def test_exemplo_ensina_algo_modelos_ganham_do_chute(nome):
    tabela = dados.carregar_exemplo(nome)
    alvo = tabela.columns[-1]
    tipo = dados.sugerir_tipo_problema(tabela[alvo])
    nota = "Acurácia" if tipo == dados.CLASSIFICACAO else "R²"
    colunas = dados.sugerir_colunas(tabela, alvo)
    for modelo in (modelos.XGBOOST, modelos.KNN):
        resultado = treino.treinar_modelo(
            tabela,
            alvo,
            colunas,
            tipo,
            modelo,
            modelos.parametros_padrao(modelo),
            0.2,
            42,
        )
        ganho = resultado["notas_teste"][nota] - resultado["notas_referencia"][nota]
        assert ganho > 0.15, (nome, modelo, ganho)


def test_exemplos_de_demanda_tem_texto_e_vazios_para_treinar_a_preparacao():
    lojas = dados.carregar_exemplo("Demanda alta ou baixa (dias de uma loja)")
    assert lojas["dia_da_semana"].nunique() == 7
    assert 0 < lojas["clientes_mil"].isna().sum() < len(lojas) * 0.1
    assert set(lojas["demanda"]) == {"alta", "baixa"}
    sorvete = dados.carregar_exemplo("Demanda de sorvete (vendas por dia)")
    assert (sorvete["vendas"] >= 0).all()
    assert set(sorvete["estacao"]) == {"verão", "outono", "inverno", "primavera"}


def test_exemplos_aposentados_nao_estao_mais_na_lista():
    assert not set(dados.EXEMPLOS_APOSENTADOS) & set(dados.EXEMPLOS)


def _tabela_com_copia_do_alvo():
    alvo = ["a", "b", "c"] * 20
    ruido = np.random.default_rng(0).normal(size=60)
    return pd.DataFrame(
        {
            "util": ruido,
            "alvo": alvo,
            "alvo_codigo": [{"a": 0, "b": 1, "c": 2}[v] for v in alvo],
            "linha": range(60),
        }
    )


def test_sugerir_colunas_deixa_de_fora_a_copia_do_alvo_em_outra_forma():
    tabela = _tabela_com_copia_do_alvo()
    assert dados.sugerir_colunas(tabela, "alvo") == ["util", "linha"]


def test_copia_numerica_do_alvo_e_achada_mas_coluna_independente_nao():
    ruido = np.random.default_rng(1).normal(size=100)
    tabela = pd.DataFrame(
        {"preco": ruido, "preco_em_mil": ruido / 1000 + 0.001, "outra": ruido[::-1]}
    )
    assert dados.achar_colunas_copia_do_alvo(
        tabela, "preco", ["preco_em_mil", "outra"]
    ) == ["preco_em_mil"]


def test_alvo_nunca_e_considerado_copia_de_si_mesmo():
    tabela = _tabela_com_copia_do_alvo()
    assert "alvo" not in dados.achar_colunas_copia_do_alvo(
        tabela, "alvo", ["alvo", "util"]
    )


@pytest.mark.parametrize("nome", list(dados.EXEMPLOS))
def test_nenhum_exemplo_tem_coluna_que_pareca_copia_do_alvo(nome):
    tabela = dados.carregar_exemplo(nome)
    alvo = tabela.columns[-1]
    colunas = [c for c in tabela.columns if c != alvo]
    assert dados.achar_colunas_copia_do_alvo(tabela, alvo, colunas) == []


def test_exemplos_nao_tem_coluna_chamada_alvo_e_os_nomes_sao_diferentes():
    ultimas = [dados.carregar_exemplo(nome).columns[-1] for nome in dados.EXEMPLOS]
    assert "alvo" not in ultimas
    assert len(set(ultimas)) == len(ultimas)


def test_experimento_antigo_de_exemplo_troca_o_nome_alvo_pelo_novo():
    tabela = dados.carregar_exemplo("Wine (tipos de vinho)")
    antigo = {"dados": "Wine (tipos de vinho)", "alvo": "alvo", "colunas": ["ash"]}
    assert dados.traduzir_nome_antigo_do_alvo(antigo, tabela)["alvo"] == "tipo_de_vinho"
    outro = {
        "dados": "Wine (tipos de vinho)",
        "alvo": "ash",
        "colunas": ["alvo", "hue"],
    }
    assert dados.traduzir_nome_antigo_do_alvo(outro, tabela)["colunas"] == [
        "tipo_de_vinho",
        "hue",
    ]
    csv = {"dados": "casas.csv", "alvo": "alvo", "colunas": []}
    assert dados.traduzir_nome_antigo_do_alvo(csv, tabela) == csv
