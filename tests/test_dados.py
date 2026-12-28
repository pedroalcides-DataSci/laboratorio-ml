import numpy as np
import pandas as pd
import pytest

from laboratorio_ml.motor import dados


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


def test_colunas_sugeridas_ignora_alvo_e_textos_quase_unicos():
    tabela = pd.DataFrame(
        {
            "nome": [f"pessoa {i}" for i in range(50)],
            "cidade": ["A", "B", "C", "D", "E"] * 10,
            "idade": [20 + i % 40 for i in range(50)],
            "alvo": [0, 1] * 25,
        }
    )
    assert dados.analisar_colunas(tabela, "alvo")["sugeridas"] == ["cidade", "idade"]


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


def test_colunas_sugeridas_deixa_de_fora_a_copia_do_alvo_em_outra_forma():
    tabela = _tabela_com_copia_do_alvo()
    # "linha" é um contador.
    assert dados.analisar_colunas(tabela, "alvo")["sugeridas"] == ["util"]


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


def _tabela_de_cancelamento(linhas=500):
    """Quem cancela (20%) é o único que tem motivo; o resto da tabela é sem relação."""
    azar = np.random.default_rng(5)
    cancelou = azar.random(linhas) < 0.2
    return pd.DataFrame(
        {
            "tempo_de_casa": azar.normal(size=linhas),
            "motivo": np.where(cancelou, "preco", None),
            "cancelamento": np.where(cancelou, "cancelou", "ficou"),
        }
    )


def test_coluna_so_preenchida_para_uma_classe_e_vazamento_pelo_vazio():
    tabela = _tabela_de_cancelamento()
    colunas = ["tempo_de_casa", "motivo"]
    assert dados.achar_colunas_com_vazio_suspeito(tabela, "cancelamento", colunas) == [
        "motivo"
    ]
    assert dados.analisar_colunas(tabela, "cancelamento")["sugeridas"] == [
        "tempo_de_casa"
    ]


def test_vazios_ao_acaso_nao_sao_vazamento_nem_com_classe_muito_rara():
    azar = np.random.default_rng(6)
    linhas = 600
    tabela = pd.DataFrame(
        {
            "renda": np.where(
                azar.random(linhas) < 0.15, np.nan, azar.normal(size=linhas)
            ),
            "alvo": np.where(azar.random(linhas) < 0.03, "raro", "comum"),
        }
    )
    assert dados.achar_colunas_com_vazio_suspeito(tabela, "alvo", ["renda"]) == []


def test_vazio_nao_e_suspeito_em_regressao():
    tabela = pd.DataFrame(
        {"andar": [None, 2.0] * 30, "preco": np.linspace(100, 900, 60)}
    )
    assert dados.achar_colunas_com_vazio_suspeito(tabela, "preco", ["andar"]) == []


def test_copia_de_texto_com_um_pouco_de_ruido_e_achada_mas_nao_com_muito():
    alvo = np.array(["a", "b", "c"] * 100)
    quase_copia = alvo.copy()
    quase_copia[[0, 1, 2, 3]] = "c"  # 4 erros em 300 linhas (1,3%)
    muito_ruidosa = alvo.copy()
    muito_ruidosa[::2] = "a"  # cerca de um terço das linhas erradas
    tabela = pd.DataFrame(
        {"alvo": alvo, "quase_copia": quase_copia, "muito_ruidosa": muito_ruidosa}
    )
    assert dados.achar_colunas_copia_do_alvo(
        tabela, "alvo", ["quase_copia", "muito_ruidosa"]
    ) == ["quase_copia"]


def test_identificador_numerico_em_sequencia_ou_com_nome_de_id_e_achado():
    azar = np.random.default_rng(7)
    tabela = pd.DataFrame(
        {
            "contador": range(1, 201),
            "embaralhado": azar.permutation(200),
            "id_cliente": azar.choice(10**6, size=200, replace=False) + 10**6,
            "idade": 20 + azar.integers(0, 40, size=200),
            "preco": azar.normal(size=200),
            "alvo": ["a", "b"] * 100,
        }
    )
    colunas = [c for c in tabela.columns if c != "alvo"]
    assert dados.achar_colunas_identificador(tabela, colunas) == [
        "contador",
        "embaralhado",
        "id_cliente",
    ]
    assert dados.analisar_colunas(tabela, "alvo")["sugeridas"] == ["idade", "preco"]


def test_identificador_ignora_acento_e_pequenas_tabelas():
    codigo = pd.Series([1000 + 7 * i for i in range(20)], name="Código")
    assert dados.achar_colunas_identificador(codigo.to_frame(), ["Código"]) == [
        "Código"
    ]
    pequena = pd.DataFrame({"id": range(5)})
    assert dados.achar_colunas_identificador(pequena, ["id"]) == []


def test_contar_linhas_repetidas_so_conta_linhas_identicas_em_tudo():
    tabela = pd.DataFrame(
        {"x": [1, 1, 1, 2], "y": [5, 5, 6, 7], "alvo": ["a", "a", "a", "b"]}
    )
    assert dados.contar_linhas_repetidas(tabela) == 1
    assert dados.contar_linhas_repetidas(tabela.drop_duplicates()) == 0


def test_numeros_com_ponto_de_milhar_viram_numeros_sem_estragar_o_decimal():
    tabela = dados.ler_csv(b"a;b;c\n1.234,5;1.5;1.234\n7;2.25;5.678", ";", ",")
    assert tabela["a"].tolist() == [1234.5, 7.0]
    assert tabela["b"].tolist() == ["1.5", "2.25"]  # sem vírgula não vira 15
    # com vírgula como decimal, o ponto só pode ser milhar
    assert tabela["c"].tolist() == [1234, 5678]


def test_decimal_detectado_e_virgula_mesmo_com_milhar():
    conteudo = b"x;y\n1.234,50;a\n2.000,00;b\n3.100,25;c"
    assert dados.detectar_decimal_csv(conteudo, ";") == ","


def test_precos_com_milhar_e_sem_virgula_nao_viram_decimais_no_modo_automatico():
    conteudo = b"produto;preco\na;1.500\nb;12.000\nc;2.350\nd;980\n"
    assert dados.detectar_decimal_csv(conteudo, ";") == ","
    tabela = dados.ler_csv(conteudo, ";", ",")
    assert tabela["preco"].tolist() == [1500, 12000, 2350, 980]
    mudancas = dados.listar_mudancas_da_leitura(conteudo, ";", ",")
    assert "preco" in " ".join(mudancas) and "milhar" in " ".join(mudancas)


def test_decimal_com_ponto_continua_sendo_achado_se_outra_coluna_prova():
    conteudo = b"a;b\n1.500;0.5\n2.350;1.25\n"
    assert dados.detectar_decimal_csv(conteudo, ";") == "."


def test_zero_ponto_tres_casas_e_decimal_e_nao_milhar():
    assert dados.detectar_decimal_csv(b"a;b\n0.500;1\n0.250;2\n", ";") == "."
    tabela = dados.ler_csv(b"a;b\n0.500;1\n1.500;2\n", ";", ",")
    assert tabela["a"].tolist() == ["0.500", "1.500"]  # mistura: não adivinha


def test_nomes_com_espaco_nas_pontas_sao_limpos_mas_sem_criar_repetidos():
    tabela = dados.ler_csv(b" idade ;valor\n1;2", ";", ",")
    assert tabela.columns.tolist() == ["idade", "valor"]
    tabela = dados.ler_csv(b"a; a\n1;2", ";", ",")
    assert tabela.columns.tolist() == ["a", " a"]


def test_listar_mudancas_da_leitura_conta_o_que_mudou():
    conteudo = b" cidade;a;a;preco\nNA;1;2;1.234,5\nNone;3;4;7\n;5;6;8"
    mudancas = dados.listar_mudancas_da_leitura(conteudo, ";", ",")
    texto = " | ".join(mudancas)
    assert "cidade (2)" in texto  # o vazio de verdade não conta
    assert '"a" aparece 2 vezes' in texto
    assert '"cidade"' in texto and "espaços" in texto
    assert "preco" in texto and "milhar" in texto


def test_csv_comum_nao_tem_mudancas_para_listar():
    conteudo = b"cidade;preco\nA;1,5\n;2"
    assert dados.listar_mudancas_da_leitura(conteudo, ";", ",") == []


@pytest.mark.parametrize(
    "linhas",
    ["1;2;x;\n3;4;y;\n", "1;2;x;;\n3;4;y;;\n", "1;2;x;\n3;4;y\n"],
    ids=["um_a_mais", "dois_a_mais", "so_na_primeira_linha"],
)
def test_separador_sobrando_no_fim_das_linhas_nao_troca_os_nomes(linhas):
    conteudo = ("idade;renda;comprou\n" + linhas).encode()
    tabela = dados.ler_csv(conteudo, ";", ",")
    assert tabela.to_dict("list") == {
        "idade": [1, 3],
        "renda": [2, 4],
        "comprou": ["x", "y"],
    }
    assert "sobravam" in " ".join(dados.listar_mudancas_da_leitura(conteudo, ";", ","))


def test_primeira_coluna_sem_nome_no_cabecalho_e_o_nome_da_linha():
    conteudo = b"idade;renda\nana;1;2\nbia;3;4\n"  # o programa R grava assim
    tabela = dados.ler_csv(conteudo, ";", ",")
    assert tabela.to_dict("list") == {"idade": [1, 3], "renda": [2, 4]}
    assert tabela.index.tolist() == [0, 1]
    mudancas = dados.listar_mudancas_da_leitura(conteudo, ";", ",")
    assert "nome de cada linha" in " ".join(mudancas)


def test_linhas_com_mais_valores_do_que_nomes_geram_erro_claro():
    conteudo = b"Relatorio;2026\nidade;renda;gasto;comprou\n1;2;3;x\n"
    with pytest.raises(dados.ErroLaboratorio, match="2 nomes.*4 valores"):
        dados.ler_csv(conteudo, ";", ",")


def test_arquivo_grande_com_milhar_so_no_fim_nao_perde_numeros():
    # O pandas lia em pedaços: o começo virava número e o fim, texto.
    valores = [i % 1000 for i in range(90_000)] + [1000 + i for i in range(10_000)]
    resto = ";7,5" * 10
    escritos = [f"{valor:,}".replace(",", ".") for valor in valores]
    linhas = "\n".join(escrito + resto for escrito in escritos)
    nomes = ";".join(["vendas", *(f"c{i}" for i in range(10))])
    tabela = dados.ler_csv(f"{nomes}\n{linhas}\n".encode(), ";", ",")
    assert tabela["vendas"].tolist() == valores


def test_colunas_de_texto_ficam_como_estao_no_arquivo():
    conteudo = b"codigo ;valor\n01;1.500\n;2.000\n"
    tabela = dados.ler_csv(conteudo, ";", ",", colunas_de_texto=("codigo",))
    assert tabela["codigo"].iloc[0] == "01" and tabela["codigo"].isna().tolist()[1]
    assert tabela["valor"].tolist() == [1500, 2000]
    como_texto = dados.ler_csv(conteudo, ";", ",", colunas_de_texto=("valor",))
    assert como_texto["valor"].tolist() == ["1.500", "2.000"]


def _linhas_numeradas(quantas: int) -> list[str]:
    return [f"{i};{i * 2};t{i % 3};{'s' if i % 2 else 'n'}" for i in range(quantas)]


@pytest.mark.parametrize(("segunda", "engolidas"), [(60, 50), (11, 1)])
def test_aspas_abertas_que_engolem_linhas_geram_aviso(segunda, engolidas):
    linhas = _linhas_numeradas(80)
    for posicao in (10, segunda):
        linhas[posicao] = f'{posicao};0;"abc;s'
    conteudo = "\n".join(["a;b;c;d", *linhas]).encode()
    assert len(dados.ler_csv(conteudo, ";", ",")) == 80 - engolidas
    (aviso,) = dados.listar_mudancas_da_leitura(conteudo, ";", ",")
    assert f"{engolidas} linha(s)" in aviso and "aspa" in aviso


def test_texto_de_varias_linhas_entre_aspas_nao_gera_aviso():
    linhas = _linhas_numeradas(20)
    linhas[3] = '3;6;"bom dia\ntudo; certo\nate logo";s'
    conteudo = "\n".join(["a;b;c;d", *linhas]).encode()
    assert dados.listar_mudancas_da_leitura(conteudo, ";", ",") == []


def test_inteiros_gigantes_sao_lidos_como_texto():
    chave = "0" + "35" * 21 + "7"  # 44 algarismos, como a chave de uma nota fiscal
    conteudo = f"chave;valor\n{chave};1,5\n;2,5\n".encode()
    tabela = dados.ler_csv(conteudo, ";", ",")
    assert tabela["chave"].iloc[0] == chave  # o zero da frente continua
    assert pd.isna(tabela["chave"].iloc[1])
    assert tabela["valor"].tolist() == [1.5, 2.5]


@pytest.mark.parametrize("quebra", ["\r", "\r\n", "\n"])
def test_qualquer_quebra_de_linha_e_aceita(quebra):
    conteudo = quebra.join(["a;b", "1,5;x", "2,5;y", ""]).encode()
    separador = dados.detectar_separador_csv(conteudo)
    tabela = dados.ler_csv(conteudo, separador, ",")
    assert tabela.to_dict("list") == {"a": [1.5, 2.5], "b": ["x", "y"]}
    assert dados.listar_mudancas_da_leitura(conteudo, separador, ",") == []


def test_celula_com_texto_enorme_e_lida():
    conteudo = f"a;b\n1;{'x' * 200_000}\n2;y\n".encode()
    assert dados.ler_csv(conteudo, ";", ",").shape == (2, 2)


@pytest.mark.parametrize("codificacao", ["utf-16", "utf-8", "utf-8-sig", "cp1252"])
@pytest.mark.parametrize("primeira", ["", "sep=;\n", '"sep=;"\r\n', "SEP=;\n"])
def test_utf16_e_linha_do_separador_nao_estragam_a_tabela(codificacao, primeira):
    texto = primeira + "região;preço\nSão Paulo;1,5\nBelém;2,5\n"
    conteudo = texto.encode(codificacao)
    separador = dados.detectar_separador_csv(conteudo)
    decimal = dados.detectar_decimal_csv(conteudo, separador)
    tabela = dados.ler_csv(conteudo, separador, decimal)
    assert tabela.to_dict("list") == {
        "região": ["São Paulo", "Belém"],
        "preço": [1.5, 2.5],
    }
    assert dados.listar_mudancas_da_leitura(conteudo, separador, decimal) == []


def test_utf16_grande_tem_o_formato_descoberto_pela_amostra():
    conteudo = ("a\tb\n" + "1,5\tx\n" * 20_000).encode("utf-16")
    assert len(conteudo) > dados.AMOSTRA_CSV_BYTES
    assert dados.detectar_separador_csv(conteudo) == "\t"
    assert dados.detectar_decimal_csv(conteudo, "\t") == ","


@pytest.mark.parametrize(
    ("conteudo", "trecho"),
    [
        (b"PK\x03\x04" + bytes(range(256)) * 20, "planilha do Excel"),
        (b"\xd0\xcf\x11\xe0" + bytes(range(256)) * 20, "planilha do Excel"),
        (b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 20, "não é texto"),
        (b"%PDF-1.7\na;b\n1;2\n3;4\n", "não é texto"),
        ("a;b\n1;2\n".encode("utf-16-le"), "não é texto"),  # sem a marca do UTF-16
    ],
    ids=["xlsx", "xls", "imagem", "pdf", "utf16_sem_marca"],
)
def test_arquivo_de_outro_tipo_gera_erro_claro(conteudo, trecho):
    separador = dados.detectar_separador_csv(conteudo)
    decimal = dados.detectar_decimal_csv(conteudo, separador)
    with pytest.raises(dados.ErroLaboratorio, match=trecho):
        dados.ler_csv(conteudo, separador, decimal)


def test_analise_diz_quais_textos_tem_valores_demais_e_da_um_exemplo():
    tabela = pd.DataFrame(
        {
            "idade": [*(f"{i},5" for i in range(29)), "Total"],
            "peso": [f"{i}.5" for i in range(30)],
            "frase": ["x" * 50 + str(i) for i in range(30)],
            "util": [1, 2, 3] * 10,
            "alvo": ["a", "b"] * 15,
        }
    )
    analise = dados.analisar_colunas(tabela, "alvo")
    assert analise["sugeridas"] == ["util"]
    assert analise["variadas"] == {
        "idade": "Total",
        "peso": "0.5",
        "frase": "x" * dados.MAIOR_EXEMPLO_DE_TEXTO + "…",
    }


@pytest.mark.parametrize(
    "conteudo",
    [b"a;b;\n1;x;\n2;y;\n", b"a;b;;\n1;x;;\n2;y;;\n", b"a;b; \n1;x;\n2;y;NA\n"],
    ids=["uma", "duas", "nome_so_com_espaco"],
)
def test_coluna_sem_nome_e_vazia_sai_da_tabela_com_aviso(conteudo):
    tabela = dados.ler_csv(conteudo, ";", ",")
    assert tabela.to_dict("list") == {"a": [1, 2], "b": ["x", "y"]}
    mudancas = dados.listar_mudancas_da_leitura(conteudo, ";", ",")
    assert "sem nome e sem nenhum valor" in mudancas[0]
    assert not any("aparece" in mudanca for mudanca in mudancas)


@pytest.mark.parametrize(
    ("cabecalho", "nomes"),
    [
        ("a; ;b", ["a", "coluna_2", "b"]),
        (" ;  ;b", ["coluna_1", "coluna_2", "b"]),
        (" ; ;b", ["coluna_1", "coluna_2", "b"]),
        ("coluna_2; ;b", ["coluna_2", "coluna_2_", "b"]),
    ],
)
def test_nome_so_com_espacos_vira_a_posicao_da_coluna(cabecalho, nomes):
    conteudo = f"{cabecalho}\n1;01;x\n2;{'7' * 44};y\n".encode()  # um código gigante
    tabela = dados.ler_csv(conteudo, ";", ",")
    assert tabela.columns.tolist() == nomes
    assert tabela[nomes[1]].tolist() == ["01", "7" * 44]
    frases = dados.listar_mudancas_da_leitura(conteudo, ";", ",")
    assert all("só espaços no nome" in frase for frase in frases)
    assert len(frases) == cabecalho.split(";").count(" ") + cabecalho.count("  ")


def test_coluna_sem_nome_com_valores_continua_na_tabela():
    conteudo = b"a;b;\n1;x;\n2;y;9\n"
    assert dados.ler_csv(conteudo, ";", ",").shape == (2, 3)
    assert dados.listar_mudancas_da_leitura(conteudo, ";", ",") == []


@pytest.mark.parametrize(
    ("conteudo", "decimal", "valores"),
    [
        (b'a,b\n"0,5",x\n"1,25",y\n2,z\n', ",", [0.5, 1.25, 2.0]),
        (b'a,b\n"1.234,5",x\n"0,5",y\n', ",", [1234.5, 0.5]),
        (b'a,b\n0.5,"x, y"\n1.5,"1,2"\n2.5,z\n', ".", [0.5, 1.5, 2.5]),
        (b'a,b\n"1,234",x\n"5,678",y\n', ".", ["1,234", "5,678"]),  # ambíguo
    ],
    ids=["entre_aspas", "com_milhar", "ponto", "milhar_americano"],
)
def test_decimal_com_virgula_entre_aspas_num_csv_separado_por_virgula(
    conteudo, decimal, valores
):
    assert dados.detectar_separador_csv(conteudo) == ","
    assert dados.detectar_decimal_csv(conteudo, ",") == decimal
    assert dados.ler_csv(conteudo, ",", decimal)["a"].tolist() == valores
