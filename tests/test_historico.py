import sqlite3
import threading
from contextlib import closing

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from laboratorio_ml import config
from laboratorio_ml.motor import (
    guardados,
    historico,
    modelos,
    preparacao,
    versoes,
)
from laboratorio_ml.motor.dados import ErroLaboratorio
from laboratorio_ml.tela import pagina_historico

EXPERIMENTO = {
    "dados": "vendas.csv",
    "linhas": 100,
    "colunas": ["preço", "cidade"],
    "alvo": "comprou",
    "tipo_problema": "Classificação",
    "modelo": "XGBoost",
    "parametros": {"numero_arvores": 100, "taxa_aprendizado": 0.1},
    "tamanho_teste": 0.2,
    "semente": 42,
    "notas_treino": {"Acurácia": 1.0},
    "notas_teste": {"Acurácia": 0.9},
}


@pytest.fixture(autouse=True)
def usar_banco_temporario(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "nova" / "teste.db")


def test_varias_abas_abrindo_um_banco_antigo_ao_mesmo_tempo_nao_quebram(
    tmp_path, monkeypatch
):
    abas = 4
    erros = []
    for rodada in range(10):
        caminho = tmp_path / f"antigo_{rodada}.db"
        with closing(sqlite3.connect(caminho)) as conexao:
            conexao.execute(historico.CRIAR_TABELA)  # só as colunas da 1ª versão
        monkeypatch.setattr(config, "CAMINHO_HISTORICO", caminho)
        largada = threading.Barrier(abas)

        def abrir(largada=largada):
            largada.wait()
            try:
                historico.listar_experimentos()
            except sqlite3.Error as erro:
                erros.append(str(erro))

        threads = [threading.Thread(target=abrir) for _ in range(abas)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert erros == []
    with closing(sqlite3.connect(caminho)) as conexao:
        colunas = {
            linha[1] for linha in conexao.execute("PRAGMA table_info(experimentos)")
        }
    assert set(historico.COLUNAS_NOVAS) <= colunas


def test_banco_que_nao_abre_nao_deixa_o_arquivo_preso():
    config.CAMINHO_HISTORICO.parent.mkdir(parents=True)
    config.CAMINHO_HISTORICO.write_bytes(b"isto nao e um banco sqlite" * 50)
    with pytest.raises(sqlite3.DatabaseError) as erro:
        historico.listar_experimentos()
    # Com a conexão esquecida aberta, o Windows não deixa apagar o arquivo.
    config.CAMINHO_HISTORICO.unlink()
    assert erro.value is not None


def test_historico_comeca_vazio():
    assert historico.listar_experimentos() == []


def test_salvar_e_listar_devolve_os_mesmos_valores():
    numero = historico.salvar_experimento(EXPERIMENTO)
    (salvo,) = historico.listar_experimentos()
    assert salvo["id"] == numero
    assert salvo["data_hora"]
    assert {chave: salvo[chave] for chave in EXPERIMENTO} == EXPERIMENTO


def test_listar_mostra_o_mais_novo_primeiro():
    for nome in ["primeiro", "segundo"]:
        historico.salvar_experimento(EXPERIMENTO | {"dados": nome})
    nomes = [experimento["dados"] for experimento in historico.listar_experimentos()]
    assert nomes == ["segundo", "primeiro"]


def test_csv_do_historico_tem_notas_e_detalhes():
    historico.salvar_experimento(EXPERIMENTO)
    csv = pagina_historico.montar_csv(historico.listar_experimentos()).decode(
        "utf-8-sig"
    )
    cabecalho, linha = csv.strip().splitlines()
    assert cabecalho.startswith(
        "Nº;Favorito;Nome;Data;Dados;Impressão;Alvo;Modelo;Busca;Etiquetas;Acurácia (teste)"
    )
    assert "preço, cidade" in linha
    assert "0,9" in linha


def test_banco_antigo_ganha_colunas_novas_sem_perder_experimentos(monkeypatch):
    # Cria um banco no formato antigo, com um experimento já salvo.
    config.CAMINHO_HISTORICO.parent.mkdir(parents=True)
    with closing(sqlite3.connect(config.CAMINHO_HISTORICO)) as conexao, conexao:
        conexao.execute(historico.CRIAR_TABELA)
        conexao.execute(
            historico._montar_insercao(historico.COLUNAS_BASE),
            {
                **EXPERIMENTO,
                "data_hora": "2026-01-01 10:00:00",
                "colunas": '["a"]',
                "parametros": "{}",
                "notas_treino": "{}",
                "notas_teste": "{}",
            },
        )

    monkeypatch.setattr(
        historico,
        "COLUNAS_NOVAS",
        historico.COLUNAS_NOVAS | {"extra": "TEXT NOT NULL DEFAULT 'padrao'"},
    )
    (antigo,) = historico.listar_experimentos()
    assert antigo["dados"] == "vendas.csv"
    assert antigo["extra"] == "padrao"

    historico.salvar_experimento(EXPERIMENTO | {"extra": "novo"})
    assert [e["extra"] for e in historico.listar_experimentos()] == ["novo", "padrao"]


def test_salvar_coluna_desconhecida_gera_erro():
    with pytest.raises(ValueError, match="desconhecidas"):
        historico.salvar_experimento(EXPERIMENTO | {"inventada": 1})


def test_aviso_quando_o_mesmo_nome_de_dados_tem_conteudos_diferentes():
    for codigo in ["aaaaaaaa", "bbbbbbbb"]:
        historico.salvar_experimento(EXPERIMENTO | {"impressao_digital": codigo})
    historico.salvar_experimento(EXPERIMENTO | {"dados": "outro.csv"})
    experimentos = historico.listar_experimentos()
    assert pagina_historico.encontrar_dados_alterados(experimentos) == ["vendas.csv"]


def test_experimento_antigo_sem_impressao_nao_gera_aviso():
    historico.salvar_experimento(EXPERIMENTO)
    historico.salvar_experimento(EXPERIMENTO | {"impressao_digital": "aaaaaaaa"})
    experimentos = historico.listar_experimentos()
    assert pagina_historico.encontrar_dados_alterados(experimentos) == []


def test_validacao_cruzada_volta_do_banco_e_aparece_no_csv():
    validacao = {"notas_modelo": {"Acurácia": {"media": 0.912, "desvio": 0.031}}}
    historico.salvar_experimento(EXPERIMENTO | {"validacao": validacao})
    (salvo,) = historico.listar_experimentos()
    assert salvo["validacao"] == validacao
    assert pagina_historico.formatar_validacao(salvo) == "Acurácia 0,912 ± 0,031"
    csv = pagina_historico.montar_csv([salvo]).decode("utf-8-sig")
    assert "Acurácia 0,912 ± 0,031" in csv


def test_csv_baixado_nao_deixa_o_excel_ler_texto_como_formula():
    historico.salvar_experimento(
        EXPERIMENTO | {"dados": '=HYPERLINK("http://x")', "alvo": "@soma"}
    )
    csv = pagina_historico.montar_csv(historico.listar_experimentos()).decode(
        "utf-8-sig"
    )
    assert "'=HYPERLINK" in csv
    assert "'@soma" in csv
    assert ";=HYPERLINK" not in csv


def test_experimento_sem_preparacao_volta_com_o_padrao_antigo():
    historico.salvar_experimento(EXPERIMENTO)
    (antigo,) = historico.listar_experimentos()
    assert antigo["preparacao"] == preparacao.PADRAO_ANTIGO


def test_experimento_sem_divisao_volta_como_sorteio():
    numero = historico.salvar_experimento(EXPERIMENTO)
    assert historico.buscar_experimento(numero)["divisao"] == {"modo": "sorteio"}


def test_divisao_pelo_tempo_e_salva_e_volta_do_banco():
    divisao = {"modo": "tempo", "coluna": "data"}
    numero = historico.salvar_experimento({**EXPERIMENTO, "divisao": divisao})
    assert historico.buscar_experimento(numero)["divisao"] == divisao


def test_preparacao_escolhida_e_salva_e_aparece_na_configuracao():
    escolha = preparacao.PADRAO_NOVO | {"escala": "zero_a_um"}
    historico.salvar_experimento(EXPERIMENTO | {"preparacao": escolha})
    (salvo,) = historico.listar_experimentos()
    assert salvo["preparacao"] == escolha
    configuracao = pagina_historico.montar_configuracao(salvo)
    assert configuracao["Escala dos números"] == "De 0 a 1"
    assert configuracao["Números vazios"] == "Preencher com a mediana"


def test_configuracao_mostra_decimais_com_virgula_e_o_teste_em_porcentagem():
    parametros = EXPERIMENTO["parametros"] | {"taxa_aprendizado": 0.25}
    historico.salvar_experimento(EXPERIMENTO | {"parametros": parametros})
    (salvo,) = historico.listar_experimentos()
    configuracao = pagina_historico.montar_configuracao(salvo)
    assert configuracao["Parte usada no teste"] == "20%"
    assert "0,25" in configuracao.values()
    assert "0.25" not in configuracao.values()


def test_configuracao_com_escolha_de_preparacao_desconhecida_nao_quebra():
    historico.salvar_experimento(EXPERIMENTO)
    (salvo,) = historico.listar_experimentos()
    salvo["preparacao"] = salvo["preparacao"] | {"campo_antigo": "algo"}
    assert pagina_historico.montar_configuracao(salvo)["campo_antigo"] == "algo"


def test_backup_com_modelo_desconhecido_nao_quebra_a_configuracao_nem_a_comparacao():
    historico.salvar_experimento(
        EXPERIMENTO | {"modelo": "SVM (versão futura)", "parametros": {"kernel": "rbf"}}
    )
    historico.salvar_experimento(EXPERIMENTO)
    experimentos = historico.listar_experimentos()
    desconhecido = next(e for e in experimentos if e["modelo"].startswith("SVM"))
    assert pagina_historico.montar_configuracao(desconhecido)["kernel"] == "rbf"
    tabela = pagina_historico.montar_tabela_comparacao(experimentos)
    assert list(tabela.columns) == [f"Nº {e['id']}" for e in experimentos]


def test_pagina_do_historico_abre_com_modelo_que_esta_versao_nao_conhece():
    def pagina():
        from laboratorio_ml.tela import pagina_historico

        pagina_historico.mostrar()

    historico.salvar_experimento(
        EXPERIMENTO | {"modelo": "SVM (versão futura)", "parametros": {"kernel": "rbf"}}
    )
    tela = AppTest.from_function(pagina, default_timeout=60).run()
    assert not tela.exception
    assert tela.dataframe[0].value["Modelo"].tolist() == ["SVM (versão futura)"]


def test_backup_com_parametro_desconhecido_mostra_o_nome_guardado():
    parametros = EXPERIMENTO["parametros"] | {"criterio": "gini"}
    historico.salvar_experimento(EXPERIMENTO | {"parametros": parametros})
    (salvo,) = historico.listar_experimentos()
    configuracao = pagina_historico.montar_configuracao(salvo)
    assert configuracao["criterio"] == "gini"
    assert configuracao["Número de árvores"] == "100"


def test_treino_unico_fica_sem_busca_e_cada_busca_ganha_um_numero():
    historico.salvar_experimento(EXPERIMENTO)
    assert historico.proximo_grupo_busca() == 1
    primeiro = historico.proximo_grupo_busca()
    historico.salvar_experimento(EXPERIMENTO | {"grupo_busca": primeiro})
    historico.salvar_experimento(EXPERIMENTO | {"grupo_busca": primeiro})
    assert historico.proximo_grupo_busca() == 2
    grupos = [e["grupo_busca"] for e in historico.listar_experimentos()]
    assert grupos == [1, 1, 0]


def test_experimento_novo_nao_tem_anotacao_etiqueta_nem_favorito():
    historico.salvar_experimento(EXPERIMENTO)
    (salvo,) = historico.listar_experimentos()
    assert (salvo["anotacao"], salvo["etiquetas"], salvo["favorito"]) == ("", [], 0)


def test_atualizar_anotacoes_guarda_texto_etiquetas_sem_repetir_e_favorito():
    numero = historico.salvar_experimento(EXPERIMENTO)
    outro = historico.salvar_experimento(EXPERIMENTO)
    historico.atualizar_anotacoes(
        numero, "  melhor até agora  ", ["bom", " bom ", "vinho", ""], True
    )
    por_id = {e["id"]: e for e in historico.listar_experimentos()}
    assert por_id[numero]["anotacao"] == "melhor até agora"
    assert por_id[numero]["etiquetas"] == ["bom", "vinho"]
    assert por_id[numero]["favorito"] == 1
    assert por_id[outro]["favorito"] == 0  # os outros não mudam
    historico.atualizar_anotacoes(numero, "", [], False)
    assert historico.listar_experimentos()[1]["favorito"] == 0


def test_apagar_experimento_remove_so_ele_e_avisa_se_nao_existe():
    primeiro = historico.salvar_experimento(EXPERIMENTO)
    segundo = historico.salvar_experimento(EXPERIMENTO)
    assert historico.apagar_experimento(primeiro) is True
    assert [e["id"] for e in historico.listar_experimentos()] == [segundo]
    assert historico.apagar_experimento(primeiro) is False
    # O número de um experimento apagado não é reaproveitado.
    assert historico.salvar_experimento(EXPERIMENTO) == segundo + 1


def test_buscar_experimento_devolve_so_o_pedido_e_none_se_nao_existe():
    primeiro = historico.salvar_experimento(EXPERIMENTO | {"dados": "a"})
    segundo = historico.salvar_experimento(EXPERIMENTO | {"dados": "b"})
    achado = historico.buscar_experimento(primeiro)
    assert achado["dados"] == "a"
    assert achado["colunas"] == EXPERIMENTO["colunas"]  # o JSON já vem aberto
    assert achado["preparacao"]  # experimento sem preparação ganha o padrão antigo
    historico.apagar_experimento(segundo)
    assert historico.buscar_experimento(segundo) is None
    assert historico.buscar_experimento(999) is None


def test_apagar_experimentos_apaga_varios_fora_de_ordem_e_conta_so_os_que_existiam():
    primeiro = historico.salvar_experimento(EXPERIMENTO)
    segundo = historico.salvar_experimento(EXPERIMENTO)
    terceiro = historico.salvar_experimento(EXPERIMENTO)
    # Fora de ordem, com número repetido e um número que não existe.
    assert historico.apagar_experimentos([terceiro, primeiro, primeiro, 999]) == 2
    assert [e["id"] for e in historico.listar_experimentos()] == [segundo]
    assert historico.apagar_experimentos([]) == 0


@pytest.fixture
def backup_com_tres_experimentos(monkeypatch, tmp_path):
    """Cria um histórico com 3 experimentos (um deles de uma busca) e devolve o .db."""
    historico.salvar_experimento(EXPERIMENTO | {"dados": "a"})
    historico.salvar_experimento(EXPERIMENTO | {"dados": "b", "grupo_busca": 1})
    historico.salvar_experimento(EXPERIMENTO | {"dados": "c", "grupo_busca": 1})
    historico.atualizar_anotacoes(1, "nota do a", ["x"], True)
    conteudo = historico.exportar_banco()
    # Volta para um histórico vazio (outro arquivo).
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "outro" / "novo.db")
    return conteudo


def test_backup_exportado_e_importado_traz_tudo_de_volta(backup_com_tres_experimentos):
    resultado = historico.importar_banco(backup_com_tres_experimentos)
    assert resultado == {"novos": 3, "repetidos": 0, "ignorados": 0}
    por_dados = {e["dados"]: e for e in historico.listar_experimentos()}
    assert por_dados["a"]["anotacao"] == "nota do a"
    assert por_dados["a"]["etiquetas"] == ["x"]
    assert por_dados["a"]["favorito"] == 1
    assert por_dados["b"]["grupo_busca"] == por_dados["c"]["grupo_busca"] == 1


def test_importar_duas_vezes_nao_duplica(backup_com_tres_experimentos):
    historico.importar_banco(backup_com_tres_experimentos)
    segundo = historico.importar_banco(backup_com_tres_experimentos)
    assert segundo == {"novos": 0, "repetidos": 3, "ignorados": 0}
    assert len(historico.listar_experimentos()) == 3


def test_importar_nunca_apaga_o_que_ja_existe_e_refaz_numeros_de_busca(
    backup_com_tres_experimentos,
):
    historico.salvar_experimento(EXPERIMENTO | {"dados": "meu", "grupo_busca": 1})
    historico.importar_banco(backup_com_tres_experimentos)
    experimentos = {e["dados"]: e for e in historico.listar_experimentos()}
    assert set(experimentos) == {"meu", "a", "b", "c"}
    # A busca 1 do backup não se mistura com a busca 1 que já existia.
    assert experimentos["meu"]["grupo_busca"] == 1
    assert experimentos["b"]["grupo_busca"] == experimentos["c"]["grupo_busca"] == 2
    assert len({e["id"] for e in experimentos.values()}) == 4


@pytest.mark.parametrize(
    "conteudo", [b"", b"isto nao e um banco", b"SQLite format 3\x00lixo" * 10]
)
def test_arquivo_que_nao_e_backup_gera_mensagem_clara(conteudo):
    with pytest.raises(ErroLaboratorio, match="não parece um backup"):
        historico.importar_banco(conteudo)


def test_banco_sqlite_de_outra_coisa_gera_mensagem_clara(tmp_path):
    caminho = tmp_path / "outro.db"
    with closing(sqlite3.connect(caminho)) as conexao, conexao:
        conexao.execute("CREATE TABLE clientes (nome TEXT)")
    with pytest.raises(ErroLaboratorio, match="não parece um backup"):
        historico.importar_banco(caminho.read_bytes())


def test_backup_no_formato_antigo_entra_com_valores_padrao(tmp_path):
    caminho = tmp_path / "antigo.db"
    with closing(sqlite3.connect(caminho)) as conexao, conexao:
        conexao.execute(historico.CRIAR_TABELA)
        conexao.execute(
            historico._montar_insercao(historico.COLUNAS_BASE),
            {
                **EXPERIMENTO,
                "data_hora": "2026-01-01 10:00:00",
                "colunas": '["a"]',
                "parametros": "{}",
                "notas_treino": "{}",
                "notas_teste": "{}",
            },
        )
    resultado = historico.importar_banco(caminho.read_bytes())
    assert resultado["novos"] == 1
    (importado,) = historico.listar_experimentos()
    assert importado["favorito"] == 0
    assert importado["preparacao"] == preparacao.PADRAO_ANTIGO


def test_linha_com_json_quebrado_e_ignorada_e_as_outras_entram(tmp_path):
    caminho = tmp_path / "quebrado.db"
    with closing(sqlite3.connect(caminho)) as conexao, conexao:
        conexao.execute(historico.CRIAR_TABELA)
        base = {
            **EXPERIMENTO,
            "colunas": '["a"]',
            "parametros": "{}",
            "notas_treino": "{}",
            "notas_teste": "{}",
        }
        for data, parametros in [
            ("2026-01-01 10:00:00", "{"),
            ("2026-01-02 10:00:00", "{}"),
        ]:
            conexao.execute(
                historico._montar_insercao(historico.COLUNAS_BASE),
                base | {"data_hora": data, "parametros": parametros},
            )
    resultado = historico.importar_banco(caminho.read_bytes())
    assert resultado == {"novos": 1, "repetidos": 0, "ignorados": 1}


@pytest.mark.parametrize(
    "campo, valor",
    [
        ("etiquetas", "5"),
        ("etiquetas", "[1, 2]"),
        ("notas_teste", "null"),
        ("notas_teste", "[1]"),
        ("colunas", '"a"'),
        ("favorito", "sim"),
    ],
)
def test_backup_com_formato_errado_e_ignorado_e_o_historico_continua_abrindo(
    tmp_path, campo, valor
):
    caminho = tmp_path / "formato_errado.db"
    with closing(sqlite3.connect(caminho)) as conexao, conexao:
        conexao.row_factory = sqlite3.Row
        conexao.execute(historico.CRIAR_TABELA)
        historico._atualizar_tabela(conexao)
        base = {
            **EXPERIMENTO,
            "colunas": '["a"]',
            "parametros": "{}",
            "notas_treino": "{}",
            "notas_teste": "{}",
        }
        for data, extra in [
            ("2026-01-01 10:00:00", {campo: valor}),
            ("2026-01-02 10:00:00", {}),
        ]:
            linha = base | {"data_hora": data} | extra
            conexao.execute(historico._montar_insercao(list(linha)), linha)
    resultado = historico.importar_banco(caminho.read_bytes())
    assert resultado == {"novos": 1, "repetidos": 0, "ignorados": 1}
    assert len(historico.listar_experimentos()) == 1
    assert pagina_historico.listar_etiquetas(historico.listar_experimentos()) == []


def test_banco_novo_separa_modelos_de_outro_historico_sem_apagar(tmp_path):
    pasta = tmp_path / "nova" / config.NOME_PASTA_MODELOS
    pasta.mkdir(parents=True)
    (pasta / "modelo_1.pkl").write_bytes(b"x")
    (pasta / "modelo_1.sha256").write_text("abc")
    historico.listar_experimentos()  # cria o banco novo
    assert not pasta.exists()
    (separada,) = pasta.parent.glob("modelos_sem_historico_*")
    assert (separada / "modelo_1.pkl").read_bytes() == b"x"
    assert (separada / "modelo_1.sha256").read_text() == "abc"


def test_banco_novo_abre_mesmo_se_nao_der_para_mudar_a_pasta(tmp_path, monkeypatch):
    pasta = tmp_path / "nova" / config.NOME_PASTA_MODELOS
    pasta.mkdir(parents=True)
    (pasta / "modelo_1.pkl").write_bytes(b"x")

    def recusar(*_):
        raise PermissionError("arquivo em uso")

    monkeypatch.setattr(type(pasta), "rename", recusar)
    assert historico.listar_experimentos() == []
    assert (pasta / "modelo_1.pkl").exists()


def test_comparar_validacao_sem_a_nota_do_chute_ou_do_modelo_nao_quebra():
    sem_chute = {"notas_modelo": {"Acurácia": {"media": 0.9, "desvio": 0.1}}}
    historico.salvar_experimento(EXPERIMENTO | {"validacao": sem_chute})
    historico.salvar_experimento(
        EXPERIMENTO | {"validacao": {"notas_referencia": sem_chute["notas_modelo"]}}
    )
    experimentos = historico.listar_experimentos()
    dados_do_grafico = pagina_historico.montar_dados_comparacao(
        experimentos, "Acurácia", usar_validacao=True
    )
    assert dados_do_grafico["Nota"].tolist() == [0.9]
    assert dados_do_grafico["Chute"].isna().all()


def test_banco_ja_existente_mantem_os_modelos_salvos(tmp_path):
    historico.listar_experimentos()  # cria o banco
    pasta = tmp_path / "nova" / config.NOME_PASTA_MODELOS
    pasta.mkdir()
    (pasta / "modelo_1.pkl").write_bytes(b"x")
    historico.listar_experimentos()
    assert (pasta / "modelo_1.pkl").exists()


def test_configuracao_mostra_uma_linha_de_validacao_por_nota():
    validacao = {
        "notas_modelo": {
            "MAE": {"media": 102.608, "desvio": 10.865},
            "R²": {"media": 0.883, "desvio": 0.028},
        }
    }
    historico.salvar_experimento(EXPERIMENTO | {"validacao": validacao})
    (salvo,) = historico.listar_experimentos()
    configuracao = pagina_historico.montar_configuracao(salvo)
    assert configuracao["Validação cruzada (MAE)"] == "102,608 ± 10,865"
    assert configuracao["Validação cruzada (R²)"] == "0,883 ± 0,028"
    assert "Validação cruzada" not in configuracao


def test_nome_do_experimento_e_salvo_arrumado_e_pode_ser_trocado():
    historico.salvar_experimento(EXPERIMENTO | {"nome": "  Floresta   rasa  "})
    (salvo,) = historico.listar_experimentos()
    assert salvo["nome"] == "Floresta rasa"
    historico.atualizar_nome(salvo["id"], "Outro nome")
    assert historico.buscar_experimento(salvo["id"])["nome"] == "Outro nome"
    historico.atualizar_nome(salvo["id"], "   ")
    assert historico.buscar_experimento(salvo["id"])["nome"] == ""


def test_nome_longo_demais_e_cortado():
    historico.salvar_experimento(EXPERIMENTO | {"nome": "a" * 200})
    (salvo,) = historico.listar_experimentos()
    assert len(salvo["nome"]) == historico.TAMANHO_MAXIMO_DO_NOME


def test_experimento_sem_nome_fica_com_nome_vazio():
    historico.salvar_experimento(EXPERIMENTO)
    (salvo,) = historico.listar_experimentos()
    assert salvo["nome"] == ""


def test_backup_leva_o_nome_junto_e_backup_antigo_entra_sem_nome():
    historico.salvar_experimento(EXPERIMENTO | {"nome": "Meu teste"})
    copia = historico.exportar_banco()
    for numero in [e["id"] for e in historico.listar_experimentos()]:
        historico.apagar_experimento(numero)
    assert historico.importar_banco(copia)["novos"] == 1
    (volta,) = historico.listar_experimentos()
    assert volta["nome"] == "Meu teste"


def test_rotulo_do_experimento_usa_o_nome_quando_existe():
    from laboratorio_ml.tela import formato

    assert formato.rotular_experimento({"id": 5}) == "Nº 5"
    assert formato.rotular_experimento({"id": 5, "nome": ""}) == "Nº 5"
    assert (
        formato.rotular_experimento({"id": 5, "nome": "Meu teste"})
        == "Nº 5 · Meu teste"
    )


def test_configuracao_e_csv_dizem_como_treino_e_teste_foram_separados():
    divisoes = [
        ({"modo": "sorteio"}, "Sorteio"),
        ({"modo": "tempo", "coluna": ""}, "Pelo tempo (ordem das linhas)"),
        ({"modo": "tempo", "coluna": "data"}, "Pelo tempo (coluna data)"),
        ({"modo": "futuro"}, "futuro"),  # backup de outra versão: mostra o que veio
    ]
    for divisao, _ in divisoes:
        historico.salvar_experimento(EXPERIMENTO | {"divisao": divisao})
    guardados = list(reversed(historico.listar_experimentos()))
    for experimento, (_, texto) in zip(guardados, divisoes, strict=True):
        configuracao = pagina_historico.montar_configuracao(experimento)
        assert configuracao["Separação treino/teste"] == texto
    csv = pagina_historico.montar_csv(guardados).decode("utf-8-sig")
    assert "Separação treino/teste" in csv
    assert "Pelo tempo (coluna data)" in csv


def test_salvar_guarda_as_versoes_do_dia():
    historico.salvar_experimento(EXPERIMENTO)
    (salvo,) = historico.listar_experimentos()
    assert set(salvo["versoes"]) == set(versoes.NOMES)


def test_experimento_antigo_sem_versoes_mostra_nao_guardado():
    historico.salvar_experimento(EXPERIMENTO | {"versoes": {}})
    (salvo,) = historico.listar_experimentos()
    configuracao = pagina_historico.montar_configuracao(salvo)
    assert configuracao["Versão: scikit-learn"] == "não guardado"


def test_so_o_scikit_learn_avisa_de_mudanca_pequena():
    antes = {"scikit-learn": "1.10.0", "pandas": "3.1.0"}
    agora = {"scikit-learn": "1.10.1", "pandas": "3.1.9", "numpy": "2.0.0"}
    assert versoes.comparar_versoes(antes, agora) == [
        "scikit-learn 1.10.0 (agora 1.10.1)"
    ]


def test_tempo_de_treino_e_guardado_e_antigo_mostra_nao_guardado():
    historico.salvar_experimento(EXPERIMENTO)
    historico.salvar_experimento(EXPERIMENTO | {"segundos_treino": 1.234})
    novo, antigo = historico.listar_experimentos()
    mostrar = pagina_historico.montar_configuracao
    assert mostrar(novo)["Tempo de treino"] == "1,23 s"
    assert mostrar(antigo)["Tempo de treino"] == "não guardado"


def test_matriz_e_importancia_vao_e_voltam_do_historico():
    matriz = pd.DataFrame(
        [[5, 1], [2, 7]],
        index=pd.Index(["não", "sim"], name="Real"),
        columns=pd.Index(["não", "sim"], name="Previsto"),
    )
    valores = pd.Series({"cidade": 0.3, "preço": -0.01})
    desvios = pd.Series({"preço": 0.02, "cidade": 0.05})
    historico.salvar_experimento(
        EXPERIMENTO
        | {
            "matriz_confusao": guardados.matriz_para_dicionario(matriz),
            "importancia": guardados.importancia_para_dicionario(
                valores, desvios, "F1"
            ),
        }
    )
    (salvo,) = historico.listar_experimentos()
    pd.testing.assert_frame_equal(
        guardados.dicionario_para_matriz(salvo["matriz_confusao"]), matriz
    )
    lidos, lidos_desvios, medida = guardados.dicionario_para_importancia(
        salvo["importancia"]
    )
    pd.testing.assert_series_equal(lidos, valores)
    pd.testing.assert_series_equal(lidos_desvios, desvios[valores.index])
    assert medida == "F1"


def test_graficos_nao_guardados_ou_quebrados_viram_none():
    assert guardados.dicionario_para_matriz({}) is None
    assert (
        guardados.dicionario_para_matriz({"classes": ["a"], "contagens": "x"}) is None
    )
    assert guardados.dicionario_para_importancia({"colunas": ["a"]}) is None


def test_matriz_com_classes_demais_nao_e_guardada():
    classes = [str(i) for i in range(guardados.MAXIMO_CLASSES_GUARDADAS + 1)]
    grande = pd.DataFrame(0, index=classes, columns=classes)
    assert guardados.matriz_para_dicionario(grande) == {}


def test_backup_leva_e_traz_as_colunas_novas(tmp_path, monkeypatch):
    novas = {
        "reguas": {"chute": {"resposta": "sim"}},
        "segundos_treino": 1.5,
        "importancia": {
            "medida": "F1",
            "colunas": ["a"],
            "valores": [0.1],
            "desvios": [0],
        },
        "matriz_confusao": {"classes": ["a"], "contagens": [[3]]},
    }
    historico.salvar_experimento(EXPERIMENTO | novas)
    backup = historico.exportar_banco()
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "outro.db")
    assert historico.importar_banco(backup)["novos"] == 1
    (importado,) = historico.listar_experimentos()
    for campo, valor in novas.items():
        assert importado[campo] == valor
    assert importado["versoes"]


@pytest.mark.parametrize(
    "reguas",
    [
        {"arvore": "x", "chute_recente": "y", "chute": "z"},
        {"arvore": {"notas": "x", "regra": 3}, "chute_recente": {"notas": []}},
        {"arvore": {"notas": {"F1": "alta"}}, "chute_recente": {"notas": {"F1": None}}},
        {"arvore": {"notas": {"F1": 10**400}}, "chute": {"resposta": 10**400}},
    ],
)
def test_reguas_quebradas_de_um_backup_nao_derrubam_o_historico(reguas):
    historico.salvar_experimento(EXPERIMENTO | {"reguas": reguas})
    (salvo,) = historico.listar_experimentos()
    configuracao = pagina_historico.montar_configuracao(salvo)
    assert configuracao["Árvore pequena no teste"] == "não guardado"
    assert "Chute recente" not in configuracao
    assert pagina_historico.montar_csv([salvo])


GRAFICO_BOM = {"classes": ["a", "b"], "contagens": [[5, 1], [2, 7]]}
RANKING_BOM = {"medida": "F1", "colunas": ["a"], "valores": [0.1], "desvios": [0.0]}
VALORES_IMPOSSIVEIS = [
    {"matriz_confusao": GRAFICO_BOM | {"contagens": [[float("inf"), 1], [2, 7]]}},
    {"matriz_confusao": GRAFICO_BOM | {"contagens": [[10**30, 1], [2, 7]]}},
    {"matriz_confusao": GRAFICO_BOM | {"classes": ["a", "a"]}},
    {"importancia": RANKING_BOM | {"valores": [10**400]}},
    {"reguas": {"arvore": {"notas": {"F1": 10**400}, "regra": ["x"]}}},
    {"reguas": {"chute": {"resposta": 10**400}}},
    {"segundos_treino": float("inf")},
    # Formato errado: texto no lugar da nota, lista no lugar de uma escolha.
    {"notas_teste": {"Acurácia": "alta"}},
    {"notas_treino": {}},
    {"notas_referencia": {"Acurácia": None}},
    {"validacao": {"notas_modelo": [1]}},
    {"validacao": {"notas_modelo": {"Acurácia": 0.9}}},
    {"preparacao": {"escala": ["padrao"]}},
    {"parametros": {"numero_arvores": [1, 2]}},
    {"divisao": {"tipo": ["tempo"]}},
]


@pytest.mark.parametrize("quebrado", VALORES_IMPOSSIVEIS)
def test_importar_recusa_valores_impossiveis(tmp_path, monkeypatch, quebrado):
    historico.salvar_experimento(EXPERIMENTO | quebrado)
    bom = {"matriz_confusao": GRAFICO_BOM, "importancia": RANKING_BOM}
    historico.salvar_experimento(EXPERIMENTO | bom | {"semente": 1})
    backup = historico.exportar_banco()
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "outro.db")
    resultado = historico.importar_banco(backup)
    assert resultado == {"novos": 1, "repetidos": 0, "ignorados": 1}


@pytest.mark.parametrize("quebrado", VALORES_IMPOSSIVEIS)
def test_valor_impossivel_ja_guardado_nao_derruba_a_pagina(quebrado):
    # Quem importou o backup numa versão antiga já tem estes valores no banco.
    def pagina():
        from laboratorio_ml.tela import pagina_historico

        pagina_historico.mostrar()

    historico.salvar_experimento(EXPERIMENTO | quebrado)
    tela = AppTest.from_function(pagina, default_timeout=60).run()
    assert not tela.exception
    assert pagina_historico.montar_csv(historico.listar_experimentos())


MATRIZ_GUARDADA = {"classes": ["a", "b"], "contagens": [[5, 1], [2, 7]]}


@pytest.mark.parametrize(
    ("mudanca", "trechos"),
    [
        # Repetir não cria nenhum gráfico: a frase não pode mandar repetir.
        (
            {"modelo": modelos.REFERENCIA, "tipo_problema": "Regressão"},
            ["O chute não olha as colunas"],
        ),
        (
            {"importancia": {"colunas": ["a"]}, "tem_importancia": True},
            ["mais de 30 classes"],
        ),
        ({"tipo_problema": "Regressão", "tem_importancia": True}, []),
        (
            {"matriz_confusao": MATRIZ_GUARDADA, "tem_matriz": True, "grupo_busca": 3},
            ["não é calculada nas tentativas de uma busca"],
        ),
        # Experimento de antes de os gráficos serem guardados.
        ({}, ["A matriz de confusão deste", "A importância das colunas deste"]),
    ],
)
def test_historico_explica_por_que_falta_cada_grafico(mudanca, trechos):
    tem = {"tem_matriz": False, "tem_importancia": False}
    tem |= {chave: mudanca[chave] for chave in tem if chave in mudanca}
    frases = pagina_historico.explicar_graficos_ausentes(EXPERIMENTO | mudanca, **tem)
    assert len(frases) == len(trechos)
    for trecho, frase in zip(trechos, frases, strict=True):
        assert trecho in frase


def test_csv_do_historico_diz_de_qual_regua_e_cada_nota():
    reguas = {
        "arvore": {"notas": {"MAE": 2.0}, "regra": ["x"]},
        "chute_recente": {"notas": {"MAE": 3.0}, "resposta": 1.0, "linhas": 5},
    }
    historico.salvar_experimento(EXPERIMENTO | {"reguas": reguas})
    csv = pagina_historico.montar_csv(historico.listar_experimentos())
    titulos, valores = csv.decode("utf-8-sig").splitlines()
    lido = dict(zip(titulos.split(";"), valores.split(";"), strict=True))
    assert lido["MAE (árvore pequena)"] == "2,0"
    assert lido["MAE (chute recente)"] == "3,0"


def test_o_que_foi_apagado_nao_fica_no_arquivo_nem_no_backup():
    segredo = "SEGREDO_NA_ANOTACAO_123"
    historico.salvar_experimento(EXPERIMENTO)
    numero = historico.salvar_experimento(EXPERIMENTO | {"anotacao": segredo})
    historico.apagar_experimento(numero)

    assert segredo.encode() not in config.CAMINHO_HISTORICO.read_bytes()
    assert segredo.encode() not in historico.exportar_banco()


def test_o_backup_sai_limpo_do_que_foi_apagado_antes_desta_protecao():
    segredo = "SEGREDO_APAGADO_HA_TEMPOS"
    historico.salvar_experimento(EXPERIMENTO)
    historico.salvar_experimento(EXPERIMENTO | {"anotacao": segredo})
    # Como as versões antigas apagavam: sem zerar o espaço liberado.
    with closing(sqlite3.connect(config.CAMINHO_HISTORICO)) as conexao, conexao:
        conexao.execute("PRAGMA secure_delete = OFF")
        conexao.execute("DELETE FROM experimentos WHERE anotacao = ?", (segredo,))
    assert segredo.encode() in config.CAMINHO_HISTORICO.read_bytes()

    backup = historico.exportar_banco()

    assert segredo.encode() not in backup
    assert backup.startswith(historico.CABECALHO_SQLITE)


def montar_backup(*linhas: dict) -> bytes:
    """Monta um backup como alguém mal-intencionado montaria, linha por linha."""
    base = {
        **EXPERIMENTO,
        "data_hora": "2026-01-01 10:00:00",
        "colunas": '["a"]',
        "parametros": "{}",
        "notas_treino": "{}",
        "notas_teste": "{}",
    }
    with closing(sqlite3.connect(":memory:")) as conexao:
        conexao.row_factory = sqlite3.Row
        conexao.execute(historico.CRIAR_TABELA)
        historico._atualizar_tabela(conexao)
        for numero, extra in enumerate(linhas):
            linha = base | {"semente": numero} | extra
            conexao.execute(historico._montar_insercao(list(linha)), linha)
        conexao.commit()
        return conexao.serialize()


MUITO_ANINHADO = '{"arvore": ' + "[" * 100_000 + "]" * 100_000 + "}"


@pytest.mark.parametrize(
    "estrago",
    [
        {"dados": b"\xff\x00"},
        {"modelo": b"\xff"},
        {"tipo_problema": b"\xff"},
        {"nome": b"\xff"},
        {"parametros": b"{}"},
        # Meio caractere: o JSON aceita, mas a tela não consegue escrever.
        {"notas_teste": '{"\\ud800": 1.0}', "notas_treino": '{"\\ud800": 1.0}'},
        {"etiquetas": '["\\ud800"]'},
        {"versoes": '{"python": "\\ud800"}'},
        {"reguas": MUITO_ANINHADO},
    ],
    ids=lambda estrago: next(iter(estrago)),
)
def test_backup_com_conteudo_que_quebraria_a_pagina_e_ignorado(estrago):
    resultado = historico.importar_banco(montar_backup(estrago, {}))
    assert resultado == {"novos": 1, "repetidos": 0, "ignorados": 1}


def test_backup_com_texto_ilegivel_gera_mensagem_clara():
    conteudo = montar_backup({"dados": "TROCAR_AQUI"})
    conteudo = conteudo.replace(b"TROCAR_AQUI", b"TROCAR_\xff\xfe\xfdI")
    with pytest.raises(ErroLaboratorio, match="não parece um backup"):
        historico.importar_banco(conteudo)
    assert historico.listar_experimentos() == []


def test_backup_com_consulta_no_lugar_da_tabela_e_recusado():
    # Uma consulta (VIEW) inventa linhas sem parar, e a importação nunca terminaria.
    # Aqui ela para na terceira, para o teste não travar se a proteção falhar.
    with closing(sqlite3.connect(":memory:")) as conexao:
        campos = ", ".join(f"'{{}}' AS {coluna}" for coluna in historico.COLUNAS_BASE)
        conexao.execute(
            "CREATE VIEW experimentos AS WITH RECURSIVE g(id) AS "
            f"(SELECT 1 UNION ALL SELECT id + 1 FROM g LIMIT 3) SELECT id, {campos} "
            "FROM g"
        )
        conteudo = conexao.serialize()
    with pytest.raises(ErroLaboratorio, match="não parece um backup"):
        historico.importar_banco(conteudo)


@pytest.mark.parametrize(
    "coluna",
    [
        "anotacao TEXT AS (printf('%.*c', 1000, 'x')) VIRTUAL",
        "anotacao TEXT AS (printf('%.*c', 1000, 'x')) STORED",
        f"anotacao TEXT NOT NULL DEFAULT '{'x' * 1000}'",
    ],
    ids=["calculada", "calculada e guardada", "padrao enorme"],
)
def test_backup_com_coluna_que_incha_o_historico_e_recusado(coluna):
    # A fórmula e o valor padrão ocupam pouco no backup, mas iriam inteiros para o
    # histórico, repetidos em cada linha.
    criar_tabela = historico.CRIAR_TABELA.replace(
        "semente INTEGER NOT NULL,",
        f"semente INTEGER NOT NULL, {coluna},",
    )
    valores = {coluna: "{}" for coluna in historico.COLUNAS_BASE} | {
        "colunas": '["idade"]',
        "linhas": 10,
        "tamanho_teste": 0.2,
        "semente": 42,
    }
    with closing(sqlite3.connect(":memory:")) as conexao:
        conexao.execute(criar_tabela)
        conexao.execute(historico._montar_insercao(list(valores)), valores)
        conexao.commit()
        conteudo = conexao.serialize()
    with pytest.raises(ErroLaboratorio, match="não parece um backup"):
        historico.importar_banco(conteudo)
    assert historico.listar_experimentos() == []
