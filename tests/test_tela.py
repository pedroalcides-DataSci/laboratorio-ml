import pytest
from streamlit.testing.v1 import AppTest

from laboratorio_ml import config
from laboratorio_ml.motor import historico

ESPERA_MAXIMA = 60


@pytest.fixture(autouse=True)
def usar_banco_temporario(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "teste.db")


@pytest.fixture
def tela():
    return AppTest.from_file(
        str(config.CAMINHO_TELA), default_timeout=ESPERA_MAXIMA
    ).run()


def abrir_pagina_historico():
    def pagina():
        from laboratorio_ml.tela import pagina_historico

        pagina_historico.mostrar()

    return AppTest.from_function(pagina, default_timeout=ESPERA_MAXIMA).run()


@pytest.mark.parametrize(
    ("exemplo", "modelo", "notas"),
    [
        ("Iris (espécies de flores)", "Random Forest", 4),
        ("Diabetes (avanço da doença)", "XGBoost", 3),
    ],
)
def test_treinar_mostra_notas_e_aparece_no_historico(tela, exemplo, modelo, notas):
    tela.selectbox(key="exemplo").select(exemplo)
    tela.radio(key="modelo").set_value(modelo).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    assert len(tela.metric) == notas

    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert pagina.dataframe[0].value["Modelo"].tolist() == [modelo]
    assert pagina.dataframe[0].value["Dados"].tolist() == [exemplo]


def test_mexer_na_tela_sem_clicar_em_treinar_nao_salva(tela):
    tela.button(key="treinar").click().run()
    tela.slider(key="tamanho_teste").set_value(0.3).run()
    assert len(tela.metric) == 4
    assert len(historico.listar_experimentos()) == 1


def test_treinar_sem_colunas_mostra_erro_e_nao_salva(tela):
    tela.multiselect[0].set_value([]).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert "pelo menos uma coluna" in tela.error[0].value
    assert not tela.metric
    assert historico.listar_experimentos() == []


def test_enviar_csv_brasileiro_e_treinar(tela):
    linhas = [f"{i},5;{'A' if i % 3 else 'B'};{i * 2},5" for i in range(40)]
    conteudo = "\n".join(["tamanho;região;preço", *linhas]).encode("cp1252")
    tela.radio(key="fonte").set_value("Meu CSV").run()
    tela.file_uploader(key="arquivo").set_value(
        ("casas.csv", conteudo, "text/csv")
    ).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    (experimento,) = historico.listar_experimentos()
    assert len(experimento["impressao_digital"]) == 8
    assert experimento["dados"] == "casas.csv"
    assert experimento["alvo"] == "preço"
    assert experimento["tipo_problema"] == "Regressão"
    assert experimento["colunas"] == ["tamanho", "região"]


def test_historico_vazio_mostra_aviso():
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert "Nenhum experimento ainda" in pagina.info[0].value


def test_classe_chamada_real_nao_quebra_o_grafico(tela):
    linhas = [f"{i},{'Real' if i % 2 else 'Previsto'}" for i in range(40)]
    conteudo = "\n".join(["tamanho,noticia", *linhas]).encode()
    tela.radio(key="fonte").set_value("Meu CSV").run()
    tela.selectbox(key="separador").select("Vírgula (,)")
    tela.selectbox(key="decimal").select("Ponto (1.5)")
    tela.file_uploader(key="arquivo").set_value(
        ("noticias.csv", conteudo, "text/csv")
    ).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    assert len(tela.metric) == 4


def test_historico_tem_botao_de_baixar_csv(tela):
    tela.button(key="treinar").click().run()
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert len(pagina.get("download_button")) == 1


def test_notas_mostram_a_diferenca_contra_o_chute(tela):
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert all("contra o chute" in metrica.delta for metrica in tela.metric)


def test_treinar_o_proprio_chute_funciona_sem_ranking_de_colunas(tela):
    tela.radio(key="modelo").set_value("Referência (chute)").run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    assert len(tela.metric) == 4
    assert "não tem ranking" in tela.info[0].value
    (experimento,) = historico.listar_experimentos()
    assert experimento["notas_referencia"] == experimento["notas_teste"]


def test_validacao_cruzada_mostra_media_e_desvio_e_salva_no_historico(tela):
    tela.checkbox(key="validacao").check().run()
    tela.slider(key="repeticoes").set_value(2).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    assert len(tela.metric) == 8
    assert "±" in tela.metric[4].value
    (experimento,) = historico.listar_experimentos()
    assert experimento["validacao"]["avaliacoes"] == 10


def test_treino_sem_validacao_cruzada_nao_mostra_media(tela):
    tela.button(key="treinar").click().run()
    assert len(tela.metric) == 4
    (experimento,) = historico.listar_experimentos()
    assert experimento["validacao"] == {}
