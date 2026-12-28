import json
import os
import re
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from laboratorio_ml import config
from laboratorio_ml.motor import (
    dados,
    exemplos,
    exploracao,
    historico,
    modelos,
    modelos_salvos,
    preparacao,
    treino,
)
from laboratorio_ml.motor.reguas import escrever_resposta
from laboratorio_ml.tela import (
    exportacao,
    formato,
    pagina_historico,
    pagina_prever,
    pagina_treinar,
)
from laboratorio_ml.tela.controles import FONTE_CSV, FONTE_EXEMPLO

ESPERA_MAXIMA = 60


@pytest.fixture(autouse=True)
def usar_banco_temporario(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "teste.db")


@pytest.fixture
def tela():
    return AppTest.from_file(
        str(config.CAMINHO_TELA), default_timeout=ESPERA_MAXIMA
    ).run()


def abrir_pagina_de_treino(fonte, estado=None):
    """Abre só a página de treino com exemplos ou com CSV (o menu real não é usado)."""

    def pagina(fonte):
        from laboratorio_ml.tela import pagina_treinar

        pagina_treinar.mostrar(fonte)

    app = AppTest.from_function(pagina, args=(fonte,), default_timeout=ESPERA_MAXIMA)
    for chave, valor in (estado or {}).items():
        app.session_state[chave] = valor
    return app.run()


@pytest.fixture
def tela_csv():
    return abrir_pagina_de_treino(FONTE_CSV)


def abrir_pagina_historico():
    def pagina():
        from laboratorio_ml.tela import pagina_historico

        pagina_historico.mostrar()

    return AppTest.from_function(pagina, default_timeout=ESPERA_MAXIMA).run()


@pytest.mark.parametrize(
    ("exemplo", "modelo", "notas"),
    [
        ("Falha de máquinas (sensores de uma fábrica)", "Random Forest", 4),
        ("Demanda de sorvete (vendas por dia)", "XGBoost", 3),
    ],
)
def test_treinar_mostra_notas_e_aparece_no_historico(tela, exemplo, modelo, notas):
    tela.selectbox(key="exemplo").select(exemplo)
    tela.selectbox(key="modelo").select(modelo).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    assert len(tela.metric) == notas

    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert pagina.dataframe[0].value["Modelo"].tolist() == [modelo]
    assert pagina.dataframe[0].value["Dados"].tolist() == [exemplo]


def test_tela_de_treino_nao_refaz_as_analises_a_cada_clique(monkeypatch):
    pagina_treinar._analisar_colunas_guardado.clear()
    pagina_treinar._explorar_guardado.clear()
    chamadas = []
    analisar_original = dados.analisar_colunas
    explorar_original = exploracao.resumir_colunas

    def analisar_contando(tabela, alvo):
        chamadas.append("colunas")
        return analisar_original(tabela, alvo)

    def resumir_contando(tabela):
        chamadas.append("resumo")
        return explorar_original(tabela)

    monkeypatch.setattr(dados, "analisar_colunas", analisar_contando)
    monkeypatch.setattr(exploracao, "resumir_colunas", resumir_contando)
    pagina = abrir_pagina_de_treino(FONTE_EXEMPLO)
    pagina.selectbox(key="modelo").select(modelos.ARVORE_DECISAO).run()
    pagina.slider(key="tamanho_teste").set_value(0.3).run()
    assert not pagina.exception
    assert sorted(chamadas) == ["colunas", "resumo"]  # uma vez cada, nos 3 cliques


def test_csv_grande_corrigido_e_reenviado_refaz_o_resumo(tela_csv):
    # Com 50 mil linhas ou mais, o Streamlit compara só uma amostra da tabela.
    linhas = [f"{i % 60};{i % 8000};{'a' if i % 3 else 'b'}" for i in range(55_000)]
    maximos = []
    for posicao in range(4):
        erradas = linhas.copy()
        erradas[10_000 * posicao + 7] = "5;999999999;a"
        for versao in (erradas, linhas):
            _enviar_csv(tela_csv, "idade;renda;classe", versao)
            resumo = tela_csv.dataframe[1].value.set_index("Coluna")
            maximos.append(resumo.loc["renda", "Máximo"].replace(".", ""))
    assert not tela_csv.exception
    assert maximos == ["999999999", "7999"] * 4


def test_analisar_colunas_junta_os_detectores_e_a_sugestao():
    tabela = pd.DataFrame(
        {
            "linha": range(1, 31),
            "util": [1.0, 2.0, 3.0] * 10,
            "alvo": ["a", "b"] * 15,
        }
    )
    tabela["repetida"] = tabela["alvo"]
    analise = dados.analisar_colunas(tabela, "alvo")
    assert analise["identificador"] == ["linha"]
    assert analise["copia"] == ["repetida"]
    assert analise["sugeridas"] == dados.sugerir_colunas(tabela, "alvo") == ["util"]
    assert analise["repetidas"] == 0


def test_barra_lateral_avisa_onde_trocar_o_tema(tela):
    legendas = [legenda.value for legenda in tela.sidebar.caption]
    assert any("Tema claro ou escuro" in legenda for legenda in legendas)


def test_menu_tem_as_paginas_de_exemplos_e_de_csv_antes_do_historico():
    def pagina():
        import streamlit as st

        from laboratorio_ml.tela import navegacao

        paginas = navegacao.criar_paginas()
        st.session_state["caminhos"] = [p.url_path for p in paginas]
        st.session_state["titulos"] = [p.title for p in paginas]
        st.session_state["destinos"] = [
            navegacao.criar_pagina_do_treino(True).url_path,
            navegacao.criar_pagina_do_treino(False).url_path,
        ]

    app = AppTest.from_function(pagina, default_timeout=ESPERA_MAXIMA).run()
    assert not app.exception
    assert app.session_state["caminhos"][:3] == ["exemplos", "meu_csv", "historico"]
    assert app.session_state["titulos"][:2] == ["Exemplos", "Meu CSV"]
    # É para onde o botão "Repetir este experimento" do Histórico leva.
    assert app.session_state["destinos"] == ["exemplos", "meu_csv"]


def test_pagina_de_exemplos_nao_pede_arquivo_e_a_de_csv_nao_mostra_exemplos(
    tela, tela_csv
):
    assert tela.title[0].value == "Treinar com um exemplo"
    assert tela.selectbox(key="exemplo")
    assert not tela.get("file_uploader")
    assert not [r for r in tela.radio if r.label == "De onde vêm os dados?"]

    assert tela_csv.title[0].value == "Treinar com o meu CSV"
    assert tela_csv.get("file_uploader")
    assert "exemplo" not in [s.key for s in tela_csv.selectbox]
    assert "Envie um arquivo CSV" in tela_csv.info[0].value


def test_resultado_feito_numa_pagina_nao_aparece_na_outra(tela_csv):
    treinar_csv_de_casas(tela_csv)
    assert tela_csv.session_state["fonte_resultado"] == FONTE_CSV
    assert len(tela_csv.metric) == 3

    # Como se a pessoa tivesse treinado na página de exemplos e aberto esta.
    tela_csv.session_state["fonte_resultado"] = FONTE_EXEMPLO
    tela_csv.run()
    assert not tela_csv.exception
    assert "resultado" not in tela_csv.session_state
    assert not tela_csv.metric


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


def test_enviar_csv_brasileiro_e_treinar(tela_csv):
    linhas = [
        f"{i},5;{'A' if i % 3 else 'B'};{i * 2 + (i * 7 % 11) * 5},5" for i in range(40)
    ]
    conteudo = "\n".join(["tamanho;região;preço", *linhas]).encode("cp1252")
    tela_csv.file_uploader(key="arquivo").set_value(
        ("casas.csv", conteudo, "text/csv")
    ).run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert not tela_csv.error
    (experimento,) = historico.listar_experimentos()
    assert len(experimento["impressao_digital"]) == 8
    assert experimento["dados"] == "casas.csv"
    assert experimento["alvo"] == "preço"
    assert experimento["tipo_problema"] == "Regressão"
    assert experimento["colunas"] == ["tamanho", "região"]


@pytest.mark.parametrize(
    ("cabecalho", "separador", "decimal", "nome_formato"),
    [
        ("a,b,c", ",", ".", "vírgula (,), símbolo decimal ponto (1.5)"),
        ("a;b;c", ";", ",", "ponto e vírgula (;), símbolo decimal vírgula (1,5)"),
    ],
    ids=["virgula_e_ponto", "ponto_e_virgula_e_virgula"],
)
def test_csv_e_lido_sozinho_em_qualquer_formato_e_a_tela_diz_qual_usou(
    tela_csv, cabecalho, separador, decimal, nome_formato
):
    linhas = [
        separador.join(
            [str(i * 7 % 13), str(i % 3), f"{i * 2.5}".replace(".", decimal)]
        )
        for i in range(40)
    ]
    conteudo = "\n".join([cabecalho, *linhas]).encode()
    tela_csv.file_uploader(key="arquivo").set_value(
        ("v.csv", conteudo, "text/csv")
    ).run()
    assert not tela_csv.exception
    assert not tela_csv.error
    assert any(nome_formato in c.value.lower() for c in tela_csv.caption)
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.error
    (experimento,) = historico.listar_experimentos()
    assert experimento["colunas"] == ["a", "b"]
    assert experimento["alvo"] == "c"


def test_escolher_o_formato_na_mao_nao_mostra_o_aviso_de_automatico(tela_csv):
    conteudo = b"a;b\n1;2\n3;4\n5;6\n"
    tela_csv.selectbox(key="separador").select("Ponto e vírgula (;)")
    tela_csv.selectbox(key="decimal").select("Vírgula (1,5)")
    tela_csv.file_uploader(key="arquivo").set_value(
        ("v.csv", conteudo, "text/csv")
    ).run()
    assert not tela_csv.exception
    assert not any("Formato usado" in c.value for c in tela_csv.caption)


def test_historico_vazio_mostra_aviso():
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert "Nenhum experimento ainda" in pagina.info[0].value


def test_classe_chamada_real_nao_quebra_o_grafico(tela_csv):
    linhas = [f"{(i * 7) % 13},{'Real' if i % 2 else 'Previsto'}" for i in range(40)]
    conteudo = "\n".join(["tamanho,noticia", *linhas]).encode()
    tela_csv.selectbox(key="separador").select("Vírgula (,)")
    tela_csv.selectbox(key="decimal").select("Ponto (1.5)")
    tela_csv.file_uploader(key="arquivo").set_value(
        ("noticias.csv", conteudo, "text/csv")
    ).run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert not tela_csv.error
    assert len(tela_csv.metric) == 4


def test_historico_tem_botao_de_baixar_csv(tela):
    tela.button(key="treinar").click().run()
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    chaves = {botao.key for botao in pagina.get("download_button")}
    assert {"baixar_historico", "baixar_backup"} <= chaves


def test_diferenca_zero_contra_o_chute_fica_cinza(tela):
    tela.selectbox(key="exemplo").select("Preço de imóveis (anúncios de venda)").run()
    tela.selectbox(key="modelo").select(modelos.REFERENCIA).run()
    tela.checkbox(key="validacao").check().run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert len(tela.metric) == 6  # as 3 notas do teste e as 3 da validação
    for metrica in tela.metric:
        assert metrica.delta.startswith("+0,000")
        assert metrica.proto.color == metrica.proto.MetricColor.GRAY


@pytest.mark.parametrize(
    ("diferenca", "maior_e_melhor", "cor"),
    [
        (0.2, True, "normal"),
        (-0.2, True, "normal"),
        (-0.2, False, "inverse"),
        (0.0, False, "off"),
        (-0.0004, False, "off"),  # na tela aparece +0,000
        (0.0006, False, "inverse"),  # na tela aparece +0,001
    ],
)
def test_cor_da_diferenca_acompanha_o_que_esta_escrito(diferenca, maior_e_melhor, cor):
    assert pagina_treinar._cor_da_diferenca(diferenca, 3, maior_e_melhor) == cor


def test_notas_mostram_a_diferenca_contra_o_chute(tela):
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert all("contra o chute" in metrica.delta for metrica in tela.metric)


def test_treinar_o_proprio_chute_funciona_sem_ranking_de_colunas(tela):
    tela.selectbox(key="modelo").select("Referência (chute)").run()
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


def abrir_tela_repetindo(experimento, fonte=None):
    """Abre a página de treino como se "Repetir este experimento" tivesse sido clicado.

    Sem a fonte, abre a página certa para o experimento (exemplo ou CSV), como o
    Histórico faz.
    """
    if fonte is None:
        eh_exemplo = experimento["dados"] in exemplos.EXEMPLOS
        fonte = FONTE_EXEMPLO if eh_exemplo else FONTE_CSV
    return abrir_pagina_de_treino(fonte, {"repeticao_nova": experimento})


def test_repetir_modelo_desconhecido_nao_diz_que_carregou_a_configuracao(tela):
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    futuro = original | {"modelo": "SVM (versão futura)", "parametros": {}}
    nova = abrir_tela_repetindo(futuro)
    assert not nova.exception
    assert not nova.success
    assert any("só os dados, o alvo e as colunas" in i.value for i in nova.info)
    assert any('"SVM (versão futura)" não existe' in w.value for w in nova.warning)


def test_repetir_experimento_de_exemplo_preenche_os_controles(tela):
    tela.selectbox(key="exemplo").select("Calote no crédito (pedidos de empréstimo)")
    tela.selectbox(key="modelo").select("XGBoost").run()
    tela.slider(key="XGBoost_taxa_aprendizado").set_value(0.1)
    tela.slider(key="tamanho_teste").set_value(0.3)
    tela.number_input(key="semente").set_value(7)
    tela.checkbox(key="validacao").check().run()
    tela.slider(key="repeticoes").set_value(2).run()
    tela.multiselect[0].set_value(["idade", "renda_mensal"]).run()
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()

    nova = abrir_tela_repetindo(original)
    assert not nova.exception
    # O calote tem classes desiguais de propósito: só esse aviso é esperado.
    assert not [w for w in nova.warning if "Classes desiguais" not in w.value]
    assert "Nº 1 carregada" in nova.success[0].value
    assert (
        nova.selectbox(key="exemplo").value
        == "Calote no crédito (pedidos de empréstimo)"
    )
    assert nova.selectbox(key="modelo").value == "XGBoost"
    assert nova.slider(key="XGBoost_taxa_aprendizado").value == 0.1
    assert nova.slider(key="tamanho_teste").value == 0.3
    assert nova.number_input(key="semente").value == 7
    assert nova.checkbox(key="validacao").value is True
    assert nova.slider(key="repeticoes").value == 2
    assert nova.multiselect[0].value == ["idade", "renda_mensal"]

    # Treinar de novo dá o mesmo resultado, e o pedido já foi consumido.
    nova.button(key="treinar").click().run()
    repetido, _ = historico.listar_experimentos()
    assert repetido["notas_teste"] == original["notas_teste"]
    assert "repeticao_pendente" not in nova.session_state


def treinar_csv_de_casas(tela_csv, linhas=40):
    conteudo = montar_csv_de_casas(linhas)
    tela_csv.file_uploader(key="arquivo").set_value(
        ("casas.csv", conteudo, "text/csv")
    ).run()
    tela_csv.button(key="treinar").click().run()
    return conteudo


def montar_csv_de_casas(linhas, mudar=0):
    corpo = [
        f"{i},5;{'A' if i % 3 else 'B'};{i * 2 + (i * 7 % 11) * 5 + mudar},5"
        for i in range(linhas)
    ]
    return "\n".join(["tamanho;região;preço", *corpo]).encode("cp1252")


def test_repetir_experimento_de_csv_pede_o_arquivo_e_confere_a_impressao(tela_csv):
    conteudo = treinar_csv_de_casas(tela_csv)
    (original,) = historico.listar_experimentos()

    nova = abrir_tela_repetindo(original)
    assert nova.title[0].value == "Treinar com o meu CSV"
    assert "envie de novo o arquivo" in nova.info[0].value
    assert not nova.success

    nova.file_uploader(key="arquivo").set_value(
        ("casas.csv", conteudo, "text/csv")
    ).run()
    assert not nova.exception
    assert not nova.warning
    assert "Nº 1 carregada" in nova.success[0].value
    assert nova.multiselect[0].value == ["tamanho", "região"]


def test_repetir_com_csv_diferente_avisa_que_a_impressao_mudou(tela_csv):
    treinar_csv_de_casas(tela_csv)
    (original,) = historico.listar_experimentos()

    nova = abrir_tela_repetindo(original)
    nova.file_uploader(key="arquivo").set_value(
        ("casas.csv", montar_csv_de_casas(40, mudar=1), "text/csv")
    ).run()
    assert not nova.exception
    assert "parecem diferentes" in nova.warning[0].value


def test_repetir_com_csv_sem_a_coluna_alvo_avisa_e_nao_quebra(tela_csv):
    treinar_csv_de_casas(tela_csv)
    (original,) = historico.listar_experimentos()

    nova = abrir_tela_repetindo(original)
    outro = b"a;b;c\n" + b"\n".join(b"1;2;3" for _ in range(20))
    nova.file_uploader(key="arquivo").set_value(("outro.csv", outro, "text/csv")).run()
    assert not nova.exception
    assert any('"preço" não existe' in aviso.value for aviso in nova.warning)


def test_botao_repetir_do_historico_pede_a_repeticao(tela):
    tela.button(key="treinar").click().run()

    def pagina():
        from laboratorio_ml.tela import pagina_historico

        pagina_historico.mostrar()

    historico_tela = AppTest.from_function(pagina, default_timeout=ESPERA_MAXIMA).run()
    historico_tela.button(key="repetir").click().run()
    # Fora do menu real, a troca de página falha, mas o pedido já deve ter sido feito.
    assert historico_tela.session_state["repeticao_nova"]["modelo"] == "Random Forest"


def test_limites_do_grafico_de_previsoes_ignoram_a_coluna_de_erro():
    import pandas as pd

    from laboratorio_ml.tela import graficos

    previsoes = pd.DataFrame({"Real": [100.0, 300.0], "Previsto": [120.0, 280.0]})
    assert graficos.calcular_limites_previsoes(previsoes) == [100.0, 300.0]
    # Com a coluna de erro junto, o limite de baixo cairia para perto de zero.
    com_erro = previsoes.assign(Erro=[20.0, 20.0])
    assert graficos.calcular_limites_previsoes(com_erro) == [100.0, 300.0]


def test_repetir_csv_nao_vale_para_dados_de_exemplo_e_pode_ser_cancelado(tela_csv):
    treinar_csv_de_casas(tela_csv)
    (original,) = historico.listar_experimentos()

    # Na página de exemplos, o pedido de repetir um CSV fica esperando.
    nova = abrir_tela_repetindo(original, FONTE_EXEMPLO)
    assert not nova.exception
    assert not nova.success
    assert "esperando os dados" in nova.info[0].value
    assert "Abra a página Meu CSV" in nova.info[0].value
    assert "repeticao_pendente" in nova.session_state

    nova.button(key="cancelar_repeticao").click().run()
    assert "repeticao_pendente" not in nova.session_state
    assert not nova.exception


def test_repetir_experimento_com_valores_fora_da_faixa_nao_quebra(tela):
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()

    nova = abrir_tela_repetindo(original | {"tamanho_teste": 0.9, "semente": -3})
    assert not nova.exception
    assert nova.slider(key="tamanho_teste").value == 0.2
    assert nova.number_input(key="semente").value == 42


def test_preparacao_escolhida_na_tela_e_salva_e_repetida(tela):
    tela.selectbox(key="prep_escala").select("zero_a_um")
    tela.selectbox(key="prep_textos").select("numeros_em_ordem")
    tela.button(key="treinar").click().run()
    assert not tela.exception
    (original,) = historico.listar_experimentos()
    assert original["preparacao"]["escala"] == "zero_a_um"
    assert original["preparacao"]["textos"] == "numeros_em_ordem"

    nova = abrir_tela_repetindo(original)
    assert nova.selectbox(key="prep_escala").value == "zero_a_um"
    assert nova.selectbox(key="prep_textos").value == "numeros_em_ordem"
    assert nova.selectbox(key="prep_numeros_vazios").value == "mediana"


@pytest.mark.parametrize(
    ("modelo", "aviso"),
    [
        ("KNN (vizinhos mais próximos)", True),
        ("Linear (logística ou Ridge)", True),
        ("Random Forest", False),
    ],
)
def test_texto_em_ordem_avisa_so_nos_modelos_que_usam_distancia(tela, modelo, aviso):
    tela.selectbox(key="modelo").select(modelo).run()
    tela.selectbox(key="prep_textos").select("numeros_em_ordem").run()
    assert not tela.exception
    assert any("ordem alfabética" in w.value for w in tela.warning) is aviso


def test_texto_em_colunas_de_0_e_1_nao_mostra_aviso_de_ordem(tela):
    tela.selectbox(key="modelo").select("KNN (vizinhos mais próximos)").run()
    assert not any("ordem alfabética" in w.value for w in tela.warning)


def test_repetir_experimento_antigo_usa_a_preparacao_antiga(tela):
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    antigo = original | {"preparacao": preparacao.PADRAO_ANTIGO}
    nova = abrir_tela_repetindo(antigo)
    assert nova.selectbox(key="prep_escala").value == "nenhuma"


@pytest.mark.parametrize(
    "modelo",
    [
        "Árvore de decisão",
        "Linear (logística ou Ridge)",
        "KNN (vizinhos mais próximos)",
    ],
)
def test_treinar_cada_novo_modelo_pela_tela(tela, modelo):
    tela.selectbox(key="modelo").select(modelo).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    assert len(tela.metric) == 4
    (experimento,) = historico.listar_experimentos()
    assert experimento["modelo"] == modelo


def test_historico_mostra_o_nome_dos_novos_modelos_nos_detalhes(tela):
    tela.selectbox(key="modelo").select("KNN (vizinhos mais próximos)").run()
    tela.button(key="treinar").click().run()
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert "Número de vizinhos" in pagina.table[0].value.index


def contar_graficos(tela_de_teste):
    return len(tela_de_teste.get("vega_lite_chart"))


def test_classificacao_mostra_tres_graficos_novos_e_regressao_so_dois(tela):
    antes = contar_graficos(tela)  # os da exploração dos dados
    tela.button(key="treinar").click().run()
    assert not tela.exception
    # matriz de confusão, importância das colunas e curva ROC
    assert contar_graficos(tela) - antes == 3
    assert "Curva ROC" in " ".join(m.value for m in tela.markdown)

    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)").run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    # Regressão: distribuição e correlação (exploração) + real × previsto e importância.
    assert contar_graficos(tela) == 4


def test_regressao_mostra_o_nome_do_alvo_nos_eixos_do_real_x_previsto(tela):
    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)").run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    alvo = tela.session_state["resultado"]["alvo"]
    graficos_da_tela = [json.loads(g.proto.spec) for g in tela.get("vega_lite_chart")]
    titulos = {
        camada["encoding"]["x"].get("title")
        for grafico in graficos_da_tela
        for camada in grafico.get("layer", [])
        if "x" in camada.get("encoding", {})
    }
    assert f"Real ({alvo})" in titulos


def test_tabelas_dos_numeros_dos_graficos_usam_virgula_e_casas_iguais(tela):
    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)").run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    tabelas = [d.value for d in tela.dataframe]
    real_previsto = next(t for t in tabelas if list(t.columns) == ["Real", "Previsto"])
    importancia = next(
        t for t in tabelas if list(t.columns) == ["Importância", "Desvio"]
    )
    for coluna in (*real_previsto.columns, *importancia.columns):
        tabela = real_previsto if coluna in real_previsto.columns else importancia
        textos = tabela[coluna].astype(str)
        assert not textos.str.contains(".", regex=False).any()  # nada de ponto decimal
        casas = textos.map(lambda x: len(x.split(",")[1]) if "," in x else 0)
        assert casas.nunique() == 1  # mesmas casas em toda a coluna


def test_chute_nao_mostra_grafico_de_importancia_mas_mostra_a_curva_roc(tela):
    tela.selectbox(key="modelo").select("Referência (chute)").run()
    antes = contar_graficos(tela)
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert contar_graficos(tela) - antes == 2
    assert "não tem ranking" in tela.info[0].value


def test_explorar_os_dados_mostra_resumo_distribuicao_e_correlacao(tela):
    assert not tela.exception
    resumo = tela.dataframe[1].value  # a primeira é a prévia dos dados
    assert "% vazios" in resumo.columns
    assert len(resumo) == 7
    # distribuição da coluna escolhida, correlação e balanço das classes
    assert contar_graficos(tela) == 3


def test_previa_dos_dados_usa_virgula_e_traco_no_lugar_de_none(tela_csv):
    linhas = [f"{'' if i == 0 else str(1000 + i) + ',5'};{i % 2}" for i in range(30)]
    conteudo = "\n".join(["renda;alvo", *linhas]).encode()
    tela_csv.file_uploader(key="arquivo").set_value(
        ("t.csv", conteudo, "text/csv")
    ).run()
    assert not tela_csv.exception
    previa = tela_csv.dataframe[0].value
    assert previa.loc[0, "renda"] == "—"
    assert previa.loc[1, "renda"] == "1.001,5"
    assert "None" not in previa.to_string()


def test_explorar_coluna_de_texto_e_coluna_toda_vazia_nao_quebra(tela_csv):
    conteudo = b"n;cidade;vazia;alvo\n" + b"\n".join(
        f"{i};{'A' if i % 2 else 'B'};;{i % 2}".encode() for i in range(30)
    )
    tela_csv.file_uploader(key="arquivo").set_value(
        ("t.csv", conteudo, "text/csv")
    ).run()
    seletor = next(s for s in tela_csv.selectbox if s.label == "Ver a distribuição de")
    for coluna in ["cidade", "vazia", "n"]:
        seletor.select(coluna).run()
        assert not tela_csv.exception
        seletor = next(
            s for s in tela_csv.selectbox if s.label == "Ver a distribuição de"
        )
    assert (
        any("toda vazia" in c.value for c in tela_csv.caption) is False
    )  # voltou para "n"
    seletor.select("vazia").run()
    assert any("toda vazia" in c.value for c in tela_csv.caption)


def test_classes_muito_desiguais_mostram_aviso_sobre_acuracia(tela_csv):
    linhas = [f"{i};{'raro' if i < 5 else 'comum'}" for i in range(100)]
    conteudo = "\n".join(["x;alvo", *linhas]).encode()
    tela_csv.file_uploader(key="arquivo").set_value(
        ("d.csv", conteudo, "text/csv")
    ).run()
    assert not tela_csv.exception
    aviso = " ".join(w.value for w in tela_csv.warning)
    assert "Classes desiguais" in aviso
    assert '"comum" tem 95%' in aviso
    assert "acurácia engana" in aviso


def test_classes_equilibradas_nao_mostram_aviso(tela):
    assert not [w for w in tela.warning if "Classes desiguais" in w.value]


def test_alvo_com_muitos_valores_diferentes_sugere_regressao(tela_csv):
    linhas = [f"{i};{i}" for i in range(60)]
    conteudo = "\n".join(["x;alvo", *linhas]).encode()
    tela_csv.file_uploader(key="arquivo").set_value(
        ("m.csv", conteudo, "text/csv")
    ).run()
    classificacao = next(r for r in tela_csv.radio if r.label == "Tipo de problema")
    classificacao.set_value("Classificação").run()
    assert not tela_csv.exception
    assert any("60 valores diferentes" in w.value for w in tela_csv.warning)


def preparar_busca(
    tela, exemplo="Demanda alta ou baixa (dias de uma loja)", modelo="Árvore de decisão"
):
    tela.selectbox(key="exemplo").select(exemplo)
    tela.selectbox(key="modelo").select(modelo).run()
    tela.radio(key="modo").set_value("Busca de parâmetros").run()
    return tela


def test_busca_sem_escolher_parametro_para_variar_deixa_o_botao_desligado(tela):
    preparar_busca(tela)
    assert tela.button(key="buscar").disabled
    assert any("pelo menos um parâmetro" in c.value for c in tela.caption)


def test_lista_de_opcoes_da_busca_nao_mostra_texto_em_ingles(tela):
    preparar_busca(tela, modelo="Random Forest")
    chave = "busca_Random Forest_colunas_por_divisao"
    tela.checkbox(key=f"{chave}_variar").check().run()
    campo = tela.multiselect(key=f"{chave}_opcoes")
    # Sem placeholder o Streamlit escreve "Choose options".
    assert campo.proto.placeholder == "Escolha as opções"


def test_tela_da_busca_lista_os_valores_que_serao_testados(tela):
    preparar_busca(tela, modelo="Random Forest")
    tela.checkbox(key="busca_Random Forest_numero_arvores_variar").check().run()
    legendas = [c.value for c in tela.caption]
    assert any("A busca testará 3 combinações" in c for c in legendas)
    assert any("Número de árvores: 100 · 200 · 300" in c for c in legendas)


def test_busca_roda_salva_cada_tentativa_e_mostra_ranking(tela):
    preparar_busca(tela)
    tela.checkbox(
        key="busca_Árvore de decisão_profundidade_maxima_variar"
    ).check().run()
    tela.number_input(
        key="busca_Árvore de decisão_profundidade_maxima_quantidade"
    ).set_value(3).run()
    assert any("3 combinações" in c.value for c in tela.caption)
    tela.button(key="buscar").click().run()
    assert not tela.exception
    assert not tela.error
    assert any("Melhor combinação" in s.value for s in tela.success)
    assert any("um pouco otimista" in c.value for c in tela.caption)
    assert len(tela.dataframe) >= 2  # a tabela de dados e o ranking
    experimentos = historico.listar_experimentos()
    assert len(experimentos) == 3
    assert {e["grupo_busca"] for e in experimentos} == {1}
    assert all(e["validacao"]["dobras"] == 3 for e in experimentos)
    assert all(e["notas_teste"] and e["notas_referencia"] for e in experimentos)


@pytest.mark.parametrize("separacao", ["sorteio", "tempo"])
def test_cada_tentativa_da_busca_vai_para_o_historico_como_foi_mostrada(
    tela, separacao
):
    exemplo = "Demanda alta ou baixa (dias de uma loja)"
    preparar_busca(tela, exemplo)
    tela.checkbox(
        key="busca_Árvore de decisão_profundidade_maxima_variar"
    ).check().run()
    # Valores diferentes do padrão, para provar que são eles que ficam gravados.
    tela.slider(key="tamanho_teste").set_value(0.3)
    tela.number_input(key="semente").set_value(7)
    tela.radio(key="divisao_modo").set_value(separacao).run()
    tela.button(key="buscar").click().run()
    assert not tela.exception
    assert not tela.error

    tentativas = tela.session_state["busca"]["tentativas"]
    salvos = {e["id"]: e for e in historico.listar_experimentos()}
    assert sorted(salvos) == sorted(t["numero"] for t in tentativas)
    assert len({t["parametros"]["profundidade_maxima"] for t in tentativas}) == 3

    tabela = exemplos.carregar_exemplo(exemplo)
    for tentativa in tentativas:
        salvo = salvos[tentativa["numero"]]
        for campo in (
            "parametros",
            "notas_treino",
            "notas_teste",
            "notas_referencia",
            "validacao",
            "reguas",
            "matriz_confusao",
            "segundos_treino",
        ):
            assert tentativa[campo], campo
            assert salvo[campo] == tentativa[campo], campo
        assert salvo["dados"] == exemplo
        assert salvo["impressao_digital"] == dados.calcular_impressao_digital(tabela)
        assert salvo["modelo"] == modelos.ARVORE_DECISAO
        assert salvo["grupo_busca"] == 1
        assert (salvo["tamanho_teste"], salvo["semente"]) == (0.3, 7)
        assert salvo["divisao"]["modo"] == separacao
        assert set(salvo["parametros"]) == set(
            modelos.parametros_padrao(modelos.ARVORE_DECISAO)
        )
        # Só com o que foi gravado, um treino novo chega às mesmas notas.
        refeito = treino.treinar_modelo(
            tabela,
            **{
                campo: salvo[campo]
                for campo in (
                    "alvo",
                    "colunas",
                    "tipo_problema",
                    "modelo",
                    "parametros",
                    "tamanho_teste",
                    "semente",
                    "preparacao",
                    "divisao",
                )
            },
        )
        assert refeito["notas_treino"] == salvo["notas_treino"]
        assert refeito["notas_teste"] == salvo["notas_teste"]
        assert refeito["linhas_usadas"] == salvo["linhas"]


def test_busca_com_combinacoes_demais_desliga_o_botao_e_explica(tela):
    preparar_busca(tela)
    for nome in ["profundidade_maxima", "minimo_por_folha"]:
        chave = f"busca_Árvore de decisão_{nome}"
        tela.checkbox(key=f"{chave}_variar").check().run()
        tela.number_input(key=f"{chave}_quantidade").set_value(6).run()
    assert tela.button(key="buscar").disabled
    assert any("o limite é 30" in c.value for c in tela.caption)


def test_modelo_sem_parametros_nao_oferece_busca(tela):
    tela.selectbox(key="modelo").select("Referência (chute)").run()
    assert len([r for r in tela.radio if r.key == "modo"]) == 0


def test_treinar_depois_da_busca_troca_o_resultado_mostrado(tela):
    preparar_busca(tela)
    tela.checkbox(
        key="busca_Árvore de decisão_profundidade_maxima_variar"
    ).check().run()
    tela.button(key="buscar").click().run()
    assert any("Busca Nº 1" in s.value for s in tela.subheader)
    tela.radio(key="modo").set_value("Um treino").run()
    tela.button(key="treinar").click().run()
    assert not any("Busca Nº" in s.value for s in tela.subheader)
    assert len(tela.metric) == 4


def test_historico_mostra_a_busca_na_tabela_e_filtra_por_ela(tela):
    preparar_busca(tela)
    tela.checkbox(
        key="busca_Árvore de decisão_profundidade_maxima_variar"
    ).check().run()
    tela.button(key="buscar").click().run()
    tela.radio(key="modo").set_value("Um treino").run()
    tela.button(key="treinar").click().run()
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert len(historico.listar_experimentos()) == 4
    assert len(pagina.dataframe[0].value) == 4
    pagina.multiselect(key="filtro_rotulo_busca").select("Busca Nº 1").run()
    assert not pagina.exception
    assert len(pagina.dataframe[0].value) == 3
    assert set(pagina.dataframe[0].value["Busca"]) == {"Nº 1"}


def test_repetir_uma_tentativa_da_busca_volta_ao_treino_unico_sem_validacao(tela):
    preparar_busca(tela)
    tela.checkbox(
        key="busca_Árvore de decisão_profundidade_maxima_variar"
    ).check().run()
    tela.button(key="buscar").click().run()
    melhor = historico.listar_experimentos()[0]
    nova = abrir_tela_repetindo(melhor)
    assert nova.radio(key="modo").value == "Um treino"
    assert nova.checkbox(key="validacao").value is False
    assert (
        nova.slider(key="Árvore de decisão_profundidade_maxima").value
        == (melhor["parametros"]["profundidade_maxima"])
    )


def test_curva_de_aprendizado_so_aparece_quando_pedida(tela):
    tela.button(key="treinar").click().run()
    assert not tela.exception
    antes = contar_graficos(tela)
    tela.button(key="curva").click().run()
    assert not tela.exception
    assert not tela.error
    assert contar_graficos(tela) == antes + 1
    assert any("Nota: F1" in c.value for c in tela.caption)


def test_curva_some_quando_treina_de_novo(tela):
    tela.button(key="treinar").click().run()
    tela.button(key="curva").click().run()
    assert "curva_aprendizado" in tela.session_state
    tela.button(key="treinar").click().run()
    assert "curva_aprendizado" not in tela.session_state


def test_curva_com_erro_mostra_mensagem_e_nao_quebra(tela_csv):
    # Poucas linhas: o menor treino da curva fica com menos linhas que os 50 vizinhos.
    linhas = [f"{(i * 7) % 13};{'a' if i % 2 else 'b'}" for i in range(100)]
    conteudo = "\n".join(["x;alvo", *linhas]).encode()
    tela_csv.file_uploader(key="arquivo").set_value(
        ("c.csv", conteudo, "text/csv")
    ).run()
    tela_csv.selectbox(key="modelo").select("KNN (vizinhos mais próximos)").run()
    tela_csv.slider(key="KNN (vizinhos mais próximos)_vizinhos").set_value(50).run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    tela_csv.button(key="curva").click().run()
    assert not tela_csv.exception
    assert any("vizinhos" in e.value for e in tela_csv.error)


def test_o_exemplo_mostra_uma_descricao_curta(tela):
    assert any("sorveteria" in c.value for c in tela.caption) is False
    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)").run()
    assert any("sorveteria" in c.value for c in tela.caption)


def test_repetir_experimento_de_exemplo_aposentado_explica_e_nao_troca_de_pagina():
    from laboratorio_ml.motor.exemplos import APOSENTADOS

    historico.salvar_experimento(
        {
            "dados": APOSENTADOS[1],
            "linhas": 442,
            "colunas": ["bmi"],
            "alvo": "alvo",
            "tipo_problema": "Regressão",
            "modelo": "Random Forest",
            "parametros": {},
            "tamanho_teste": 0.2,
            "semente": 42,
            "notas_treino": {"R²": 0.9},
            "notas_teste": {"R²": 0.4},
        }
    )
    pagina = abrir_pagina_historico()
    pagina.button(key="repetir").click().run()
    assert not pagina.exception
    assert any("saíram dos exemplos" in e.value for e in pagina.error)


def treinar_dois_experimentos(tela):
    tela.button(key="treinar").click().run()
    tela.button(key="treinar").click().run()
    return [e["id"] for e in historico.listar_experimentos()]


def test_campo_de_etiquetas_do_historico_nao_mostra_texto_em_ingles(tela):
    treinar_dois_experimentos(tela)
    pagina = abrir_pagina_historico()
    numero = pagina.selectbox(key="detalhe").value
    campo = pagina.multiselect(key=f"etiquetas_{numero}")
    assert campo.proto.placeholder == "Escolha ou crie etiquetas"


def test_salvar_anotacao_etiqueta_e_favorito_pela_tela(tela):
    treinar_dois_experimentos(tela)
    pagina = abrir_pagina_historico()
    numero = pagina.selectbox(key="detalhe").value
    pagina.text_area(key=f"anotacao_{numero}").set_value("ficou bom").run()
    pagina.multiselect(key=f"etiquetas_{numero}").set_value(["promissor"]).run()
    pagina.toggle(key=f"favorito_{numero}").set_value(True).run()
    pagina.button(key="salvar_anotacoes").click().run()
    assert not pagina.exception
    salvo = {e["id"]: e for e in historico.listar_experimentos()}[numero]
    assert salvo["anotacao"] == "ficou bom"
    assert salvo["etiquetas"] == ["promissor"]
    assert salvo["favorito"] == 1


def test_filtros_de_favorito_e_etiqueta_no_historico(tela):
    primeiro, segundo = sorted(treinar_dois_experimentos(tela))
    historico.atualizar_anotacoes(primeiro, "", ["vinho"], True)
    pagina = abrir_pagina_historico()
    assert len(pagina.dataframe[0].value) == 2
    pagina.toggle(key="filtro_favoritos").set_value(True).run()
    assert list(pagina.dataframe[0].value["Nº"]) == [primeiro]
    assert list(pagina.dataframe[0].value["Favorito"]) == ["★"]
    pagina.toggle(key="filtro_favoritos").set_value(False).run()
    pagina.multiselect(key="filtro_etiquetas").select("vinho").run()
    assert list(pagina.dataframe[0].value["Nº"]) == [primeiro]
    assert segundo not in list(pagina.dataframe[0].value["Nº"])


def test_botao_apagar_abre_a_confirmacao_e_nao_apaga_sozinho(tela):
    treinar_dois_experimentos(tela)
    pagina = abrir_pagina_historico()
    pagina.button(key="apagar").click().run()
    assert not pagina.exception
    assert len(historico.listar_experimentos()) == 2


def test_montar_aviso_apagar_lista_todos_e_avisa_modelo_salvo(tela):
    from laboratorio_ml.tela import pagina_historico

    tela.button(key="treinar").click().run()
    tela.button(key="salvar_modelo").click().run()
    tela.button(key="treinar").click().run()
    experimentos = historico.listar_experimentos()  # do mais novo para o mais antigo
    linhas = pagina_historico.montar_aviso_apagar(experimentos)
    assert len(linhas) == 2
    assert linhas[0].startswith(f"Nº {experimentos[0]['id']} ·")
    assert "modelo salvo" not in linhas[0]
    assert "tem modelo salvo" in linhas[1]


def test_botao_apagar_marcados_so_aparece_com_linha_marcada(tela):
    treinar_dois_experimentos(tela)
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert "apagar_marcados" not in [b.key for b in pagina.button]


def test_botao_apagar_marcados_aparece_com_linhas_marcadas_e_nao_apaga_sozinho(
    tela, monkeypatch
):
    treinar_dois_experimentos(tela)

    # O AppTest não marca linhas da tabela; as marcações são simuladas aqui. A troca
    # do st.dataframe usa o monkeypatch, que a desfaz no fim do teste (sem ele, os
    # testes seguintes ficavam com uma tabela falsa).
    selecao = SimpleNamespace(selection=SimpleNamespace(rows=[0, 1]))
    monkeypatch.setattr(st, "dataframe", lambda *args, **kwargs: selecao)

    def pagina():
        from laboratorio_ml.tela import pagina_historico

        pagina_historico.mostrar()

    app = AppTest.from_function(pagina, default_timeout=ESPERA_MAXIMA).run()
    assert not app.exception
    botao = app.button(key="apagar_marcados")
    assert "(2)" in botao.label
    botao.click().run()
    assert not app.exception
    assert len(historico.listar_experimentos()) == 2


def test_historico_com_backup_abre_sem_erro_e_exporta_um_banco_sqlite(tela):
    tela.button(key="treinar").click().run()
    conteudo = historico.exportar_banco()
    assert conteudo.startswith(b"SQLite format 3")

    pagina = abrir_pagina_historico()
    assert not pagina.exception


def test_formatar_resultado_da_importacao_conta_o_que_aconteceu():
    from laboratorio_ml.tela import pagina_historico

    texto = pagina_historico.formatar_resultado_da_importacao(
        {"novos": 3, "repetidos": 2, "ignorados": 1}
    )
    assert "3 experimentos novos juntados ao histórico" in texto
    assert "2 já existiam e foram pulados" in texto
    assert "1 ignorado por estar com dados quebrados" in texto
    sem_extras = pagina_historico.formatar_resultado_da_importacao(
        {"novos": 1, "repetidos": 1, "ignorados": 0}
    )
    assert sem_extras == (
        "1 experimento novo juntado ao histórico, 1 já existia e foi pulado."
    )
    assert "existia" not in pagina_historico.formatar_resultado_da_importacao(
        {"novos": 1, "repetidos": 0, "ignorados": 0}
    )


@pytest.mark.parametrize("quantidade", [2, 3, 4, 6])
def test_tabela_lado_a_lado_da_espaco_para_os_nomes_e_cabe_na_pagina(quantidade):
    from laboratorio_ml.tela import pagina_historico

    tabela = pd.DataFrame({f"Nº {n}": ["x"] for n in range(quantidade)})
    larguras = pagina_historico._larguras_da_comparacao(tabela)
    nomes = larguras["_index"]["width"]
    experimentos = [larguras[coluna]["width"] for coluna in tabela.columns]
    assert nomes >= 280  # cabe "Profundidade máxima (0 = sem limite)"
    assert min(experimentos) >= 220
    if quantidade <= 3:  # até 3 experimentos, tudo aparece sem rolar para o lado
        assert nomes + sum(experimentos) <= pagina_historico.LARGURA_UTIL_DA_PAGINA


def test_legendas_da_comparacao_nao_dizem_a_cor_da_linha_nem_do_destaque():
    # No tema escuro a linha de variação é clara e o destaque é marrom: dizer
    # "linha escura" ou "linhas em âmbar" estaria errado em um dos temas.
    from laboratorio_ml.tela import pagina_historico

    legenda = pagina_historico.LEGENDA_DA_COMPARACAO
    assert "Linha fina" in legenda
    assert "escura" not in legenda
    assert "âmbar" not in pagina_historico.TITULO_DA_TABELA_LADO_A_LADO


def test_pluralizar_usa_o_singular_so_para_um():

    assert formato.pluralizar(1, "experimento", "experimentos") == "1 experimento"
    assert formato.pluralizar(0, "experimento", "experimentos") == "0 experimentos"
    assert formato.pluralizar(3, "experimento", "experimentos") == "3 experimentos"


def test_lista_do_historico_mostra_so_as_notas_do_teste_por_padrao():
    from laboratorio_ml.tela import pagina_historico

    colunas = pd.Index(
        [
            "Nº",
            "Modelo",
            "Etiquetas",
            "Acurácia (teste)",
            "Acurácia (treino)",
            "Acurácia (chute)",
            "F1 (teste)",
            "F1 (treino)",
        ]
    )
    assert pagina_historico.escolher_colunas_da_lista(colunas) == [
        "Nº",
        "Modelo",
        "Etiquetas",
        "Acurácia (teste)",
        "F1 (teste)",
    ]


def test_confirmacao_de_apagar_fala_no_singular_e_no_plural():
    from laboratorio_ml.tela import pagina_historico

    um = pagina_historico.montar_texto_de_apagar(1)
    varios = pagina_historico.montar_texto_de_apagar(3)
    assert "Vai apagar 1 experimento." in um
    assert "etiquetas dele." in um
    assert "Vai apagar 3 experimentos." in varios
    assert "etiquetas deles." in varios
    assert pagina_historico.montar_aviso_de_apagado(1) == "1 experimento apagado."
    assert pagina_historico.montar_aviso_de_apagado(2) == "2 experimentos apagados."


def abrir_pagina_prever():
    def pagina():
        from laboratorio_ml.tela import pagina_prever

        pagina_prever.mostrar()

    return AppTest.from_function(pagina, default_timeout=ESPERA_MAXIMA).run()


def test_prever_sem_modelo_salvo_explica_como_salvar():
    pagina = abrir_pagina_prever()
    assert not pagina.exception
    assert any("Salvar este modelo" in i.value for i in pagina.info)


def test_salvar_modelo_pela_tela_e_abrir_na_pagina_prever(tela):
    tela.button(key="treinar").click().run()
    tela.button(key="salvar_modelo").click().run()
    assert not tela.exception
    assert any("salvo" in s.value for s in tela.success)
    (experimento,) = historico.listar_experimentos()
    assert modelos_salvos.existe_modelo(experimento["id"])

    pagina = abrir_pagina_prever()
    assert not pagina.exception
    assert pagina.selectbox(key="modelo_salvo").value == experimento["id"]
    assert any(
        "Colunas que o arquivo novo precisa ter" in c.value for c in pagina.caption
    )


def salvar_um_modelo(tela):
    tela.button(key="treinar").click().run()
    tela.button(key="salvar_modelo").click().run()
    (experimento,) = historico.listar_experimentos()
    return experimento["id"]


def test_prever_mostra_o_tamanho_e_o_botao_de_apagar_sem_apagar_sozinho(tela):
    numero = salvar_um_modelo(tela)
    pagina = abrir_pagina_prever()
    assert not pagina.exception
    assert any("Arquivo do modelo:" in c.value for c in pagina.caption)
    pagina.button(key="apagar_modelo").click().run()
    assert not pagina.exception
    assert modelos_salvos.existe_modelo(numero)  # só abriu a confirmação


def prever_pela_tela(numero, linhas_estranhas: bool):
    """Envia linhas do exemplo para o modelo salvo e clica em Prever."""
    pacote = modelos_salvos.carregar_modelo(numero)
    exemplo = exemplos.carregar_exemplo("Demanda alta ou baixa (dias de uma loja)")
    novas = exemplo[pacote["colunas"]].dropna().head(3).copy()
    if linhas_estranhas:
        coluna = next(c for c, tipo in pacote["tipos"].items() if tipo == "numero")
        novas[coluna] = novas[coluna].astype(float)
        novas.iloc[0, novas.columns.get_loc(coluna)] = 10**6
    conteudo = novas.to_csv(index=False, sep=";", decimal=",").encode("utf-8")
    pagina = abrir_pagina_prever()
    pagina.file_uploader(key="prever_arquivo").set_value(
        ("novas.csv", conteudo, "text/csv")
    ).run()
    pagina.button(key="prever").click().run()
    assert not pagina.exception
    assert not pagina.error
    return pagina


def test_prever_avisa_das_linhas_com_dados_fora_do_que_o_modelo_viu(tela):
    pagina = prever_pela_tela(salvar_um_modelo(tela), linhas_estranhas=True)
    (aviso,) = [
        w.value for w in pagina.warning if "fora do que o modelo viu" in w.value
    ]
    assert aviso.startswith("1 de 3 linhas")


def test_tabela_do_prever_tem_probabilidade_com_tres_casas_e_aviso_largo(tela):
    pagina = prever_pela_tela(salvar_um_modelo(tela), linhas_estranhas=True)
    tabela = pagina.dataframe[-1].value
    assert all(len(texto.split(",")[1]) == 3 for texto in tabela["probabilidade"])
    assert tabela["aviso"].str.contains("fora").any()
    configuracao = pagina.dataframe[-1].proto.columns
    larguras = re.findall(r'"width":(\d+)', configuracao.replace(" ", ""))
    assert larguras
    # A coluna do aviso ganha, em pixels, a largura que a frase mais longa pede.
    frase = tabela["aviso"].str.len().max()
    assert int(larguras[-1]) >= frase * pagina_prever.PIXELS_POR_LETRA_DO_AVISO


def test_largura_do_aviso_cresce_com_a_frase_e_tem_minimo_e_maximo():
    curta = pd.Series(["", "a = 1"])
    longa = pd.Series(["x" * 150])
    enorme = pd.Series(["x" * 5000])
    assert (
        pagina_prever._largura_do_aviso(curta) == pagina_prever.LARGURA_MINIMA_DO_AVISO
    )
    assert (
        pagina_prever._largura_do_aviso(longa) > pagina_prever.LARGURA_MINIMA_DO_AVISO
    )
    assert (
        pagina_prever._largura_do_aviso(enorme) == pagina_prever.LARGURA_MAXIMA_DO_AVISO
    )


def test_prever_so_monta_o_csv_de_download_quando_a_pessoa_clica(tela, monkeypatch):
    chamadas = []
    montar_original = exportacao.montar_csv_para_excel

    def montar_contando(tabela):
        chamadas.append(len(tabela))
        return montar_original(tabela)

    monkeypatch.setattr(exportacao, "montar_csv_para_excel", montar_contando)
    prever_pela_tela(salvar_um_modelo(tela), linhas_estranhas=False)
    assert chamadas == []


def test_baixar_previsoes_leva_todas_as_linhas_e_nao_so_as_da_tela(
    tela_csv, monkeypatch
):
    linhas = [f"{i % 9};{(i % 9) * 100}" for i in range(80)]
    _enviar_csv(tela_csv, "andar;preco", linhas).set_value(["andar"]).run()
    salvar_um_modelo(tela_csv)
    baixados = []
    monkeypatch.setattr(
        st, "download_button", lambda *_, data, **__: baixados.append(data)
    )
    quantas = pagina_prever.LINHAS_NA_TELA + 50
    pagina = abrir_pagina_prever()
    novas = "andar;x\n" + "".join(f"{i % 9};{i}\n" for i in range(quantas))
    pagina.file_uploader(key="prever_arquivo").set_value(
        ("novas.csv", novas.encode(), "text/csv")
    ).run()
    pagina.button(key="prever").click().run()
    assert not pagina.exception and not pagina.error
    assert len(pagina.dataframe[-1].value) == pagina_prever.LINHAS_NA_TELA
    baixado = baixados[-1]().decode("utf-8-sig").splitlines()
    assert len(baixado) == 1 + quantas
    assert baixado[-1].startswith(f"{(quantas - 1) % 9};{quantas - 1};")


def test_prever_nao_avisa_quando_as_linhas_sao_como_as_do_treino(tela):
    numero = salvar_um_modelo(tela)
    pacote = modelos_salvos.carregar_modelo(numero)
    # Linhas dentro das faixas e das categorias que o modelo guardou.
    exemplo = exemplos.carregar_exemplo("Demanda alta ou baixa (dias de uma loja)")
    dentro = modelos_salvos.prever(pacote, exemplo[pacote["colunas"]])
    normais = dentro[dentro.get("aviso", "") == ""].head(3)[pacote["colunas"]]
    conteudo = normais.to_csv(index=False, sep=";", decimal=",").encode("utf-8")
    pagina = abrir_pagina_prever()
    pagina.file_uploader(key="prever_arquivo").set_value(
        ("normais.csv", conteudo, "text/csv")
    ).run()
    pagina.button(key="prever").click().run()
    assert not pagina.exception
    assert not any("fora do que o modelo viu" in w.value for w in pagina.warning)


def test_celula_vazia_nao_muda_a_previsao_das_outras_linhas(tela_csv):
    quartos = ["01", "02", "03", "4 ou mais"]
    linhas = [f"{quartos[i % 4]};{i % 9};{(i % 4) * 500 + i % 9}" for i in range(80)]
    colunas = _enviar_csv(tela_csv, "quartos;andar;preco", linhas)
    colunas.set_value(["quartos", "andar"]).run()
    numero = salvar_um_modelo(tela_csv)
    previsoes = {}
    for nome, meio in {"cheio": "02", "vazio": ""}.items():
        pagina = abrir_pagina_prever()
        conteudo = f"quartos;andar\n01;3\n{meio};3\n03;3\n".encode()
        pagina.file_uploader(key="prever_arquivo").set_value(
            ("novos.csv", conteudo, "text/csv")
        ).run()
        pagina.button(key="prever").click().run()
        assert not pagina.exception and not pagina.error
        previsoes[nome] = pagina.dataframe[-1].value
        escritas = previsoes[nome]["previsao"]
        assert escritas.str.fullmatch(r"[\d.]+,\d{3}").all()  # e não 417,2150202
    assert numero and "aviso" not in previsoes["cheio"]
    for linha in (0, 2):
        cheio, vazio = (previsoes[n].iloc[linha] for n in ("cheio", "vazio"))
        assert cheio["previsao"] == vazio["previsao"]
        assert vazio["quartos"] in ("01", "03") and vazio["aviso"] == ""


def test_modelo_salvo_sem_perfil_avisa_que_nao_confere_dados_estranhos(tela):
    numero = salvar_um_modelo(tela)
    pacote = modelos_salvos.carregar_modelo(numero)
    del pacote["perfil"], pacote["versao_diferente"]
    modelos_salvos.salvar_modelo(numero, pacote)
    pagina = abrir_pagina_prever()
    assert not pagina.exception
    assert any("antes dos avisos de dados estranhos" in c.value for c in pagina.caption)


def test_prever_recusa_modelo_que_ficou_no_numero_de_outro_experimento(tela):
    """Backup juntado muda os números; a pasta de modelos copiada continua com os velhos."""
    tela.button(key="treinar").click().run()  # Nº 1, apagado: o backup só tem o Nº 2
    tela.button(key="treinar").click().run()
    tela.button(key="salvar_modelo").click().run()
    tela.button(key="treinar").click().run()  # Nº 3
    historico.apagar_experimentos([1])
    backup = historico.exportar_banco()
    config.CAMINHO_HISTORICO.unlink()
    modelo = modelos_salvos._caminho(2)
    guardado, impressao = modelo.read_bytes(), modelo.with_suffix(".sha256")
    texto = impressao.read_text()
    assert historico.importar_banco(backup)["novos"] == 2  # agora são o Nº 1 e o Nº 2
    modelo.parent.mkdir(exist_ok=True)
    modelo.write_bytes(guardado)
    impressao.write_text(texto)
    # No teste os treinos acontecem no mesmo segundo: aqui o novo Nº 2 ganha outra data.
    with closing(sqlite3.connect(config.CAMINHO_HISTORICO)) as banco, banco:
        banco.execute("UPDATE experimentos SET data_hora = '2026-01-01' WHERE id = 2")

    pagina = abrir_pagina_prever()
    assert not pagina.exception
    assert any("é de outro experimento" in e.value for e in pagina.error)
    assert "apagar_modelo" in [b.key for b in pagina.button]


def test_prever_recusa_um_modelo_alterado_e_ainda_deixa_apagar(tela):
    numero = salvar_um_modelo(tela)
    caminho = modelos_salvos._caminho(numero)
    caminho.write_bytes(caminho.read_bytes() + b"x")
    pagina = abrir_pagina_prever()
    assert any("alterado fora do app" in e.value for e in pagina.error)
    assert "apagar_modelo" in [b.key for b in pagina.button]


def test_prever_avisa_quando_o_modelo_nao_tem_como_ser_conferido(tela):
    numero = salvar_um_modelo(tela)
    modelos_salvos._caminho_da_impressao(numero).unlink()
    pagina = abrir_pagina_prever()
    assert not pagina.exception
    assert any("antes da conferência do arquivo" in c.value for c in pagina.caption)


def test_modelo_estragado_ainda_pode_ser_apagado_pela_pagina_prever(tela):
    numero = salvar_um_modelo(tela)
    modelos_salvos._caminho(numero).write_bytes(b"lixo")
    pagina = abrir_pagina_prever()
    assert any("Não consegui abrir" in e.value for e in pagina.error)
    assert "apagar_modelo" in [b.key for b in pagina.button]


def test_apagar_modelo_salvo_apaga_so_o_arquivo_e_limpa_a_tela(tela):
    numero = salvar_um_modelo(tela)

    def pagina():
        import streamlit as st

        from laboratorio_ml.tela import pagina_prever

        st.session_state["previsoes"] = "velhas"
        pagina_prever.apagar_modelo_salvo(1)
        st.write(st.session_state.pop("mensagem_modelo_apagado"))
        st.write("previsoes" in st.session_state)

    app = AppTest.from_function(pagina, default_timeout=ESPERA_MAXIMA).run()
    assert not app.exception
    assert numero == 1
    assert not modelos_salvos.existe_modelo(numero)
    assert len(historico.listar_experimentos()) == 1  # o experimento continua
    assert "foi apagado" in app.markdown[0].value
    assert "False" in app.markdown[1].value  # as previsões velhas sumiram


def test_prever_abre_o_modelo_do_disco_so_uma_vez_e_de_novo_se_ele_mudar(
    tela, monkeypatch
):
    import streamlit as st

    st.cache_resource.clear()
    tela.button(key="treinar").click().run()
    tela.button(key="salvar_modelo").click().run()
    (experimento,) = historico.listar_experimentos()
    aberturas = []
    original = modelos_salvos.carregar_modelo

    def contar_aberturas(numero):
        aberturas.append(numero)
        return original(numero)

    monkeypatch.setattr(modelos_salvos, "carregar_modelo", contar_aberturas)
    pagina = abrir_pagina_prever()
    pagina.run()
    assert not pagina.exception
    assert aberturas == [experimento["id"]]

    # Salvar de novo troca o arquivo: o modelo velho da memória não pode ser usado.
    pacote = modelos_salvos.carregar_modelo(experimento["id"])
    aberturas.clear()
    modelos_salvos.salvar_modelo(experimento["id"], pacote)
    # Força outra hora de alteração: dois salvamentos seguidos podem empatar no Windows.
    os.utime(modelos_salvos._caminho(experimento["id"]), ns=(1, 1))
    pagina.run()
    assert len(aberturas) == 1


def test_apagar_experimento_apaga_o_modelo_salvo_dele(tela):
    tela.button(key="treinar").click().run()
    tela.button(key="salvar_modelo").click().run()
    (experimento,) = historico.listar_experimentos()
    historico.apagar_experimento(experimento["id"])
    modelos_salvos.apagar_modelo(experimento["id"])
    assert modelos_salvos.numeros_salvos() == set()


def avisos_de_controles_mudados(tela):
    return [i for i in tela.info if "controles mudaram" in i.value]


def test_resultado_novo_nao_traz_o_aviso_de_controles_mudados(tela):
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert avisos_de_controles_mudados(tela) == []
    tela.run()  # qualquer outro clique que não mexe nos controles
    assert avisos_de_controles_mudados(tela) == []


def test_mudar_modelo_depois_de_treinar_avisa_que_o_resultado_ficou_velho(tela):
    tela.button(key="treinar").click().run()
    tela.selectbox(key="modelo").set_value("KNN (vizinhos mais próximos)").run()
    assert not tela.exception
    assert len(avisos_de_controles_mudados(tela)) == 1
    # Voltando ao que era, o resultado volta a combinar e o aviso some.
    tela.selectbox(key="modelo").set_value("Random Forest").run()
    assert avisos_de_controles_mudados(tela) == []


def test_mudar_um_parametro_ou_o_teste_tambem_avisa(tela):
    tela.button(key="treinar").click().run()
    tela.slider(key="tamanho_teste").set_value(0.3).run()
    assert len(avisos_de_controles_mudados(tela)) == 1
    tela.button(key="treinar").click().run()
    assert avisos_de_controles_mudados(tela) == []


def test_resultado_da_busca_tambem_avisa_quando_os_controles_mudam(tela):
    tela.radio(key="modo").set_value("Busca de parâmetros").run()
    caixa = next(c for c in tela.checkbox if c.key.endswith("_variar"))
    caixa.check().run()
    tela.button(key="buscar").click().run()
    assert not tela.exception
    assert avisos_de_controles_mudados(tela) == []
    tela.number_input(key="semente").set_value(7).run()
    assert len(avisos_de_controles_mudados(tela)) == 1


def fazer_busca_de_numero_de_arvores(tela):
    """Busca variando só o número de árvores (10, 255 e 500) no Random Forest."""
    tela.radio(key="modo").set_value("Busca de parâmetros").run()
    tela.checkbox(key="busca_Random Forest_numero_arvores_variar").check().run()
    tela.button(key="buscar").click().run()
    assert not tela.exception


def test_usar_a_melhor_combinacao_da_busca_preenche_o_treino_com_ela(tela):
    fazer_busca_de_numero_de_arvores(tela)
    melhor = tela.session_state["busca"]["tentativas"][0]
    tela.button(key="usar_melhor").click().run()
    assert not tela.exception
    assert tela.radio(key="modo").value == "Um treino"
    assert (
        tela.slider(key="Random Forest_numero_arvores").value
        == melhor["parametros"]["numero_arvores"]
    )
    assert any("carregada" in s.value for s in tela.success)
    # O aviso também aparece junto ao botão, no fim da página (onde a pessoa clicou).
    assert any(
        f"preenchidos com a tentativa Nº {melhor['numero']}" in s.value
        for s in tela.success
    )
    # Pronta para treinar: o resultado novo é um experimento só, fora de busca.
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert historico.listar_experimentos()[0]["grupo_busca"] == 0


def test_nome_dado_ao_melhor_da_busca_vai_para_a_tentativa_e_para_o_treino(tela):
    fazer_busca_de_numero_de_arvores(tela)
    busca = tela.session_state["busca"]
    melhor = busca["tentativas"][0]
    tela.text_input(key=f"nome_da_melhor_{busca['grupo']}").input(
        "  Floresta   campeã "
    ).run()
    tela.button(key="usar_melhor").click().run()
    assert not tela.exception
    # A tentativa da busca, no histórico, ganha o nome (com os espaços arrumados).
    assert historico.buscar_experimento(melhor["numero"])["nome"] == "Floresta campeã"
    # O campo do treino já vem preenchido, e a pessoa ainda pode mudar.
    assert tela.text_input(key="nome_do_experimento_0").value == "Floresta campeã"
    assert any("Floresta campeã" in s.value for s in tela.success)
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert historico.listar_experimentos()[0]["nome"] == "Floresta campeã"
    # Depois de treinar, o campo volta vazio, como em qualquer treino.
    tela.run()
    assert tela.text_input(key="nome_do_experimento_1").value == ""


def test_melhor_da_busca_sem_nome_continua_sem_nome(tela):
    fazer_busca_de_numero_de_arvores(tela)
    melhor = tela.session_state["busca"]["tentativas"][0]
    tela.button(key="usar_melhor").click().run()
    assert not tela.exception
    assert historico.buscar_experimento(melhor["numero"])["nome"] == ""
    assert tela.text_input(key="nome_do_experimento_0").value == ""


def test_usar_a_melhor_combinacao_avisa_se_a_tentativa_foi_apagada(tela):
    fazer_busca_de_numero_de_arvores(tela)
    melhor = tela.session_state["busca"]["tentativas"][0]
    historico.apagar_experimento(melhor["numero"])
    tela.button(key="usar_melhor").click().run()
    assert not tela.exception
    assert any("foi apagada do histórico" in e.value for e in tela.error)


def test_assinatura_nao_muda_se_os_controles_mudarem_depois():
    from laboratorio_ml.tela import pagina_treinar

    escolhas = {"colunas": ["a"], "parametros": {"x": 1}}
    guardada = pagina_treinar.montar_assinatura("dados", escolhas, 0, None, None)
    escolhas["colunas"].append("b")
    escolhas["parametros"]["x"] = 2
    assert guardada["escolhas"] == {"colunas": ["a"], "parametros": {"x": 1}}


def test_nao_deixa_salvar_modelo_de_um_experimento_ja_apagado(tela):
    tela.button(key="treinar").click().run()
    (experimento,) = historico.listar_experimentos()
    historico.apagar_experimento(experimento["id"])
    tela.run()
    assert not tela.exception
    assert "salvar_modelo" not in [b.key for b in tela.button]
    assert any("foi apagado do histórico" in c.value for c in tela.caption)
    assert modelos_salvos.numeros_salvos() == set()


def test_coluna_que_copia_o_alvo_fica_de_fora_e_aviso_aparece_se_for_escolhida(
    tela_csv,
):
    linhas = [f"{(i * 7) % 13};{i % 5};{(i % 5) * 10}" for i in range(40)]
    conteudo = "\n".join(["numero;nota;nota_x10", *linhas]).encode("utf-8")
    tela_csv.file_uploader(key="arquivo").set_value(
        ("n.csv", conteudo, "text/csv")
    ).run()
    escolha = next(s for s in tela_csv.selectbox if s.label.startswith("Alvo"))
    escolha.select("nota").run()
    colunas = next(m for m in tela_csv.multiselect if m.label.startswith("Colunas"))
    assert colunas.value == ["numero"]
    assert any(
        "Deixadas de fora porque parecem cópia" in c.value for c in tela_csv.caption
    )
    assert not any("parece(m) uma cópia" in w.value for w in tela_csv.warning)
    colunas.set_value(["numero", "nota_x10"]).run()
    assert any("parece(m) uma cópia" in w.value for w in tela_csv.warning)


def test_resultado_sem_sinal_mostra_o_aviso_do_chute_na_tela(tela_csv):
    azar = np.random.default_rng(4)
    linhas = [
        f"{azar.normal():.3f};{'b' if azar.random() < 0.1 else 'a'}" for _ in range(300)
    ]
    conteudo = "\n".join(["x;classe", *linhas]).encode("utf-8")
    tela_csv.file_uploader(key="arquivo").set_value(
        ("sem_sinal.csv", conteudo, "text/csv")
    ).run()
    tela_csv.selectbox(key="modelo").select("Árvore de decisão").run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert any("não passou do chute" in w.value for w in tela_csv.warning)


def test_caixa_de_peso_das_classes_so_aparece_na_classificacao(tela):
    chave = "Random Forest_peso_das_classes"
    tela.selectbox(key="modelo").select("Random Forest").run()
    assert chave in [s.key for s in tela.selectbox]
    tela.selectbox(key="modelo").select("KNN (vizinhos mais próximos)").run()
    assert "KNN (vizinhos mais próximos)_peso_das_classes" not in [
        s.key for s in tela.selectbox
    ]
    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)").run()
    tela.selectbox(key="modelo").select("Random Forest").run()
    assert chave not in [s.key for s in tela.selectbox]


def test_treinar_com_peso_das_classes_guarda_a_escolha_no_historico(tela):
    tela.selectbox(key="modelo").select("Random Forest").run()
    tela.selectbox(key="Random Forest_peso_das_classes").select(
        "Mais peso para a classe rara"
    ).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    (experimento,) = historico.listar_experimentos()
    assert (
        experimento["parametros"]["peso_das_classes"] == "Mais peso para a classe rara"
    )


def test_repetir_devolve_o_peso_das_classes_e_experimento_antigo_nao_quebra(tela):
    tela.selectbox(key="modelo").select("Random Forest").run()
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    chave = "Random Forest_peso_das_classes"
    com_peso = original | {
        "parametros": original["parametros"]
        | {"peso_das_classes": "Mais peso para a classe rara"}
    }
    nova = abrir_tela_repetindo(com_peso)
    assert not nova.exception
    assert nova.selectbox(key=chave).value == "Mais peso para a classe rara"

    sem_a_chave = {
        k: v for k, v in original["parametros"].items() if k != "peso_das_classes"
    }
    antiga = abrir_tela_repetindo(original | {"parametros": sem_a_chave})
    assert not antiga.exception
    assert antiga.selectbox(key=chave).value == "Igual para todas"


def test_tela_avisa_o_que_a_leitura_do_csv_mudou(tela_csv):
    linhas = [
        f"{(i * 7) % 13};{'NA' if i < 3 else 'A'};{'a' if i % 2 else 'b'}"
        for i in range(40)
    ]
    _enviar_csv(tela_csv, "medida ;cidade;classe", linhas)
    assert not tela_csv.exception
    (aviso,) = [i.value for i in tela_csv.info if "Na leitura do CSV" in i.value]
    assert "cidade (3)" in aviso and "espaços" in aviso


def _enviar_csv(tela_csv, cabecalho, linhas):
    conteudo = "\n".join([cabecalho, *linhas]).encode("utf-8")
    tela_csv.file_uploader(key="arquivo").set_value(
        ("d.csv", conteudo, "text/csv")
    ).run()
    return next(m for m in tela_csv.multiselect if m.label.startswith("Colunas"))


def test_identificador_fica_de_fora_e_aviso_aparece_se_for_escolhido(tela_csv):
    linhas = [f"{i};{(i * 7) % 13};{'a' if i % 3 else 'b'}" for i in range(60)]
    colunas = _enviar_csv(tela_csv, "id;medida;classe", linhas)
    assert colunas.value == ["medida"]
    assert any(
        "porque parecem um número de identificação: id" in c.value
        for c in tela_csv.caption
    )
    colunas.set_value(["id", "medida"]).run()
    assert any("número de identificação" in w.value for w in tela_csv.warning)


def test_aviso_de_linhas_repetidas_aparece_so_quando_sao_muitas(tela_csv):
    diferentes = [f"{i % 11};{(i * 5) % 17};{'a' if i % 3 else 'b'}" for i in range(40)]
    _enviar_csv(tela_csv, "x;y;classe", diferentes)
    assert not any("são idênticas a outra" in w.value for w in tela_csv.warning)
    repetidas = ["1;1;a"] * 30 + diferentes
    _enviar_csv(tela_csv, "x;y;classe", repetidas)
    assert any("são idênticas a outra" in w.value for w in tela_csv.warning)


def test_repetir_experimento_antigo_de_exemplo_aceita_o_nome_alvo_antigo(tela):
    tela.selectbox(key="exemplo").select(
        "Demanda alta ou baixa (dias de uma loja)"
    ).run()
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    antigo = original | {
        "alvo": "alvo",
        "colunas": ["promocao", "chuva_mm"],
        "impressao_digital": "00000000",  # o código de antes de renomear a coluna
    }
    nova = abrir_tela_repetindo(antigo)
    assert not nova.exception
    assert not nova.warning
    assert (
        nova.selectbox(key="alvo_Demanda alta ou baixa (dias de uma loja)").value
        == "demanda"
    )
    assert nova.multiselect[0].value == ["promocao", "chuva_mm"]


def test_treino_com_nome_salva_o_nome_mostra_no_titulo_e_esvazia_o_campo(tela):
    tela.text_input(key="nome_do_experimento_0").input("  Floresta   rasa ").run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    (experimento,) = historico.listar_experimentos()
    assert experimento["nome"] == "Floresta rasa"
    assert "Floresta rasa" in tela.session_state["titulo_resultado"]
    # O campo já volta vazio na mesma hora: a tela mostra o que o próximo clique salva.
    assert [(c.key, c.value) for c in tela.text_input] == [
        ("nome_do_experimento_1", "")
    ]
    tela.button(key="treinar").click().run()
    assert [e["nome"] for e in historico.listar_experimentos()] == ["", "Floresta rasa"]


def test_nome_continua_no_campo_quando_o_treino_da_erro(tela_csv):
    linhas = [f"{i % 7};{'a' if i % 2 else 'b'}" for i in range(40)]
    _enviar_csv(tela_csv, "x;alvo", linhas)
    tela_csv.selectbox(key="modelo").select(modelos.KNN).run()
    tela_csv.slider(key=f"{modelos.KNN}_vizinhos").set_value(50)
    tela_csv.text_input(key="nome_do_experimento_0").input("Meu KNN").run()
    tela_csv.button(key="treinar").click().run()
    assert any("vizinhos" in e.value for e in tela_csv.error)
    assert tela_csv.text_input(key="nome_do_experimento_0").value == "Meu KNN"


def test_treino_sem_nome_continua_com_o_titulo_de_sempre(tela):
    tela.button(key="treinar").click().run()
    (experimento,) = historico.listar_experimentos()
    assert experimento["nome"] == ""
    titulo = tela.session_state["titulo_resultado"]
    assert titulo.startswith(f"Experimento {experimento['id']}: ")
    assert "(" not in titulo.split(" em ")[0]


def test_historico_mostra_e_troca_o_nome_do_experimento(tela):
    tela.text_input(key="nome_do_experimento_0").input("Primeiro").run()
    tela.button(key="treinar").click().run()
    numero = historico.listar_experimentos()[0]["id"]
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert pagina.dataframe[0].value["Nome"].tolist() == ["Primeiro"]
    pagina.text_input(key=f"nome_{numero}").input("Segundo").run()
    pagina.button(key="salvar_anotacoes").click().run()
    assert not pagina.exception
    assert historico.buscar_experimento(numero)["nome"] == "Segundo"


@pytest.mark.parametrize(
    ("avisos", "trechos"),
    [
        (["novo", ""], ["1 de 2 linhas tem dados", "A previsão dessa linha tem"]),
        (["novo", "x"], ["2 de 2 linhas têm dados", "A previsão dessas linhas tem"]),
    ],
)
def test_aviso_do_prever_concorda_com_a_quantidade(monkeypatch, avisos, trechos):
    mostrados = []
    monkeypatch.setattr(pagina_prever.st, "warning", mostrados.append)
    previsoes = pd.DataFrame({"previsao": [1, 2], "aviso": avisos})
    previsoes.attrs["coluna_aviso"] = "aviso"
    pagina_prever._avisar_dados_estranhos(previsoes)
    assert all(trecho in mostrados[0] for trecho in trechos), mostrados[0]


def test_lista_de_modelos_do_prever_mostra_o_nome_quando_existe():
    experimento = {
        "id": 5,
        "nome": "Floresta rasa",
        "modelo": "Random Forest",
        "dados": "Calote",
        "data_hora": "2026-12-20 10:30:15",
    }
    rotulo = pagina_prever._rotular_modelo(experimento)
    assert rotulo == "Nº 5 · Floresta rasa · Random Forest em Calote (2026-12-20 10:30)"
    sem_nome = pagina_prever._rotular_modelo(experimento | {"nome": ""})
    assert sem_nome == "Nº 5 · Random Forest em Calote (2026-12-20 10:30)"


# --- Separar treino e teste pelo tempo ---


def achar_selectbox(app, rotulo):
    return next(s for s in app.selectbox if s.label == rotulo)


def vendas_do_dia(i):
    """Vendas que sobem com o tempo, mais um efeito do estoque (que não é cópia delas)."""
    return i * 3 + (i * 7) % 13


def montar_csv_com_datas(linhas=40, estragar=False):
    """Vendas por dia, com a data em DD/MM/AAAA e as linhas embaralhadas."""
    dias = pd.date_range("2024-01-01", periods=linhas)
    corpo = [
        f"{dia:%d/%m/%Y};{(i * 7) % 13};{i % 2};{vendas_do_dia(i)}"
        for i, dia in enumerate(dias)
    ]
    if estragar:
        corpo[5] = "ontem à tarde;9;1;30"
    ordem = np.random.default_rng(0).permutation(linhas)
    cabecalho = "data;estoque;promocao;vendas"
    return "\n".join([cabecalho, *(corpo[i] for i in ordem)]).encode("utf-8")


def enviar_csv_com_datas(tela_csv, **opcoes):
    tela_csv.file_uploader(key="arquivo").set_value(
        ("vendas.csv", montar_csv_com_datas(**opcoes), "text/csv")
    ).run()


def test_treinar_pelo_tempo_com_a_ordem_do_arquivo_guarda_a_divisao(tela):
    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)").run()
    assert tela.radio(key="divisao_modo").value == "sorteio"
    tela.radio(key="divisao_modo").set_value("tempo").run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    assert not tela.error
    (experimento,) = historico.listar_experimentos()
    assert experimento["divisao"] == {"modo": "tempo", "coluna": ""}
    assert any("separados pelo tempo" in c.value for c in tela.caption)


def test_validacao_cruzada_no_tempo_esconde_o_sorteio_e_fala_em_janelas(tela):
    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)").run()
    tela.radio(key="divisao_modo").set_value("tempo").run()
    tela.checkbox(key="validacao").check().run()
    assert not [s for s in tela.slider if s.key == "repeticoes"]
    tela.button(key="treinar").click().run()
    assert not tela.exception
    (experimento,) = historico.listar_experimentos()
    assert experimento["validacao"]["no_tempo"] is True
    assert any("janelas no tempo" in m.value for m in tela.markdown)


def test_coluna_de_data_ordena_o_tempo_e_nao_entra_no_modelo(tela_csv):
    enviar_csv_com_datas(tela_csv)
    tela_csv.radio(key="divisao_modo").set_value("tempo").run()
    achar_selectbox(tela_csv, "Ordem do tempo").select("data").run()
    assert any('"data" só ordena' in c.value for c in tela_csv.caption)
    colunas = next(
        m for m in tela_csv.multiselect if m.label == "Colunas que o modelo pode usar"
    )
    colunas.select("data").run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert not tela_csv.error
    (experimento,) = historico.listar_experimentos()
    assert experimento["divisao"] == {"modo": "tempo", "coluna": "data"}
    assert "data" not in experimento["colunas"]
    # O teste são os dias mais recentes (os últimos 8 de 40), mesmo com as linhas embaralhadas.
    real = tela_csv.session_state["resultado"]["previsoes"]["Real"].tolist()
    assert real == [float(vendas_do_dia(i)) for i in range(32, 40)]


def test_data_ilegivel_mostra_mensagem_clara_e_nao_salva(tela_csv):
    enviar_csv_com_datas(tela_csv, estragar=True)
    tela_csv.radio(key="divisao_modo").set_value("tempo").run()
    achar_selectbox(tela_csv, "Ordem do tempo").select("data").run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert "não são datas nem números" in tela_csv.error[0].value
    assert historico.listar_experimentos() == []


def test_repetir_experimento_pelo_tempo_preenche_o_modo_e_a_coluna(tela_csv):
    enviar_csv_com_datas(tela_csv)
    tela_csv.radio(key="divisao_modo").set_value("tempo").run()
    achar_selectbox(tela_csv, "Ordem do tempo").select("data").run()
    tela_csv.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()

    nova = abrir_tela_repetindo(original)
    nova.file_uploader(key="arquivo").set_value(
        ("vendas.csv", montar_csv_com_datas(), "text/csv")
    ).run()
    assert not nova.exception
    assert nova.radio(key="divisao_modo").value == "tempo"
    assert achar_selectbox(nova, "Ordem do tempo").value == "data"


def test_busca_pelo_tempo_diz_que_a_validacao_anda_em_janelas(tela):
    preparar_busca(tela, "Demanda de sorvete (vendas por dia)")
    tela.radio(key="divisao_modo").set_value("tempo").run()
    tela.checkbox(
        key="busca_Árvore de decisão_profundidade_maxima_variar"
    ).check().run()
    tela.number_input(
        key="busca_Árvore de decisão_profundidade_maxima_quantidade"
    ).set_value(3).run()
    tela.button(key="buscar").click().run()
    assert not tela.exception
    assert not tela.error
    assert any("janelas no tempo" in c.value for c in tela.caption)
    divisoes = {e["divisao"]["modo"] for e in historico.listar_experimentos()}
    assert divisoes == {"tempo"}


def test_usar_a_melhor_volta_a_ordem_do_tempo_para_a_das_linhas(tela):
    preparar_busca(tela, "Demanda de sorvete (vendas por dia)")
    tela.radio(key="divisao_modo").set_value("tempo").run()
    tela.checkbox(
        key="busca_Árvore de decisão_profundidade_maxima_variar"
    ).check().run()
    tela.button(key="buscar").click().run()
    melhor = tela.session_state["busca"]["tentativas"][0]

    ordem = next(s for s in tela.selectbox if s.label == "Ordem do tempo")
    ordem.select("temperatura").run()
    next(b for b in tela.button if b.label == "Usar a melhor combinação").click().run()

    ordem = next(s for s in tela.selectbox if s.label == "Ordem do tempo")
    assert ordem.value == treino.ORDEM_DO_ARQUIVO
    tela.button(key="treinar").click().run()
    assert not tela.exception
    refeito = historico.listar_experimentos()[0]
    assert refeito["notas_teste"] == melhor["notas_teste"]


@pytest.mark.parametrize(
    ("modo", "vezes", "faixa"),
    [("sorteio", 25, "entre as dobras"), ("tempo", 5, "há uma divisão só")],
)
def test_legendas_da_curva_combinam_com_a_separacao(tela, modo, vezes, faixa):
    tela.radio(key="divisao_modo").set_value(modo).run()
    tela.button(key="treinar").click().run()
    assert any(f"treina o modelo {vezes} vezes" in c.value for c in tela.caption)
    tela.button(key="curva").click().run()
    assert any(faixa in c.value for c in tela.caption)


def test_semente_pelo_tempo_nao_fala_em_sorteio_e_guarda_o_valor(tela):
    tela.number_input(key="semente").set_value(7).run()
    assert tela.number_input(key="semente").label == "Semente (repete o mesmo sorteio)"
    tela.radio(key="divisao_modo").set_value("tempo").run()
    campo = tela.number_input(key="semente")
    assert campo.label == "Semente (repete o mesmo resultado)"
    assert campo.value == 7
    tela.radio(key="divisao_modo").set_value("sorteio").run()
    assert tela.number_input(key="semente").value == 7


def avisos_da_repeticao(nova):
    """Os avisos da tela, sem o das classes desiguais, que é dos dados."""
    return [w.value for w in nova.warning if "Classes desiguais" not in w.value]


@pytest.mark.parametrize(
    ("mudanca", "trecho"),
    [
        ({"parametros": {"inventado": 1}}, '"inventado" não existe mais'),
        ({"parametros": {"numero_arvores": 9999}}, "(9999) não é mais aceito"),
        ({"parametros": {}}, '"Número de árvores": não foi guardado'),
        ({"tamanho_teste": 0.9}, '"Tamanho do teste": o valor guardado (0,9)'),
        ({"semente": -3}, '"Semente"'),
        ({"preparacao": {"escala": "gigante"}}, '"Escala dos números"'),
        ({"preparacao": {"escala": 0.5}}, "o valor guardado (0,5)"),
        ({"preparacao": {"magia": "sim"}}, '"magia" não existe mais'),
        ({"divisao": {"modo": "lua"}}, 'O modo de separar "lua"'),
        ({"modelo": "Rede neural"}, 'O modelo "Rede neural" não existe'),
    ],
)
def test_repetir_avisa_o_que_nao_deu_para_restaurar(tela, mudanca, trecho):
    tela.selectbox(key="modelo").select("Random Forest").run()
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    mudado = original | mudanca
    for campo in ("parametros", "preparacao"):
        if mudanca.get(campo):
            mudado[campo] = original[campo] | mudanca[campo]
    nova = abrir_tela_repetindo(mudado)
    assert not nova.exception
    assert any(trecho in aviso for aviso in avisos_da_repeticao(nova))
    assert "repeticao_avisos" not in nova.session_state


@pytest.mark.parametrize("modelo", list(modelos.PARAMETROS))
def test_repetir_um_treino_de_agora_nao_gera_aviso(tela, modelo):
    tela.selectbox(key="modelo").select(modelo).run()
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    assert avisos_da_repeticao(abrir_tela_repetindo(original)) == []


def test_repetir_parametro_que_nao_cabe_volta_ao_padrao(tela):
    tela.selectbox(key="modelo").select("Random Forest").run()
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    ruim = original["parametros"] | {"numero_arvores": 9999}
    nova = abrir_tela_repetindo(original | {"parametros": ruim})
    assert nova.slider(key="Random Forest_numero_arvores").value == 100


def test_repetir_com_outra_versao_avisa_qual_mudou(tela):
    tela.button(key="treinar").click().run()
    (original,) = historico.listar_experimentos()
    antigas = original["versoes"] | {"scikit-learn": "0.1.0"}
    nova = abrir_tela_repetindo(original | {"versoes": antigas})
    assert any("scikit-learn 0.1.0 (agora" in a for a in avisos_da_repeticao(nova))


def test_treino_guarda_o_tempo(tela):
    tela.button(key="treinar").click().run()
    assert any("O treino levou" in c.value for c in tela.caption)
    (salvo,) = historico.listar_experimentos()
    assert salvo["segundos_treino"] > 0


def test_historico_mostra_os_graficos_guardados_sem_treinar(tela):
    tela.button(key="treinar").click().run()
    (salvo,) = historico.listar_experimentos()
    assert salvo["importancia"]["colunas"]
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert any("Colunas mais importantes" in m.value for m in pagina.markdown)
    assert not any("não foi guardada" in c.value for c in pagina.caption)


def test_tela_e_historico_mostram_o_que_o_chute_respondeu(tela):
    tela.button(key="treinar").click().run()
    assert any("ele respondeu sempre" in c.value for c in tela.caption)
    (salvo,) = historico.listar_experimentos()
    resposta = salvo["reguas"]["chute"]["resposta"]
    mostrado = pagina_historico.montar_configuracao(salvo)["Resposta do chute"]
    assert mostrado == escrever_resposta(resposta)


def test_pelo_tempo_a_tela_e_o_historico_mostram_o_chute_recente(tela_csv):
    tela_csv.file_uploader(key="arquivo").set_value(
        ("casas.csv", montar_csv_de_casas(60), "text/csv")
    ).run()
    tela_csv.radio(key="divisao_modo").set_value("tempo").run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert any("há também o chute recente" in c.value for c in tela_csv.caption)
    (salvo,) = historico.listar_experimentos()
    configuracao = pagina_historico.montar_configuracao(salvo)
    assert "Chute recente" in configuracao
    # Uma linha por nota: juntas numa célula, a última saía cortada.
    for regua in ("Chute recente", "Árvore pequena"):
        for nota in ("MAE", "RMSE", "R²"):
            escrita = configuracao[f"{regua} no teste ({nota})"]
            assert re.fullmatch(r"-?[\d.]+,\d{3}", escrita), escrita


def test_treino_mostra_a_tabela_de_reguas_e_as_perguntas(tela):
    tela.button(key="treinar").click().run()
    assert not tela.exception
    (tabela,) = [t.value for t in tela.table]
    assert list(tabela.index) == [
        "Chute",
        "Árvore pequena (até 3 perguntas)",
        "Seu modelo",
    ]
    (salvo,) = historico.listar_experimentos()
    assert salvo["reguas"]["arvore"]["regra"]
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert any("até" in t.value or "?" in t.value for t in pagina.text)


def test_historico_mostra_o_experimento_como_codigo_python(tela):
    tela.button(key="treinar").click().run()
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    (codigo,) = pagina.code
    assert "fluxo.fit(entradas_treino, real_treino)" in codigo.value
    assert any(e.label == "Ver como código Python" for e in pagina.expander)


def test_exemplo_aposentado_explica_em_vez_de_mostrar_codigo():
    historico.salvar_experimento(
        {
            "dados": exemplos.APOSENTADOS[0],
            "linhas": 10,
            "colunas": ["a"],
            "alvo": "b",
            "tipo_problema": "Classificação",
            "modelo": modelos.ARVORE_DECISAO,
            "parametros": {},
            "tamanho_teste": 0.2,
            "semente": 1,
            "notas_treino": {"F1": 1.0},
            "notas_teste": {"F1": 1.0},
        }
    )
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    assert not pagina.code
    assert any("saíram dos exemplos" in i.value for i in pagina.info)


def test_modelo_que_empata_com_o_chute_nao_e_chamado_de_chute(tela_csv):
    # 92% de uma classe e colunas ao acaso: o modelo linear responde sempre a comum.
    azar = np.random.default_rng(0)
    linhas = [
        f"{azar.integers(18, 80)};{'rara' if i % 12 == 0 else 'comum'}"
        for i in range(400)
    ]
    _enviar_csv(tela_csv, "idade;classe", linhas)
    tela_csv.selectbox(key="modelo").select(modelos.LINEAR).run()
    tela_csv.button(key="treinar").click().run()
    resultado = tela_csv.session_state["resultado"]
    assert resultado["notas_teste"] == resultado["notas_referencia"]
    assert not any("próprio chute" in c.value for c in tela_csv.caption)
    assert "Seu modelo" in tela_csv.table[0].value.index


def test_treinar_o_chute_diz_que_e_o_proprio_chute(tela):
    tela.selectbox(key="modelo").select(modelos.REFERENCIA).run()
    tela.button(key="treinar").click().run()
    assert any("Este é o próprio chute" in c.value for c in tela.caption)
    assert "Seu modelo" not in tela.table[0].value.index


def test_tela_sem_a_arvore_pequena_mostra_as_outras_linhas(tela_csv):
    # O alvo oscila bastante, para "massa" não parecer uma cópia dele.
    linhas = [f"{i}5e39;{i + i * 7 % 60}" for i in range(1, 60)]
    _enviar_csv(tela_csv, "massa;valor", linhas)
    tela_csv.selectbox(key="modelo").select(modelos.LINEAR).run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert not tela_csv.error
    assert list(tela_csv.table[0].value.index) == ["Chute", "Seu modelo"]


def test_historico_do_chute_em_regressao_nao_manda_repetir(tela):
    tela.selectbox(key="exemplo").select("Demanda de sorvete (vendas por dia)")
    tela.selectbox(key="modelo").select(modelos.REFERENCIA).run()
    tela.button(key="treinar").click().run()
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    legendas = [c.value for c in pagina.caption]
    assert any("O chute não olha as colunas" in legenda for legenda in legendas)
    assert not any("Repita o experimento" in legenda for legenda in legendas)


@pytest.mark.parametrize(
    ("exemplo", "metades"),
    [
        ("Demanda de sorvete (vendas por dia)", 0),
        ("Demanda alta ou baixa (dias de uma loja)", 2),
        # Classes de nomes compridos: um gráfico embaixo do outro.
        ("Falha de máquinas (sensores de uma fábrica)", 0),
    ],
)
def test_grafico_guardado_sozinho_usa_a_largura_toda(tela, exemplo, metades):
    tela.selectbox(key="exemplo").select(exemplo).run()
    tela.button(key="treinar").click().run()
    pagina = abrir_pagina_historico()
    assert not pagina.exception
    com_titulo_de_grafico = [
        coluna
        for coluna in pagina.columns
        if any(
            "Matriz de confusão" in m.value or "Colunas mais importantes" in m.value
            for m in coluna.markdown
        )
    ]
    assert len(com_titulo_de_grafico) == metades


@pytest.mark.parametrize(
    ("exemplo", "lado_a_lado"),
    [
        ("Demanda alta ou baixa (dias de uma loja)", 3),
        ("Falha de máquinas (sensores de uma fábrica)", 0),
    ],
)
def test_resultado_com_nomes_compridos_poe_os_graficos_em_largura_total(
    tela, exemplo, lado_a_lado
):
    tela.selectbox(key="exemplo").select(exemplo).run()
    tela.button(key="treinar").click().run()
    assert not tela.exception
    titulos = ("Matriz de confusão", "Colunas mais importantes", "Curva ROC")
    em_colunas = [
        coluna
        for coluna in tela.columns
        if any(titulo in m.value for m in coluna.markdown for titulo in titulos)
    ]
    assert len(em_colunas) == lado_a_lado


def test_codigo_python_do_historico_quebra_as_linhas_longas(tela):
    tela.button(key="treinar").click().run()
    (codigo,) = abrir_pagina_historico().code
    assert codigo.proto.wrap_lines


CLASSE_COM_LINK = "_baixo_ [ver](x)"
CLASSE_COM_FORMULA = "R$ 1.000 a R$ 2.000"


@pytest.mark.parametrize("modelo", [modelos.LINEAR, modelos.REFERENCIA])
def test_nome_de_classe_do_arquivo_nao_vira_link_nem_formula(tela_csv, modelo):
    # Poucas linhas da classe rara: aparecem a frase do chute e os dois avisos.
    azar = np.random.default_rng(0)
    linhas = [
        f"{azar.integers(99)};{CLASSE_COM_FORMULA if i % 12 == 0 else CLASSE_COM_LINK}"
        for i in range(120)
    ]
    _enviar_csv(tela_csv, "idade;faixa", linhas)
    tela_csv.selectbox(key="modelo").select(modelo).run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    tabela = abrir_pagina_historico().table[0].value["Valor"]
    textos = [
        *[c.value for c in tela_csv.caption if "respondeu sempre" in c.value],
        *[w.value for w in tela_csv.warning],
        tabela["Resposta do chute"],
    ]
    com_nome = [t for t in textos if "baixo" in t or "1.000" in t]
    assert len(com_nome) == 4
    for texto in com_nome:
        assert CLASSE_COM_LINK not in texto and CLASSE_COM_FORMULA not in texto
        assert r"\[ver\]" in texto or r"R\$ 1.000" in texto


def test_nome_de_classe_na_mensagem_de_erro_nao_vira_link(tela_csv):
    linhas = [f"{i};{'a' if i % 2 else 'b'}" for i in range(40)]
    _enviar_csv(tela_csv, "idade;faixa", [*linhas, f"3;{CLASSE_COM_LINK}"])
    tela_csv.button(key="treinar").click().run()
    (erro,) = tela_csv.error
    assert "só aparece 1 vez" in erro.value
    assert r"\_baixo\_ \[ver\](x)" in erro.value


def treinar_alvo_na_escala(tela_csv, escala):
    azar = np.random.default_rng(2)
    linhas = []
    for x in range(1, 80):
        alvo = f"{(x % 9 + azar.random() * 4) * escala:.12f}".replace(".", ",")
        linhas.append(f"{x % 9};{alvo}")
    _enviar_csv(tela_csv, "medida;peso", linhas)
    tela_csv.checkbox(key="validacao").check().run()
    tela_csv.button(key="treinar").click().run()
    assert not tela_csv.exception
    assert not tela_csv.error


def test_alvo_muito_pequeno_aparece_por_extenso_em_todas_as_telas(tela_csv):
    treinar_alvo_na_escala(tela_csv, 0.000001)
    pagina = abrir_pagina_historico()
    detalhes = pagina.table[0].value["Valor"]
    escritos = [
        *[m.value for m in tela_csv.metric if m.label.startswith(("MAE", "RMSE"))],
        *[m.delta for m in tela_csv.metric if m.label.startswith(("MAE", "RMSE"))],
        *tela_csv.table[0].value[["MAE", "RMSE"]].to_numpy().ravel(),
        *pagina.dataframe[0].value[["MAE (teste)", "RMSE (chute)"]].iloc[0],
        detalhes["Árvore pequena no teste (MAE)"],
        detalhes["Validação cruzada (MAE)"],
    ]
    for texto in escritos:
        assert "0,00000" in texto, texto
        assert not re.fullmatch(r"\D*0,0+( contra o chute)?", texto), texto
    frases = [c.value for c in tela_csv.caption] + [t.value for t in pagina.text]
    assert not any(re.search(r"\de-\d", frase) for frase in frases)
    csv = pagina_historico.montar_csv(historico.listar_experimentos()).decode("utf-8")
    assert "0,0;0,0;0,0" not in csv


def test_numeros_grandes_tem_o_mesmo_formato_na_frase_na_tabela_e_na_regra(tela_csv):
    treinar_alvo_na_escala(tela_csv, 10_000_000)
    com_milhar = r"-?\d{1,3}(\.\d{3})+,\d+"
    for texto in tela_csv.table[0].value["MAE"]:
        assert re.fullmatch(com_milhar, texto), texto
    (frase,) = [c.value for c in tela_csv.caption if "respondeu sempre" in c.value]
    assert re.search(com_milhar, frase)
    regra = historico.listar_experimentos()[0]["reguas"]["arvore"]["regra"]
    assert re.search(com_milhar, " ".join(regra))


def test_o_menu_lateral_abre_a_documentacao_em_outra_aba(tela):
    # Trocar de página volta as escolhas ao padrão; o link abre sem sair do treino.
    botoes = tela.sidebar.get("link_button")
    assert [(b.proto.label, b.proto.url) for b in botoes] == [
        ("Documentação em nova aba", "documentacao")
    ]


def test_numero_de_44_algarismos_nao_derruba_as_paginas(tela_csv):
    linhas = [
        f"{'35' * 20}{i + 1000};{i % 7};{'a' if i % 2 else 'b'}" for i in range(40)
    ]
    colunas = _enviar_csv(tela_csv, "chave;x;classe", linhas)
    assert not tela_csv.exception
    colunas.set_value(["x"]).run()
    salvar_um_modelo(tela_csv)
    pagina = abrir_pagina_prever()
    pagina.file_uploader(key="prever_arquivo").set_value(
        ("n.csv", "\n".join(["chave;x;classe", *linhas]).encode(), "text/csv")
    ).run()
    pagina.button(key="prever").click().run()
    assert not pagina.exception and not pagina.error


def test_tela_explica_por_que_a_coluna_de_texto_ficou_de_fora(tela_csv):
    linhas = [f"{i};R$ {i},50;{'a' if i % 3 else 'b'}" for i in range(20, 60)]
    colunas = _enviar_csv(
        tela_csv, "idade;preco;classe", [*linhas, *linhas, "Total;R$ 9;"]
    )
    assert colunas.value == []

    def legendas():
        return " ".join(c.value for c in tela_csv.caption if "mais de 20" in c.value)

    assert 'idade (por exemplo, "Total")' in legendas()
    assert "preco (por exemplo" in legendas()
    colunas.set_value(["preco"]).run()
    assert "idade" in legendas() and "preco" not in legendas()


def test_caixa_das_colunas_vazia_fala_portugues(tela):
    # Sem placeholder o Streamlit escreve "Choose options".
    (campo,) = [m for m in tela.multiselect if m.label.startswith("Colunas que o")]
    assert campo.proto.placeholder == "Escolha as colunas"
