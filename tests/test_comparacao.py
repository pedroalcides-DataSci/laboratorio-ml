import pytest

from laboratorio_ml import config
from laboratorio_ml.motor import historico, modelos
from laboratorio_ml.motor.preparacao import PADRAO_SEM_ESCALA
from laboratorio_ml.motor.treino import DIVISAO_PADRAO
from laboratorio_ml.tela import pagina_historico as pagina

BASE = {
    "dados": "iris",
    "impressao_digital": "aaaaaaaa",
    "linhas": 150,
    "colunas": ["a", "b"],
    "alvo": "especie",
    "tipo_problema": "Classificação",
    "modelo": modelos.RANDOM_FOREST,
    "parametros": modelos.parametros_padrao(modelos.RANDOM_FOREST),
    "tamanho_teste": 0.2,
    "semente": 42,
    "notas_treino": {"Acurácia": 1.0, "F1": 1.0},
    "notas_teste": {"Acurácia": 0.9, "F1": 0.88},
    "notas_referencia": {"Acurácia": 0.33, "F1": 0.17},
    "validacao": {},
    "preparacao": PADRAO_SEM_ESCALA,
    "divisao": DIVISAO_PADRAO,
    "versoes": {"pandas": "3.1.2"},
    "reguas": {"chute": {"resposta": "setosa"}},
    "segundos_treino": 0.5,
    "matriz_confusao": {},
    "importancia": {},
    "grupo_busca": 0,
    "nome": "",
}
VALIDACAO = {
    "avaliacoes": 5,
    "notas_modelo": {
        "Acurácia": {"media": 0.92, "desvio": 0.03},
        "F1": {"media": 0.9, "desvio": 0.04},
    },
    "notas_referencia": {
        "Acurácia": {"media": 0.33, "desvio": 0.0},
        "F1": {"media": 0.17, "desvio": 0.0},
    },
}


def criar(numero, **mudancas):
    return {"id": numero} | BASE | mudancas


def test_tabela_de_comparacao_marca_so_o_que_difere():
    xgboost = modelos.XGBOOST
    experimentos = [
        criar(1),
        criar(
            2,
            modelo=xgboost,
            parametros=modelos.parametros_padrao(xgboost),
            semente=7,
        ),
    ]
    tabela = pagina.montar_tabela_comparacao(experimentos)
    assert list(tabela.columns) == ["Nº 1", "Nº 2"]
    # Identificação primeiro, na ordem de sempre (não em ordem alfabética).
    assert list(tabela.index[:6]) == [
        "Modelo",
        "Dados",
        "Impressão dos dados",
        "Alvo",
        "Tipo de problema",
        "Colunas usadas",
    ]
    # Parâmetro que só um modelo tem aparece com traço no outro.
    assert tabela.loc["Taxa de aprendizado", "Nº 1"] == "—"
    diferentes = pagina.encontrar_linhas_diferentes(tabela)
    assert {"Modelo", "Semente", "Taxa de aprendizado"} <= set(diferentes)
    assert "Dados" not in diferentes
    assert "Parte usada no teste" not in diferentes


def test_avisos_de_base_diferente():
    assert pagina.avisar_diferencas_de_base([criar(1), criar(2)]) == []
    avisos = pagina.avisar_diferencas_de_base(
        [criar(1), criar(2, dados="vinho", alvo="tipo")]
    )
    assert len(avisos) == 1  # um aviso só, e não um por motivo
    assert "têm dados e alvos diferentes" in avisos[0]
    assert "tipos de problema" not in avisos[0]
    mudou = pagina.avisar_diferencas_de_base(
        [criar(1), criar(2, impressao_digital="bbbbbbbb")]
    )
    assert "conteúdo mudou" in mudou[0]


def test_aviso_de_base_diferente_concorda_com_o_motivo():
    (so_dados,) = pagina.avisar_diferencas_de_base([criar(1), criar(2, dados="vinho")])
    assert "têm dados diferentes" in so_dados
    (todos,) = pagina.avisar_diferencas_de_base(
        [
            criar(1),
            criar(2, dados="vinho", alvo="tipo", tipo_problema="regressao"),
        ]
    )
    assert "têm dados, alvos e tipos de problema diferentes" in todos
    assert "notas que os experimentos têm em comum" in todos


def test_so_aparecem_as_notas_que_todos_tem():
    regressao = criar(2, notas_teste={"R²": 0.5, "F1": 0.7})
    assert pagina.encontrar_notas_em_comum([criar(1), regressao]) == ["F1"]


def test_dados_do_grafico_usam_o_teste_ou_a_validacao():
    experimentos = [criar(1), criar(2, validacao=VALIDACAO)]
    teste = pagina.montar_dados_comparacao(experimentos, "Acurácia", False)
    assert teste["Nota"].tolist() == [0.9, 0.9]
    assert teste["Desvio"].isna().all()

    validado = pagina.montar_dados_comparacao(experimentos, "Acurácia", True)
    assert validado["Experimento"].tolist() == [f"Nº 2 · {modelos.RANDOM_FOREST}"]
    assert validado.loc[0, "Nota"] == pytest.approx(0.92)
    assert validado.loc[0, "Inicio"] == pytest.approx(0.89)
    assert validado.loc[0, "Fim"] == pytest.approx(0.95)


def test_experimento_sem_a_nota_do_chute_nao_quebra_o_grafico():
    incompleto = criar(1, notas_referencia={"Acurácia": 0.33})
    dados = pagina.montar_dados_comparacao([incompleto, criar(2)], "F1", False)
    assert dados["Chute"].isna().tolist() == [True, False]


def desenhar_comparacao_com_tabela_de_exemplo():
    import pandas as pd
    import streamlit as st

    from laboratorio_ml.tela import graficos

    tabela = pd.DataFrame(
        {
            "Experimento": ["Nº 1", "Nº 2"],
            "Nota": [0.9, 0.92],
            "Desvio": [None, 0.03],
            "Inicio": [None, 0.89],
            "Fim": [None, 0.95],
            "Chute": [0.33, None],
        }
    )
    st.altair_chart(graficos.criar_grafico_comparacao(tabela, "Acurácia"))


def test_grafico_de_comparacao_e_desenhado_sem_erro():
    from streamlit.testing.v1 import AppTest

    tela = AppTest.from_function(desenhar_comparacao_com_tabela_de_exemplo).run()
    assert not tela.exception


def preparar_historico_com_linhas_marcadas(monkeypatch, tmp_path, linhas):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "teste.db")
    historico.salvar_experimento(BASE)
    xgboost = modelos.XGBOOST
    historico.salvar_experimento(
        BASE
        | {
            "modelo": xgboost,
            "parametros": modelos.parametros_padrao(xgboost),
            "validacao": VALIDACAO,
        }
    )

    def pagina_historico():
        from laboratorio_ml.tela import pagina_historico

        pagina_historico.mostrar()

    tela = AppTest.from_function(pagina_historico, default_timeout=60)
    chave = pagina.chave_da_tabela(historico.listar_experimentos())
    tela.session_state[chave] = {
        "selection": {"rows": linhas, "columns": [], "cells": []}
    }
    return tela


def abrir_historico_com_linhas_marcadas(monkeypatch, tmp_path, linhas):
    return preparar_historico_com_linhas_marcadas(monkeypatch, tmp_path, linhas).run()


def test_marcar_duas_linhas_mostra_a_comparacao(monkeypatch, tmp_path):
    tela = abrir_historico_com_linhas_marcadas(monkeypatch, tmp_path, [0, 1])
    assert not tela.exception
    assert [s.value for s in tela.subheader] == ["Comparar", "Detalhes"]
    assert len(tela.dataframe) == 2


def test_marcar_uma_linha_mostra_so_os_detalhes_dela(monkeypatch, tmp_path):
    tela = abrir_historico_com_linhas_marcadas(monkeypatch, tmp_path, [1])
    assert not tela.exception
    assert [s.value for s in tela.subheader] == ["Detalhes"]
    # O histórico mostra o mais novo primeiro: a linha 1 é o experimento Nº 1.
    assert any("Experimento Nº 1" in c.value for c in tela.caption)


def test_linhas_marcadas_sao_esquecidas_quando_a_lista_muda(monkeypatch, tmp_path):
    tela = preparar_historico_com_linhas_marcadas(monkeypatch, tmp_path, [0, 1])
    assert [s.value for s in tela.run().subheader] == ["Comparar", "Detalhes"]
    # Um experimento novo desloca as posições: a marcação antiga não pode valer.
    historico.salvar_experimento(BASE)
    assert [s.value for s in tela.run().subheader] == ["Detalhes"]


def test_chave_da_tabela_muda_com_os_experimentos():
    assert pagina.chave_da_tabela([{"id": 1}, {"id": 2}]) != pagina.chave_da_tabela(
        [{"id": 2}]
    )
    assert pagina.chave_da_tabela([{"id": 1}]) == pagina.chave_da_tabela([{"id": 1}])
