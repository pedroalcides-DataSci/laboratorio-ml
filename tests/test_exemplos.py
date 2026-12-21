import pytest

from laboratorio_ml.motor import dados, exemplos, modelos, preparacao, treino

LOJA = "Demanda alta ou baixa (dias de uma loja)"
SORVETE = "Demanda de sorvete (vendas por dia)"
MAQUINAS = "Falha de máquinas (sensores de uma fábrica)"
CALOTE = "Calote no crédito (pedidos de empréstimo)"
IMOVEIS = "Preço de imóveis (anúncios de venda)"
REGRESSOES = (SORVETE, IMOVEIS)


@pytest.mark.parametrize("nome", exemplos.EXEMPLOS)
def test_carregar_exemplo_tem_alvo_e_tipo_certo(nome):
    tabela = exemplos.carregar_exemplo(nome)
    esperado = dados.REGRESSAO if nome in REGRESSOES else dados.CLASSIFICACAO
    assert len(tabela) > 500
    assert dados.sugerir_tipo_problema(tabela.iloc[:, -1]) == esperado


@pytest.mark.parametrize("nome", exemplos.EXEMPLOS)
def test_todo_exemplo_tem_descricao_e_alvo_na_ultima_coluna(nome):
    tabela = exemplos.carregar_exemplo(nome)
    assert exemplos.DESCRICOES[nome]
    assert tabela.columns[-1] not in {"alvo", "target"}  # nome que diz o que é
    assert tabela.iloc[:, -1].notna().all()
    assert set(exemplos.DESCRICOES) == set(exemplos.EXEMPLOS)


@pytest.mark.parametrize("nome", exemplos.EXEMPLOS)
def test_exemplo_e_sempre_o_mesmo_para_o_historico_reconhecer(nome):
    primeiro = dados.calcular_impressao_digital(exemplos.carregar_exemplo(nome))
    assert dados.calcular_impressao_digital(exemplos.carregar_exemplo(nome)) == primeiro


@pytest.mark.parametrize("nome", exemplos.EXEMPLOS)
def test_exemplo_ensina_algo_modelos_ganham_do_chute(nome):
    tabela = exemplos.carregar_exemplo(nome)
    alvo = tabela.columns[-1]
    tipo = dados.sugerir_tipo_problema(tabela[alvo])
    # Com classes desiguais a acurácia do chute já é alta: o F1 mostra o que aprendeu.
    nota = "F1" if tipo == dados.CLASSIFICACAO else "R²"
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


@pytest.mark.parametrize("nome", exemplos.EXEMPLOS)
def test_nenhum_exemplo_tem_coluna_que_pareca_copia_do_alvo(nome):
    tabela = exemplos.carregar_exemplo(nome)
    alvo = tabela.columns[-1]
    colunas = [c for c in tabela.columns if c != alvo]
    assert dados.achar_colunas_copia_do_alvo(tabela, alvo, colunas) == []


@pytest.mark.parametrize("nome", exemplos.EXEMPLOS)
def test_nenhum_exemplo_dispara_aviso_de_vazamento_identificador_ou_repeticao(nome):
    tabela = exemplos.carregar_exemplo(nome)
    alvo = tabela.columns[-1]
    colunas = dados.sugerir_colunas(tabela, alvo)
    todas = [c for c in tabela.columns if c != alvo]
    assert colunas == todas  # nada de fora por engano
    assert dados.achar_colunas_com_vazio_suspeito(tabela, alvo, todas) == []
    assert dados.achar_colunas_identificador(tabela, todas) == []
    repetidas = dados.contar_linhas_repetidas(tabela)
    assert repetidas / len(tabela) < dados.LIMITE_LINHAS_REPETIDAS


def test_exemplos_nao_tem_coluna_chamada_alvo_e_os_nomes_sao_diferentes():
    ultimas = [
        exemplos.carregar_exemplo(nome).columns[-1] for nome in exemplos.EXEMPLOS
    ]
    assert "alvo" not in ultimas
    assert len(set(ultimas)) == len(ultimas)


def test_exemplos_aposentados_nao_estao_mais_na_lista():
    assert not set(exemplos.APOSENTADOS) & set(exemplos.EXEMPLOS)
    assert "Iris (espécies de flores)" in exemplos.APOSENTADOS


def test_exemplos_de_demanda_tem_texto_e_vazios_para_treinar_a_preparacao():
    lojas = exemplos.carregar_exemplo(LOJA)
    assert lojas["dia_da_semana"].nunique() == 7
    assert 0 < lojas["clientes_mil"].isna().sum() < len(lojas) * 0.1
    assert set(lojas["demanda"]) == {"alta", "baixa"}
    sorvete = exemplos.carregar_exemplo(SORVETE)
    assert (sorvete["vendas"] >= 0).all()
    assert set(sorvete["estacao"]) == {"verão", "outono", "inverno", "primavera"}


def test_falha_de_maquinas_tem_tres_classes_raras_e_sensores_que_falham():
    tabela = exemplos.carregar_exemplo(MAQUINAS)
    proporcoes = tabela["situacao"].value_counts(normalize=True)
    assert set(proporcoes.index) == {"normal", "superaquecimento", "desgaste"}
    assert proporcoes["normal"] > 0.8
    assert proporcoes[["superaquecimento", "desgaste"]].min() > 0.04
    assert tabela["temperatura_c"].isna().any()
    assert tabela["vibracao_mm_s"].isna().any()
    assert tabela["tipo_de_maquina"].nunique() == 3


def test_falha_de_maquinas_colunas_sem_efeito_nao_se_ligam_a_resposta():
    tabela = exemplos.carregar_exemplo(MAQUINAS)
    falhou = (tabela["situacao"] != "normal").astype(int)
    for coluna in ("rpm", "umidade_pct"):
        assert abs(tabela[coluna].corr(falhou)) < 0.08
    assert abs(tabela["horas_desde_manutencao"].corr(falhou)) > 0.05


def test_calote_e_raro_e_o_risco_sobe_com_a_parcela_pesada():
    tabela = exemplos.carregar_exemplo(CALOTE)
    assert tabela["pagamento"].value_counts(normalize=True)["calote"] == pytest.approx(
        0.10, abs=0.005
    )
    calote = tabela["pagamento"] == "calote"
    assert tabela["parcela_sobre_renda"].corr(calote.astype(int)) > 0.2
    assert tabela["score_credito"].corr(calote.astype(int)) < -0.1
    assert abs(tabela["canal"].eq("app").astype(int).corr(calote.astype(int))) < 0.06
    assert tabela["score_credito"].isna().any()
    assert tabela["tempo_de_emprego_anos"].isna().any()
    assert (tabela["tempo_de_emprego_anos"].dropna() >= 0).all()
    assert tabela["idade"].between(18, 75).all()


def test_imoveis_tem_precos_coerentes_e_andar_vazio_so_nas_casas():
    tabela = exemplos.carregar_exemplo(IMOVEIS)
    casas = tabela["tipo"] == "casa"
    assert tabela.loc[casas, "andar"].isna().all()
    assert tabela.loc[~casas, "andar"].notna().all()
    assert tabela["idade_anos"].isna().any()
    assert (tabela["preco_mil"] > 0).all()
    assert set(tabela["bairro"]) == set(exemplos.BAIRROS_DOS_IMOVEIS)
    por_bairro = (
        tabela.assign(m2=tabela["preco_mil"] / tabela["area_m2"])
        .groupby("bairro")["m2"]
        .median()
    )
    # Os bairros mais caros ficam na frente, como no preço do m² usado para gerar.
    assert por_bairro.idxmax() == "Jardins"
    assert por_bairro.idxmin() == "Distrito Industrial"
    assert abs(tabela["numero_do_corretor"].corr(tabela["preco_mil"])) < 0.1
    assert tabela["area_m2"].corr(tabela["preco_mil"]) > 0.6


def test_ranking_de_importancia_do_imovel_acha_bairro_e_area():
    tabela = exemplos.carregar_exemplo(IMOVEIS)
    resultado = treino.treinar_modelo(
        tabela,
        "preco_mil",
        dados.sugerir_colunas(tabela, "preco_mil"),
        dados.REGRESSAO,
        modelos.RANDOM_FOREST,
        modelos.parametros_padrao(modelos.RANDOM_FOREST),
        0.2,
        42,
    )
    assert set(resultado["importancia"].head(2).index) == {"bairro", "area_m2"}


def test_experimento_antigo_de_exemplo_troca_o_nome_alvo_pelo_novo():
    tabela = exemplos.carregar_exemplo(LOJA)
    antigo = {"dados": LOJA, "alvo": "alvo", "colunas": ["promocao"]}
    assert exemplos.traduzir_nome_antigo_do_alvo(antigo, tabela)["alvo"] == "demanda"
    outro = {"dados": LOJA, "alvo": "promocao", "colunas": ["alvo", "chuva_mm"]}
    assert exemplos.traduzir_nome_antigo_do_alvo(outro, tabela)["colunas"] == [
        "demanda",
        "chuva_mm",
    ]
    csv = {"dados": "casas.csv", "alvo": "alvo", "colunas": []}
    assert exemplos.traduzir_nome_antigo_do_alvo(csv, tabela) == csv


@pytest.mark.parametrize("nome", [CALOTE, IMOVEIS, MAQUINAS])
def test_padronizar_melhora_o_knn_nos_exemplos_de_escalas_diferentes(nome):
    tabela = exemplos.carregar_exemplo(nome)
    alvo = tabela.columns[-1]
    tipo = dados.sugerir_tipo_problema(tabela[alvo])
    nota = "F1" if tipo == dados.CLASSIFICACAO else "R²"
    notas = {}
    for escala in ("nenhuma", "padronizar"):
        resultado = treino.treinar_modelo(
            tabela,
            alvo,
            dados.sugerir_colunas(tabela, alvo),
            tipo,
            modelos.KNN,
            modelos.parametros_padrao(modelos.KNN),
            0.2,
            42,
            preparacao.PADRAO_NOVO | {"escala": escala},
        )
        notas[escala] = resultado["notas_teste"][nota]
    assert notas["padronizar"] > notas["nenhuma"] + 0.05, notas
