import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from laboratorio_ml import config
from laboratorio_ml.motor import modelos, modelos_salvos, treino
from laboratorio_ml.motor.dados import CLASSIFICACAO, REGRESSAO, ErroLaboratorio
from tests.apoio import exemplo_com_alvo

IRIS = "Iris (espécies de flores)"
LOJAS = "Demanda alta ou baixa (dias de uma loja)"
SORVETE = "Demanda de sorvete (vendas por dia)"


@pytest.fixture(autouse=True)
def usar_pasta_temporaria(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "teste.db")


HOJE = "2026-12-28 10:00:00"


def treinar_e_salvar(nome_exemplo, tipo, modelo=modelos.ARVORE_DECISAO, numero=1):
    tabela = exemplo_com_alvo(nome_exemplo)
    colunas = [c for c in tabela.columns if c != "alvo"]
    escolhas = {
        "alvo": "alvo",
        "colunas": colunas,
        "tipo_problema": tipo,
        "modelo": modelo,
    }
    resultado = treino.treinar_modelo(
        tabela,
        "alvo",
        colunas,
        tipo,
        modelo,
        modelos.parametros_padrao(modelo),
        0.2,
        42,
    )
    pacote = modelos_salvos.criar_pacote(
        resultado, escolhas, tabela, nome_exemplo, HOJE
    )
    modelos_salvos.salvar_modelo(numero, pacote)
    return tabela, pacote


def test_salvar_e_carregar_devolve_um_modelo_que_preve_igual():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    assert modelos_salvos.existe_modelo(1)
    assert modelos_salvos.numeros_salvos() == {1}
    carregado = modelos_salvos.carregar_modelo(1)
    assert carregado["versao_diferente"] is False
    novas = tabela.drop(columns="alvo").head(20)
    esperado = modelos_salvos.prever(pacote, novas)
    assert modelos_salvos.prever(carregado, novas).equals(esperado)


def test_classificacao_devolve_nome_da_classe_e_probabilidade():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    previsoes = modelos_salvos.prever(pacote, tabela.drop(columns="alvo"))
    assert set(previsoes["previsao"]) <= {"setosa", "versicolor", "virginica"}
    assert previsoes["probabilidade"].between(0, 1).all()
    assert (previsoes["previsao"] == tabela["alvo"]).mean() > 0.9
    colunas = list(previsoes.columns)
    assert colunas.index("probabilidade") == colunas.index("previsao") + 1


def test_regressao_devolve_numeros():
    tabela, pacote = treinar_e_salvar(SORVETE, REGRESSAO, modelos.LINEAR)
    previsoes = modelos_salvos.prever(pacote, tabela.drop(columns="alvo"))
    assert "probabilidade" not in previsoes
    assert np.corrcoef(previsoes["previsao"], tabela["alvo"])[0, 1] > 0.9


def test_arquivo_com_colunas_a_mais_vazios_e_categoria_nova_funciona():
    tabela, pacote = treinar_e_salvar(LOJAS, CLASSIFICACAO, modelos.KNN)
    novas = tabela.drop(columns="alvo").head(10).assign(coluna_extra="x")
    novas.loc[0, "dia_da_semana"] = "feriado"  # categoria que o treino nunca viu
    novas.loc[1, "clientes_mil"] = np.nan
    novas.loc[2, "dia_da_semana"] = None
    previsoes = modelos_salvos.prever(pacote, novas)
    assert len(previsoes) == 10
    assert "coluna_extra" in previsoes
    assert previsoes["previsao"].isin(["alta", "baixa"]).all()


def test_coluna_que_ja_se_chama_previsao_nao_e_sobrescrita():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    novas = tabela.drop(columns="alvo").head(5).assign(previsao="minha")
    previsoes = modelos_salvos.prever(pacote, novas)
    assert list(previsoes["previsao"]) == ["minha"] * 5
    assert "previsao_modelo" in previsoes


def test_faltando_coluna_gera_erro_que_lista_as_colunas():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    novas = tabela.drop(columns=["alvo", "petal width (cm)"])
    with pytest.raises(ErroLaboratorio, match="petal width"):
        modelos_salvos.prever(pacote, novas)


def test_texto_em_coluna_que_era_numero_sugere_conferir_o_decimal():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    novas = tabela.drop(columns="alvo").head(3).astype({"sepal length (cm)": str})
    with pytest.raises(ErroLaboratorio, match="símbolo decimal"):
        modelos_salvos.prever(pacote, novas)


def test_arquivo_sem_linhas_gera_erro():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    with pytest.raises(ErroLaboratorio, match="nenhuma linha"):
        modelos_salvos.prever(pacote, tabela.drop(columns="alvo").head(0))


def test_modelo_inexistente_ou_estragado_gera_mensagem_clara():
    with pytest.raises(ErroLaboratorio, match="não tem modelo salvo"):
        modelos_salvos.carregar_modelo(99)
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    modelos_salvos._caminho(1).write_bytes(b"lixo")
    with pytest.raises(ErroLaboratorio, match="Não consegui abrir"):
        modelos_salvos.carregar_modelo(1)


def test_apagar_modelo_e_idempotente_e_ignora_arquivos_estranhos():
    treinar_e_salvar(IRIS, CLASSIFICACAO, numero=3)
    (modelos_salvos._pasta() / "modelo_abc.pkl").write_bytes(b"x")
    (modelos_salvos._pasta() / "outro.txt").write_text("x")
    assert modelos_salvos.numeros_salvos() == {3}
    modelos_salvos.apagar_modelo(3)
    modelos_salvos.apagar_modelo(3)
    assert modelos_salvos.numeros_salvos() == set()


def test_marca_do_arquivo_muda_com_a_hora_ou_o_tamanho_e_e_zero_sem_arquivo():
    assert modelos_salvos.marca_do_arquivo(1) == (0, 0)
    _, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    primeira = modelos_salvos.marca_do_arquivo(1)
    assert primeira[0] > 0
    assert primeira[1] == modelos_salvos._caminho(1).stat().st_size
    # No Windows, dois salvamentos seguidos podem ter a mesma hora: o tamanho ajuda.
    pacote["enfeite"] = "x" * 1000
    modelos_salvos.salvar_modelo(1, pacote)
    assert modelos_salvos.marca_do_arquivo(1) != primeira
    segunda = modelos_salvos.marca_do_arquivo(1)
    os.utime(modelos_salvos._caminho(1), ns=(1, 1))  # só a hora muda
    assert modelos_salvos.marca_do_arquivo(1) != segunda
    modelos_salvos.apagar_modelo(1)
    assert modelos_salvos.marca_do_arquivo(1) == (0, 0)


def test_tamanho_em_mb_vem_do_arquivo_e_e_zero_sem_arquivo():
    assert modelos_salvos.tamanho_em_mb(1) == 0
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    tamanho = modelos_salvos.tamanho_em_mb(1)
    assert tamanho == modelos_salvos._caminho(1).stat().st_size / 1_000_000
    assert tamanho > 0


def test_versao_diferente_do_scikit_learn_e_avisada():
    _, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    pacote["versao_sklearn"] = "0.0.1"
    modelos_salvos.salvar_modelo(1, pacote)
    assert modelos_salvos.carregar_modelo(1)["versao_diferente"] is True


def test_pasta_de_modelos_fica_ao_lado_do_historico(tmp_path):
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    assert (tmp_path / config.NOME_PASTA_MODELOS / "modelo_1.pkl").exists()


def test_a_ordem_das_colunas_do_arquivo_novo_nao_importa():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    embaralhada = tabela.drop(columns="alvo").head(5)
    embaralhada = embaralhada[list(reversed(embaralhada.columns))]
    normal = modelos_salvos.prever(pacote, tabela.drop(columns="alvo").head(5))
    assert (
        modelos_salvos.prever(pacote, embaralhada)["previsao"].tolist()
        == normal["previsao"].tolist()
    )


def test_erro_inesperado_na_previsao_vira_mensagem_clara():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)

    class FluxoQuebrado:
        def predict(self, entradas):
            raise ValueError("coisa estranha por dentro do scikit-learn")

    pacote["fluxo"] = FluxoQuebrado()
    with pytest.raises(ErroLaboratorio, match="Não consegui fazer a previsão"):
        modelos_salvos.prever(pacote, tabela.drop(columns="alvo").head(3))


def treinar_com_texto_e_numero():
    """Casas com bairro (texto) e area (número): o modelo vê só estas faixas."""
    azar = np.random.default_rng(11)
    bairros = azar.choice(["Centro", "Jardins", "Vila"], size=300)
    area = azar.uniform(40, 200, size=300)
    tabela = pd.DataFrame(
        {
            "bairro": bairros,
            "area": area,
            "alvo": area * 5
            + np.where(bairros == "Centro", 100, 0)
            + azar.normal(size=300),
        }
    )
    colunas = ["bairro", "area"]
    escolhas = {
        "alvo": "alvo",
        "colunas": colunas,
        "tipo_problema": REGRESSAO,
        "modelo": modelos.ARVORE_DECISAO,
    }
    resultado = treino.treinar_modelo(
        tabela,
        "alvo",
        colunas,
        REGRESSAO,
        modelos.ARVORE_DECISAO,
        modelos.parametros_padrao(modelos.ARVORE_DECISAO),
        0.2,
        42,
    )
    return modelos_salvos.criar_pacote(resultado, escolhas, tabela, "casas", HOJE)


def test_prever_avisa_de_categoria_nova_e_de_numero_fora_da_faixa():
    pacote = treinar_com_texto_e_numero()
    novas = pd.DataFrame(
        {
            "bairro": ["Centro", "Lapa", None, "Vila"],
            "area": [100.0, 120.0, 90.0, 20000.0],
        }
    )
    previsoes = modelos_salvos.prever(pacote, novas)
    coluna = previsoes.attrs["coluna_aviso"]
    avisos = list(previsoes[coluna])
    assert avisos[0] == ""
    assert avisos[1] == 'bairro: categoria nova "Lapa"'
    assert avisos[2] == "bairro: vazio (o treino não tinha vazios)"
    assert avisos[3].startswith("area = 20000, fora do que o modelo viu (")
    assert len(previsoes) == 4  # a previsão sai mesmo assim, agora com o aviso


def test_frase_de_aviso_so_e_montada_para_as_linhas_com_problema(monkeypatch):
    pacote = treinar_com_texto_e_numero()
    novas = pd.DataFrame({"bairro": ["Centro"] * 500, "area": [100.0] * 500})
    novas.loc[7, "area"] = 20000.0
    chamadas = []
    original = modelos_salvos._texto_do_numero

    def contando(valor, milhar=False):
        chamadas.append(valor)
        return original(valor, milhar)

    monkeypatch.setattr(modelos_salvos, "_texto_do_numero", contando)
    previsoes = modelos_salvos.prever(pacote, novas)
    avisos = previsoes[previsoes.attrs["coluna_aviso"]]
    assert (avisos != "").sum() == 1
    assert avisos.iloc[7].startswith("area = 20000")
    # 2 chamadas para escrever a faixa e 1 para a única linha fora dela (não 500)
    assert len(chamadas) == 3


def avisos_de_numero(minimo, maximo, valores):
    """Roda só a busca de dados estranhos, com uma coluna de números."""
    perfil = {"renda": {"minimo": minimo, "maximo": maximo}}
    entradas = pd.DataFrame({"renda": valores})
    return list(modelos_salvos._achar_dados_estranhos(perfil, entradas))


def test_aviso_escreve_milhar_quando_a_coluna_tem_casas_decimais():
    avisos = avisos_de_numero(1200.5, 98000.0, [3000.25, 250000.0])
    assert avisos[0] == ""
    assert avisos[1] == "renda = 250.000, fora do que o modelo viu (1.200,5 a 98.000)"


def test_aviso_nao_escreve_milhar_em_coluna_de_inteiros():
    # Uma coluna de inteiros pode ser ano ou código: 2024 não vira 2.024.
    avisos = avisos_de_numero(1990.0, 2023.0, [2010.0, 2024.0])
    assert avisos[1] == "renda = 2024, fora do que o modelo viu (1990 a 2023)"


def test_aviso_nao_usa_notacao_cientifica_em_numero_grande():
    avisos = avisos_de_numero(10.5, 2000.0, [1500000.5])
    assert "e+" not in avisos[0]
    assert avisos[0].startswith("renda = 1.500.000,5, fora do que")


def test_sem_nada_estranho_nao_ha_coluna_de_aviso():
    pacote = treinar_com_texto_e_numero()
    novas = pd.DataFrame({"bairro": ["Centro", "Vila"], "area": [100.0, 150.0]})
    previsoes = modelos_salvos.prever(pacote, novas)
    assert "aviso" not in previsoes
    assert "coluna_aviso" not in previsoes.attrs


def test_coluna_que_ja_se_chama_aviso_nao_e_sobrescrita():
    pacote = treinar_com_texto_e_numero()
    novas = pd.DataFrame({"bairro": ["Lapa"], "area": [100.0], "aviso": ["meu texto"]})
    previsoes = modelos_salvos.prever(pacote, novas)
    assert list(previsoes["aviso"]) == ["meu texto"]
    assert previsoes.attrs["coluna_aviso"] == "aviso_modelo"
    assert previsoes["aviso_modelo"].iloc[0] == 'bairro: categoria nova "Lapa"'


def test_modelo_salvo_antes_do_perfil_continua_prevendo_sem_avisos():
    pacote = treinar_com_texto_e_numero()
    del pacote["perfil"]
    novas = pd.DataFrame({"bairro": ["Lapa"], "area": [20000.0]})
    previsoes = modelos_salvos.prever(pacote, novas)
    assert "coluna_aviso" not in previsoes.attrs


def test_texto_onde_deveria_ter_numero_diz_a_coluna_e_um_exemplo():
    pacote = treinar_com_texto_e_numero()
    novas = pd.DataFrame({"bairro": ["Vila"], "area": ["cem"]})
    with pytest.raises(ErroLaboratorio, match='"area".*por exemplo, "cem"'):
        modelos_salvos.prever(pacote, novas)


def test_codigos_numericos_onde_o_treino_tinha_texto_nao_quebram_e_avisam():
    pacote = treinar_com_texto_e_numero()
    novas = pd.DataFrame({"bairro": [1, 2], "area": [100.0, 120.0]})
    previsoes = modelos_salvos.prever(pacote, novas)
    assert len(previsoes) == 2
    assert (
        'bairro: categoria nova "1"'
        in previsoes[previsoes.attrs["coluna_aviso"]].iloc[0]
    )


def test_modelo_com_nome_de_coluna_com_espaco_ainda_preve_o_csv_ja_limpo():
    pacote = treinar_com_texto_e_numero()
    pacote["colunas"] = ["bairro ", "area"]  # como um modelo salvo antes da limpeza
    pacote["tipos"] = {"bairro ": "texto", "area": "numero"}
    del pacote["perfil"]
    novas = pd.DataFrame({"bairro": ["Vila"], "area": [100.0]})
    colunas = modelos_salvos._conferir_colunas(pacote, novas).columns.tolist()
    assert colunas == ["bairro ", "area"]


def test_salvar_grava_as_versoes_e_a_impressao_do_arquivo():
    _, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    assert set(pacote["versoes"]) == {
        "scikit-learn",
        "xgboost",
        "pandas",
        "numpy",
        "python",
    }
    impressao = modelos_salvos._caminho_da_impressao(1).read_text(encoding="ascii")
    assert len(impressao) == 64
    carregado = modelos_salvos.carregar_modelo(1)
    assert carregado["sem_impressao"] is False
    assert carregado["versoes_diferentes"] == []


def test_arquivo_alterado_fora_do_app_nao_e_aberto():
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    caminho = modelos_salvos._caminho(1)
    caminho.write_bytes(caminho.read_bytes() + b"x")
    with pytest.raises(ErroLaboratorio, match="alterado fora do app"):
        modelos_salvos.carregar_modelo(1)


class _CodigoAoAbrir:
    """Um objeto que, ao ser aberto pelo pickle, cria um arquivo (o código de alguém)."""

    def __init__(self, marcador):
        self.marcador = marcador

    def __reduce__(self):
        return Path.touch, (self.marcador,)


def test_modelo_trocado_por_outro_e_recusado_antes_de_ser_aberto(tmp_path):
    # Abrir um arquivo de modelo executa código: recusar depois já seria tarde.
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    marcador = tmp_path / "o_codigo_rodou"
    conteudo = pickle.dumps(_CodigoAoAbrir(marcador))
    modelos_salvos._caminho(1).write_bytes(conteudo)
    with pytest.raises(ErroLaboratorio, match="alterado fora do app"):
        modelos_salvos.carregar_modelo(1)
    assert not marcador.exists()
    pickle.loads(conteudo)  # prova que o arquivo de teste rodaria mesmo o código
    assert marcador.exists()


def test_modelo_antigo_sem_impressao_abre_e_e_marcado():
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    modelos_salvos._caminho_da_impressao(1).unlink()
    assert modelos_salvos.carregar_modelo(1)["sem_impressao"] is True


def test_modelo_so_serve_ao_experimento_de_onde_veio():
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    pacote = modelos_salvos.carregar_modelo(1)
    modelos_salvos.conferir_dono(pacote, {"id": 1, "data_hora": HOJE})
    outro = {"id": 1, "data_hora": "2026-12-20 08:00:00"}
    with pytest.raises(ErroLaboratorio, match="é de outro experimento"):
        modelos_salvos.conferir_dono(pacote, outro)


def test_apagar_modelo_remove_o_arquivo_e_a_impressao():
    treinar_e_salvar(IRIS, CLASSIFICACAO)
    modelos_salvos.apagar_modelo(1)
    # Confere os dois arquivos exatos, e não um glob: no Windows, outro programa cria
    # por um instante um "MODELO_1.PKL.tmp" que o glob "modelo_1.*" pegaria sem querer.
    assert not modelos_salvos._caminho(1).exists()
    assert not modelos_salvos._caminho_da_impressao(1).exists()


def test_versoes_avisam_so_de_mudanca_grande_fora_do_scikit_learn():
    _, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    atuais = pacote["versoes"]
    pacote["versoes"] = atuais | {
        "numpy": atuais["numpy"].rsplit(".", 1)[0] + ".99",  # só a última parte
        "xgboost": "0.1.0",
    }
    diferentes = modelos_salvos._versoes_diferentes(pacote)
    assert [d.split()[0] for d in diferentes] == ["xgboost"]


def test_previsao_guarda_o_nome_da_coluna_de_probabilidade():
    tabela, pacote = treinar_e_salvar(IRIS, CLASSIFICACAO)
    previsoes = modelos_salvos.prever(pacote, tabela.drop(columns="alvo"))
    assert previsoes.attrs["coluna_probabilidade"] == "probabilidade"


def test_colunas_de_texto_deixa_de_fora_verdadeiro_falso_e_modelo_antigo():
    pacote = {
        "tipos": {"codigo": "texto", "ativo": "texto", "area": "numero"},
        "perfil": {
            "codigo": {"categorias": ["1", "A"]},
            "ativo": {"categorias": ["(vazio)", "False", "True"]},
            "area": {"minimo": 1.0, "maximo": 2.0},
        },
    }
    assert modelos_salvos.colunas_de_texto(pacote) == ("codigo",)
    del pacote["perfil"]
    assert modelos_salvos.colunas_de_texto(pacote) == ()


def test_modelo_antigo_com_coluna_sem_nome_e_vazia_ainda_preve():
    x = np.arange(40, dtype=float)
    tabela = pd.DataFrame({"a": x, "Unnamed: 1": np.nan, "alvo": x * 2})
    parametros = modelos.parametros_padrao(modelos.ARVORE_DECISAO)
    escolhas = (REGRESSAO, modelos.ARVORE_DECISAO, parametros, 0.2, 1)
    for vazia, preve in ((tabela["Unnamed: 1"], True), (x, False)):
        tabela["Unnamed: 1"] = vazia
        colunas = ["a", "Unnamed: 1"]
        resultado = treino.treinar_modelo(tabela, "alvo", colunas, *escolhas)
        pacote = modelos_salvos.criar_pacote(
            resultado,
            {
                "alvo": "alvo",
                "colunas": colunas,
                "tipo_problema": REGRESSAO,
                "modelo": modelos.ARVORE_DECISAO,
            },
            tabela,
            "teste.csv",
            HOJE,
        )
        if preve:
            assert len(modelos_salvos.prever(pacote, tabela[["a"]])) == 40
        else:  # tinha valores no treino: a falta dela continua sendo um erro
            with pytest.raises(ErroLaboratorio, match="Unnamed: 1"):
                modelos_salvos.prever(pacote, tabela[["a"]])
