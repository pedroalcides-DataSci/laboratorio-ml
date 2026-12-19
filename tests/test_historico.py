import pytest

from laboratorio_ml import config
from laboratorio_ml.motor import historico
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
    assert cabecalho.startswith("Nº;Data;Dados;Alvo;Modelo;Acurácia (teste)")
    assert "preço, cidade" in linha
    assert "0,9" in linha
