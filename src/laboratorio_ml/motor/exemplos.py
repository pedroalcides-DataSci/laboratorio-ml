"""Os dados de exemplo do laboratório (todos inventados, sempre os mesmos).

Cada exemplo tem uma história, uma regra escondida e "defeitos" de dados reais
(números vazios, colunas de texto, classes desiguais) para treinar o olhar.
"""

import numpy as np
import pandas as pd

# Nome da coluna a prever de cada exemplo (antes todas se chamavam "alvo", o que
# confundia: parecia uma coluna comum que podia entrar no treino).
NOME_ANTIGO_DO_ALVO = "alvo"


def _marcar_vazios(
    tabela: pd.DataFrame, gerador: np.random.Generator, chances: dict[str, float]
) -> None:
    """Esvazia, ao acaso, uma parte de cada coluna citada (sensor que falha, campo em branco)."""
    for coluna, chance in chances.items():
        tabela.loc[gerador.random(len(tabela)) < chance, coluna] = np.nan


def _carregar_demanda_sorvete() -> pd.DataFrame:
    """Vendas diárias de uma sorveteria em 2 anos.

    O calor, o fim de semana, o feriado e a promoção puxam a demanda. O "barulho" das
    vendas cresce junto com a demanda: dias fortes variam mais que dias fracos.
    """
    gerador = np.random.default_rng(42)
    dias = 730
    dia_do_ano = np.arange(dias) % 365
    # Ano no hemisfério sul: o calor máximo cai perto de 15 de janeiro.
    temperatura = 24 + 6 * np.sin(2 * np.pi * (dia_do_ano + 76) / 365)
    temperatura = temperatura + gerador.normal(0, 2, dias)
    fim_de_semana = (np.arange(dias) % 7 >= 5).astype(int)
    feriado = (gerador.random(dias) < 0.03).astype(int)
    promocao = (gerador.random(dias) < 0.2).astype(int)
    chuva_mm = gerador.exponential(8, dias) * (gerador.random(dias) < 0.3)
    preco = 8 - 1.5 * promocao + gerador.normal(0, 0.3, dias)

    esperado = (
        30
        + 7 * np.maximum(temperatura - 18, 0)
        + 45 * fim_de_semana
        + 35 * feriado
        + 40 * promocao
        - 10 * (preco - 7)
        - 1.2 * chuva_mm
    )
    esperado = np.maximum(esperado, 5)
    vendas = esperado + gerador.normal(0, 0.12 * esperado)

    estacoes = np.select(
        [dia_do_ano < 79, dia_do_ano < 171, dia_do_ano < 265, dia_do_ano < 355],
        ["verão", "outono", "inverno", "primavera"],
        default="verão",
    )
    return pd.DataFrame(
        {
            "temperatura": temperatura.round(1),
            "chuva_mm": chuva_mm.round(1),
            "fim_de_semana": fim_de_semana,
            "feriado": feriado,
            "promocao": promocao,
            "preco": preco.round(2),
            "estacao": estacoes,
            "vendas": np.maximum(vendas, 0).round().astype(int),
        }
    )


def _carregar_demanda_lojas() -> pd.DataFrame:
    """Dias de uma loja com demanda "alta" ou "baixa".

    Tem uma coluna de texto (dia da semana) e alguns números vazios, para treinar a
    preparação dos dados.
    """
    gerador = np.random.default_rng(7)
    linhas = 900
    dias = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
    dia_da_semana = gerador.choice(dias, linhas)
    promocao = (gerador.random(linhas) < 0.25).astype(int)
    preco_relativo = gerador.normal(1.0, 0.12, linhas)  # preço da loja ÷ do concorrente
    clientes_mil = gerador.lognormal(2.0, 0.4, linhas)  # moradores por perto
    concorrente_perto = (gerador.random(linhas) < 0.35).astype(int)
    chuva_mm = gerador.exponential(6, linhas) * (gerador.random(linhas) < 0.3)

    fim_de_semana = np.isin(dia_da_semana, ["sexta", "sábado", "domingo"])
    forca = (
        1.2 * promocao
        - 4 * (preco_relativo - 1)
        + 0.5 * (clientes_mil - clientes_mil.mean()) / clientes_mil.std()
        + 0.9 * fim_de_semana
        - 0.7 * concorrente_perto
        - 0.03 * chuva_mm
        + gerador.normal(0, 0.8, linhas)
    )
    alta = forca > np.quantile(forca, 0.6)  # cerca de 40% dos dias têm demanda alta

    tabela = pd.DataFrame(
        {
            "dia_da_semana": dia_da_semana,
            "promocao": promocao,
            "preco_relativo": preco_relativo.round(2),
            "clientes_mil": clientes_mil.round(1),
            "concorrente_perto": concorrente_perto,
            "chuva_mm": chuva_mm.round(1),
            "demanda": np.where(alta, "alta", "baixa"),
        }
    )
    _marcar_vazios(tabela, gerador, {"clientes_mil": 0.05})  # sensor que às vezes falha
    return tabela


# Preço do m² (em mil reais) e chance de aparecer, de cada bairro.
BAIRROS_DOS_IMOVEIS = {
    "Jardins": (14.0, 0.10),
    "Centro": (9.5, 0.20),
    "Vila Nova": (8.0, 0.25),
    "Parque Azul": (6.5, 0.20),
    "Zona Norte": (4.8, 0.15),
    "Distrito Industrial": (3.6, 0.10),
}


def _carregar_imoveis() -> pd.DataFrame:
    """1200 anúncios de imóveis à venda, com o preço em mil reais.

    O preço é a área vezes o preço do m² do bairro, ajustado por idade, reforma, vagas,
    distância do metrô e andar. Casas não têm andar (vazio de verdade), e algumas idades
    não foram informadas. "numero_do_corretor" não influencia o preço.
    """
    gerador = np.random.default_rng(11)
    anuncios = 1200
    nomes = list(BAIRROS_DOS_IMOVEIS)
    bairro = gerador.choice(
        nomes, anuncios, p=[BAIRROS_DOS_IMOVEIS[nome][1] for nome in nomes]
    )
    preco_m2 = np.array([BAIRROS_DOS_IMOVEIS[nome][0] for nome in bairro])
    casa = gerador.random(anuncios) < 0.3

    area = np.where(
        casa,
        gerador.lognormal(5.0, 0.35, anuncios),
        gerador.lognormal(4.2, 0.35, anuncios),
    ).clip(25, 500)
    quartos = np.clip(np.round(area / 32 + gerador.normal(0, 0.6, anuncios)), 1, 6)
    banheiros = np.clip(
        np.round(quartos * 0.6 + gerador.normal(0, 0.5, anuncios)), 1, 5
    )
    vagas = np.clip(gerador.poisson(0.8 + 1.2 * casa), 0, 4)
    idade = np.clip(gerador.exponential(18, anuncios), 0, 70).round()
    perto_do_centro = np.isin(bairro, ["Centro", "Jardins"])
    distancia_metro = np.clip(
        gerador.exponential(np.where(perto_do_centro, 600, 1800)), 50, 8000
    ).round()
    andar = np.where(casa, np.nan, gerador.integers(1, 21, anuncios))
    reformado = (gerador.random(anuncios) < 0.25).astype(int)

    preco = (
        area
        * preco_m2
        * np.clip(1 - 0.007 * idade, 0.55, 1)
        * (1 + 0.10 * reformado)
        * (1 + 0.04 * vagas)
        * np.exp(-0.00005 * distancia_metro)
        * (1 + 0.006 * np.nan_to_num(andar))
        * np.where(casa, 0.92, 1.0)
        * gerador.lognormal(0, 0.09, anuncios)
    )
    tabela = pd.DataFrame(
        {
            "bairro": bairro,
            "tipo": np.where(casa, "casa", "apartamento"),
            "area_m2": area.round(),
            "quartos": quartos.astype(int),
            "banheiros": banheiros.astype(int),
            "vagas": vagas,
            "idade_anos": idade,
            "distancia_metro_m": distancia_metro.astype(int),
            "andar": andar,
            "reformado": reformado,
            "numero_do_corretor": gerador.integers(1, 41, anuncios),
            "preco_mil": preco.round().astype(int),
        }
    )
    _marcar_vazios(tabela, gerador, {"idade_anos": 0.06})  # dono não sabia a idade
    return tabela


# Temperatura (°C) de cada tipo de máquina trabalhando com carga média.
TEMPERATURA_NORMAL_DAS_MAQUINAS = {"torno": 62, "prensa": 70, "esteira": 55}


def _carregar_falhas_de_maquinas() -> pd.DataFrame:
    """1800 leituras de sensores de máquinas de uma fábrica e o que aconteceu depois.

    Falhas são raras (cerca de 6% de cada tipo): "superaquecimento" vem de temperatura
    muito acima do normal da máquina, e "desgaste" vem de vibração alta, muitas horas
    sem manutenção e idade. Alguns sensores às vezes não respondem (números vazios).
    "rpm" e "umidade_pct" não influenciam nada.
    """
    gerador = np.random.default_rng(23)
    leituras = 1800
    tipo = gerador.choice(
        list(TEMPERATURA_NORMAL_DAS_MAQUINAS), leituras, p=[0.4, 0.3, 0.3]
    )
    normal = np.array([TEMPERATURA_NORMAL_DAS_MAQUINAS[nome] for nome in tipo])
    idade = gerador.uniform(0, 15, leituras)
    horas = gerador.uniform(0, 1200, leituras)
    carga = np.clip(gerador.normal(70, 15, leituras), 20, 100)

    temperatura = (
        normal + 0.15 * (carga - 70) + 0.004 * horas + gerador.normal(0, 4, leituras)
    )
    vibracao = (
        1.5
        * np.exp(0.05 * idade + 0.0006 * horas)
        * gerador.lognormal(0, 0.25, leituras)
    )

    calor = temperatura - normal + gerador.normal(0, 1.5, leituras)
    superaquece = calor > np.quantile(calor, 0.94)
    desgaste_nota = (
        np.log(vibracao)
        + 0.0015 * horas
        + 0.05 * idade
        + gerador.normal(0, 0.25, leituras)
    )
    desgaste_nota = np.where(superaquece, -np.inf, desgaste_nota)
    desgasta = desgaste_nota > np.quantile(desgaste_nota[~superaquece], 0.935)

    tabela = pd.DataFrame(
        {
            "tipo_de_maquina": tipo,
            "idade_anos": idade.round(1),
            "horas_desde_manutencao": horas.round(),
            "carga_pct": carga.round(),
            "temperatura_c": temperatura.round(1),
            "vibracao_mm_s": vibracao.round(2),
            "rpm": gerador.normal(1500, 120, leituras).round(),
            "umidade_pct": gerador.uniform(30, 80, leituras).round(),
            "situacao": np.select(
                [superaquece, desgasta],
                ["superaquecimento", "desgaste"],
                default="normal",
            ),
        }
    )
    _marcar_vazios(tabela, gerador, {"temperatura_c": 0.04, "vibracao_mm_s": 0.03})
    return tabela


def _carregar_calote() -> pd.DataFrame:
    """2000 pedidos de empréstimo e quem deixou de pagar ("calote") ou pagou.

    Só 10% dão calote, então a acurácia engana: um modelo que sempre diz "pagou" já
    acerta 90%. O risco sobe com a parcela pesada no salário e com atrasos antigos, e
    cai com bom score e tempo de emprego. Alguns campos vieram em branco. "canal" não
    influencia nada.
    """
    gerador = np.random.default_rng(31)
    pedidos = 2000
    idade = np.clip(gerador.normal(38, 11, pedidos), 18, 75).round()
    renda = gerador.lognormal(np.log(3800), 0.55, pedidos).round(-1)
    emprego = np.minimum(gerador.exponential(5, pedidos), idade - 18).round(1)
    residencia = gerador.choice(
        ["própria", "alugada", "com a família", "financiada"],
        pedidos,
        p=[0.25, 0.35, 0.20, 0.20],
    )
    finalidade = gerador.choice(
        ["carro", "reforma", "dívidas", "viagem", "estudos"],
        pedidos,
        p=[0.30, 0.25, 0.20, 0.10, 0.15],
    )
    parcelas = gerador.choice([12, 24, 36, 48, 60], pedidos)
    valor = (renda * gerador.uniform(1, 8, pedidos)).round(-2)
    parcela_sobre_renda = valor / parcelas * 1.3 / renda
    atrasos = np.clip(
        gerador.poisson(np.where(residencia == "alugada", 0.9, 0.5)), 0, 8
    )
    score = np.clip(
        650 + 60 * np.log(renda / 3800) - 45 * atrasos + gerador.normal(0, 60, pedidos),
        300,
        900,
    ).round()

    def padronizar(valores: np.ndarray) -> np.ndarray:
        return (valores - valores.mean()) / valores.std()

    risco = (
        1.0 * padronizar(parcela_sobre_renda)
        + 0.6 * padronizar(atrasos)
        - 0.7 * padronizar(score)
        - 0.3 * padronizar(emprego)
        + 0.4 * (residencia == "alugada")
        + 0.4 * (finalidade == "dívidas")
        + gerador.normal(0, 1.0, pedidos)
    )
    calote = risco > np.quantile(risco, 0.90)

    tabela = pd.DataFrame(
        {
            "idade": idade.astype(int),
            "renda_mensal": renda.astype(int),
            "tempo_de_emprego_anos": emprego,
            "tipo_de_residencia": residencia,
            "finalidade": finalidade,
            "valor_emprestimo": valor.astype(int),
            "parcelas": parcelas,
            "parcela_sobre_renda": parcela_sobre_renda.round(2),
            "atrasos_anteriores": atrasos,
            "score_credito": score.astype(int),
            "canal": gerador.choice(["app", "site", "agência"], pedidos),
            "pagamento": np.where(calote, "calote", "pagou"),
        }
    )
    _marcar_vazios(
        tabela, gerador, {"tempo_de_emprego_anos": 0.06, "score_credito": 0.08}
    )
    return tabela


EXEMPLOS = {
    "Demanda alta ou baixa (dias de uma loja)": _carregar_demanda_lojas,
    "Falha de máquinas (sensores de uma fábrica)": _carregar_falhas_de_maquinas,
    "Calote no crédito (pedidos de empréstimo)": _carregar_calote,
    "Preço de imóveis (anúncios de venda)": _carregar_imoveis,
    "Demanda de sorvete (vendas por dia)": _carregar_demanda_sorvete,
}

# Exemplos que já existiram: o histórico ainda pode citá-los, mas não dá mais para
# recarregar os dados deles.
APOSENTADOS = (
    "Breast cancer (tumor maligno ou benigno)",
    "Diabetes (avanço da doença)",
    "Iris (espécies de flores)",
    "Wine (tipos de vinho)",
    "Inventados (make_friedman1)",
)

DESCRICOES = {
    "Demanda alta ou baixa (dias de uma loja)": (
        "900 dias de uma loja. Prever se a demanda foi alta ou baixa. Tem uma coluna "
        "de texto e alguns números vazios: um bom primeiro treino."
    ),
    "Falha de máquinas (sensores de uma fábrica)": (
        "1800 leituras de sensores. Prever se a máquina fica normal, superaquece ou se "
        "desgasta (3 classes, as falhas são raras). Alguns sensores não respondem, e "
        "duas colunas não influenciam em nada."
    ),
    "Calote no crédito (pedidos de empréstimo)": (
        "2000 pedidos de empréstimo. Prever quem dá calote: só 10% dão, então a "
        "acurácia engana e vale olhar o Recall e o F1. Tem textos e campos em branco."
    ),
    "Preço de imóveis (anúncios de venda)": (
        "1200 anúncios. Prever o preço em mil reais. O bairro e a área mandam, os "
        "números têm escalas bem diferentes (área, metrô, preço) e casas não têm "
        "andar. Bom para ver o efeito de padronizar no KNN."
    ),
    "Demanda de sorvete (vendas por dia)": (
        "730 dias de uma sorveteria. Prever as vendas do dia. Calor, fim de semana e "
        "promoção puxam a demanda, e dias fortes variam mais que dias fracos."
    ),
}


def carregar_exemplo(nome: str) -> pd.DataFrame:
    """Devolve a tabela de exemplo. A coluna a prever é sempre a última."""
    return EXEMPLOS[nome]()


def traduzir_nome_antigo_do_alvo(experimento: dict, tabela: pd.DataFrame) -> dict:
    """Devolve o experimento com o nome novo da coluna a prever dos exemplos.

    Experimentos antigos chamavam essa coluna de "alvo". Nos exemplos ela é a última.
    """
    if experimento["dados"] not in EXEMPLOS:
        return experimento
    novo = tabela.columns[-1]
    troca = {NOME_ANTIGO_DO_ALVO: novo}
    return experimento | {
        "alvo": troca.get(experimento["alvo"], experimento["alvo"]),
        "colunas": [troca.get(c, c) for c in experimento["colunas"]],
    }
