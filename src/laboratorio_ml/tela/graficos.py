"""Gráficos dos resultados, feitos com o Altair (já vem com o Streamlit)."""

import functools
import math
import unicodedata
from decimal import Decimal

import altair as alt
import pandas as pd
import streamlit as st

from laboratorio_ml.motor.exploracao import casas_para_o_tamanho
from laboratorio_ml.tela.formato import casas_da_nota, formatar_numero

MAXIMO_COLUNAS_NO_GRAFICO = 15
# Com mais classes que isto, a matriz de confusão encolhe as linhas e os números.
MAXIMO_CLASSES_COM_QUADROS_GRANDES = 10
# "Letras dos nomes" = quantidade de classes × tamanho do maior nome. Acima destes
# valores, os nomes não cabem deitados numa matriz de meia largura (janela estreita)
# ou nem na largura toda.
MAXIMO_LETRAS_LADO_A_LADO = 36
MAXIMO_LETRAS_DEITADAS = 45
MAXIMO_LETRAS_DE_COLUNA_LADO_A_LADO = 25  # nome de coluna no ranking de importância
# A ROC tem uma linha de legenda por classe, e a altura dela inclui a legenda.
ALTURA_DA_ROC = 380
ALTURA_DA_ROC_SEM_LEGENDA = 340
ALTURA_DA_LINHA_DE_LEGENDA = 20
LARGURA_DOS_NOMES_DA_CONFUSAO = 220  # pixels antes de cortar um nome com "…"
CASAS_MAXIMAS_DO_EIXO = 6  # um parâmetro com mais casas que isso não cabe no eixo
# Na comparação, só escreve a nota dentro da barra se ela tiver ao menos essa fração
# da maior (barras muito curtas não comportam o número).
FRACAO_MINIMA_DA_BARRA_COM_VALOR = 0.15

# Dias da semana (sem acento, minúsculos e sem "-feira") e a posição de cada um:
# segunda = 0 ... domingo = 6. Aceita português e inglês, por extenso ou abreviado.
POSICAO_DO_DIA = {
    nome: posicao
    for posicao, nomes in enumerate(
        [
            ("segunda", "seg", "monday", "mon"),
            ("terca", "ter", "tuesday", "tue"),
            ("quarta", "qua", "wednesday", "wed"),
            ("quinta", "qui", "thursday", "thu"),
            ("sexta", "sex", "friday", "fri"),
            ("sabado", "sab", "saturday", "sat"),
            ("domingo", "dom", "sunday", "sun"),
        ]
    )
    for nome in nomes
}

# Cores para categorias (uma por classe), na ordem: âmbar, framboesa, verde, oliva,
# rosa-antigo e mostarda. Claras e escuras se alternam para separar no daltonismo
# (conferido nos dois temas). Cada cor tem pelo menos 3:1 de contraste com o fundo.
# Vermelho/laranja (erro) e cinza (chute) ficam de fora. Com mais de 6 classes as
# cores se repetem (a legenda e a dica ao passar o mouse dizem qual é qual).
CATEGORIAS_CLARO = [
    "#9C4F0B", "#901A57", "#3F945B", "#495B03", "#B54B69", "#938010",
]  # fmt: skip
CATEGORIAS_ESCURO = [
    "#E39B3B", "#DB6397", "#2A824A", "#92AA50", "#AE4564", "#8D7A11",
]  # fmt: skip

# Cor do número nas células fracas e nas fortes da correlação. Preto e branco puros: com
# os textos do tema, as células de força média ficavam difíceis de ler.
TEXTOS_DA_CORRELACAO = {
    "claro": ("#000000", "#FFFFFF"),
    "escuro": ("#FFFFFF", "#000000"),
}
# Acima destes valores (positivo, negativo), a célula é forte. São o ponto em que os dois
# textos têm o mesmo contraste, medido em cada tema.
LIMITE_TEXTO_CORRELACAO = {"claro": (0.85, 0.85), "escuro": (0.59, 0.60)}
# Matriz de confusão: acima desta fração da linha (classe real), o número troca para
# "numero_forte". Um limite por resultado, pois o verde e o laranja têm brilhos
# diferentes. Acima de 1 = nunca troca (no tema claro o texto escuro vence em todo
# quadro laranja). Medido com as cores de cada tema.
LIMITE_TEXTO_CONFUSAO = {
    "claro": {"Acerto": 0.75, "Erro": 1.01},
    "escuro": {"Acerto": 0.81, "Erro": 0.55},
}


def _tema_escuro() -> bool:
    return st.context.theme.type == "dark"


def _escolher_cores() -> dict[str, str]:
    """Devolve as cores que combinam com o tema claro ou escuro da tela.

    forte = cor principal (âmbar); negativo = verde-petróleo da correlação;
    fraco = começo da rampa de importância; apoio = cinza das linhas de referência
    (o "chute"); sobre_forte = cor do texto por cima de uma célula forte; numero e
    numero_forte = o mesmo par, só para a matriz de confusão. No escuro são branco e
    preto puros: com os textos do tema, os quadros de força média ficavam difíceis de ler.
    """
    if _tema_escuro():
        return {
            "neutro": "#34302A",
            "acerto": "#3E9A66",  # verde
            "erro": "#FFA07A",  # laranja-salmão (mais claro que o verde: separa no daltonismo)
            "negativo": "#5DB6B3",  # verde-petróleo (correlação negativa)
            "fraco": "#9C6726",
            "forte": "#E39B3B",  # âmbar
            "texto": "#ECE5D8",
            "sobre_forte": "#1E1B17",
            "numero": "#FFFFFF",
            "numero_forte": "#000000",
            "apoio": "#9C9489",  # cinza do chute
        }
    return {
        "neutro": "#E8E1D3",
        "acerto": "#17603D",
        "erro": "#D25A2A",
        "negativo": "#1F6E73",
        "fraco": "#B27234",
        "forte": "#9C4F0B",
        "texto": "#17120D",
        "sobre_forte": "#FBF8F2",
        "numero": "#17120D",
        "numero_forte": "#FBF8F2",
        "apoio": "#776F65",
    }


def _eixo_com_todos_os_nomes(**opcoes) -> alt.Axis:
    """Eixo de categorias que nunca esconde nomes.

    O tema do Streamlit liga `labelOverlap` em todos os eixos e o gráfico pula nomes
    que acha que se encostam. Aqui cada nome importa, então a regra é desligada.
    """
    return alt.Axis(labelOverlap=False, **opcoes)


# Os números encolhem com o quadro (até 12) e somem se ele tem menos de 24 pixels: numa
# janela estreita, eles ficavam grudados uns nos outros.
LETRA_DA_CORRELACAO = "bandwidth('x') < 24 ? 0 : min(12, bandwidth('x') / 3)"

# O título do eixo fica deitado, acima das barras. De pé, à esquerda, ele aparecia por cima
# dos nomes compridos.
TITULO_ACIMA_DOS_NOMES = {
    "titleAngle": 0,
    "titleAnchor": "end",
    "titleAlign": "left",
    "titleBaseline": "bottom",
    "titleX": 0,
    "titleY": -6,
}


# Números no jeito brasileiro: 1.000,5 (e não 1,000.5).
FORMATO_NUMEROS = {
    "decimal": ",",
    "thousands": ".",
    "grouping": [3],
    "currency": ["R$ ", ""],
}
FOLGA_DIREITA = 20  # pixels: sem ela, o último número do eixo encosta na borda


def _no_formato_brasileiro(criar_grafico):
    """Decorador: números com vírgula decimal e uma folga na borda direita.

    Vale para todo `criar_grafico_*`, e assim um gráfico novo não esquece disso.
    """

    @functools.wraps(criar_grafico)
    def criar_grafico_formatado(*argumentos, **opcoes):
        grafico = criar_grafico(*argumentos, **opcoes)
        return grafico.configure(locale={"number": FORMATO_NUMEROS}).properties(
            padding={"right": FOLGA_DIREITA}
        )

    return criar_grafico_formatado


def _cor_da_legenda_do_chute(rotulo: str, orient: str = "bottom") -> alt.Color:
    """Cor só para o "chute" aparecer na legenda (cinza tracejado), ao lado das outras.

    O campo `Marca` precisa existir na camada: `transform_calculate(Marca="'chute'")`.
    """
    return alt.Color(
        "Marca:N",
        scale=alt.Scale(domain=[rotulo], range=[_escolher_cores()["apoio"]]),
        legend=alt.Legend(
            title=None,
            orient=orient,
            symbolType="stroke",
            symbolDash=[6, 4],
            symbolStrokeWidth=2,
            labelLimit=0,  # sem "…" em textos como "chute (AUC 0,5)"
        ),
    )


def _marcas_redondas(minimo: float, maximo: float, quantas: int = 7) -> list[float]:
    """Marcas de eixo em passos redondos (1, 2 ou 5 vezes uma potência de 10) com o 0.

    Ex.: de -0,043 a 0,137 devolve -0,05, 0, 0,05, 0,10, 0,15. Serve para o eixo da
    importância, onde o zero (quem ajuda x quem atrapalha) precisa ter rótulo.
    """
    # Valor ausente (NaN) não entra na conta: o eixo cobre só o que existe.
    menor = min(0.0, minimo) if math.isfinite(minimo) else 0.0
    maior = max(0.0, maximo) if math.isfinite(maximo) else 0.0
    if maior - menor <= 1e-12:  # quase zero não tem passo redondo
        return [0.0]
    bruto = (maior - menor) / quantas
    potencia = 10 ** math.floor(math.log10(bruto))
    passo = next(m * potencia for m in (1, 2, 5, 10) if m * potencia >= bruto)
    primeira, ultima = math.floor(menor / passo), math.ceil(maior / passo)
    return [round(i * passo, 10) for i in range(primeira, ultima + 1)]


@_no_formato_brasileiro
def criar_grafico_importancia(
    importancia: pd.Series, desvio: pd.Series | None = None
) -> alt.LayerChart | alt.Chart:
    """Barras com as colunas mais importantes, da maior para a menor.

    Com o desvio, desenha um traço em cada barra: se ele cruza o zero, a coluna pode
    não ajudar de verdade.
    """
    cores = _escolher_cores()
    tabela = (
        importancia.head(MAXIMO_COLUNAS_NO_GRAFICO)
        .rename_axis("Coluna")
        .reset_index(name="Importância")
    )
    tabela["Desvio"] = (
        0.0 if desvio is None else desvio.reindex(tabela["Coluna"]).to_numpy()
    )
    tabela["Inicio"] = tabela["Importância"] - tabela["Desvio"]
    tabela["Fim"] = tabela["Importância"] + tabela["Desvio"]
    y = alt.Y(
        "Coluna:N", sort=None, title=None, axis=_eixo_com_todos_os_nomes(labelLimit=220)
    )
    marcas = _marcas_redondas(
        float(tabela[["Importância", "Inicio"]].min().min()),
        float(tabela[["Importância", "Fim"]].max().max()),
    )
    # A mesma escala e as mesmas marcas em todas as camadas, para o eixo não se misturar.
    eixo_x = alt.Axis(values=marcas)
    escala_x = alt.Scale(domain=[marcas[0], marcas[-1]], nice=False)

    def coordenada_x(campo: str) -> alt.X:
        return alt.X(f"{campo}:Q", title="Importância", axis=eixo_x, scale=escala_x)

    barras = (
        alt.Chart(tabela)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=coordenada_x("Importância"),
            color=alt.Color(
                "Importância:Q",
                scale=alt.Scale(range=[cores["fraco"], cores["forte"]]),
                legend=None,
            ),
            y=y,
            tooltip=[
                "Coluna:N",
                alt.Tooltip("Importância:Q", format=".3f"),
                alt.Tooltip("Desvio:Q", format=".3f"),
            ],
        )
    )
    camadas = [barras]
    if tabela[["Importância", "Inicio"]].min().min() < 0:
        # Com valores negativos, uma linha no zero mostra quem ajuda e quem atrapalha.
        camadas.append(
            alt.Chart(pd.DataFrame({"Zero": [0]}))
            .mark_rule(color=cores["apoio"], strokeWidth=2)
            .encode(x=coordenada_x("Zero"))
        )
    if desvio is not None:
        camadas.append(
            alt.Chart(tabela)
            .mark_rule(color=cores["texto"], strokeWidth=1.5)
            # Sem o título aqui, o eixo junta os nomes das três colunas.
            .encode(x=coordenada_x("Inicio"), x2="Fim:Q", y=y)
        )
    if len(camadas) == 1:
        return barras.properties(height=alt.Step(26))
    return alt.layer(*camadas).properties(height=alt.Step(26))


def _letras_dos_nomes(classes: list) -> int:
    return len(classes) * max((len(str(classe)) for classe in classes), default=0)


def nomes_pedem_largura_total(colunas: list, classes: list) -> bool:
    """Diz se a matriz, a importância e a ROC ficam melhor uma embaixo da outra.

    O Python não sabe a largura da janela. Decidir pelo tamanho dos nomes garante que,
    numa janela estreita, os nomes compridos não esmaguem os gráficos lado a lado.
    """
    coluna_comprida = any(
        len(str(coluna)) > MAXIMO_LETRAS_DE_COLUNA_LADO_A_LADO for coluna in colunas
    )
    return coluna_comprida or _letras_dos_nomes(classes) > MAXIMO_LETRAS_LADO_A_LADO


def criar_areas_dos_graficos(empilhar: bool) -> list:
    """Duas áreas: lado a lado ou, com nomes compridos, uma embaixo da outra."""
    return [st.container(), st.container()] if empilhar else st.columns(2)


def _medidas_da_confusao(classes: list) -> dict:
    """Eixo do topo, altura do gráfico e letra da matriz, conforme as classes.

    Quando os nomes não cabem deitados no topo, eles ficam em pé, e a altura passa a ser
    contada por linha (alt.Step): uma altura total incluiria os nomes em pé e espremeria
    os quadros.
    """
    poucas = len(classes) <= MAXIMO_CLASSES_COM_QUADROS_GRANDES
    linha, letra = (45, 15) if poucas else (22, 10)
    if poucas and _letras_dos_nomes(classes) <= MAXIMO_LETRAS_DEITADAS:
        altura = max(220, linha * len(classes))
        return {"eixo": {"labelAngle": 0}, "altura": altura, "letra": letra}
    em_pe = {"labelAngle": -90, "labelAlign": "left", "labelBaseline": "middle"}
    return {"eixo": em_pe, "altura": alt.Step(linha), "letra": letra}


@_no_formato_brasileiro
def criar_grafico_confusao(matriz: pd.DataFrame) -> alt.LayerChart:
    """Quadro de acertos (verde) e erros (laranja).

    A cor forte mostra a fração de cada classe real (cada linha soma 100%), e não o
    tamanho absoluto: assim a classe rara não fica sempre apagada. Quadros com
    exemplos ganham uma borda na cor do resultado, para verde e laranja não
    dependerem só da intensidade.
    """
    cores = _escolher_cores()
    classes = matriz.index.tolist()
    medidas = _medidas_da_confusao(classes)
    tabela = matriz.stack().reset_index(name="Exemplos")
    tabela["Resultado"] = (tabela["Real"] == tabela["Previsto"]).map(
        {True: "Acerto", False: "Erro"}
    )
    total_da_linha = tabela.groupby("Real")["Exemplos"].transform("sum")
    # Linha sem nenhum exemplo (0 de 0) fica com 0, e não NaN.
    tabela["Proporção"] = (
        tabela["Exemplos"] / total_da_linha.where(total_da_linha > 0)
    ).fillna(0.0)
    base = alt.Chart(tabela).encode(
        x=alt.X(
            "Previsto:N",
            sort=classes,
            axis=_eixo_com_todos_os_nomes(
                orient="top",
                labelLimit=LARGURA_DOS_NOMES_DA_CONFUSAO,
                **medidas["eixo"],
            ),
        ),
        y=alt.Y(
            "Real:N",
            sort=classes,
            axis=_eixo_com_todos_os_nomes(labelLimit=LARGURA_DOS_NOMES_DA_CONFUSAO),
        ),
        tooltip=[
            "Real:N",
            "Previsto:N",
            "Exemplos:Q",
            alt.Tooltip("Proporção:Q", format=".0%", title="Da classe real"),
            "Resultado:N",
        ],
    )
    # A mesma escala de força nos dois grupos, para a intensidade ser comparável.
    # fillOpacity mexe só no preenchimento: a borda continua inteira.
    forca = alt.FillOpacity(
        "Proporção:Q", scale=alt.Scale(domain=[0, 1], range=[0.06, 1]), legend=None
    )
    borda = alt.condition(alt.datum.Exemplos > 0, alt.value(2), alt.value(0))
    camadas = [
        base.transform_filter(alt.datum.Resultado == resultado)
        # opacity=1: sem isso o tema do Streamlit esmaecia as marcas.
        .mark_rect(
            fill=cores[chave],
            stroke=cores[chave],
            cornerRadius=4,
            opacity=1,
        )
        .encode(fillOpacity=forca, strokeWidth=borda)
        for resultado, chave in [("Acerto", "acerto"), ("Erro", "erro")]
    ]
    # Nos quadros bem fortes o texto troca para a cor "numero_forte" (claro no tema
    # claro, escuro no escuro), para o número continuar legível.
    limites = LIMITE_TEXTO_CONFUSAO["escuro" if _tema_escuro() else "claro"]
    quadro_forte = " || ".join(
        f"(datum.Resultado == '{resultado}' && datum['Proporção'] > {limite})"
        for resultado, limite in limites.items()
    )
    numeros = base.mark_text(fontSize=medidas["letra"]).encode(
        text="Exemplos:Q",
        color=alt.condition(
            quadro_forte,
            alt.value(cores["numero_forte"]),
            alt.value(cores["numero"]),
        ),
    )
    return alt.layer(*camadas, numeros).properties(height=medidas["altura"])


def calcular_limites_previsoes(previsoes: pd.DataFrame) -> list[float]:
    """Menor e maior valor entre o real e o previsto (a coluna Erro não conta)."""
    valores = previsoes[["Real", "Previsto"]]
    return [float(valores.min().min()), float(valores.max().max())]


def _formato_da_nota(nome: str, chutes: list[float]) -> str:
    """Formato com as casas da nota nas tabelas: num alvo minúsculo, 3 dariam 0,000."""
    casas = max((casas_da_nota(nome, chute) for chute in chutes), default=3)
    return f",.{casas}f"


@_no_formato_brasileiro
def criar_grafico_previsoes(
    previsoes: pd.DataFrame, nome_alvo: str | None = None
) -> alt.LayerChart:
    """Pontos de real × previsto. Na linha tracejada, a previsão seria perfeita.

    A cor mostra o tamanho do erro: verde = perto do real, laranja = longe.
    Com o nome do alvo, os eixos dizem o que está sendo medido (e a unidade dele).
    """
    cores = _escolher_cores()
    limites = calcular_limites_previsoes(previsoes)
    previsoes = previsoes.assign(Erro=(previsoes["Real"] - previsoes["Previsto"]).abs())
    escala = alt.Scale(domain=limites, nice=True, zero=False)
    formato_dos_numeros = f",.{casas_para_o_tamanho(max(map(abs, limites)))}f"
    # As duas camadas precisam do mesmo título, senão o eixo junta os dois.
    sufixo = f" ({nome_alvo})" if nome_alvo else ""
    titulo_x, titulo_y = f"Real{sufixo}", f"Previsto{sufixo}"
    linha = (
        alt.Chart(pd.DataFrame({"Real": limites, "Previsto": limites}))
        .transform_calculate(Marca="'previsão perfeita'")
        .mark_line(strokeDash=[6, 4], strokeWidth=2)
        .encode(
            x=alt.X("Real:Q", scale=escala, title=titulo_x),
            y=alt.Y("Previsto:Q", scale=escala, title=titulo_y),
            color=_cor_da_legenda_do_chute("previsão perfeita", orient="top"),
        )
    )
    pontos = (
        alt.Chart(previsoes)
        .mark_circle(size=70, opacity=0.75)
        .encode(
            x=alt.X("Real:Q", scale=escala, title=titulo_x),
            y=alt.Y("Previsto:Q", scale=escala, title=titulo_y),
            color=alt.Color(
                "Erro:Q",
                scale=alt.Scale(range=[cores["acerto"], cores["erro"]]),
                # Embaixo: ao lado, numa janela estreita, sobrava um fio de gráfico.
                legend=alt.Legend(title="Tamanho do erro", orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("Real:Q", format=formato_dos_numeros),
                alt.Tooltip("Previsto:Q", format=formato_dos_numeros),
                alt.Tooltip("Erro:Q", format=formato_dos_numeros),
            ],
        )
    )
    return (linha + pontos).properties(height=430)


@_no_formato_brasileiro
def criar_grafico_comparacao(
    comparacao: pd.DataFrame, nome_nota: str
) -> alt.LayerChart:
    """Uma barra por experimento. Traço fino = variação da validação; cinza = chute.

    O valor da nota fica escrito dentro das barras (nas muito curtas ele só aparece
    ao passar o mouse).
    """
    cores = _escolher_cores()
    formato_da_nota = _formato_da_nota(nome_nota, comparacao["Chute"].tolist())
    y = alt.Y(
        "Experimento:N",
        sort=None,
        title=None,
        axis=_eixo_com_todos_os_nomes(labelLimit=260),
    )
    # Todos os x levam o mesmo título, senão o eixo junta os nomes das camadas.
    x = alt.X("Nota:Q", title=nome_nota)
    base = alt.Chart(comparacao).encode(y=y)
    barras = base.mark_bar(color=cores["forte"], opacity=0.9, cornerRadiusEnd=4).encode(
        x=x,
        tooltip=[
            "Experimento:N",
            alt.Tooltip("Nota:Q", format=formato_da_nota),
            alt.Tooltip("Desvio:Q", format=formato_da_nota),
            alt.Tooltip("Chute:Q", format=formato_da_nota),
        ],
    )
    # Cada marca por cima da barra ganha um contorno claro por baixo, para não sumir.
    # opacity=1 em todas: sem isso o tema do Streamlit deixava as marcas meio
    # transparentes (o cinza do chute saía bem mais claro que a cor pedida).
    tem_variacao = base.transform_filter("isValid(datum.Inicio)")
    eixo_variacao = {"x": alt.X("Inicio:Q", title=nome_nota), "x2": "Fim:Q"}
    contorno_da_variacao = tem_variacao.mark_rule(
        color=cores["sobre_forte"], strokeWidth=5, opacity=1
    ).encode(**eixo_variacao)
    variacao = tem_variacao.mark_rule(
        color=cores["texto"], strokeWidth=2, opacity=1
    ).encode(**eixo_variacao)
    tem_chute = base.transform_filter("isValid(datum.Chute)")
    eixo_chute = alt.X("Chute:Q", title=nome_nota)
    contorno_do_chute = tem_chute.mark_tick(
        color=cores["sobre_forte"], thickness=8, size=30, opacity=1
    ).encode(x=eixo_chute)
    # A cor pela escala existe só para a marca aparecer na legenda como "chute".
    legenda_do_chute = alt.Color(
        "Marca:N",
        scale=alt.Scale(domain=["chute"], range=[cores["apoio"]]),
        legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=4),
    )
    chute = (
        tem_chute.transform_calculate(Marca="'chute'")
        .mark_tick(color=cores["apoio"], thickness=4, size=30, opacity=1)
        .encode(x=eixo_chute, color=legenda_do_chute)
    )
    camadas = [barras, contorno_da_variacao, variacao, contorno_do_chute, chute]
    valores = _valores_dentro_das_barras(comparacao, y, nome_nota, formato_da_nota)
    if valores is not None:
        camadas.append(valores)
    return alt.layer(*camadas).properties(height=alt.Step(36))


def _valores_dentro_das_barras(
    comparacao: pd.DataFrame, y: alt.Y, nome_nota: str, formato_da_nota: str
) -> alt.Chart | None:
    """Camada com a nota escrita no começo de cada barra larga o bastante."""
    cores = _escolher_cores()
    largas = comparacao[
        comparacao["Nota"]
        >= FRACAO_MINIMA_DA_BARRA_COM_VALOR * comparacao["Nota"].max()
    ]
    largas = largas[largas["Nota"] > 0]
    if largas.empty:
        return None
    return (
        alt.Chart(largas.assign(Zero=0.0))
        .mark_text(
            align="left",
            baseline="middle",
            dx=8,
            fontSize=12,
            fontWeight="bold",
            color=cores["sobre_forte"],
        )
        .encode(
            x=alt.X("Zero:Q", title=nome_nota),
            y=y,
            text=alt.Text("Nota:Q", format=formato_da_nota),
        )
    )


def _formato_dos_valores(valores: list) -> str:
    """Formato do eixo com as casas que os valores testados precisam: ".2~f" para 0,01.

    Sem isso o eixo arredonda (0,01 vira 0,0). O "~" tira os zeros que sobram (1,0 vira 1).
    """
    casas = max(
        (max(0, -Decimal(str(valor)).as_tuple().exponent) for valor in valores),
        default=0,
    )
    return f".{min(casas, CASAS_MAXIMAS_DO_EIXO)}~f"


@_no_formato_brasileiro
def criar_grafico_busca(
    tentativas: pd.DataFrame,
    nome_parametro: str,
    nome_nota: str,
    chute: float,
    maior_e_melhor: bool,
) -> alt.LayerChart:
    """Nota de cada combinação por valor do parâmetro, com a melhor de cada valor."""
    cores = _escolher_cores()
    numerico = pd.api.types.is_numeric_dtype(tentativas["Valor"])
    tipo_x = "Q" if numerico else "O"
    # Valores de lista (como "igual" ou 0,1) ficam em ordem, não na da busca.
    ordem = sorted(tentativas["Valor"].unique().tolist())
    melhores = (
        tentativas.groupby("Valor", as_index=False)["Nota"].max()
        if maior_e_melhor
        else tentativas.groupby("Valor", as_index=False)["Nota"].min()
    )
    # Números: o eixo marca só os valores testados (e não 0, 2, 4... que ninguém testou)
    # e deixa uma folga nas pontas, para os pontos não ficarem colados na borda.
    # Textos são categorias: todos os nomes têm de aparecer.
    if numerico:
        eixo_x = alt.Axis(
            labelAngle=0,
            labelLimit=120,
            values=ordem,
            format=_formato_dos_valores(ordem),
        )
        escala_x = alt.Scale(nice=False, padding=12)
    else:
        eixo_x = _eixo_com_todos_os_nomes(labelAngle=0, labelLimit=120)
        escala_x = alt.Scale()
    x = alt.X(
        f"Valor:{tipo_x}",
        title=nome_parametro,
        sort=ordem,
        axis=eixo_x,
        scale=escala_x,
    )
    y = alt.Y("Nota:Q", title=nome_nota, scale=alt.Scale(zero=False, nice=True))
    dica_da_nota = alt.Tooltip("Nota:Q", format=_formato_da_nota(nome_nota, [chute]))
    pontos = (
        alt.Chart(tentativas)
        .mark_circle(size=80, opacity=0.7, color=cores["forte"])
        .encode(x=x, y=y, tooltip=["Valor", dica_da_nota])
    )
    linha = (
        alt.Chart(melhores)
        .mark_line(point=True, strokeWidth=2.5, color=cores["forte"])
        .encode(x=x, y=y)
    )
    referencia = (
        alt.Chart(pd.DataFrame({"Chute": [chute]}))
        .transform_calculate(Marca="'chute'")
        .mark_rule(strokeDash=[6, 4], strokeWidth=2)
        .encode(y="Chute:Q", color=_cor_da_legenda_do_chute("chute", orient="top"))
    )
    return (referencia + pontos + linha).properties(height=240)


@_no_formato_brasileiro
def criar_grafico_curva_aprendizado(
    curva: pd.DataFrame, nome_medida: str
) -> alt.LayerChart:
    """Nota no treino e na validação por quantidade de exemplos, com faixa de variação."""
    paleta = CATEGORIAS_ESCURO if _tema_escuro() else CATEGORIAS_CLARO
    partes = [
        pd.DataFrame(
            {
                "Exemplos": curva["Exemplos de treino"],
                "Linha": serie,
                "Nota": curva[serie],
                "Inicio": curva[serie] - curva[f"{serie} (desvio)"],
                "Fim": curva[serie] + curva[f"{serie} (desvio)"],
            }
        )
        for serie in ("Treino", "Validação")
    ]
    tabela = pd.concat(partes, ignore_index=True)
    escala = alt.Scale(domain=["Treino", "Validação"], range=paleta[:2])
    cor = alt.Color(
        "Linha:N", scale=escala, legend=alt.Legend(title=None, orient="bottom")
    )
    x = alt.X("Exemplos:Q", title="Exemplos de treino")
    faixa = (
        alt.Chart(tabela)
        .mark_area(opacity=0.18)
        .encode(
            x=x,
            y=alt.Y("Inicio:Q", title=nome_medida, scale=alt.Scale(zero=False)),
            y2="Fim:Q",
            color=alt.Color("Linha:N", scale=escala, legend=None),
        )
    )
    linhas = (
        alt.Chart(tabela)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=x,
            y=alt.Y("Nota:Q", scale=alt.Scale(zero=False)),
            color=cor,
            tooltip=[
                "Linha:N",
                "Exemplos:Q",
                alt.Tooltip("Nota:Q", format=".3f"),
            ],
        )
    )
    camadas = [faixa, linhas]
    if "Chute" in curva:
        chute = pd.DataFrame(
            {"Exemplos": curva["Exemplos de treino"], "Chute": curva["Chute"]}
        )
        camadas.append(
            alt.Chart(chute)
            .transform_calculate(Marca="'chute'")
            .mark_line(strokeDash=[6, 4], strokeWidth=2)
            .encode(
                x=x,
                y=alt.Y("Chute:Q", scale=alt.Scale(zero=False)),
                color=_cor_da_legenda_do_chute("chute"),
                tooltip=["Exemplos:Q", alt.Tooltip("Chute:Q", format=".3f")],
            )
        )
    # A legenda vem só das linhas (a da faixa sairia apagada pela transparência).
    # Escalas independentes também: senão o "chute" entra na escala de Treino/Validação
    # e ganha a cor dela.
    return (
        alt.layer(*camadas)
        .resolve_legend(color="independent")
        .resolve_scale(color="independent")
        .properties(height=300)
    )


@_no_formato_brasileiro
def criar_grafico_roc(curva: pd.DataFrame) -> alt.LayerChart:
    """Uma linha por classe. Quanto mais perto do canto de cima à esquerda, melhor."""
    paleta = CATEGORIAS_ESCURO if _tema_escuro() else CATEGORIAS_CLARO
    curva = curva.assign(
        Curva=[
            f"{classe} (AUC {formatar_numero(auc)})"
            for classe, auc in zip(curva["Classe"], curva["AUC"], strict=True)
        ]
    )
    ordem = list(dict.fromkeys(curva["Curva"]))
    escala = alt.Scale(domain=[0, 1])
    diagonal = (
        alt.Chart(
            pd.DataFrame({"Falsos positivos": [0, 1], "Verdadeiros positivos": [0, 1]})
        )
        .transform_calculate(Marca="'chute (AUC 0,5)'")
        .mark_line(strokeDash=[6, 4], strokeWidth=2)
        .encode(
            x=alt.X("Falsos positivos:Q", scale=escala),
            y=alt.Y("Verdadeiros positivos:Q", scale=escala),
            color=_cor_da_legenda_do_chute("chute (AUC 0,5)"),
        )
    )
    linhas = (
        alt.Chart(curva)
        .mark_line(strokeWidth=2.5, interpolate="step-after")
        .encode(
            x=alt.X(
                "Falsos positivos:Q", scale=escala, title="Falsos positivos (taxa)"
            ),
            y=alt.Y(
                "Verdadeiros positivos:Q",
                scale=escala,
                title="Acertos nos positivos (taxa)",
            ),
            color=alt.Color(
                "Curva:N",
                sort=ordem,
                scale=alt.Scale(domain=ordem, range=paleta),
                # Uma curva por linha: em duas colunas a legenda era cortada.
                # labelLimit=0: sem limite, senão "(AUC 0,925)" era cortado com "…".
                # symbolLimit=0: senão, acima de 30 classes, o resto virava
                # "…6 entries", em inglês.
                legend=alt.Legend(
                    title=None,
                    orient="bottom",
                    columns=1,
                    labelLimit=0,
                    symbolLimit=0,
                ),
            ),
            tooltip=[
                "Curva:N",
                alt.Tooltip("Falsos positivos:Q", format=".2f"),
                alt.Tooltip("Verdadeiros positivos:Q", format=".2f"),
            ],
        )
    )
    # Sem crescer com a legenda (curvas + chute), muitas classes apagavam as curvas.
    legenda = ALTURA_DA_LINHA_DE_LEGENDA * (len(ordem) + 1)
    altura = max(ALTURA_DA_ROC, ALTURA_DA_ROC_SEM_LEGENDA + legenda)
    # Escalas e legendas independentes: o "chute" não pode tomar a cor das curvas.
    return (
        alt.layer(diagonal, linhas)
        .resolve_scale(color="independent")
        .resolve_legend(color="independent")
        .properties(height=altura)
    )


def _posicao_do_dia_da_semana(valor: object) -> int | None:
    """Devolve 0 para segunda ... 6 para domingo, ou None se não for um dia da semana."""
    texto = unicodedata.normalize("NFKD", str(valor)).encode("ascii", "ignore").decode()
    texto = texto.lower().strip().rstrip(".").removesuffix("-feira")
    return POSICAO_DO_DIA.get(texto.removesuffix(" feira"))


def ordenar_dias_da_semana(contagem: pd.Series) -> pd.Series:
    """Põe os dias de segunda a domingo. Se algum valor não for dia, não mexe."""
    posicoes = [_posicao_do_dia_da_semana(valor) for valor in contagem.index]
    if len(posicoes) < 2 or None in posicoes:
        return contagem
    ordem = sorted(range(len(posicoes)), key=posicoes.__getitem__)
    return contagem.iloc[ordem]


# Nos dois gráficos abaixo o campo se chama "Valor" porque nomes de coluna com ponto ou
# parênteses confundem o Altair.
def _criar_barras_por_valor(contagem: pd.Series, nome: str) -> alt.Chart:
    """Uma barra deitada para cada valor, na ordem em que a contagem vier."""
    tabela = pd.DataFrame({"Valor": contagem.index, "Exemplos": contagem.to_numpy()})
    return (
        alt.Chart(tabela)
        .mark_bar(color=_escolher_cores()["forte"], opacity=0.85, cornerRadiusEnd=4)
        .encode(
            x=alt.X("Exemplos:Q", axis=alt.Axis(tickMinStep=1)),  # sem "0,5 exemplo"
            y=alt.Y(
                "Valor:N",
                sort=None,
                title=nome,
                axis=_eixo_com_todos_os_nomes(labelLimit=220, **TITULO_ACIMA_DOS_NOMES),
            ),
            tooltip=["Valor:N", "Exemplos:Q"],
        )
        .properties(height=alt.Step(26))
    )


def _criar_histograma(numeros: pd.Series, nome: str, inteiros: bool) -> alt.Chart:
    """Divide os números em até 30 faixas e conta os exemplos de cada uma."""
    eixo_x = alt.Axis(tickCount=8)
    cestos = alt.Bin(maxbins=30)
    if inteiros:
        # O eixo não mostra casas (18, e não 18,0) e as faixas não ficam mais
        # estreitas que 1. Elas vão até o máximo + 1 porque a biblioteca soma o valor
        # do fim à última faixa: sem isso, 19 e 20 cairiam na mesma barra.
        eixo_x = alt.Axis(tickCount=8, format=".0f")
        limites = [float(numeros.min()), float(numeros.max()) + 1]
        cestos = alt.Bin(maxbins=30, minstep=1, extent=limites)
    return (
        alt.Chart(pd.DataFrame({"Valor": numeros}))
        .mark_bar(color=_escolher_cores()["forte"], opacity=0.85, cornerRadiusEnd=2)
        .encode(
            x=alt.X("Valor:Q", bin=cestos, title=nome, axis=eixo_x),
            y=alt.Y("count()", title="Exemplos", axis=alt.Axis(tickMinStep=1)),
        )
        .properties(height=260)
    )


@_no_formato_brasileiro
def criar_grafico_distribuicao(valores: pd.Series, eh_numero: bool) -> alt.Chart:
    """Uma barra por valor (textos e poucos números inteiros) ou histograma (o resto)."""
    nome = str(valores.name)
    if not eh_numero:
        mais_comuns = valores.dropna().astype(str).value_counts()
        mais_comuns = mais_comuns.head(MAXIMO_COLUNAS_NO_GRAFICO)
        return _criar_barras_por_valor(ordenar_dias_da_semana(mais_comuns), nome)

    limpos = valores.replace([float("inf"), float("-inf")], pd.NA).dropna()
    numeros = limpos.astype(float)
    inteiros = bool((numeros % 1 == 0).all())
    if inteiros and numeros.nunique() <= MAXIMO_COLUNAS_NO_GRAFICO:
        contagem = numeros.value_counts().sort_index()
        contagem.index = [f"{valor:z.0f}" for valor in contagem.index]
        return _criar_barras_por_valor(contagem, nome)
    return _criar_histograma(numeros, nome, inteiros)


@_no_formato_brasileiro
def criar_grafico_correlacao(correlacao: pd.DataFrame) -> alt.LayerChart:
    """Mapa de cores: âmbar = andam juntas, verde-petróleo = uma sobe e a outra cai."""
    cores = _escolher_cores()
    nomes = correlacao.columns.tolist()
    tabela = correlacao.stack().reset_index()
    tabela.columns = ["Coluna", "Com", "Correlação"]
    base = alt.Chart(tabela).encode(
        x=alt.X(
            "Com:N",
            sort=nomes,
            title=None,
            axis=_eixo_com_todos_os_nomes(labelAngle=-45, labelLimit=140),
        ),
        y=alt.Y(
            "Coluna:N",
            sort=nomes,
            title=None,
            axis=_eixo_com_todos_os_nomes(labelLimit=140),
        ),
        tooltip=["Coluna:N", "Com:N", alt.Tooltip("Correlação:Q", format=".2f")],
    )
    quadros = base.mark_rect().encode(
        color=alt.Color(
            "Correlação:Q",
            # interpolate="lab": a rampa vai direto do verde-petróleo ao âmbar, passando
            # pelo bege neutro, sem cores estranhas no meio.
            scale=alt.Scale(
                domain=[-1, 0, 1],
                range=[cores["negativo"], cores["neutro"], cores["forte"]],
                interpolate="lab",
            ),
            legend=alt.Legend(title="Correlação"),
        )
    )
    camadas = [quadros]
    if len(nomes) <= 10:  # com mais colunas os números não cabem
        tema = "escuro" if _tema_escuro() else "claro"
        limite_positivo, limite_negativo = LIMITE_TEXTO_CORRELACAO[tema]
        texto_fraco, texto_forte = TEXTOS_DA_CORRELACAO[tema]
        camadas.append(
            base.mark_text(fontSize=alt.ExprRef(LETRA_DA_CORRELACAO)).encode(
                text=alt.Text("Correlação:Q", format=".2f"),
                color=alt.condition(
                    f"datum['Correlação'] > {limite_positivo} "
                    f"|| datum['Correlação'] < -{limite_negativo}",
                    alt.value(texto_forte),
                    alt.value(texto_fraco),
                ),
            )
        )
    # Cada linha tem uma altura garantida (34 px), em vez de dividir uma altura total.
    return alt.layer(*camadas).properties(height=alt.Step(34))


@_no_formato_brasileiro
def criar_grafico_classes(contagem: pd.DataFrame) -> alt.Chart:
    """Barras com a quantidade de exemplos de cada classe."""
    cores = _escolher_cores()
    tabela = contagem.head(MAXIMO_COLUNAS_NO_GRAFICO)
    return (
        alt.Chart(tabela)
        .mark_bar(color=cores["forte"], opacity=0.85, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "Exemplos:Q",
                title="Quantidade de exemplos",
                axis=alt.Axis(tickMinStep=1),  # sem "0,5 exemplo"
            ),
            y=alt.Y(
                "Classe:N",
                sort=None,
                title="Classe",
                axis=_eixo_com_todos_os_nomes(labelLimit=220, **TITULO_ACIMA_DOS_NOMES),
            ),
            tooltip=[
                "Classe:N",
                "Exemplos:Q",
                alt.Tooltip("Proporção:Q", format=".1%"),
            ],
        )
        .properties(height=alt.Step(26))
    )
