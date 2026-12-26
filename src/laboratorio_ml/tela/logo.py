"""A logo do app: um frasco de laboratório com três cubos de dados.

O desenho é um SVG (imagem descrita por formas, nítida em qualquer tamanho). As
posições são pixels de uma folha de 840 × 840, com o frasco no meio.

Se mudar o desenho, refaça a imagem do README:
    uv run python -m laboratorio_ml.tela.logo
"""

import streamlit as st

from laboratorio_ml import config

CORES_CLARO = {"frasco": "#9C4F0B", "bolha": "#17603D", "fundo": "#F6F1E7"}
CORES_ESCURO = {"frasco": "#E39B3B", "bolha": "#3E9A66", "fundo": "#1E1B17"}

# Que parte da folha aparece: x, y, largura e altura.
RECORTE_JUSTO = (230, 151, 380, 539)  # só o frasco, sem sobra em volta
RECORTE_QUADRADO = (110, 110, 620, 620)  # com uma margem, para o ícone da aba
CURVA_DOS_CANTOS_DO_ICONE = 120

ALTURA_NO_MENU = 44  # pixels
LADO_NO_README = 120  # pixels

# Um traço só: borda, gargalo, bojo redondo, gargalo e borda.
CONTORNO_DO_FRASCO = "M330 230H365V339.1A170 170 0 1 0 475 339.1V230H510"
# As três ondas de cima e, por último, a volta redonda de baixo.
LIQUIDO = (
    "M287.8 491.8A36.1 36.1 0 0 1 355.7 468.1A54.6 54.6 0 0 1 460.4 460.5"
    "A61.7 61.7 0 0 1 550.7 474.9A132.2 132.2 0 0 1 420 627.2A132.2 132.2 0 0 1 287.8 491.8Z"
)
LADO_DO_CUBO = 50
CUBOS = [(395, 457.5), (362.5, 522.5), (427.5, 522.5)]  # canto de cima, à esquerda
BOLHAS = [(405, 372.5, 20), (435, 302.5, 15)]  # centro e raio
BOLHA_VERDE = (420, 175, 22.5)


def _desenhar_cubo(x: float, y: float) -> str:
    """Um quadrado de cantos redondos, para recortar do líquido."""
    reto = LADO_DO_CUBO - 20
    return (
        f"M{x + 10} {y}h{reto}a10 10 0 0 1 10 10v{reto}a10 10 0 0 1 -10 10"
        f"h-{reto}a10 10 0 0 1 -10 -10v-{reto}a10 10 0 0 1 10 -10Z"
    )


def _desenhar_bolha(bolha: tuple[float, float, float], cor: str) -> str:
    x, y, raio = bolha
    return f'<circle cx="{x}" cy="{y}" r="{raio}" fill="{cor}"/>'


def desenhar_logo(
    escuro: bool, com_fundo: bool = False, altura_na_tela: int | None = None
) -> str:
    """Devolve a logo em SVG, nas cores do tema claro ou do escuro.

    Com fundo, sai quadrada e com margem (ícone); sem fundo, só o frasco.
    `altura_na_tela` muda o tamanho em pixels sem mudar o desenho.
    """
    cores = CORES_ESCURO if escuro else CORES_CLARO
    x, y, largura, altura = RECORTE_QUADRADO if com_fundo else RECORTE_JUSTO
    frasco = (
        f'<path d="{CONTORNO_DO_FRASCO}" fill="none" stroke="{cores["frasco"]}" '
        'stroke-width="37.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    # "evenodd" faz os cubos virarem furos: aparece neles o que está atrás da logo.
    cubos = "".join(_desenhar_cubo(x_cubo, y_cubo) for x_cubo, y_cubo in CUBOS)
    liquido = (
        f'<path d="{LIQUIDO}{cubos}" fill="{cores["frasco"]}" fill-rule="evenodd"/>'
    )
    formas = [
        frasco,
        liquido,
        *[_desenhar_bolha(bolha, cores["frasco"]) for bolha in BOLHAS],
        _desenhar_bolha(BOLHA_VERDE, cores["bolha"]),
    ]
    if com_fundo:
        formas.insert(
            0,
            f'<rect x="{x}" y="{y}" width="{largura}" height="{altura}" '
            f'rx="{CURVA_DOS_CANTOS_DO_ICONE}" fill="{cores["fundo"]}"/>',
        )
    altura_final = altura_na_tela or altura
    largura_final = round(largura * altura_final / altura)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{largura_final}" height="{altura_final}" '
        f'viewBox="{x} {y} {largura} {altura}">{"".join(formas)}</svg>'
    )


def criar_icone_da_aba() -> str:
    """O ícone da aba do navegador.

    É sempre o escuro, com fundo próprio: a cor da aba não segue o tema do app.
    """
    return desenhar_logo(escuro=True, com_fundo=True)


def criar_imagem_do_readme() -> str:
    """A imagem do topo do README: a versão escura com fundo.

    O fundo próprio faz ela aparecer bem no GitHub claro e no escuro.
    """
    return desenhar_logo(escuro=True, com_fundo=True, altura_na_tela=LADO_NO_README)


def salvar_imagem_do_readme() -> None:
    caminho = config.CAMINHO_LOGO_DO_README
    caminho.parent.mkdir(exist_ok=True)
    caminho.write_text(criar_imagem_do_readme(), encoding="utf-8")


def mostrar_logo() -> None:
    """Põe a logo no topo do menu: a escura, com fundo próprio, nos dois temas.

    Uma logo por tema ficaria com a cor errada ao trocar o tema pelo menu ⋮, porque
    o Streamlit não refaz a página nessa hora.
    """
    st.logo(desenhar_logo(escuro=True, com_fundo=True), size=ALTURA_NO_MENU)


if __name__ == "__main__":
    salvar_imagem_do_readme()
