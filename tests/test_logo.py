import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from laboratorio_ml import config
from laboratorio_ml.tela import graficos, logo

RAIZ = Path(__file__).resolve().parent.parent
SVG = "{http://www.w3.org/2000/svg}"


@pytest.mark.parametrize("escuro", [False, True])
def test_logo_usa_as_cores_do_app(monkeypatch, escuro):
    # Se a cor da marca mudar no app, a logo não pode ficar com a antiga.
    monkeypatch.setattr(graficos, "_tema_escuro", lambda: escuro)
    tema = tomllib.loads((RAIZ / ".streamlit" / "config.toml").read_text("utf-8"))
    cores = logo.CORES_ESCURO if escuro else logo.CORES_CLARO
    assert cores == {
        "frasco": graficos._escolher_cores()["forte"],
        "bolha": graficos._escolher_cores()["acerto"],
        "fundo": tema["theme"]["dark" if escuro else "light"]["backgroundColor"],
    }


@pytest.mark.parametrize("escuro", [False, True])
def test_logo_e_um_svg_valido_e_so_o_icone_tem_fundo(escuro):
    # Um SVG malformado não dá erro no app: a logo só some da tela.
    cores = logo.CORES_ESCURO if escuro else logo.CORES_CLARO
    sem_fundo = ET.fromstring(logo.desenhar_logo(escuro))
    com_fundo = ET.fromstring(logo.desenhar_logo(escuro, com_fundo=True))
    assert len(sem_fundo.findall(f"{SVG}path")) == 2  # o frasco e o líquido
    bolhas = [bolha.get("fill") for bolha in sem_fundo.findall(f"{SVG}circle")]
    assert bolhas == [cores["frasco"], cores["frasco"], cores["bolha"]]
    assert sem_fundo.find(f"{SVG}rect") is None
    assert com_fundo[0].get("fill") == cores["fundo"]
    assert com_fundo.get("width") == com_fundo.get("height")


def test_logo_do_menu_tem_fundo_proprio_e_nao_depende_do_tema(monkeypatch):
    # Seguindo o tema, ela ficava com a cor antiga ao trocar o tema pelo menu.
    mostradas = []
    # Sem "context": se a função voltar a ler o tema, o teste falha.
    st_falso = SimpleNamespace(logo=lambda imagem, size: mostradas.append(imagem))
    monkeypatch.setattr(logo, "st", st_falso)
    logo.mostrar_logo()
    assert mostradas == [logo.desenhar_logo(escuro=True, com_fundo=True)]


def test_app_mostra_a_logo_no_menu(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CAMINHO_HISTORICO", tmp_path / "teste.db")
    mostradas = []
    monkeypatch.setattr(logo, "mostrar_logo", lambda: mostradas.append(1))
    app = AppTest.from_file(str(config.CAMINHO_TELA), default_timeout=60).run()
    assert not app.exception
    assert mostradas


def test_imagem_do_readme_e_a_logo_de_hoje():
    # Se o desenho mudar e a imagem não for refeita, o README mostra a logo antiga.
    imagem = config.CAMINHO_LOGO_DO_README
    assert imagem.read_text(encoding="utf-8") == logo.criar_imagem_do_readme()
    assert ET.fromstring(imagem.read_text(encoding="utf-8")).get("width") == "120"
    readme = (RAIZ / "README.md").read_text(encoding="utf-8")
    assert f"]({imagem.relative_to(RAIZ).as_posix()})" in readme
