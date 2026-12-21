"""As páginas do menu. Ficam aqui para qualquer página poder levar a outra.

As páginas são criadas por funções, a cada execução da tela: o Streamlit não gosta
de objetos de página criados na importação. Ele reconhece a página pelo url_path.
"""

import streamlit as st

from laboratorio_ml.tela.controles import FONTE_CSV, FONTE_EXEMPLO


def _desenhar_exemplos() -> None:
    # A importação fica aqui dentro para as páginas poderem importar este arquivo.
    from laboratorio_ml.tela import pagina_treinar

    pagina_treinar.mostrar(FONTE_EXEMPLO)


def _desenhar_csv() -> None:
    from laboratorio_ml.tela import pagina_treinar

    pagina_treinar.mostrar(FONTE_CSV)


def _desenhar_historico() -> None:
    from laboratorio_ml.tela import pagina_historico

    pagina_historico.mostrar()


def _desenhar_prever() -> None:
    from laboratorio_ml.tela import pagina_prever

    pagina_prever.mostrar()


def _desenhar_documentacao() -> None:
    from laboratorio_ml.tela import pagina_documentacao

    pagina_documentacao.mostrar()


def criar_pagina_exemplos() -> st.Page:
    return st.Page(_desenhar_exemplos, title="Exemplos", url_path="exemplos")


def criar_pagina_csv() -> st.Page:
    return st.Page(_desenhar_csv, title="Meu CSV", url_path="meu_csv")


def criar_pagina_do_treino(com_exemplo: bool) -> st.Page:
    """A página de treino que usa dados de exemplo ou um CSV enviado."""
    return criar_pagina_exemplos() if com_exemplo else criar_pagina_csv()


def criar_pagina_historico() -> st.Page:
    return st.Page(_desenhar_historico, title="Histórico", url_path="historico")


def criar_pagina_prever() -> st.Page:
    return st.Page(_desenhar_prever, title="Prever", url_path="prever")


def criar_pagina_documentacao() -> st.Page:
    return st.Page(
        _desenhar_documentacao, title="Documentação", url_path="documentacao"
    )


def criar_paginas() -> list[st.Page]:
    """Todas as páginas do menu, na ordem em que aparecem."""
    return [
        criar_pagina_exemplos(),
        criar_pagina_csv(),
        criar_pagina_historico(),
        criar_pagina_prever(),
        criar_pagina_documentacao(),
    ]
