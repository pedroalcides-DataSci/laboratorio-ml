"""Página com todos os experimentos já feitos."""

import json
from datetime import date

import pandas as pd
import streamlit as st

from laboratorio_ml.motor import (
    codigo_python,
    dados,
    exemplos,
    guardados,
    historico,
    modelos,
    modelos_salvos,
    preparacao,
    treino,
    versoes,
)
from laboratorio_ml.motor.dados import ErroLaboratorio
from laboratorio_ml.motor.reguas import escrever_resposta
from laboratorio_ml.tela import (
    exportacao,
    formato,
    graficos,
    navegacao,
    reguas_na_tela,
    repeticao,
)

# Destaque das linhas que diferem na comparação: o âmbar do app, transparente.
COR_DESTAQUE_CLARO = "rgba(156, 79, 11, 0.24)"
COR_DESTAQUE_ESCURO = "rgba(227, 155, 59, 0.24)"

ORIGEM_TESTE = "Teste"
NAO_GUARDADO = "não guardado"
ORIGEM_VALIDACAO = "Validação cruzada"
ARVORE_NO_TESTE = "Árvore pequena no teste"
# Sem dizer a cor das marcas: no tema escuro a linha de variação é clara.
LEGENDA_DA_COMPARACAO = (
    "Marca cinza = chute (modelo de referência). Linha fina = o quanto a nota "
    "varia na validação cruzada. Em MAE e RMSE, menor é melhor."
)
TITULO_DA_TABELA_LADO_A_LADO = "**Escolhas lado a lado** (linhas destacadas = diferem)"

FILTROS = {
    "Dados": "dados",
    "Tipo de problema": "tipo_problema",
    "Modelo": "modelo",
    "Busca": "rotulo_busca",
}
TREINO_UNICO = "Treino único"


def rotulo_busca(experimento: dict) -> str:
    """Diz de qual busca de parâmetros o experimento veio (ou "Treino único")."""
    grupo = experimento.get("grupo_busca", 0)
    return f"Busca Nº {grupo}" if grupo else TREINO_UNICO


def _ordenar_rotulos_de_busca(rotulos: set[str]) -> list[str]:
    """Treino único primeiro, depois as buscas em ordem de número (2 antes de 10)."""
    buscas = sorted(rotulos - {TREINO_UNICO}, key=lambda r: int(r.rsplit(" ", 1)[1]))
    return [TREINO_UNICO] * (TREINO_UNICO in rotulos) + buscas


def _filtrar_experimentos(experimentos: list[dict]) -> list[dict]:
    """Mostra os filtros e devolve os experimentos escolhidos (vazio = todos)."""
    experimentos = [e | {"rotulo_busca": rotulo_busca(e)} for e in experimentos]
    # "Dados" ganha mais espaço: o nome de um arquivo costuma ser longo
    larguras = [3] + [2] * (len(FILTROS) - 1)
    for area, (rotulo, campo) in zip(
        st.columns(larguras), FILTROS.items(), strict=True
    ):
        opcoes = {experimento[campo] for experimento in experimentos}
        opcoes = (
            _ordenar_rotulos_de_busca(opcoes)
            if campo == "rotulo_busca"
            else sorted(opcoes)
        )
        escolhidos = area.multiselect(
            rotulo, opcoes, placeholder="Todos", key=f"filtro_{campo}"
        )
        if escolhidos:
            experimentos = [e for e in experimentos if e[campo] in escolhidos]
    return _filtrar_por_etiqueta_e_favorito(experimentos)


def listar_etiquetas(experimentos: list[dict]) -> list[str]:
    """Todas as etiquetas já usadas, em ordem alfabética."""
    return sorted({etiqueta for e in experimentos for etiqueta in e["etiquetas"]})


def _filtrar_por_etiqueta_e_favorito(experimentos: list[dict]) -> list[dict]:
    """Filtros de etiqueta (qualquer uma das escolhidas) e "só favoritos"."""
    area_etiquetas, area_favoritos = st.columns([3, 1], vertical_alignment="bottom")
    escolhidas = area_etiquetas.multiselect(
        "Etiquetas",
        listar_etiquetas(experimentos),
        placeholder="Todas",
        key="filtro_etiquetas",
    )
    so_favoritos = area_favoritos.toggle("Só favoritos", key="filtro_favoritos")
    if escolhidas:
        experimentos = [
            e for e in experimentos if set(e["etiquetas"]) & set(escolhidas)
        ]
    if so_favoritos:
        experimentos = [e for e in experimentos if e["favorito"]]
    return experimentos


def encontrar_dados_alterados(experimentos: list[dict]) -> list[str]:
    """Devolve os nomes de dados que aparecem com mais de uma impressão digital."""
    impressoes: dict[str, set[str]] = {}
    for experimento in experimentos:
        if experimento["impressao_digital"]:  # os experimentos antigos não têm
            impressoes.setdefault(experimento["dados"], set()).add(
                experimento["impressao_digital"]
            )
    return sorted(nome for nome, codigos in impressoes.items() if len(codigos) > 1)


def formatar_validacao(experimento: dict) -> str:
    """Resume a validação cruzada em texto: "Acurácia 0,912 ± 0,031; F1 ..."."""
    notas = formato.escrever_validacao(experimento["validacao"])
    return "; ".join(f"{nome} {nota}" for nome, nota in notas.items())


def chave_da_tabela(experimentos: list[dict]) -> str:
    """Muda quando a lista mostrada muda, para as linhas marcadas serem esquecidas.

    Sem isto, a marcação (guardada como posição) passaria a apontar outro experimento
    depois de um filtro ou de um treino novo.
    """
    return f"tabela_historico_{hash(tuple(e['id'] for e in experimentos))}"


def _configurar_colunas_da_lista(tabela: pd.DataFrame) -> dict:
    """Largura das colunas da lista (para nomes não saírem cortados) e notas à direita."""
    colunas = formato.alinhar_numeros_a_direita(tabela, largura="medium")
    colunas["Dados"] = st.column_config.TextColumn(width="large")
    colunas["Modelo"] = st.column_config.TextColumn(width="medium")
    colunas["Nome"] = st.column_config.TextColumn(width="medium")
    return colunas


def escolher_colunas_da_lista(colunas: pd.Index) -> list[str]:
    """Colunas mostradas na lista: sem as notas do treino e do chute, para ficar curta.

    Elas continuam no CSV baixado e na tabela: o ícone do olho (canto da tabela) as
    mostra de novo.
    """
    return [
        nome for nome in colunas if not str(nome).endswith((" (treino)", " (chute)"))
    ]


# Larguras (em pixels) da tabela "Escolhas lado a lado". A página tem uns 1.060 px
# úteis: a coluna dos nomes das escolhas leva 300, e o resto é dividido entre os
# experimentos (nunca menos de 220: com 4 ou mais, a tabela rola para o lado).
LARGURA_UTIL_DA_PAGINA = 1060
LARGURA_DOS_NOMES_DAS_ESCOLHAS = 300
LARGURA_MINIMA_DO_EXPERIMENTO = 220
LARGURA_MAXIMA_DO_EXPERIMENTO = 400


def _larguras_da_comparacao(tabela: pd.DataFrame) -> dict:
    """Larguras da comparação lado a lado: nomes das escolhas inteiros e experimentos
    dividindo o resto da página.

    A coluna dos nomes é o índice da tabela, que o Streamlit configura pela chave
    "_index" (sem ela, nomes como "Profundidade máxima (0 = sem limite)" saíam cortados).
    """
    sobra = LARGURA_UTIL_DA_PAGINA - LARGURA_DOS_NOMES_DAS_ESCOLHAS
    por_experimento = sobra // max(1, len(tabela.columns))
    largura = max(
        LARGURA_MINIMA_DO_EXPERIMENTO,
        min(LARGURA_MAXIMA_DO_EXPERIMENTO, por_experimento),
    )
    configuracao = {
        nome: st.column_config.TextColumn(width=largura) for nome in tabela.columns
    }
    configuracao["_index"] = st.column_config.Column(
        width=LARGURA_DOS_NOMES_DAS_ESCOLHAS
    )
    return configuracao


def _rotular_na_comparacao(experimento: dict) -> str:
    """Nome da barra: "Nº 5 · Meu nome", ou "Nº 5 · Random Forest" sem nome."""
    if experimento.get("nome"):
        return formato.rotular_experimento(experimento)
    return f"Nº {experimento['id']} · {experimento['modelo']}"


def _casas_no_experimento(experimento: dict, nome: str) -> int:
    chute = experimento.get("notas_referencia", {}).get(nome)
    return formato.casas_da_nota(nome, chute)


def _montar_tabela(experimentos: list[dict]) -> pd.DataFrame:
    """Uma linha por experimento, com as notas do teste e do treino."""
    linhas = []
    for experimento in experimentos:
        linha = {
            "Nº": experimento["id"],
            "Favorito": "★" if experimento["favorito"] else "",
            "Nome": experimento.get("nome", ""),
            "Data": experimento["data_hora"],
            "Dados": experimento["dados"],
            "Impressão": experimento["impressao_digital"],
            "Alvo": experimento["alvo"],
            "Modelo": experimento["modelo"],
            "Busca": f"Nº {experimento['grupo_busca']}"
            if experimento.get("grupo_busca")
            else "—",
            "Etiquetas": ", ".join(experimento["etiquetas"]),
        }
        for nome, nota in experimento["notas_teste"].items():
            casas = _casas_no_experimento(experimento, nome)
            linha[f"{nome} (teste)"] = round(nota, casas)
            linha[f"{nome} (treino)"] = round(experimento["notas_treino"][nome], casas)
            if nome in experimento["notas_referencia"]:
                linha[f"{nome} (chute)"] = round(
                    experimento["notas_referencia"][nome], casas
                )
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _acrescentar_notas_das_reguas(
    tabela: pd.DataFrame, experimentos: list[dict]
) -> None:
    """Põe no CSV uma coluna para cada nota do chute recente e da árvore pequena."""
    for regua, rotulo in [
        ("chute_recente", "chute recente"),
        ("arvore", "árvore pequena"),
    ]:
        notas = [
            formato.ler_regua(e.get("reguas") or {}, regua).get("notas", {})
            for e in experimentos
        ]
        for nome in dict.fromkeys(nome for uma in notas for nome in uma):
            tabela[f"{nome} ({rotulo})"] = [
                round(uma[nome], _casas_no_experimento(experimento, nome))
                if nome in uma
                else None
                for experimento, uma in zip(experimentos, notas, strict=True)
            ]


def montar_csv(experimentos: list[dict]) -> bytes:
    """Monta o CSV para baixar: a tabela da tela mais os detalhes de cada experimento.

    Usa ";" e vírgula decimal, que o Excel em português abre direto.
    """
    tabela = _montar_tabela(experimentos)
    tabela["Anotação"] = [e["anotacao"] for e in experimentos]
    tabela["Tipo de problema"] = [e["tipo_problema"] for e in experimentos]
    tabela["Validação cruzada"] = [formatar_validacao(e) for e in experimentos]
    tabela["Colunas usadas"] = [", ".join(e["colunas"]) for e in experimentos]
    tabela["Parâmetros"] = [
        json.dumps(e["parametros"], ensure_ascii=False) for e in experimentos
    ]
    tabela["Separação treino/teste"] = [
        formato.descrever_divisao(e["divisao"]) for e in experimentos
    ]
    tabela["Parte usada no teste"] = [e["tamanho_teste"] for e in experimentos]
    tabela["Semente"] = [e["semente"] for e in experimentos]
    tabela["Linhas usadas"] = [e["linhas"] for e in experimentos]
    tabela["Resposta do chute"] = [
        formato.descrever_resposta_do_chute(e.get("reguas") or {}) for e in experimentos
    ]
    _acrescentar_notas_das_reguas(tabela, experimentos)
    tabela["Segundos de treino"] = [
        round(e["segundos_treino"], 4) if e.get("segundos_treino") else None
        for e in experimentos
    ]
    return exportacao.montar_csv_para_excel(tabela)


def _uma_linha_por_nota(
    rotulo: str, notas: dict[str, float], notas_chute: dict[str, float]
) -> dict[str, str]:
    """Cada nota na sua linha: juntas num texto só, a última saía cortada na tabela."""
    return {
        f"{rotulo} ({nome})": formato.formatar_numero(
            nota, formato.casas_da_nota(nome, notas_chute.get(nome))
        )
        for nome, nota in notas.items()
    }


def _montar_chute_recente(
    reguas: dict, notas_chute: dict[str, float]
) -> dict[str, str]:
    """As linhas do chute recente (só existe na regressão pelo tempo)."""
    recente = formato.ler_regua(reguas, "chute_recente")
    if not {"resposta", "linhas"} <= set(recente):
        return {}
    resposta = escrever_resposta(recente["resposta"])
    return {
        "Chute recente": f"{resposta} (média de {recente['linhas']} linhas)",
        **_uma_linha_por_nota("Chute recente no teste", recente["notas"], notas_chute),
    }


def montar_configuracao(experimento: dict) -> dict[str, str]:
    """Os parâmetros e as escolhas de um experimento, com rótulos prontos para mostrar."""
    # Um backup de outra versão pode trazer modelo ou parâmetro que esta não conhece:
    # nesse caso mostra o nome e o valor guardados, em vez de quebrar a página.
    regras = modelos.PARAMETROS.get(experimento["modelo"], {})
    configuracao = {
        regras.get(nome, {}).get("rotulo", nome): valor
        for nome, valor in experimento["parametros"].items()
    }
    for campo, valor in experimento["preparacao"].items():
        regra = preparacao.OPCOES.get(campo)
        if regra is None:  # escolha que não existe mais: mostra o valor guardado
            configuracao[campo] = valor
            continue
        configuracao[regra["rotulo"]] = regra["valores"].get(valor, valor)
    if experimento.get("grupo_busca"):
        configuracao["Busca de parâmetros"] = f"Nº {experimento['grupo_busca']}"
    configuracao["Separação treino/teste"] = formato.descrever_divisao(
        experimento["divisao"]
    )
    configuracao["Parte usada no teste"] = formato.formatar_porcentagem(
        experimento["tamanho_teste"]
    )
    configuracao["Semente"] = experimento["semente"]
    configuracao["Linhas usadas"] = experimento["linhas"]
    resposta = formato.descrever_resposta_do_chute(experimento.get("reguas") or {})
    configuracao["Resposta do chute"] = resposta or NAO_GUARDADO
    notas_chute = experimento.get("notas_referencia") or {}
    configuracao.update(
        _montar_chute_recente(experimento.get("reguas") or {}, notas_chute)
    )
    arvore = formato.ler_regua(experimento.get("reguas") or {}, "arvore")
    configuracao.update(
        _uma_linha_por_nota(ARVORE_NO_TESTE, arvore["notas"], notas_chute)
        if arvore
        else {ARVORE_NO_TESTE: NAO_GUARDADO}
    )
    segundos = experimento.get("segundos_treino")
    configuracao["Tempo de treino"] = (
        formato.formatar_duracao(segundos) if segundos else NAO_GUARDADO
    )
    guardadas = experimento.get("versoes") or {}
    for nome in versoes.NOMES:
        configuracao[f"Versão: {nome}"] = guardadas.get(nome, NAO_GUARDADO)
    # Uma linha por nota: texto único e longo ficava cortado e escondia o R².
    for nome, nota in formato.escrever_validacao(experimento["validacao"]).items():
        configuracao[f"{ORIGEM_VALIDACAO} ({nome})"] = nota
    return {
        nome: formato.formatar_valor_de_configuracao(valor)
        for nome, valor in configuracao.items()
    }


def _mostrar_detalhes(experimento: dict) -> None:
    """Mostra os parâmetros e as colunas usadas em um experimento."""
    # A tabela do Streamlit lê formatação, e aqui há classes e colunas do arquivo.
    proteger = formato.proteger_markdown
    configuracao = {
        proteger(nome): proteger(valor)
        for nome, valor in montar_configuracao(experimento).items()
    }
    st.table(
        pd.DataFrame(
            {"Valor": list(configuracao.values())},
            index=pd.Index(configuracao, name="Configuração"),
        )
    )
    st.markdown("**Colunas usadas**")
    st.text(", ".join(experimento["colunas"]))
    reguas_na_tela.mostrar_perguntas_da_arvore(experimento.get("reguas") or {})


def _explicar_a_falta_da_matriz(experimento: dict) -> str:
    # O chute guardado (reguas) e a importância só existem em treinos que já guardavam
    # a matriz. Neles, ela só fica vazia quando há classes demais.
    guardava = experimento.get("reguas") or experimento.get("importancia")
    if guardava and not experimento.get("matriz_confusao"):
        return (
            "A matriz de confusão não foi guardada porque há mais de "
            f"{guardados.MAXIMO_CLASSES_GUARDADAS} classes. Ela aparece ao repetir o "
            "treino."
        )
    return (
        "A matriz de confusão deste experimento não foi guardada. Repita o experimento "
        "para vê-la."
    )


def _explicar_a_falta_da_importancia(experimento: dict) -> str:
    if experimento["modelo"] == modelos.REFERENCIA:
        return "O chute não olha as colunas, então não há importância para mostrar."
    if experimento.get("grupo_busca"):
        return (
            "A importância das colunas não é calculada nas tentativas de uma busca, "
            "para a busca não ficar lenta. Repita o experimento para vê-la."
        )
    return (
        "A importância das colunas deste experimento não foi guardada. Repita o "
        "experimento para vê-la."
    )


def explicar_graficos_ausentes(
    experimento: dict, tem_matriz: bool, tem_importancia: bool
) -> list[str]:
    """Diz por que falta cada gráfico, e só manda repetir o treino quando adianta.

    Na regressão não existe matriz de confusão: a falta dela não precisa de explicação.
    """
    frases = []
    if experimento["tipo_problema"] == dados.CLASSIFICACAO and not tem_matriz:
        frases.append(_explicar_a_falta_da_matriz(experimento))
    if not tem_importancia:
        frases.append(_explicar_a_falta_da_importancia(experimento))
    return frases


def _mostrar_matriz_guardada(matriz: pd.DataFrame) -> None:
    st.markdown("**Matriz de confusão (dados de teste)**")
    st.altair_chart(graficos.criar_grafico_confusao(matriz))


def _mostrar_importancia_guardada(
    valores: pd.Series, desvios: pd.Series, medida: str
) -> None:
    st.markdown("**Colunas mais importantes para o modelo**")
    st.caption(f"Quanto a nota ({medida}) cai quando a coluna é embaralhada.")
    st.altair_chart(graficos.criar_grafico_importancia(valores, desvios))


def _mostrar_graficos_guardados(experimento: dict) -> None:
    """Desenha os gráficos que o histórico guardou, sem treinar de novo.

    Com os dois gráficos, eles ficam lado a lado (ou um embaixo do outro, se os nomes
    são compridos); um só ocupa a largura toda.
    """
    matriz = guardados.dicionario_para_matriz(experimento.get("matriz_confusao") or {})
    importancia = guardados.dicionario_para_importancia(
        experimento.get("importancia") or {}
    )
    if matriz is not None and importancia is not None:
        largura_total = graficos.nomes_pedem_largura_total(
            list(importancia[0].index), list(matriz.index)
        )
        esquerda, direita = graficos.criar_areas_dos_graficos(largura_total)
        with esquerda:
            _mostrar_matriz_guardada(matriz)
        with direita:
            _mostrar_importancia_guardada(*importancia)
    elif matriz is not None:
        _mostrar_matriz_guardada(matriz)
    elif importancia is not None:
        _mostrar_importancia_guardada(*importancia)
    for frase in explicar_graficos_ausentes(
        experimento, matriz is not None, importancia is not None
    ):
        st.caption(frase)


def _mostrar_codigo_python(experimento: dict) -> None:
    """O script que repete o experimento fora do app, para estudar e baixar."""
    with st.expander("Ver como código Python"):
        dados = experimento["dados"]
        if dados in exemplos.APOSENTADOS:
            st.info(
                f'Os dados "{dados}" saíram dos exemplos do laboratório, então não há '
                "como o script lê-los."
            )
            return
        try:
            if dados in exemplos.EXEMPLOS:
                # Experimentos antigos usavam outro nome para a coluna a prever.
                experimento = exemplos.traduzir_nome_antigo_do_alvo(
                    experimento, exemplos.carregar_exemplo(dados)
                )
            script = codigo_python.gerar_script(experimento)
        except ErroLaboratorio as erro:
            st.info(formato.proteger_markdown(str(erro)))
            return
        st.caption(
            "Este script repete o treino só com pandas, scikit-learn e XGBoost. Confira "
            "as linhas do começo, que dizem onde está o arquivo e como lê-lo."
        )
        _mostrar_botoes_do_codigo(experimento, script)
        st.code(script, language="python", wrap_lines=True)


def _mostrar_botoes_do_codigo(experimento: dict, script: str) -> None:
    """Botões para baixar o script e, nos exemplos, o CSV que ele lê."""
    dados, numero = experimento["dados"], experimento["id"]
    with st.container(horizontal=True):
        st.download_button(
            "Baixar o script (.py)",
            data=script.encode("utf-8"),
            file_name=f"experimento_{numero}.py",
            mime="text/x-python",
            icon=":material/download:",
            key="baixar_script",
            on_click="ignore",
        )
        if dados in exemplos.EXEMPLOS:
            st.download_button(
                "Baixar os dados do exemplo (CSV)",
                # Sem arredondar e só montado no clique.
                data=lambda: exemplos.carregar_exemplo(dados).to_csv(index=False),
                file_name=codigo_python.nome_do_arquivo_de_dados(dados),
                mime="text/csv",
                icon=":material/download:",
                key="baixar_dados_do_exemplo",
                on_click="ignore",
            )


def _mostrar_anotacoes(experimento: dict, etiquetas_existentes: list[str]) -> None:
    """Anotação, etiquetas, favorito e o botão de apagar do experimento."""
    numero = experimento["id"]
    st.markdown("**Suas anotações**")
    nome = st.text_input(
        "Nome do experimento",
        value=experimento.get("nome", ""),
        max_chars=historico.TAMANHO_MAXIMO_DO_NOME,
        placeholder="Um nome fácil de reconhecer (opcional)",
        key=f"nome_{numero}",
    )
    anotacao = st.text_area(
        "Anotação",
        value=experimento["anotacao"],
        placeholder="O que você aprendeu com este experimento?",
        key=f"anotacao_{numero}",
    )
    etiquetas = st.multiselect(
        "Etiquetas (digite para criar uma nova)",
        sorted(set(etiquetas_existentes) | set(experimento["etiquetas"])),
        default=experimento["etiquetas"],
        accept_new_options=True,
        placeholder="Escolha ou crie etiquetas",  # sem isto o Streamlit fala inglês
        key=f"etiquetas_{numero}",
    )
    favorito = st.toggle(
        "Favorito ★", value=bool(experimento["favorito"]), key=f"favorito_{numero}"
    )
    # Lado a lado, sem colunas: numa janela estreita, elas cortavam os textos dos botões.
    botoes = st.container(horizontal=True)
    if botoes.button("Salvar anotações", key="salvar_anotacoes"):
        historico.atualizar_nome(numero, nome)
        historico.atualizar_anotacoes(numero, anotacao, etiquetas, favorito)
        st.rerun()
    if botoes.button("Apagar", key="apagar", icon=":material/delete:"):
        _confirmar_apagar([experimento])


def montar_aviso_apagar(experimentos: list[dict]) -> list[str]:
    """Uma linha por experimento que será apagado, avisando quem tem modelo salvo."""
    linhas = []
    for experimento in experimentos:
        linha = (
            f"{formato.rotular_experimento(experimento)} · {experimento['modelo']} em "
            f"{experimento['dados']} ({experimento['data_hora']})"
        )
        if modelos_salvos.existe_modelo(experimento["id"]):
            linha += " — tem modelo salvo, que também será apagado"
        linhas.append(linha)
    return linhas


def montar_texto_de_apagar(quantidade: int) -> str:
    """O aviso da confirmação, no singular ou no plural, dizendo o que será perdido."""
    deles = "dele" if quantidade == 1 else "deles"
    return (
        f"Vai apagar {formato.pluralizar(quantidade, 'experimento', 'experimentos')}. "
        f"Você perde as notas, os parâmetros, a anotação e as etiquetas {deles}. "
        "Não dá para desfazer."
    )


def montar_aviso_de_apagado(quantidade: int) -> str:
    """A mensagem de depois de apagar: "1 experimento apagado." ou "3 experimentos ..."."""
    texto = formato.pluralizar(
        quantidade, "experimento apagado", "experimentos apagados"
    )
    return f"{texto}."


@st.dialog("Apagar do histórico?")
def _confirmar_apagar(experimentos: list[dict]) -> None:
    """Pede a confirmação e diz o que será perdido. Não dá para desfazer."""
    st.write(montar_texto_de_apagar(len(experimentos)))
    linhas = montar_aviso_apagar(experimentos)
    st.markdown("\n".join(f"- {formato.proteger_markdown(l)}" for l in linhas))
    if any(e.get("grupo_busca") for e in experimentos):
        st.caption("As outras tentativas dessas buscas continuam no histórico.")
    esquerda, direita = st.columns(2)
    if esquerda.button("Apagar de vez", type="primary", key="confirmar_apagar"):
        historico.apagar_experimentos([e["id"] for e in experimentos])
        for experimento in experimentos:
            modelos_salvos.apagar_modelo(experimento["id"])
        st.session_state["mensagem_apagar"] = montar_aviso_de_apagado(len(experimentos))
        st.rerun()
    if direita.button("Cancelar", key="cancelar_apagar"):
        st.rerun()


def montar_tabela_comparacao(experimentos: list[dict]) -> pd.DataFrame:
    """Uma coluna por experimento e uma linha por escolha. Falta de valor vira "—"."""
    colunas = {}
    for experimento in experimentos:
        escolhas = {
            "Modelo": experimento["modelo"],
            "Dados": experimento["dados"],
            "Impressão dos dados": experimento["impressao_digital"] or "—",
            "Alvo": experimento["alvo"],
            "Tipo de problema": experimento["tipo_problema"],
            "Colunas usadas": ", ".join(experimento["colunas"]),
        }
        nome = formato.rotular_experimento(experimento)
        colunas[nome] = pd.Series(escolhas | montar_configuracao(experimento))
    # O DataFrame ordenaria as linhas em ordem alfabética; aqui ficam na ordem em que
    # aparecem (modelo e dados primeiro).
    ordem = list(
        dict.fromkeys(rotulo for serie in colunas.values() for rotulo in serie.index)
    )
    return pd.DataFrame(colunas).reindex(ordem).fillna("—")


def encontrar_linhas_diferentes(tabela: pd.DataFrame) -> list[str]:
    """Devolve as linhas em que pelo menos um experimento tem valor diferente."""
    return [nome for nome, linha in tabela.iterrows() if linha.nunique() > 1]


def avisar_diferencas_de_base(experimentos: list[dict]) -> list[str]:
    """Lista os motivos pelos quais comparar as notas pode enganar."""
    avisos = []
    diferentes = [
        rotulo
        for campo, rotulo in [
            ("dados", "dados"),
            ("alvo", "alvos"),
            ("tipo_problema", "tipos de problema"),
        ]
        if len({e[campo] for e in experimentos}) > 1
    ]
    if diferentes:
        lista = diferentes[0]
        if len(diferentes) > 1:  # "dados, alvos e tipos de problema"
            lista = f"{', '.join(diferentes[:-1])} e {diferentes[-1]}"
        aviso = (
            f"Estes experimentos têm {lista} diferentes. As notas só se comparam "
            "com os mesmos dados e o mesmo alvo: confira antes de tirar conclusões."
        )
        if "tipos de problema" in diferentes:
            aviso += " Só dá para comparar as notas que os experimentos têm em comum."
        avisos.append(aviso)
    impressoes = {
        e["impressao_digital"] for e in experimentos if e["impressao_digital"]
    }
    if len(impressoes) > 1 and len({e["dados"] for e in experimentos}) == 1:
        avisos.append(
            "O nome dos dados é o mesmo, mas o conteúdo mudou (impressões diferentes)."
        )
    return avisos


def avisar_validacoes_diferentes(experimentos: list[dict]) -> str | None:
    """Avisa se as validações cruzadas foram feitas de jeitos diferentes.

    As tentativas da busca usam 3 partes só dos dados de treino, a validação normal usa
    5 dos dados todos, e pelo tempo as partes seguem a ordem em vez do sorteio. As notas
    não são diretamente comparáveis.
    """
    validados = [e for e in experimentos if e["validacao"]]
    modos = {(e.get("divisao") or {}).get("modo") == treino.TEMPO for e in validados}
    buscas = {bool(e.get("grupo_busca")) for e in validados}
    partes = {e["validacao"].get("dobras") for e in validados}
    motivos = []
    if len(modos) > 1:
        motivos.append("umas sortearam as linhas e outras seguiram o tempo")
    if len(buscas) > 1:
        motivos.append("as tentativas de uma busca usam só os dados de treino")
    if len(partes) > 1:
        motivos.append("o número de partes não é o mesmo")
    if not motivos:
        return None
    return (
        f"As validações cruzadas foram feitas de jeitos diferentes "
        f"({'; '.join(motivos)}). Não compare essas notas diretamente."
    )


def encontrar_notas_em_comum(experimentos: list[dict]) -> list[str]:
    """Devolve os nomes das notas que todos os experimentos têm."""
    comuns = set(experimentos[0]["notas_teste"])
    for experimento in experimentos[1:]:
        comuns &= set(experimento["notas_teste"])
    return [nome for nome in experimentos[0]["notas_teste"] if nome in comuns]


def montar_dados_comparacao(
    experimentos: list[dict], nome_nota: str, usar_validacao: bool
) -> pd.DataFrame:
    """Uma linha por experimento para o gráfico: nota, variação e nota do chute.

    Com usar_validacao, só entram os experimentos que fizeram validação cruzada.
    """
    linhas = []
    for experimento in experimentos:
        validado = experimento["validacao"]
        if usar_validacao:
            nota = validado.get("notas_modelo", {}).get(nome_nota)
            if not nota:
                continue
            media, desvio = nota["media"], nota["desvio"]
            chute = validado.get("notas_referencia", {}).get(nome_nota, {}).get("media")
        else:
            media, desvio = experimento["notas_teste"][nome_nota], None
            chute = experimento["notas_referencia"].get(nome_nota)
        linhas.append(
            {
                "Experimento": _rotular_na_comparacao(experimento),
                "Nota": media,
                "Desvio": desvio,
                "Inicio": None if desvio is None else media - desvio,
                "Fim": None if desvio is None else media + desvio,
                "Chute": chute,
            }
        )
    return pd.DataFrame(
        linhas, columns=["Experimento", "Nota", "Desvio", "Inicio", "Fim", "Chute"]
    )


def _destacar_linhas_diferentes(tabela: pd.DataFrame):
    """Pinta de âmbar claro as linhas em que os experimentos diferem."""
    diferentes = encontrar_linhas_diferentes(tabela)
    cor_do_destaque = (
        COR_DESTAQUE_ESCURO if st.context.theme.type == "dark" else COR_DESTAQUE_CLARO
    )
    return tabela.style.apply(
        lambda linha: (
            [f"background-color: {cor_do_destaque}" if linha.name in diferentes else ""]
            * len(linha)
        ),
        axis=1,
    )


def _mostrar_comparacao(experimentos: list[dict]) -> None:
    """Gráfico das notas e tabela de escolhas lado a lado."""
    st.subheader("Comparar")
    for aviso in avisar_diferencas_de_base(experimentos):
        st.warning(formato.proteger_markdown(aviso))

    notas = encontrar_notas_em_comum(experimentos)
    if not notas:
        st.info("Esses experimentos não têm nenhuma nota em comum para comparar.")
    else:
        esquerda, direita = st.columns(2)
        nome_nota = esquerda.selectbox("Nota", notas, key="nota_comparacao")
        com_validacao = [e for e in experimentos if e["validacao"]]
        origem = direita.radio(
            "Nota calculada pelo",
            [ORIGEM_TESTE, ORIGEM_VALIDACAO],
            horizontal=True,
            key="origem_comparacao",
        )
        usar_validacao = origem == ORIGEM_VALIDACAO
        aviso_validacao = avisar_validacoes_diferentes(experimentos)
        if usar_validacao and aviso_validacao:
            st.warning(aviso_validacao)
        if usar_validacao and len(com_validacao) < len(experimentos):
            de_fora = formato.pluralizar(
                len(experimentos) - len(com_validacao),
                "experimento sem validação cruzada ficou",
                "experimentos sem validação cruzada ficaram",
            )
            st.caption(f"{de_fora} de fora do gráfico.")
        comparacao = montar_dados_comparacao(experimentos, nome_nota, usar_validacao)
        if comparacao.empty:
            st.info("Nenhum dos experimentos marcados fez validação cruzada.")
        else:
            st.altair_chart(graficos.criar_grafico_comparacao(comparacao, nome_nota))
            st.caption(LEGENDA_DA_COMPARACAO)

    st.markdown(TITULO_DA_TABELA_LADO_A_LADO)
    tabela = montar_tabela_comparacao(experimentos)
    st.dataframe(
        _destacar_linhas_diferentes(tabela),
        height="content",
        column_config=_larguras_da_comparacao(tabela),
    )


def formatar_resultado_da_importacao(resultado: dict[str, int]) -> str:
    """Resume o que a importação fez: "3 novos, 2 já existiam"."""
    novos = formato.pluralizar(
        resultado["novos"],
        "experimento novo juntado",
        "experimentos novos juntados",
    )
    texto = f"{novos} ao histórico"
    if resultado["repetidos"]:
        texto += ", " + formato.pluralizar(
            resultado["repetidos"],
            "já existia e foi pulado",
            "já existiam e foram pulados",
        )
    if resultado["ignorados"]:
        texto += ", " + formato.pluralizar(
            resultado["ignorados"],
            "ignorado por estar com dados quebrados",
            "ignorados por estarem com dados quebrados",
        )
    return texto + "."


def _mostrar_backup() -> None:
    """Baixar o histórico inteiro e juntar um backup ao histórico atual."""
    mensagem = st.session_state.pop("mensagem_backup", None)
    if mensagem:
        st.success(mensagem)
    with st.expander("Backup do histórico"):
        st.caption(
            "Baixe o histórico inteiro para guardar (os modelos salvos não vão junto). Ao enviar um backup, os "
            "experimentos dele são juntados aos atuais: nada é apagado nem trocado, e "
            "os que já existem são pulados."
        )
        st.download_button(
            "Baixar backup (.db)",
            data=historico.exportar_banco,
            file_name=f"historico_{date.today():%Y-%m-%d}.db",
            mime="application/octet-stream",
            icon=":material/download:",
            key="baixar_backup",
        )
        contador = st.session_state.get("contador_backup", 0)
        arquivo = st.file_uploader(
            "Enviar um backup (.db)", type="db", key=f"arquivo_backup_{contador}"
        )
        if arquivo and st.button("Juntar ao histórico", key="juntar_backup"):
            try:
                resultado = historico.importar_banco(arquivo.getvalue())
            except dados.ErroLaboratorio as erro:
                st.error(str(erro))
                return
            st.session_state["mensagem_backup"] = formatar_resultado_da_importacao(
                resultado
            )
            st.session_state["contador_backup"] = contador + 1  # esvazia o envio
            st.rerun()


def mostrar() -> None:
    """Desenha a página inteira."""
    st.title("Histórico de experimentos")
    mensagem_apagar = st.session_state.pop("mensagem_apagar", None)
    if mensagem_apagar:
        st.success(mensagem_apagar)
    _mostrar_backup()
    todos = historico.listar_experimentos()
    if not todos:
        st.info(
            "Nenhum experimento ainda. Treine um modelo nas páginas Exemplos ou Meu CSV."
        )
        return

    experimentos = _filtrar_experimentos(todos)
    if not experimentos:
        st.info("Nenhum experimento combina com esses filtros.")
        return
    for nome in encontrar_dados_alterados(experimentos):
        st.warning(
            f'Os dados "{formato.proteger_markdown(nome)}" aparecem com conteúdos diferentes (coluna Impressão). '
            "Não compare as notas desses experimentos."
        )
    tabela_da_lista = _montar_tabela(experimentos)
    selecao = st.dataframe(
        formato.formatar_tabela_de_notas_arredondadas(tabela_da_lista),
        column_config=_configurar_colunas_da_lista(tabela_da_lista),
        column_order=escolher_colunas_da_lista(tabela_da_lista.columns),
        hide_index=True,
        on_select="rerun",
        selection_mode="multi-row",
        key=chave_da_tabela(experimentos),
    )
    # As linhas marcadas vêm como posições na tabela mostrada (já filtrada).
    marcados = [
        experimentos[posicao]
        for posicao in selecao.selection.rows
        if posicao < len(experimentos)
    ]
    st.caption(
        "Só compare notas de experimentos com os mesmos dados e o mesmo alvo. "
        "Marque 2 ou mais linhas (caixinha à esquerda) para comparar, ou marque as "
        "que quer apagar. A tabela mostra só as notas do teste: o ícone do olho, no "
        "canto dela, mostra também as do treino e do chute."
    )
    # "Apagar" fica longe de "Baixar", para um clique distraído não apagar nada.
    botoes = st.container(horizontal=True, horizontal_alignment="distribute")
    botoes.download_button(
        "Baixar tabela (CSV)",
        data=lambda: montar_csv(experimentos),  # só é montado quando clicar
        file_name="historico_experimentos.csv",
        mime="text/csv",
        icon=":material/download:",
        key="baixar_historico",
    )
    if marcados and botoes.button(
        f"Apagar marcados ({len(marcados)})",
        key="apagar_marcados",
        icon=":material/delete:",
    ):
        _confirmar_apagar(marcados)

    if len(marcados) >= 2:
        _mostrar_comparacao(marcados)

    st.subheader("Detalhes")
    if len(marcados) == 1:
        experimento = marcados[0]
        rotulo = formato.rotular_experimento(experimento)
        st.caption(
            formato.proteger_markdown(f"Experimento {rotulo} (marcado na tabela).")
        )
    else:
        por_numero = {e["id"]: e for e in experimentos}
        numero = st.selectbox("Número do experimento", list(por_numero), key="detalhe")
        experimento = por_numero[numero]
    _mostrar_detalhes(experimento)
    _mostrar_graficos_guardados(experimento)
    _mostrar_codigo_python(experimento)
    _mostrar_anotacoes(experimento, listar_etiquetas(todos))
    if st.button("Repetir este experimento", key="repetir", icon=":material/replay:"):
        if experimento["dados"] in exemplos.APOSENTADOS:
            st.error(
                f'Os dados "{experimento["dados"]}" saíram dos exemplos do laboratório, '
                "então este experimento não pode ser repetido. As notas continuam "
                "valendo no histórico."
            )
        else:
            repeticao.pedir_repeticao(experimento)
            st.switch_page(
                navegacao.criar_pagina_do_treino(
                    repeticao.eh_dado_de_exemplo(experimento)
                )
            )
