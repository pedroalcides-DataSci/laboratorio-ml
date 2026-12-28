"""Página para escolher os dados, treinar um modelo e ver o resultado."""

import copy

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from laboratorio_ml import config
from laboratorio_ml.motor import (
    busca,
    dados,
    exemplos,
    exploracao,
    guardados,
    historico,
    modelos,
    modelos_salvos,
    preparacao,
    treino,
    validacao,
)
from laboratorio_ml.tela import (
    busca_na_tela,
    controles,
    escolha_dados,
    formato,
    graficos,
    reguas_na_tela,
    repeticao,
)

MAXIMO_CLASSES_PLAUSIVEL = 30
# Conta quantos treinos já foram salvos; entra na chave do campo de nome para ele
# voltar vazio depois de cada treino.
CHAVE_CONTADOR_DE_NOMES = "contador_de_nomes"
# Quantas tabelas analisadas ficam guardadas na memória (cada uma ocupa pouco).
ANALISES_GUARDADAS = 4
# Em pixels, dividida entre as notas: com 4, cabe "0,912 ± 0,031" em cada uma.
LARGURA_DAS_NOTAS = 920
# Os controles do treino que gerou o resultado da tela (ver montar_assinatura).
CHAVE_ASSINATURA = "assinatura_resultado"
# De qual página (exemplo ou CSV) veio o resultado que está na tela.
CHAVE_FONTE_RESULTADO = "fonte_resultado"
CHAVES_DO_RESULTADO = ("resultado", "busca", "curva_aprendizado")
TITULOS = {
    controles.FONTE_EXEMPLO: "Treinar com um exemplo",
    controles.FONTE_CSV: "Treinar com o meu CSV",
}
INTRODUCOES = {
    controles.FONTE_EXEMPLO: (
        "Bases inventadas e sempre iguais, com defeitos de dados reais, para "
        "experimentar à vontade. Para usar o seu arquivo, abra a página Meu CSV."
    ),
    controles.FONTE_CSV: (
        "Envie o seu arquivo CSV para treinar com os seus dados. Para experimentar "
        "sem arquivo, abra a página Exemplos."
    ),
}


def _escolher_dados(fonte: str) -> tuple[str, str, pd.DataFrame] | None:
    """Devolve a identificação, o nome e a tabela, ou None se faltar o CSV."""
    if fonte == controles.FONTE_EXEMPLO:
        nome = st.selectbox(
            "Conjunto de exemplo", list(exemplos.EXEMPLOS), key="exemplo"
        )
        st.caption(exemplos.DESCRICOES[nome])
        return nome, nome, exemplos.carregar_exemplo(nome)

    pendente = repeticao.buscar_pendente()
    if pendente and not repeticao.eh_dado_de_exemplo(pendente):
        mensagem = (
            f"Para repetir o experimento Nº {pendente['id']}, envie de novo o arquivo "
            f'"{pendente["dados"]}" (impressão {pendente["impressao_digital"] or "—"}).'
        )
    else:
        mensagem = "Envie um arquivo CSV para continuar."
    return escolha_dados.escolher_csv("", mensagem)


def _escolher_parametros(modelo: str, tipo_problema: str) -> dict:
    """Mostra um controle para cada parâmetro do modelo e devolve os valores."""
    return {
        nome: controles.controle_do_parametro(modelo, nome, regra)
        for nome, regra in modelos.regras_do_modelo(modelo, tipo_problema).items()
    }


def _escolher_preparacao() -> dict:
    """Mostra as escolhas de preparação dos dados e devolve o que foi escolhido."""
    escolhas = {}
    with st.expander("Preparação dos dados"):
        st.caption(
            "Como tratar números vazios, a escala dos números e os textos antes do "
            "modelo. A preparação aprende só com os dados de treino."
        )
        for campo, regra in preparacao.OPCOES.items():
            valores = regra["valores"]
            escolhas[campo] = st.selectbox(
                regra["rotulo"],
                list(valores),
                format_func=valores.get,
                index=list(valores).index(preparacao.PADRAO_NOVO[campo]),
                key=f"prep_{campo}",
            )
    return escolhas


def _avisar_texto_em_ordem(modelo: str, escolhas: dict) -> None:
    """Avisa quando "um número por categoria" vai para um modelo que usa distância."""
    usa_distancia = modelo in (modelos.LINEAR, modelos.KNN)
    if usa_distancia and escolhas["textos"] == "numeros_em_ordem":
        st.warning(
            'Com "Um número por categoria", este modelo trata as categorias como se '
            "tivessem uma ordem (a ordem alfabética). Se não existe ordem de verdade, "
            'prefira "Uma coluna de 0 e 1 por categoria".'
        )


def _escolher_divisao(chave: str, colunas_do_tempo: list[str]) -> dict:
    """Pergunta como separar treino e teste: sorteando as linhas ou pelo tempo."""
    modo = st.radio(
        "Como separar treino e teste",
        list(controles.ROTULOS_DA_SEPARACAO),
        format_func=controles.ROTULOS_DA_SEPARACAO.get,
        key="divisao_modo",
        help=(
            "Sortear mistura as linhas. Se os dados seguem o tempo (vendas por dia, "
            "por exemplo), o sorteio deixa o teste fácil demais, porque o modelo vê "
            "o dia anterior e o seguinte. Pelo tempo, o modelo treina com o começo e "
            "é testado no fim, como na vida real."
        ),
    )
    if modo == treino.SORTEIO:
        return dict(treino.DIVISAO_PADRAO)
    coluna = st.selectbox(
        "Ordem do tempo",
        [treino.ORDEM_DO_ARQUIVO, *colunas_do_tempo],
        format_func=lambda nome: nome or controles.ORDEM_DAS_LINHAS,
        key=f"divisao_coluna_{chave}",
    )
    if coluna:
        st.caption(
            f'A coluna "{formato.proteger_markdown(coluna)}" só ordena as linhas e não entra no modelo. Para '
            "usar o mês ou o dia da semana, crie essas colunas no arquivo. O teste "
            "fica com as linhas mais recentes (o fim)."
        )
    else:
        st.caption(
            "As linhas do arquivo precisam estar da mais antiga para a mais nova. "
            "O teste fica com as últimas (o fim)."
        )
    return {"modo": treino.TEMPO, "coluna": coluna}


def _escolher_modo(modelo: str) -> str:
    """Pergunta se é um treino ou uma busca (o chute não tem parâmetros para buscar)."""
    if not modelos.PARAMETROS[modelo]:
        return controles.MODO_UM_TREINO
    return st.radio(
        "O que fazer",
        [controles.MODO_UM_TREINO, controles.MODO_BUSCA],
        horizontal=True,
        key="modo",
        help="A busca testa várias combinações de parâmetros e mostra qual é a melhor.",
    )


def _escolher_validacao(no_tempo: bool = False) -> int:
    """Pergunta se faz validação cruzada. Devolve quantos sorteios (0 = não fazer).

    No tempo não há sorteio para repetir: a validação anda em janelas, e vale 1.
    """
    if not st.checkbox(
        "Validação cruzada (mais confiável, mais lenta)", key="validacao"
    ):
        return 0
    if no_tempo:
        return 1
    return st.slider(
        "Repetir o sorteio quantas vezes",
        1,
        config.REPETICOES_MAXIMAS,
        1,
        key="repeticoes",
    )


def _validar_com_progresso(
    tabela: pd.DataFrame, escolhas: dict, repeticoes: int
) -> dict:
    """Faz a validação cruzada mostrando uma barra (ela treina o modelo várias vezes)."""
    barra = st.progress(0.0, text="Preparando a validação cruzada...")

    def avancar(feitos: int, total: int) -> None:
        texto = f"Validação cruzada: treino {min(feitos + 1, total)} de {total}..."
        barra.progress(feitos / total, text=texto)

    sem_teste = {k: v for k, v in escolhas.items() if k != "tamanho_teste"}
    try:
        return validacao.validar_cruzado(
            tabela, **sem_teste, repeticoes=repeticoes, progresso=avancar
        )
    finally:
        barra.empty()


def montar_assinatura(
    identificacao: str,
    escolhas: dict,
    repeticoes: int,
    faixas: dict | None,
    nota_busca: str | None,
) -> dict:
    """Guarda tudo o que muda o resultado: dados, escolhas, validação e busca.

    Serve para saber, mais tarde, se o resultado na tela ainda combina com os controles.
    A cópia garante que mexer nos controles depois não altera o que foi guardado.
    """
    return copy.deepcopy(
        {
            "dados": identificacao,
            "escolhas": escolhas,
            "repeticoes": repeticoes,
            "faixas": faixas,
            "nota_busca": nota_busca,
        }
    )


def _avisar_se_resultado_desatualizado(assinatura_atual: dict | None) -> None:
    """Avisa quando os controles não são mais os do resultado que está na tela."""
    if assinatura_atual != st.session_state.get(CHAVE_ASSINATURA):
        st.info(
            "Os controles mudaram desde este resultado. Clique no botão de treinar "
            "(ou de buscar) para ver o resultado com as escolhas de agora."
        )


def _treinar_e_salvar(
    nome_dados: str,
    tabela: pd.DataFrame,
    escolhas: dict,
    repeticoes: int,
    nome_experimento: str = "",
) -> None:
    """Treina, salva no histórico e guarda o resultado para mostrar na tela.

    Com repeticoes maior que zero, faz também a validação cruzada. O nome é o que a
    pessoa escolheu para o experimento (vazio = só o número).
    """
    nome_experimento = historico.limpar_nome(nome_experimento)
    with st.spinner("Treinando..."):
        resultado = treino.treinar_modelo(tabela, **escolhas)
    if repeticoes:
        resultado["validacao"] = _validar_com_progresso(tabela, escolhas, repeticoes)
    # Uma cópia com a matriz convertida: a tela ainda desenha a tabela do resultado.
    medidas = resultado | {
        "validacao": resultado.get("validacao", {}),
        "matriz_confusao": guardados.matriz_para_dicionario(
            resultado.get("matriz_confusao")
        ),
    }
    registro = historico.montar_registro(
        escolhas,
        medidas,
        dados=nome_dados,
        impressao_digital=dados.calcular_impressao_digital(tabela),
        linhas=resultado["linhas_usadas"],
        nome=nome_experimento,
        grupo_busca=0,  # 0 = treino único
        importancia=guardados.importancia_para_dicionario(
            resultado["importancia"],
            resultado["importancia_desvio"],
            resultado["medida_importancia"],
        ),
    )
    numero = historico.salvar_experimento(registro)
    st.session_state["resultado"] = resultado
    # Guarda o que a curva de aprendizado precisa e esquece a curva do treino anterior.
    st.session_state["base_curva"] = (tabela, escolhas)
    resultado["numero"] = numero
    resultado["nome_dados"] = nome_dados
    resultado["alvo"] = escolhas["alvo"]
    st.session_state.pop("curva_aprendizado", None)
    descricao = f"{escolhas['modelo']} em {nome_dados}"
    st.session_state["titulo_resultado"] = (
        f"Experimento {numero}: {nome_experimento} · {descricao}"
        if nome_experimento
        else f"Experimento {numero}: {descricao}"
    )
    # Muda a chave do campo de nome: o próximo treino começa com o campo vazio.
    st.session_state[CHAVE_CONTADOR_DE_NOMES] = (
        st.session_state.get(CHAVE_CONTADOR_DE_NOMES, 0) + 1
    )


def _treinou_o_proprio_chute(resultado: dict) -> bool:
    """Decide pelo nome do modelo: um modelo de verdade pode empatar com o chute."""
    return resultado["modelo"] == modelos.REFERENCIA


def _cor_da_diferenca(diferenca: float, casas: int, maior_e_melhor: bool) -> str:
    """Verde se o modelo ganhou do chute, vermelho se perdeu, cinza se deu +0,000."""
    if formato.formatar_diferenca(diferenca, casas) == formato.formatar_diferenca(
        0, casas
    ):
        return "off"
    # Em MAE e RMSE, cair é bom: a cor precisa inverter.
    return "normal" if maior_e_melhor else "inverse"


def _criar_areas_das_notas(quantas: int) -> list:
    """Uma área por nota, lado a lado. Se a janela é estreita, as que sobram descem."""
    linha = st.container(horizontal=True)
    largura = LARGURA_DAS_NOTAS // quantas
    return [linha.container(width=largura) for _ in range(quantas)]


def _mostrar_notas(resultado: dict) -> None:
    """Mostra cada nota no teste, a do treino e a diferença para o chute."""
    notas = resultado["notas_teste"]
    metricas = treino.METRICAS[resultado["tipo_problema"]]
    for coluna, (nome, nota) in zip(
        _criar_areas_das_notas(len(notas)), notas.items(), strict=True
    ):
        chute = resultado["notas_referencia"][nome]
        casas = formato.casas_da_nota(nome, chute)
        maior_e_melhor = metricas[nome][2]
        coluna.metric(
            f"{nome} no teste",
            formato.formatar_numero(nota, casas),
            delta=f"{formato.formatar_diferenca(nota - chute, casas)} contra o chute",
            delta_color=_cor_da_diferenca(nota - chute, casas, maior_e_melhor),
            delta_arrow="off",
        )
        no_treino = resultado["notas_treino"][nome]
        coluna.caption(f"No treino: {formato.formatar_numero(no_treino, casas)}")
    resposta = formato.proteger_markdown(
        formato.descrever_resposta_do_chute(resultado["reguas"])
    )
    if _treinou_o_proprio_chute(resultado):
        st.caption(f"Este é o próprio chute: ele respondeu sempre {resposta}.")
    else:
        st.caption(
            "O chute é um modelo bobo (a classe mais comum, ou a média). "
            "Se o seu modelo não passa dele, ainda não aprendeu nada. "
            f"Aqui, ele respondeu sempre {resposta}."
        )
    frase = formato.descrever_chute_recente(resultado["reguas"])
    if frase:
        st.caption(frase)


def _mostrar_as_reguas(resultado: dict) -> None:
    """Compara o modelo com as réguas. No próprio chute, a linha dele já é a resposta."""
    eh_o_chute = _treinou_o_proprio_chute(resultado)
    reguas_na_tela.mostrar_reguas(
        resultado["reguas"],
        resultado["notas_referencia"],
        None if eh_o_chute else resultado["notas_teste"],
    )


def _mostrar_validacao(resultado: dict) -> None:
    """Mostra a média e o desvio das notas da validação cruzada, se ela foi feita."""
    if "validacao" not in resultado:
        return
    validado = resultado["validacao"]
    metricas = treino.METRICAS[resultado["tipo_problema"]]
    if validado.get("no_tempo"):
        resumo = (
            f"{validado['avaliacoes']} janelas no tempo (cada uma treina com o passado "
            "e testa no trecho seguinte)"
        )
    else:
        resumo = (
            f"{validado['avaliacoes']} treinos "
            f"({validado['dobras']} dobras × {validado['repeticoes']} sorteio(s))"
        )
    st.markdown(
        f"**Validação cruzada:** {resumo}. Cada nota é a média ± o quanto ela varia."
    )
    st.caption(
        "Ela usa todas as linhas (treino e teste juntos): serve para ver o quanto a "
        "nota é estável, e não para escolher parâmetros. Para isso, use a busca."
    )
    notas = validado["notas_modelo"]
    escritas = formato.escrever_validacao(validado)
    for coluna, (nome, nota) in zip(
        _criar_areas_das_notas(len(notas)), notas.items(), strict=True
    ):
        chute = validado["notas_referencia"][nome]["media"]
        casas = formato.casas_da_nota(nome, chute)
        diferenca = nota["media"] - chute
        coluna.metric(
            f"{nome} (média)",
            escritas[nome],
            delta=f"{formato.formatar_diferenca(diferenca, casas)} contra o chute",
            delta_color=_cor_da_diferenca(diferenca, casas, metricas[nome][2]),
            delta_arrow="off",
        )


def _mostrar_curva_roc(curva: pd.DataFrame, largura_total: bool) -> None:
    """Mostra a curva ROC (só na classificação) com uma explicação curta."""
    area = st.container() if largura_total else st.columns(2)[0]
    with area:
        st.markdown("**Curva ROC (dados de teste)**")
        st.caption(
            "Quanto mais a curva encosta no canto de cima à esquerda, melhor. A linha "
            "tracejada é o chute (AUC 0,5). Com mais de 2 classes, há uma curva por "
            "classe (ela contra todas as outras)."
        )
        st.altair_chart(graficos.criar_grafico_roc(curva))


def _mostrar_resultado(titulo: str, resultado: dict) -> None:
    """Mostra as notas, os gráficos e as tabelas do último treino."""
    st.divider()
    st.subheader(formato.proteger_markdown(titulo))
    if resultado["linhas_removidas"]:
        st.warning(
            f"Linhas removidas por não terem o alvo: {resultado['linhas_removidas']}"
        )

    for aviso in resultado["avisos"]:
        st.warning(formato.proteger_markdown(aviso))
    if treino.divisao_no_tempo(resultado.get("divisao")):
        st.caption(
            "Treino e teste separados pelo tempo: o modelo treinou com o começo dos "
            "dados e foi testado nas linhas mais recentes."
        )
    _mostrar_notas(resultado)
    st.caption(
        f"O treino levou {formato.formatar_duracao(resultado['segundos_treino'])} "
        "neste computador (em outro, o tempo pode ser diferente)."
    )
    _mostrar_validacao(resultado)
    _mostrar_as_reguas(resultado)

    matriz = resultado.get("matriz_confusao")
    largura_total = graficos.nomes_pedem_largura_total(
        list(resultado["importancia"].index),
        [] if matriz is None else list(matriz.index),
    )
    esquerda, direita = graficos.criar_areas_dos_graficos(largura_total)
    with esquerda:
        if "matriz_confusao" in resultado:
            detalhes = resultado["matriz_confusao"]
            st.markdown("**Matriz de confusão (dados de teste)**")
            st.caption(
                "Verde = acertos, laranja = erros. Em cada linha (classe real), cor forte = maior parte dos exemplos dela."
            )
            st.altair_chart(graficos.criar_grafico_confusao(detalhes))
        else:
            detalhes = resultado["previsoes"]
            st.markdown("**Real × previsto (dados de teste)**")
            st.caption("Verde = previsão perto do real, laranja = longe.")
            st.altair_chart(
                graficos.criar_grafico_previsoes(detalhes, resultado.get("alvo"))
            )
    with direita:
        st.markdown("**Colunas mais importantes para o modelo**")
        st.caption(
            f"Quanto a nota ({resultado['medida_importancia']}) cai no teste quando a "
            "coluna é embaralhada. Valor negativo: costuma ser acaso, a coluna não está "
            "ajudando. O traço mostra o quanto o valor varia: se ele cruza o zero, "
            "a coluna pode não ajudar."
        )
        if resultado["importancia"].empty:
            st.info("Este modelo não tem ranking de colunas.")
        else:
            st.altair_chart(
                graficos.criar_grafico_importancia(
                    resultado["importancia"], resultado["importancia_desvio"]
                )
            )

    if "curva_roc" in resultado:
        _mostrar_curva_roc(resultado["curva_roc"], largura_total)

    with st.expander("Ver os números dos gráficos"):
        _mostrar_numeros_dos_graficos(detalhes, resultado)
    _mostrar_salvar_modelo(resultado)
    _mostrar_curva_de_aprendizado(resultado["tipo_problema"])


def _mostrar_numeros_dos_graficos(detalhes: pd.DataFrame, resultado: dict) -> None:
    """Tabelas por trás dos gráficos, com vírgula decimal e números à direita."""
    if "matriz_confusao" in resultado:
        st.dataframe(detalhes)  # só contagens inteiras
    else:
        st.dataframe(
            formato.formatar_real_e_previsto(detalhes),
            hide_index=True,  # o índice é a posição da linha no arquivo original
            column_config=formato.alinhar_numeros_a_direita(detalhes),
        )
    if resultado["importancia"].empty:
        return
    importancia = pd.DataFrame(
        {
            "Importância": resultado["importancia"],
            "Desvio": resultado["importancia_desvio"],
        }
    )
    st.dataframe(
        formato.formatar_tabela_de_notas(importancia),
        column_config=formato.alinhar_numeros_a_direita(importancia),
    )


def _mostrar_salvar_modelo(resultado: dict) -> None:
    """Botão para guardar o modelo treinado e usá-lo depois na página Prever."""
    numero = resultado["numero"]
    st.markdown("**Usar este modelo depois**")
    experimento = historico.buscar_experimento(numero)
    if experimento is None:
        # Sem isto, o arquivo salvo ficaria sem dono: não aparece no Prever nem é apagado.
        st.caption(
            f"O experimento Nº {numero} foi apagado do histórico, então este modelo "
            "não pode mais ser salvo. Treine de novo para guardar um modelo."
        )
        return
    if modelos_salvos.existe_modelo(numero):
        tamanho = formato.formatar_tamanho(modelos_salvos.tamanho_em_mb(numero))
        st.caption(
            f"O modelo do experimento Nº {numero} está salvo ({tamanho}). Use-o na "
            "página Prever."
        )
        return
    st.caption(
        "Guarda o modelo treinado (com a parte de treino dos dados) para fazer "
        "previsões com um CSV novo na página Prever."
    )
    if st.button("Salvar este modelo", key="salvar_modelo"):
        tabela, escolhas = st.session_state["base_curva"]
        pacote = modelos_salvos.criar_pacote(
            resultado,
            escolhas,
            tabela,
            resultado["nome_dados"],
            experimento["data_hora"],
        )
        modelos_salvos.salvar_modelo(numero, pacote)
        tamanho = formato.formatar_tamanho(modelos_salvos.tamanho_em_mb(numero))
        st.success(
            f"Modelo do experimento Nº {numero} salvo ({tamanho}). Use-o na página Prever."
        )


def _mostrar_curva_de_aprendizado(tipo_problema: str) -> None:
    """Botão e gráfico da curva de aprendizado (só calcula quando a pessoa pede)."""
    tabela, escolhas = st.session_state["base_curva"]
    no_tempo = treino.divisao_no_tempo(escolhas.get("divisao"))
    st.markdown("**Curva de aprendizado**")
    # 5 tamanhos; no sorteio, cada um em 5 dobras. Os treinos do chute não contam.
    treinos = "5 vezes" if no_tempo else "25 vezes"
    st.caption(
        f"Mostra se mais dados ajudariam. É lenta (treina o modelo {treinos}), por "
        "isso só calcula quando você pedir."
    )
    if st.button("Calcular curva de aprendizado", key="curva"):
        sem_teste = {k: v for k, v in escolhas.items() if k != "tamanho_teste"}
        try:
            with st.spinner("Calculando a curva..."):
                st.session_state["curva_aprendizado"] = (
                    validacao.calcular_curva_aprendizado(tabela, **sem_teste)
                )
        except dados.ErroLaboratorio as erro:
            st.session_state.pop("curva_aprendizado", None)
            st.error(formato.proteger_markdown(str(erro)))
    curva = st.session_state.get("curva_aprendizado")
    if curva is None:
        return
    medida = treino.MEDIDA_DA_IMPORTANCIA[tipo_problema][1]
    esquerda, _ = st.columns(2)
    with esquerda:
        st.altair_chart(graficos.criar_grafico_curva_aprendizado(curva, medida))
    tracejada = " A linha tracejada é o chute." if "Chute" in curva else ""
    faixa = (
        "Pelo tempo há uma divisão só (o fim testa, o passado treina, começando pelas "
        "linhas mais recentes), por isso não há faixa de variação."
        if no_tempo
        else "A faixa clara é o quanto a nota varia entre as dobras."
    )
    st.caption(
        f"Nota: {medida}. {faixa}{tracejada} "
        + " ".join(validacao.interpretar_curva(curva, tipo_problema))
    )


def _mostrar_repeticao_esperando(mensagem: str) -> None:
    """Avisa que há uma repetição esperando os dados certos, com opção de cancelar."""
    st.info(formato.proteger_markdown(mensagem))
    if st.button("Cancelar a repetição", key="cancelar_repeticao"):
        repeticao.cancelar_repeticao()
        st.rerun()


def _aplicar_repeticao_aos_dados(
    fonte: str, identificacao: str, nome_dados: str, tabela: pd.DataFrame
) -> None:
    """Se há um experimento para repetir e os dados combinam, preenche alvo e colunas."""
    pendente = repeticao.buscar_pendente()
    if pendente is None:
        return
    fonte_exemplo = fonte == controles.FONTE_EXEMPLO
    if not repeticao.combina_com_os_dados(pendente, fonte_exemplo, nome_dados):
        pagina = "Exemplos" if repeticao.eh_dado_de_exemplo(pendente) else "Meu CSV"
        _mostrar_repeticao_esperando(
            f"Há uma repetição do experimento Nº {pendente['id']} esperando os dados "
            f'"{pendente["dados"]}". Abra a página {pagina} e escolha-os, ou cancele.',
        )
        return
    avisos = repeticao.retirar_avisos()
    avisos += repeticao.preencher_alvo_e_colunas(pendente, identificacao, tabela)
    repeticao.cancelar_repeticao()
    if pendente["modelo"] in modelos.PARAMETROS:
        st.success(
            f"Configuração do experimento Nº {pendente['id']} carregada. "
            "Confira e clique em Treinar."
        )
    else:  # backup de outra versão: o aviso abaixo diz qual é o modelo
        st.info(
            f"Do experimento Nº {pendente['id']}, só os dados, o alvo e as colunas "
            "foram preenchidos. Escolha o modelo e confira o resto antes de treinar."
        )
    for aviso in avisos:
        st.warning(formato.proteger_markdown(aviso))


@st.cache_data(show_spinner=False, max_entries=ANALISES_GUARDADAS)
def _explorar_guardado(
    identificacao: str, _tabela: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resumo e correlação da tabela, guardados para não refazer a cada clique.

    Quem diz se os dados mudaram é a identificação. O Streamlit não olha a _tabela (por
    causa do "_"): nas grandes ele compara só uma amostra, e uma correção passava batida.
    """
    return exploracao.resumir_colunas(_tabela), exploracao.calcular_correlacao(_tabela)


@st.cache_data(show_spinner=False, max_entries=ANALISES_GUARDADAS)
def _analisar_colunas_guardado(
    identificacao: str, alvo: str, _tabela: pd.DataFrame
) -> dict:
    """Suspeitas, colunas sugeridas e linhas repetidas, guardadas por dados e alvo."""
    return dados.analisar_colunas(_tabela, alvo)


def _mostrar_exploracao(identificacao: str, tabela: pd.DataFrame) -> None:
    """Resumo das colunas, distribuição de uma coluna e correlação entre os números."""
    with st.expander("Explorar os dados"):
        st.markdown("**Resumo das colunas**")
        resumo, correlacao = _explorar_guardado(identificacao, tabela)
        st.dataframe(
            exploracao.formatar_resumo(resumo),
            hide_index=True,
            column_config=formato.alinhar_numeros_a_direita(resumo),
        )

        coluna = st.selectbox(
            "Ver a distribuição de", tabela.columns, key=f"exploracao_{identificacao}"
        )
        valores = tabela[coluna]
        if valores.dropna().empty:
            st.caption("Esta coluna está toda vazia.")
        else:
            st.altair_chart(
                graficos.criar_grafico_distribuicao(
                    valores, preparacao.eh_numerica(valores)
                )
            )

        st.markdown("**Correlação entre as colunas de números**")
        if correlacao.empty:
            st.caption("São necessárias pelo menos 2 colunas de números.")
            return
        st.altair_chart(graficos.criar_grafico_correlacao(correlacao))
        st.caption(
            "Perto de 1 (âmbar): as duas colunas sobem juntas. Perto de -1 "
            "(verde-petróleo): uma sobe quando a outra cai. Perto de 0: sem relação em linha reta. "
            "Correlação não prova que uma coluna causa a outra."
        )


def _mostrar_balanco_das_classes(valores: pd.Series) -> None:
    """Mostra quantos exemplos há de cada classe e avisa se estão muito desiguais."""
    contagem = exploracao.contar_classes(valores)
    if len(contagem) > MAXIMO_CLASSES_PLAUSIVEL:
        st.warning(
            f"O alvo tem {len(contagem)} valores diferentes. Se ele é um número "
            "contínuo, talvez o problema seja de regressão."
        )
        return
    razao = exploracao.medir_desbalanceamento(contagem)
    desbalanceado = razao >= exploracao.LIMITE_DESBALANCEAMENTO
    if desbalanceado:
        mais_comum, mais_rara = contagem.iloc[0], contagem.iloc[-1]
        comum = formato.proteger_markdown(str(mais_comum["Classe"]))
        rara = formato.proteger_markdown(str(mais_rara["Classe"]))
        st.warning(
            f'Classes desiguais: "{comum}" tem '
            f'{mais_comum["Proporção"]:.0%} dos exemplos e "{rara}" só '
            f"{mais_rara['Proporção']:.0%}. Nesse caso a acurácia engana (chutar sempre "
            "a classe comum já acerta muito): olhe também a Precisão, o Recall e o F1. "
            'Em "3. Modelo", a caixa "Peso das classes" dá mais peso à classe rara '
            "(o KNN não tem essa opção)."
        )
    with st.expander("Balanço das classes", expanded=desbalanceado):
        st.altair_chart(graficos.criar_grafico_classes(contagem))


AVISO_COPIA_DO_ALVO = (
    'parece(m) uma cópia do alvo "{alvo}". Com ela(s), o modelo recebe a resposta '
    "pronta e as notas ficam boas demais (isso se chama vazamento). Se não existiria "
    "na hora de prever, tire do campo acima."
)
AVISO_VAZIO_QUE_ENTREGA = (
    'só está(ão) preenchida(s) para uma parte das classes de "{alvo}": estar vazia já '
    "revela a resposta (vazamento). Se na hora de prever ela ainda não existiria, "
    "tire do campo acima."
)
AVISO_IDENTIFICADOR = (
    "parece(m) um número de identificação (cada linha tem o seu). O modelo só decora "
    "esse número, e ele não ajuda a prever linhas novas. Tire do campo acima."
)


def _avisar_colunas_suspeitas(analise: dict, alvo: str, colunas: list[str]) -> None:
    """Avisa sobre colunas que entregam a resposta ou que o modelo só decoraria."""
    suspeitas = [
        (
            analise["copia"],
            AVISO_COPIA_DO_ALVO,
            "parecem cópia do alvo (evita vazamento)",
        ),
        (
            analise["vazio"],
            AVISO_VAZIO_QUE_ENTREGA,
            "o vazio delas revela o alvo (evita vazamento)",
        ),
        (
            analise["identificador"],
            AVISO_IDENTIFICADOR,
            "parecem um número de identificação",
        ),
    ]
    for achadas, aviso, motivo in suspeitas:
        usadas = [nome for nome in achadas if nome in colunas]
        if usadas:
            frase = f"Cuidado: {', '.join(usadas)} {aviso.format(alvo=alvo)}"
            st.warning(formato.proteger_markdown(frase))
        fora = [nome for nome in achadas if nome not in colunas]
        if fora:
            frase = f"Deixadas de fora porque {motivo}: {', '.join(fora)}."
            st.caption(formato.proteger_markdown(frase))
    variadas = [
        f'{nome} (por exemplo, "{exemplo}")'
        for nome, exemplo in analise["variadas"].items()
        if nome not in colunas
    ]
    if variadas:
        frase = (
            f"Deixadas de fora por serem textos com mais de "
            f"{dados.MAXIMO_VALORES_COLUNA_TEXTO} valores diferentes: "
            f"{', '.join(variadas)}. Se alguma devia ser de números, corrija no arquivo "
            "os valores que não são números."
        )
        st.caption(formato.proteger_markdown(frase))


def _avisar_linhas_repetidas(repetidas: int, total_de_linhas: int) -> None:
    """Avisa quando há muitas linhas idênticas, que podem inflar a nota do teste."""
    if repetidas / total_de_linhas >= dados.LIMITE_LINHAS_REPETIDAS:
        st.warning(
            f"{repetidas} linhas são idênticas a outra no arquivo (em todas as colunas). "
            "Uma delas pode cair no treino e a outra no teste, e a nota do teste fica "
            "boa demais. Se forem registros repetidos por engano, tire-os do arquivo."
        )


def _mostrar_dados(fonte: str) -> tuple[str, str, pd.DataFrame] | None:
    """Passo 1: escolhe e mostra os dados. Devolve identificação, nome e tabela."""
    st.subheader("1. Dados")
    escolha = _escolher_dados(fonte)
    if escolha is None:
        return None
    identificacao, nome_dados, tabela = escolha
    _aplicar_repeticao_aos_dados(fonte, identificacao, nome_dados, tabela)
    st.caption(f"{len(tabela)} linhas e {tabela.shape[1]} colunas. Primeiras linhas:")
    st.dataframe(
        formato.formatar_tabela_livre(tabela.head()),
        column_config=formato.alinhar_numeros_a_direita(tabela),
    )
    _mostrar_exploracao(identificacao, tabela)
    return escolha


def _escolher_problema(identificacao: str, tabela: pd.DataFrame) -> tuple[str, dict]:
    """Passo 2: escolhe o alvo, o tipo de problema e as colunas.

    Devolve também a chave dos controles, que muda com os dados e o alvo para as
    sugestões serem refeitas.
    """
    st.subheader("2. O que prever")
    nomes = tabela.columns.tolist()
    alvo = st.selectbox(
        "Alvo (a coluna que o modelo vai prever)",
        nomes,
        index=len(nomes) - 1,
        key=f"alvo_{identificacao}",
    )
    chave = f"{identificacao}_{alvo}"
    tipo_problema = st.radio(
        "Tipo de problema",
        dados.TIPOS_PROBLEMA,
        index=dados.TIPOS_PROBLEMA.index(dados.sugerir_tipo_problema(tabela[alvo])),
        key=f"tipo_{chave}",
        horizontal=True,
    )
    if tipo_problema == dados.CLASSIFICACAO:
        _mostrar_balanco_das_classes(tabela[alvo])
    analise = _analisar_colunas_guardado(identificacao, alvo, tabela)
    colunas = st.multiselect(
        "Colunas que o modelo pode usar",
        [nome for nome in nomes if nome != alvo],
        default=analise["sugeridas"],
        placeholder="Escolha as colunas",  # sem isto o Streamlit fala inglês
        key=f"colunas_{chave}",
    )
    _avisar_colunas_suspeitas(analise, alvo, colunas)
    _avisar_linhas_repetidas(analise["repetidas"], len(tabela))
    return chave, {"alvo": alvo, "tipo_problema": tipo_problema, "colunas": colunas}


def _escolher_separacao(chave: str, colunas_do_tempo: list[str]) -> dict:
    """Escolhe como separar o teste, o tamanho dele e a semente."""
    divisao = _escolher_divisao(chave, colunas_do_tempo)
    tamanho_teste = st.slider(
        "Parte dos dados usada no teste",
        config.TAMANHO_TESTE_MINIMO,
        config.TAMANHO_TESTE_MAXIMO,
        config.TAMANHO_TESTE_PADRAO,
        0.05,
        format="percent",
        key="tamanho_teste",
    )
    repete = "resultado" if treino.divisao_no_tempo(divisao) else "sorteio"
    semente = st.number_input(
        f"Semente (repete o mesmo {repete})",
        min_value=0,
        max_value=config.SEMENTE_MAXIMA,
        value=config.SEMENTE_PADRAO,
        key="semente",
    )
    return {"divisao": divisao, "tamanho_teste": tamanho_teste, "semente": semente}


def _escolher_modelo(
    chave: str, tipo_problema: str, colunas_do_tempo: list[str]
) -> tuple[dict, dict]:
    """Passo 3: escolhe o modelo e como treinar.

    Devolve as escolhas do treino e as da conferência: repetições da validação (treino
    normal) ou faixas e nota (busca de parâmetros). Sem busca, "faixas" é None.
    """
    st.subheader("3. Modelo")
    modelo = st.selectbox("Modelo", list(modelos.PARAMETROS), key="modelo")
    modo_busca = _escolher_modo(modelo) == controles.MODO_BUSCA
    conferencia = {"repeticoes": 0, "faixas": None, "nota_busca": None}
    esquerda, direita = st.columns(2)
    with esquerda:
        if modo_busca:
            parametros, conferencia["faixas"] = busca_na_tela.escolher_busca(
                modelo, tipo_problema
            )
        else:
            parametros = _escolher_parametros(modelo, tipo_problema)
    with direita:
        separacao = _escolher_separacao(chave, colunas_do_tempo)
        if modo_busca:
            conferencia["nota_busca"] = st.selectbox(
                "Escolher a melhor combinação pela nota",
                list(treino.METRICAS[tipo_problema]),
                key=f"nota_busca_{tipo_problema}",
            )
        else:
            conferencia["repeticoes"] = _escolher_validacao(
                treino.divisao_no_tempo(separacao["divisao"])
            )
    escolha_preparacao = _escolher_preparacao()
    _avisar_texto_em_ordem(modelo, escolha_preparacao)
    escolhas = {
        "modelo": modelo,
        "parametros": parametros,
        "preparacao": escolha_preparacao,
        **separacao,
    }
    return escolhas, conferencia


def _mostrar_botao_de_buscar(
    nome_dados: str,
    tabela: pd.DataFrame,
    escolhas: dict,
    faixas: dict,
    nota_busca: str,
) -> bool:
    """Diz o que a busca testará e mostra o botão. Devolve True se a busca rodou."""
    motivo = busca_na_tela.explicar_combinacoes(faixas)
    if motivo:
        st.caption(motivo)
    else:
        valores = busca_na_tela.descrever_valores_da_busca(
            escolhas["modelo"], escolhas["tipo_problema"], faixas
        )
        total = busca.contar_combinacoes(faixas)
        st.caption(f"A busca testará {total} combinações.\n\n{valores}")
    if not st.button(
        "Buscar os melhores parâmetros",
        type="primary",
        key="buscar",
        disabled=motivo is not None,
    ):
        return False
    repeticao.cancelar_repeticao()
    st.session_state.pop("resultado", None)
    st.session_state.pop("curva_aprendizado", None)
    busca_na_tela.buscar_e_salvar(
        nome_dados,
        dados.calcular_impressao_digital(tabela),
        tabela,
        escolhas,
        escolhas["parametros"],
        faixas,
        nota_busca,
    )
    return True


def _mostrar_botao_de_treinar(
    nome_dados: str, tabela: pd.DataFrame, escolhas: dict, repeticoes: int
) -> bool:
    """Mostra o campo de nome e o botão. Devolve True se o treino rodou."""
    area_do_nome = st.empty()
    nome_experimento = _escolher_nome_do_experimento(area_do_nome)
    if not st.button("Treinar", type="primary", key="treinar"):
        return False
    repeticao.cancelar_repeticao()
    st.session_state.pop("busca", None)
    _treinar_e_salvar(nome_dados, tabela, escolhas, repeticoes, nome_experimento)
    # Troca o campo por um vazio já agora: senão ele mostraria o nome antigo, e o
    # próximo treino seria salvo sem nome.
    _escolher_nome_do_experimento(area_do_nome)
    return True


def _mostrar_escolhas(fonte: str) -> dict | None:
    """Mostra os passos até o botão de treinar. Devolve a assinatura dos controles."""
    escolha = _mostrar_dados(fonte)
    if escolha is None:
        return None
    identificacao, nome_dados, tabela = escolha
    chave, problema = _escolher_problema(identificacao, tabela)
    colunas_do_tempo = [nome for nome in tabela.columns if nome != problema["alvo"]]
    escolhas, conferencia = _escolher_modelo(
        chave, problema["tipo_problema"], colunas_do_tempo
    )
    escolhas |= problema
    escolhas["colunas"] = treino.tirar_coluna_do_tempo(
        problema["colunas"], escolhas["divisao"]
    )
    assinatura = montar_assinatura(identificacao, escolhas, **conferencia)
    if conferencia["faixas"] is None:
        rodou = _mostrar_botao_de_treinar(
            nome_dados, tabela, escolhas, conferencia["repeticoes"]
        )
    else:
        rodou = _mostrar_botao_de_buscar(
            nome_dados,
            tabela,
            escolhas,
            conferencia["faixas"],
            conferencia["nota_busca"],
        )
    if rodou:
        _guardar_origem_do_resultado(fonte, assinatura)
    return assinatura


def _escolher_nome_do_experimento(area: DeltaGenerator) -> str:
    """Campo opcional para dar um nome ao experimento (aparece no Histórico e no Prever).

    A área é um espaço da tela (st.empty) que mostra um campo só: o novo tira o antigo.
    """
    contador = st.session_state.get(CHAVE_CONTADOR_DE_NOMES, 0)
    chave = f"nome_do_experimento_{contador}"
    # A busca de parâmetros pode pedir um nome (o do melhor modelo): o campo já vem
    # preenchido, e a pessoa ainda pode mudar antes de treinar.
    nome_pedido = st.session_state.pop(repeticao.NOME_PEDIDO, None)
    if nome_pedido is not None:
        st.session_state[chave] = nome_pedido
    return area.text_input(
        "Nome do experimento (opcional)",
        max_chars=historico.TAMANHO_MAXIMO_DO_NOME,
        placeholder="Ex.: Floresta com árvores rasas",
        help=(
            "Aparece no Histórico e na página Prever, para você reconhecer este "
            "treino depois. Vazio: o experimento fica só com o número. Dá para "
            "mudar o nome no Histórico."
        ),
        key=chave,
    )


def _guardar_origem_do_resultado(fonte: str, assinatura: dict) -> None:
    """Anota os controles e a página do resultado que acabou de ir para a tela."""
    st.session_state[CHAVE_ASSINATURA] = assinatura
    st.session_state[CHAVE_FONTE_RESULTADO] = fonte


def _esquecer_resultado_de_outra_pagina(fonte: str) -> None:
    """Tira da tela o resultado feito na outra página (exemplo ou CSV)."""
    if st.session_state.get(CHAVE_FONTE_RESULTADO) == fonte:
        return
    for chave in (*CHAVES_DO_RESULTADO, CHAVE_FONTE_RESULTADO):
        st.session_state.pop(chave, None)


def mostrar(fonte: str) -> None:
    """Desenha a página inteira, para dados de exemplo ou para um CSV enviado."""
    st.title(TITULOS[fonte])
    st.caption(INTRODUCOES[fonte])
    _esquecer_resultado_de_outra_pagina(fonte)
    repeticao.iniciar_se_houver_pedido()
    assinatura = None
    try:
        assinatura = _mostrar_escolhas(fonte)
    except dados.ErroLaboratorio as erro:
        # Sem isto, o resultado do treino anterior pareceria ser deste.
        for chave in CHAVES_DO_RESULTADO:
            st.session_state.pop(chave, None)
        st.error(formato.proteger_markdown(str(erro)))
    if "busca" in st.session_state or "resultado" in st.session_state:
        _avisar_se_resultado_desatualizado(assinatura)
    if "busca" in st.session_state:
        busca_na_tela.mostrar_resultado(st.session_state["busca"])
    elif "resultado" in st.session_state:
        _mostrar_resultado(
            st.session_state["titulo_resultado"], st.session_state["resultado"]
        )
