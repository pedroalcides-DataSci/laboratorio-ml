"""A busca de parâmetros na tela: escolhas, progresso e resultado."""

import pandas as pd
import streamlit as st

from laboratorio_ml.motor import busca, historico, modelos
from laboratorio_ml.tela import controles, formato, graficos, reguas_na_tela, repeticao

# Número da tentativa que acabou de preencher os controles (para avisar junto ao botão).
CHAVE_MELHOR_APLICADA = "melhor_combinacao_aplicada"
CHAVE_NOME_APLICADO = "nome_da_melhor_aplicado"
# Mexer num controle com a busca rodando reinicia a página e joga o trabalho fora.
AVISO_NAO_MEXER = "Não mexa nos controles até terminar: isso interrompe a busca."


def _escolher_faixa(regra: dict, chave: str) -> list:
    """Mostra os controles para variar um parâmetro e devolve os valores a testar."""
    if "opcoes" in regra:
        return st.multiselect(
            regra["rotulo"],
            regra["opcoes"],
            default=[regra["padrao"]],
            placeholder="Escolha as opções",  # sem isto o Streamlit fala inglês
            key=f"{chave}_opcoes",
        )
    minimo, maximo = st.slider(
        f"{regra['rotulo']}: de quanto a quanto",
        regra["minimo"],
        regra["maximo"],
        (regra["minimo"], regra["maximo"]),
        regra["passo"],
        key=f"{chave}_faixa",
    )
    quantidade = st.number_input(
        "Quantos valores testar nessa faixa",
        min_value=2,
        max_value=busca.LIMITE_COMBINACOES,
        value=3,
        key=f"{chave}_quantidade",
    )
    return busca.valores_da_faixa(regra, minimo, maximo, int(quantidade))


def escolher_busca(modelo: str, tipo_problema: str) -> tuple[dict, dict]:
    """Mostra uma caixa "Variar" por parâmetro. Devolve os fixos e as faixas."""
    fixos, faixas = {}, {}
    for nome, regra in modelos.regras_do_modelo(modelo, tipo_problema).items():
        chave = f"busca_{modelo}_{nome}"
        with st.container(border=True):
            if st.checkbox(f"Variar: {regra['rotulo']}", key=f"{chave}_variar"):
                faixas[nome] = _escolher_faixa(regra, chave)
            else:
                fixos[nome] = controles.controle_do_parametro(modelo, nome, regra)
    return fixos, faixas


def explicar_combinacoes(faixas: dict) -> str | None:
    """Diz quantas combinações a busca terá, ou por que ela ainda não pode rodar."""
    total = busca.contar_combinacoes(faixas)
    if not faixas:
        return "Marque pelo menos um parâmetro para variar."
    if total == 0:
        return "Escolha pelo menos um valor em cada parâmetro que varia."
    if total > busca.LIMITE_COMBINACOES:
        return (
            f"Essa busca teria {total} combinações, e o limite é "
            f"{busca.LIMITE_COMBINACOES}. Escolha menos valores."
        )
    return None


def descrever_valores_da_busca(
    modelo: str, tipo_problema: str, faixas: dict[str, list]
) -> str:
    """Lista os valores que a busca vai testar: "Número de árvores: 10 · 255 · 500".

    Decimais saem com vírgula, como no resto da tela: por isso os valores são separados
    por um ponto no meio, e os parâmetros por ponto e vírgula.
    """
    regras = modelos.regras_do_modelo(modelo, tipo_problema)
    return "; ".join(
        f"{regras[nome]['rotulo']}: "
        + " · ".join(formato.formatar_valor_de_configuracao(v) for v in valores)
        for nome, valores in faixas.items()
    )


def escrever_progresso(feitas: int | None, total: int) -> str:
    """Texto da barra: qual combinação está sendo testada (ou "Preparando"), e o aviso."""
    if feitas is None:
        return f"Preparando a busca... {AVISO_NAO_MEXER}"
    atual = min(feitas + 1, total)
    return f"Testando a combinação {atual} de {total}... {AVISO_NAO_MEXER}"


def buscar_e_salvar(
    nome_dados: str,
    impressao: str,
    tabela: pd.DataFrame,
    escolhas: dict,
    fixos: dict,
    faixas: dict,
    nota: str,
) -> None:
    """Roda a busca com barra de progresso, salva cada tentativa e guarda o resultado."""
    barra = st.progress(0.0, text=escrever_progresso(None, 0))

    def avancar(feitas: int, total: int) -> None:
        barra.progress(feitas / total, text=escrever_progresso(feitas, total))

    try:
        resultado = busca.executar_busca(
            tabela, escolhas, fixos, faixas, nota, progresso=avancar
        )
    finally:
        barra.empty()
    grupo = historico.proximo_grupo_busca()
    # Da pior para a melhor: no histórico (do mais novo ao mais antigo) a melhor aparece
    # primeiro.
    for tentativa in reversed(resultado["tentativas"]):
        tentativa["numero"] = historico.salvar_experimento(
            {
                **{k: v for k, v in escolhas.items() if k != "parametros"},
                "parametros": tentativa["parametros"],
                "dados": nome_dados,
                "impressao_digital": impressao,
                "linhas": resultado["linhas_usadas"],
                "notas_treino": tentativa["notas_treino"],
                "notas_teste": tentativa["notas_teste"],
                "notas_referencia": tentativa["notas_referencia"],
                "validacao": tentativa["validacao"],
                "segundos_treino": tentativa["segundos_treino"],
                "reguas": tentativa["reguas"],
                "matriz_confusao": tentativa["matriz_confusao"],
                "grupo_busca": grupo,
            }
        )
    resultado["grupo"] = grupo
    resultado["variados"] = list(faixas)
    resultado["modelo"] = escolhas["modelo"]
    resultado["titulo"] = f"Busca Nº {grupo}: {escolhas['modelo']} em {nome_dados}"
    st.session_state["busca"] = resultado


def montar_ranking(resultado: dict) -> pd.DataFrame:
    """Tabela das tentativas, da melhor para a pior, só com os parâmetros que variaram."""
    regras = modelos.PARAMETROS[resultado["modelo"]]
    nota = resultado["nota_principal"]
    linhas = []
    for posicao, tentativa in enumerate(resultado["tentativas"], start=1):
        validacao = tentativa["validacao"]
        chute = validacao["notas_referencia"][nota]["media"]
        linha = {"Posição": posicao, "Nº": tentativa.get("numero")}
        for nome in resultado["variados"]:
            linha[regras[nome]["rotulo"]] = tentativa["parametros"][nome]
        linha[f"{nota} (validação)"] = formato.escrever_validacao(validacao)[nota]
        linha[f"{nota} (teste)"] = formato.formatar_numero(
            tentativa["notas_teste"][nota], formato.casas_da_nota(nota, chute)
        )
        linhas.append(linha)
    return pd.DataFrame(linhas)


def _mostrar_ranking(resultado: dict) -> None:
    """Mostra o ranking com todos os números (parâmetros e notas) alinhados à direita."""
    ranking = montar_ranking(resultado)
    nota = resultado["nota_principal"]
    colunas_de_nota = (f"{nota} (validação)", f"{nota} (teste)")
    st.dataframe(
        formato.formatar_tabela_livre(ranking),
        hide_index=True,
        column_config=formato.alinhar_numeros_a_direita(
            ranking, colunas_extras=colunas_de_nota
        ),
    )


def montar_dados_do_grafico(resultado: dict, parametro: str) -> pd.DataFrame:
    """Uma linha por tentativa: valor do parâmetro e nota da validação cruzada."""
    nota = resultado["nota_principal"]
    return pd.DataFrame(
        {
            "Valor": [t["parametros"][parametro] for t in resultado["tentativas"]],
            "Nota": [
                t["validacao"]["notas_modelo"][nota]["media"]
                for t in resultado["tentativas"]
            ],
        }
    )


def descrever_melhor_combinacao(resultado: dict) -> str:
    """Escreve os parâmetros da melhor tentativa: "Taxa de aprendizado = 0,34, ...".

    Os decimais saem com vírgula, como no ranking logo abaixo.
    """
    regras = modelos.PARAMETROS[resultado["modelo"]]
    melhor = resultado["tentativas"][0]["parametros"]
    return ", ".join(
        f"{regras[nome]['rotulo']} = {formato.formatar_valor_de_configuracao(melhor[nome])}"
        for nome in resultado["variados"]
    )


def mostrar_resultado(resultado: dict) -> None:
    """Mostra o ranking, a melhor combinação e um gráfico por parâmetro variado."""
    st.divider()
    st.subheader(resultado["titulo"])
    no_tempo = resultado["tentativas"][0]["validacao"].get("no_tempo", False)
    validacao = (
        f"{resultado['dobras']} janelas no tempo (cada uma treina com o passado e "
        "testa no trecho seguinte)"
        if no_tempo
        else f"{resultado['dobras']} dobras"
    )
    st.caption(
        f"{len(resultado['tentativas'])} combinações, cada uma avaliada com validação "
        f"cruzada de {validacao}, só nos dados de treino. As notas do "
        "teste ficaram guardadas só para conferir a escolha: escolher olhando o teste "
        'faria o teste "viciar". Cada tentativa foi salva no histórico.'
    )
    if resultado["linhas_removidas"]:
        st.warning(
            f"Linhas removidas por não terem o alvo: {resultado['linhas_removidas']}"
        )
    for aviso in resultado["avisos"]:
        st.warning(formato.proteger_markdown(aviso))

    nota = resultado["nota_principal"]
    melhor = resultado["tentativas"][0]
    escolhidos = descrever_melhor_combinacao(resultado)
    casas = formato.casas_da_nota(nota, melhor["notas_referencia"][nota])
    st.success(
        f"Melhor combinação pela {nota} na validação cruzada: {escolhidos}. No teste "
        f"ela tirou {formato.formatar_numero(melhor['notas_teste'][nota], casas)}."
    )
    st.caption(
        "A nota de validação da melhor combinação é um pouco otimista: ela foi a "
        "melhor entre várias, então parte da sorte entra na conta. A nota justa é a "
        "do teste, que não participou da escolha."
    )
    reguas_na_tela.mostrar_reguas(
        resultado["reguas"],
        melhor["notas_referencia"],
        melhor["notas_teste"],
        "Melhor combinação",
    )
    nome = st.text_input(
        "Nome do melhor modelo (opcional)",
        max_chars=historico.TAMANHO_MAXIMO_DO_NOME,
        placeholder="Ex.: Floresta com árvores rasas",
        help=(
            "Dê o nome depois de achar a melhor combinação. Ele vai para esta "
            "tentativa no Histórico e já aparece no campo de nome do treino, para o "
            "modelo salvo ficar com o mesmo nome. Vazio: fica só com o número."
        ),
        key=f"nome_da_melhor_{resultado['grupo']}",
    )
    if st.button(
        "Usar a melhor combinação", key="usar_melhor", icon=":material/arrow_upward:"
    ):
        _usar_a_melhor_combinacao(melhor, nome)
    aplicada = st.session_state.pop(CHAVE_MELHOR_APLICADA, None)
    nome_aplicado = st.session_state.pop(CHAVE_NOME_APLICADO, "")
    if aplicada:
        # Esta tela está no fim da página: sem este aviso aqui, a pessoa não veria o
        # que mudou lá em cima.
        com_nome = f' (nome "{nome_aplicado}")' if nome_aplicado else ""
        st.success(
            f"Controles preenchidos com a tentativa Nº {aplicada}{com_nome}. Suba até "
            "o botão Treinar e clique nele."
        )
    st.caption(
        "Preenche os controles lá em cima com a melhor combinação (e com o nome, se você "
        'deu um). Depois é só clicar em Treinar (e em "Salvar este modelo", se quiser '
        "usá-lo na página Prever)."
    )
    _mostrar_ranking(resultado)
    _mostrar_graficos(resultado)


def _usar_a_melhor_combinacao(melhor: dict, nome: str = "") -> None:
    """Manda a melhor tentativa para a tela de Treinar, pronta para treinar e salvar.

    Se a pessoa deu um nome, ele vai para a tentativa no Histórico e para o campo de
    nome do treino.
    """
    experimento = historico.buscar_experimento(melhor["numero"])
    if experimento is None:
        st.error(
            f"A tentativa Nº {melhor['numero']} foi apagada do histórico, então não "
            "dá para preencher os controles com ela."
        )
        return
    repeticao.pedir_repeticao(experimento)
    nome = historico.limpar_nome(nome)
    if nome:
        historico.atualizar_nome(melhor["numero"], nome)
        repeticao.pedir_nome_do_experimento(nome)
    st.session_state[CHAVE_NOME_APLICADO] = nome
    st.session_state[CHAVE_MELHOR_APLICADA] = melhor["numero"]
    st.rerun()


def _mostrar_graficos(resultado: dict) -> None:
    """Um gráfico por parâmetro: a nota (validação) em cada valor testado."""
    nota = resultado["nota_principal"]
    chute = resultado["tentativas"][0]["validacao"]["notas_referencia"][nota]["media"]
    regras = modelos.PARAMETROS[resultado["modelo"]]
    direcao = "alto" if resultado["maior_e_melhor"] else "baixo"
    st.markdown("**Nota em cada valor testado**")
    st.caption(
        "Pontos = cada combinação. Linha = a melhor nota em cada valor. Traço "
        f"tracejado = o chute. Quanto mais {direcao}, melhor."
    )
    variados = resultado["variados"]
    for inicio in range(0, len(variados), 2):
        for area, nome in zip(
            st.columns(2), variados[inicio : inicio + 2], strict=False
        ):
            with area:
                st.altair_chart(
                    graficos.criar_grafico_busca(
                        montar_dados_do_grafico(resultado, nome),
                        regras[nome]["rotulo"],
                        nota,
                        chute,
                        resultado["maior_e_melhor"],
                    )
                )
