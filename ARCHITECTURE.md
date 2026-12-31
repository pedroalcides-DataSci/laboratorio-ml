# Guia de manutenção do Laboratório de ML

Onde mexer, onde olhar e onde tomar cuidado. Os caminhos que começam com `motor/` ou `tela/` (e também `config.py` e `main.py`) ficam dentro de `src/laboratorio_ml/`. Os outros partem da pasta do projeto.

> [!TIP]
> Este arquivo é a fonte: a página `GUIDE.html` é gerada dele. Depois de mudar aqui, rode `uv run python scripts/build_guide.py`.

## Visão geral do fluxo

Dos dados até o que sai do app: o histórico, as previsões e os arquivos para baixar.

```mermaid
flowchart TD
    exemplo["Exemplo pronto: carregar_exemplo()"]
    arquivo["Arquivo CSV: escolher_csv() e ler_csv()"]
    tela["Tela de treino: tela/pagina_treinar.py"]
    treino["Um treino: treinar_modelo()"]
    busca["Busca de parâmetros: executar_busca()"]
    registro["montar_registro() e salvar_experimento()"]
    banco[("Histórico: historico.db")]
    historico["Página Histórico: comparar, repetir, baixar"]
    codigo["Script Python: gerar_script()"]
    pacote[("Modelo salvo: pasta modelos")]
    prever["Página Prever: prever()"]
    csv["CSV com as previsões"]
    exemplo --> tela
    arquivo --> tela
    tela -->|um modelo| treino
    tela -->|várias combinações| busca
    treino --> registro
    busca --> registro
    registro --> banco
    banco --> historico
    historico --> codigo
    treino -->|botão Salvar este modelo| pacote
    pacote --> prever
    prever --> csv
```

### O que acontece dentro de um treino

A ordem abaixo é obrigatória. Trocar dois passos deixa a nota boa demais sem avisar.

1. `preparar_dados()` tira as linhas sem alvo e, na separação pelo tempo, ordena da mais antiga para a mais nova.
2. `dividir_treino_teste()` separa o treino e o teste.
3. `criar_fluxo()` junta a preparação (`criar_preparacao()`) e o modelo (`criar_modelo()`).
4. O fluxo aprende **só com o treino**. O teste serve apenas para dar a nota.
5. O chute, as réguas, a importância das colunas e os avisos são calculados em seguida.

A validação cruzada (`validar_cruzado()`) e a curva de aprendizado (`calcular_curva_aprendizado()`) ficam em `motor/validacao.py` e só rodam quando a pessoa pede.

## Mapa de pastas e arquivos

O projeto tem duas metades: o **motor** faz as contas e não usa o Streamlit; a **tela** só mostra e chama o motor.

### Motor

| Arquivo | Papel |
|---|---|
| `motor/dados.py` | Lê o CSV, descobre o formato dele e acha colunas suspeitas. Define `ErroLaboratorio`. |
| `motor/exemplos.py` | As bases inventadas da página Exemplos. |
| `motor/exploracao.py` | Resumo das colunas, correlação e balanço das classes. |
| `motor/preparacao.py` | Números vazios, escala e textos, antes do modelo. |
| `motor/modelos.py` | Os modelos, os parâmetros de cada um e a criação deles. |
| `motor/treino.py` | Separa treino e teste, treina, calcula notas e avisos. |
| `motor/validacao.py` | Validação cruzada e curva de aprendizado. |
| `motor/busca.py` | Busca de parâmetros. |
| `motor/reguas.py` | Chute, chute recente e árvore pequena, para comparar. |
| `motor/historico.py` | O banco de experimentos (SQLite) e o backup. |
| `motor/guardados.py` | Converte matriz de confusão e importância para guardar no banco. |
| `motor/modelos_salvos.py` | Salva, abre e usa modelos treinados. |
| `motor/codigo_python.py` | Escreve um experimento como script que roda fora do app. |
| `motor/versoes.py` | Versões do app e das bibliotecas. |

### Tela

| Arquivo | Papel |
|---|---|
| `tela/app.py` | Monta o menu e a aparência geral. |
| `tela/navegacao.py` | A lista de páginas do menu. |
| `tela/pagina_treinar.py` | Páginas Exemplos e Meu CSV. |
| `tela/pagina_historico.py` | Página Histórico. |
| `tela/pagina_prever.py` | Página Prever. |
| `tela/pagina_documentacao.py` | Página Documentação (lê os textos de `docs/`). |
| `tela/busca_na_tela.py` | A busca de parâmetros na tela. |
| `tela/reguas_na_tela.py` | A tabela das réguas. |
| `tela/repeticao.py` | Preenche a tela para repetir um experimento. |
| `tela/controles.py` | Controles usados em mais de uma página. |
| `tela/escolha_dados.py` | Envio e leitura de um CSV. |
| `tela/graficos.py` | Todos os gráficos (Altair). |
| `tela/formato.py` | Como os números aparecem (vírgula decimal). |
| `tela/exportacao.py` | Prepara tabelas para baixar em CSV. |
| `tela/logo.py` | O desenho da logo e do ícone da aba. |

### Resto do projeto

| Caminho | Papel |
|---|---|
| `config.py` | Caminhos e valores padrão do projeto inteiro. |
| `main.py` | Ponto de partida: abre o Streamlit. |
| `abrir_laboratorio.bat` | Abre o app com dois cliques. |
| `tests/` | Testes do motor e da tela. `tests/apoio.py` tem ajudas comuns. |
| `docs/` | Textos da página Documentação e fichas dos modelos (`docs/modelos/`). |
| `.streamlit/config.toml` | Tema claro e escuro e proteções do servidor. |
| `.github/workflows/testes.yml` | Fiscais e testes rodados pelo GitHub a cada envio. |
| `.pre-commit-config.yaml` | Roda o ruff antes de cada commit. |
| `pyproject.toml` | Versão, bibliotecas e ajustes do ruff e do pytest. |
| `uv.lock` | Versões exatas instaladas. Só o uv escreve nele. |
| `.python-version` | Versão do Python. |
| `IDENTIDADE_VISUAL.md` | Cores, letras e jeito de escrever na tela. |
| `README.md` | Como instalar e usar. |
| `ARCHITECTURE.md` | Este guia. |
| `scripts/build_guide.py` | Gera o `GUIDE.html`. |
| `dados/processados/` | Seu histórico e seus modelos. Nasce no primeiro uso e não vai para o Git. |

## Onde mexer?

Ache a tarefa na primeira coluna. Para as quatro mais comuns há um passo a passo em **Receitas**.

| O que você quer fazer | Onde mexer | Não esqueça |
|---|---|---|
| Adicionar um **modelo** novo | `motor/modelos.py`: o nome, `PARAMETROS` e `criar_modelo()` | `motor/codigo_python.py` e a ficha em `docs/modelos/`. Veja a receita. |
| Adicionar um **parâmetro** a um modelo | `motor/modelos.py`: `PARAMETROS` e `criar_modelo()` | `_argumentos_do_modelo()` e a ficha. A tela e a busca se ajustam sozinhas. |
| Mudar o **pré-processamento** (vazios, escala, textos) | `motor/preparacao.py`: `OPCOES`, `PADRAO_NOVO` e `criar_preparacao()` | `_preparacao()` em `motor/codigo_python.py` e `docs/04_preparacao.md`. |
| Adicionar ou mudar uma **nota** (métrica) | `motor/treino.py`: `METRICAS`; a principal é `NOTA_PRINCIPAL` | `NOTAS_DE_CLASSIFICACAO` e `NOTAS_DE_REGRESSAO` em `motor/codigo_python.py`, e `docs/05_notas_e_graficos.md`. |
| Mudar **valores padrão** (semente, tamanho do teste) | `config.py` | Os controles e a repetição usam os mesmos limites. |
| Mudar **limites** (combinações, dobras, mínimo de linhas) | `LIMITE_COMBINACOES` e `DOBRAS_BUSCA` em `motor/busca.py`; `DOBRAS_PADRAO` em `motor/validacao.py`; `MINIMO_LINHAS` em `motor/treino.py` | Os textos de `docs/` citam esses números, e um teste confere. |
| Corrigir a **leitura de CSV** | `motor/dados.py`: `ler_csv()`, `detectar_separador_csv()` e `detectar_decimal_csv()` | O script gerado lê o arquivo do mesmo jeito: `LER_DADOS` em `motor/codigo_python.py`. |
| Mudar a separação **pelo tempo** ou a leitura de datas | `motor/treino.py`: `ler_ordem_do_tempo()`, `ordenar_pelo_tempo()` e `dividir_treino_teste()` | `ORDENAR_PELO_TEMPO` em `motor/codigo_python.py` e `tests/test_tempo.py`. |
| Adicionar um **exemplo** | `motor/exemplos.py`: a função, `EXEMPLOS` e `DESCRICOES` | Roteiro em `docs/01_exemplos_e_roteiros.md`. O alvo é a última coluna, com nome próprio. |
| Adicionar um **gráfico** | `tela/graficos.py` e a página que o mostra | `docs/05_notas_e_graficos.md`. Veja a receita. |
| Guardar uma **informação nova** no histórico | `motor/historico.py`: `COLUNAS_NOVAS` e `CAMPOS_MEDIDOS` | Várias listas acompanham. Veja a receita. |
| Criar uma **página** nova | `tela/navegacao.py`: `criar_paginas()`, e um arquivo novo em `tela/` | Um teste espera a Documentação por último no menu. |
| Mudar o **CSV do histórico** | `tela/pagina_historico.py`: `montar_csv()` | `montar_csv_para_excel()` em `tela/exportacao.py`. |
| Mudar o **CSV das previsões** | `motor/modelos_salvos.py`: `prever()` | `tela/pagina_prever.py` mostra e oferece o arquivo. |
| Mudar o **script Python** gerado | `motor/codigo_python.py`: `gerar_script()` | `tests/test_codigo_python.py` roda o script e compara as notas. |
| Mudar **textos de ajuda** | os arquivos de `docs/` (um por aba) | `tela/pagina_documentacao.py` só precisa mudar se criar um tipo novo de conteúdo. |
| Mudar **cores** | `.streamlit/config.toml` e `_escolher_cores()` em `tela/graficos.py` | Também `tela/logo.py`, `IDENTIDADE_VISUAL.md` e gerar o `GUIDE.html` de novo. |
| Mudar **como o app abre** | `main.py`, `abrir_laboratorio.bat` e `.streamlit/config.toml` | `tests/test_abrir_laboratorio.py` e `tests/test_servidor.py`. |

> [!WARNING]
> Se você esquecer um lugar, em geral um teste falha. Estes **nenhum teste cobra**, então confira na mão:
>
> - as listas de modelos em `README.md`, `docs/02_treinar.md` e `docs/04_preparacao.md`;
> - o aviso para modelos que usam distância, em `_avisar_texto_em_ordem()`;
> - a lista `COLUNAS_NUMERICAS`, que confere os números de um backup;
> - a informação nova aparecer em `tela/pagina_historico.py`.

## Onde tomar cuidado

Antes de mexer nestes pontos, leia a caixa correspondente.

> [!CAUTION]
> **Seus dados ficam em `dados/processados/`.** O banco `historico.db` e a pasta `modelos` andam juntos: copiar um sem o outro faz o modelo não bater com o experimento. Apagar a pasta não tem volta.

> [!CAUTION]
> **Abrir um modelo salvo executa código.** Por isso `carregar_modelo()` só abre arquivos que o próprio app gravou, conferidos pelo `.sha256`. Nunca aceite um arquivo de modelo enviado por alguém.

> [!CAUTION]
> **Banco de dados: coluna só se acrescenta.** Coluna nova entra em `COLUNAS_NOVAS`, com um valor padrão. Renomear ou apagar uma coluna quebra o histórico de quem já usa o app. Não ponha um campo novo em `CAMPOS_DESDE_A_076`: todos os experimentos antigos sumiriam da lista.

> [!CAUTION]
> **Um backup importado é dado de fora.** `_abrir_backup()` e `_json_valido()` recusam arquivos que quebrariam as páginas ou fariam o histórico inchar sem limite. Não afrouxe essas conferências para aceitar um arquivo estranho.

> [!WARNING]
> **Nomes que ficam guardados.** O nome de cada modelo, as escolhas de preparação (como `mediana` e `padronizar`), o modo da separação (`sorteio` e `tempo`) e o nome de cada parâmetro vão para o banco. Renomear um deles quebra a repetição dos experimentos antigos.

> [!WARNING]
> **A lógica do treino existe em dois lugares.** `motor/codigo_python.py` repete a leitura, a preparação, a separação e os modelos, para o script rodar fora do app. Se mudar um lado, mude o outro.

> [!WARNING]
> **O pacote do modelo salvo é um contrato.** O que `criar_pacote()` grava é o que `prever()` e `conferir_dono()` leem. Mudar um nome ali quebra os modelos já salvos.

> [!WARNING]
> **Os controles da tela têm chaves fixas.** `tela/repeticao.py` preenche os controles pelas chaves (como `modelo`, `semente` e `tamanho_teste`), e os testes também as usam.

> [!TIP]
> **Arquivos que parecem soltos, mas são conferidos:** os textos de `docs/` (opções, números e nomes), o `IDENTIDADE_VISUAL.md` (cores), o `GUIDE.html` (tem de estar em dia com este arquivo) e o `abrir_laboratorio.bat` (precisa da quebra de linha do Windows).

> [!TIP]
> **Regra da casa:** `motor/` não importa o Streamlit. Erro que a pessoa deve ler vira `ErroLaboratorio`, com uma mensagem que diz o que fazer.

## Receitas

Marque os itens enquanto faz. As marcações ficam só neste navegador.

### Como adicionar um modelo

- [ ] Em `motor/modelos.py`, crie a constante com o nome do modelo (ele fica guardado no histórico: escolha bem).
- [ ] No mesmo arquivo, acrescente os parâmetros em `PARAMETROS`, com `faixa_da_busca` nos que forem número.
- [ ] No mesmo arquivo, crie o modelo dentro de `criar_modelo()`.
- [ ] Em `motor/codigo_python.py`, ensine `_importacoes()` e `_argumentos_do_modelo()`.
- [ ] Crie a ficha em `docs/modelos/`, com a tabela dos parâmetros e a seção "Para estudar", com um link.
- [ ] Atualize a tabela de `docs/03_modelos_e_parametros.md`.
- [ ] Atualize as listas de modelos em `docs/02_treinar.md`, `docs/04_preparacao.md` e `README.md` (nenhum teste cobra).
- [ ] Se o modelo usa distância, como o KNN, inclua-o em `_avisar_texto_em_ordem()`.
- [ ] Rode os comandos abaixo e treine o modelo novo no app.

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest tests/test_treino.py tests/test_codigo_python.py tests/test_documentacao.py
uv run pytest
uv run laboratorio-ml
```

### Como adicionar um parâmetro a um modelo

- [ ] Em `motor/modelos.py`, acrescente a regra em `PARAMETROS` (com `faixa_da_busca` se for número).
- [ ] Passe o valor ao modelo em `criar_modelo()`.
- [ ] Em `motor/codigo_python.py`, inclua o argumento em `_argumentos_do_modelo()`.
- [ ] Lembre que experimentos antigos não têm esse parâmetro: quem lê o histórico precisa de um valor padrão.
- [ ] Se for na Árvore de decisão, veja `PARAMETROS_DA_ARVORE_PEQUENA` em `motor/reguas.py`: todo treino usa essa árvore como régua.
- [ ] Descreva o parâmetro na ficha do modelo em `docs/modelos/`.
- [ ] Rode os comandos abaixo.

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest tests/test_codigo_python.py tests/test_documentacao.py
uv run pytest
```

### Como guardar uma informação nova no histórico

- [ ] Em `motor/historico.py`, acrescente a coluna em `COLUNAS_NOVAS`, com um valor padrão.
- [ ] No mesmo arquivo, acrescente o nome em `CAMPOS_MEDIDOS`, a lista que `montar_registro()` usa.
- [ ] Se for lista ou dicionário, inclua em `COLUNAS_JSON`; se for lista, também em `FORMATO_JSON`.
- [ ] Se for número, inclua em `COLUNAS_NUMERICAS` (nenhum teste cobra).
- [ ] Calcule o valor em `motor/treino.py` e em `motor/busca.py`.
- [ ] Se o valor for diferente no treino e na busca, veja `tela/pagina_treinar.py` e `tela/busca_na_tela.py`.
- [ ] Mostre o valor em `tela/pagina_historico.py` (nenhum teste cobra).
- [ ] Diga em `tests/test_registro_do_historico.py` o que o treino e a busca gravam nela.
- [ ] Atualize `docs/06_historico_e_prever.md` e rode os comandos abaixo.

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest tests/test_registro_do_historico.py tests/test_historico.py
uv run pytest
```

### Como adicionar um gráfico

- [ ] Em `tela/graficos.py`, crie a função do gráfico com o enfeite `_no_formato_brasileiro`.
- [ ] Pegue as cores pelo papel, com `_escolher_cores()`, e nunca escreva um código de cor solto.
- [ ] Use `opacity=1` nas marcas e `_eixo_com_todos_os_nomes()` nos eixos de nomes.
- [ ] Mostre o gráfico na página certa de `tela/`.
- [ ] Se precisar de um dado novo, calcule em `motor/treino.py`.
- [ ] Explique o gráfico em `docs/05_notas_e_graficos.md`.
- [ ] Rode os comandos abaixo e olhe o gráfico nos temas claro e escuro.

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest tests/test_graficos.py
uv run pytest
uv run laboratorio-ml
```

## Onde olhar quando der erro

| Sintoma | Olhe primeiro |
|---|---|
| O CSV aparece com tudo numa coluna só | `detectar_separador_csv()` em `motor/dados.py`, e o separador escolhido na tela. |
| Coluna de números lida como texto | `detectar_decimal_csv()` e `ler_csv()` em `motor/dados.py`. |
| Data não reconhecida ou com dia e mês trocados | `ler_ordem_do_tempo()` em `motor/treino.py`. |
| "A classe só aparece 1 vez" ou "o teste ficou pequeno" | `validar_classes()` e `conferir_teste()` em `motor/treino.py`. |
| O KNN pede mais vizinhos do que há linhas | `validar_parametros()` em `motor/modelos.py`. |
| Aviso de que o modelo não convergiu | `traduzir_avisos()` em `motor/treino.py` e a escala na preparação. |
| Nota boa demais | Vazamento: `analisar_colunas()` em `motor/dados.py`. |
| Experimento sumiu do Histórico | `listar_experimentos()` em `motor/historico.py` (os de antes da 0.7.6 não aparecem). |
| Backup recusado | `_abrir_backup()` e `_json_valido()` em `motor/historico.py`. |
| Modelo salvo não abre | `carregar_modelo()` e `conferir_dono()` em `motor/modelos_salvos.py`. |
| "Repetir" não preenche algum controle | `tela/repeticao.py`. |
| O script baixado dá nota diferente do app | `motor/codigo_python.py` e `tests/test_codigo_python.py`. |
| Gráfico pula nomes ou corta legenda | `tela/graficos.py`. |
| Número com ponto em vez de vírgula | `tela/formato.py`. |
| Falha em `tests/test_documentacao.py` | Um texto de `docs/` ficou diferente do código. |
| Falha em `tests/test_identidade_visual.py` | Uma cor mudou e o `IDENTIDADE_VISUAL.md` não. |
| Falha em `tests/test_guia.py` | Atualize este arquivo e rode `uv run python scripts/build_guide.py`. |
| "Acesso negado" no `uv run` | O app está aberto: feche-o, ou rode `uv run --no-sync` seguido do comando. |
| O navegador não abre o app | `main.py` e o endereço mostrado na janela preta. |

### Glossário rápido

| Termo | O que quer dizer |
|---|---|
| Alvo | A coluna que o modelo tenta prever. |
| Treino e teste | O modelo aprende com o treino e é avaliado no teste, que ele não viu. |
| Vazamento | Uma coluna entrega a resposta, e a nota fica boa demais. |
| Sobreajuste | O modelo decora o treino e erra em dados novos. |
| Validação cruzada | Treinar várias vezes com divisões diferentes, para uma nota mais confiável. |
| Chute | Modelo que responde sempre a classe mais comum ou a média. Serve de régua. |
| Régua | Resposta simples usada para saber se o modelo vale a complicação. |
| Semente | Número que faz o sorteio se repetir igual. |
| Fluxo | A preparação e o modelo juntos, numa peça só. |
| Motor e tela | O motor faz as contas; a tela mostra. |
| Teste automático | Código que confere se outro código continua funcionando. |
| ruff | O fiscal que procura erros comuns e padroniza o código. |
