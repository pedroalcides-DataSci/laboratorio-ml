# Laboratório de Machine Learning

![Logo do laboratório: um frasco com três cubos de dados](docs/imagens/logo.svg)

Um lugar para estudar, treinar e comparar modelos de aprendizado de máquina (Random Forest, XGBoost, árvore de decisão, linear, KNN) no seu computador.

## Como instalar (Windows), passo a passo

Feito para **Windows 10 ou 11**. No Mac não funciona com a versão atual, porque o pacote do XGBoost usado aqui não existe para Mac.

**O que você precisa:** internet e cerca de 1 a 2 GB de espaço livre. **Não** precisa ter Python instalado nem conta no GitHub: o programa **uv** (passo 1) baixa o Python e todas as bibliotecas sozinho.

**Em resumo:** você instala o uv uma vez, baixa o projeto pelo GitHub e abre o laboratório com dois cliques.

### Passo 1. Instalar o uv

É a única parte que usa o PowerShell, a janela de comandos do Windows.

1. Aperte a tecla **Windows**, digite `PowerShell` e aperte **Enter**. Não precisa abrir "como administrador".
2. Copie o comando abaixo, cole na janela com **Ctrl+V** (ou com o botão direito do mouse) e aperte **Enter**:

```powershell
winget install --id=astral-sh.uv -e
```

**O que acontece:** o Windows baixa e instala o uv. Se aparecer uma pergunta sobre termos de uso, digite `S` (ou `Y`) e aperte Enter.

3. **Feche a janela do PowerShell e abra outra.** Sem isso, o Windows ainda não conhece o comando `uv`. Na janela nova, confira:

```powershell
uv --version
```

**Deu certo se** aparecer algo como `uv 0.13.14 (...)`. Pode fechar o PowerShell. Se aparecer "o termo 'uv' não é reconhecido", feche e abra o PowerShell mais uma vez.

> **Se o `winget` não for reconhecido** (acontece em alguns Windows 10 antigos), use o instalador oficial do uv, que não precisa do winget. Cole, aperte Enter, e depois feche e abra o PowerShell:
>
> ```powershell
> powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
> ```

### Passo 2. Baixar o projeto pelo GitHub

1. No alto desta página do GitHub, clique no botão verde **Code** e em **Download ZIP**.
2. Abra a pasta **Downloads**, clique com o **botão direito** no arquivo `laboratorio-ml-master` e escolha **Extrair tudo**.
3. Escolha onde guardar (por exemplo, em **Documentos**) e clique em **Extrair**.
4. Abra a pasta extraída até ver o arquivo `pyproject.toml`. **Esta é a pasta do projeto.** Se dentro da pasta só houver outra com o mesmo nome, entre nela: o Windows costuma criar uma dentro da outra.

Depois de extrair, pode apagar o arquivo ZIP (o que tem um zíper no ícone).

### Passo 3. Abrir o laboratório com dois cliques

Na pasta do projeto, dê **dois cliques** em `abrir_laboratorio.bat`. O Windows costuma esconder o final do nome, então ele pode aparecer só como `abrir_laboratorio`.

O Windows pode avisar que o arquivo veio da internet, porque você acabou de baixá-lo. Se baixou por esta página (passo 2), confirme que quer abrir.

**O que acontece na primeira vez** (demora **alguns minutos**, e precisa de internet):

1. abre uma janela de texto, e o uv baixa o **Python 3.14**, se você ainda não tiver;
2. ele cria uma pasta `.venv` dentro do projeto e baixa as bibliotecas (pandas, scikit-learn, XGBoost, Streamlit e Altair). Aparecem várias linhas de texto, e é normal;
3. abre o seu **navegador** na página `http://localhost:8501`: é o laboratório.

Deixe a janela de texto **aberta** enquanto usa o laboratório: ela é o "motor" do programa. Se o navegador não abrir sozinho, copie `http://localhost:8501` para a barra de endereços dele. Se essa porta já estiver em uso, a janela mostra o endereço certo (por exemplo, `8502`).

### Passo 4. Fazer o primeiro teste

No navegador:

1. no menu à esquerda, fique em **Exemplos**;
2. escolha uma base pronta (por exemplo, "Calote no crédito");
3. role a página até o fim e clique em **Treinar**;
4. veja as notas, a matriz de confusão e os outros gráficos.

Pronto: o laboratório está funcionando. Para saber o que cada parte faz, abra a página **Documentação** no menu.

O visual tem **tema claro e escuro**. Para trocar, clique no menu **⋮** (canto de cima, à direita) e escolha **Light** (claro), **Dark** (escuro) ou **System** (segue o do seu Windows).

### Passo 5. Fechar o laboratório

Feche a janela de texto. A página do navegador para de funcionar, e pode ser fechada também. O que você treinou continua salvo.

### Nos próximos dias: abrir de novo

Você **não** repete a instalação: dê dois cliques em `abrir_laboratorio.bat` de novo. Agora leva só alguns segundos, porque tudo já foi baixado.

**Para abrir pela área de trabalho:** clique com o botão direito em `abrir_laboratorio.bat`, escolha **Enviar para** e **Área de trabalho (criar atalho)**. No Windows 11, clique antes em **Mostrar mais opções**. Não arraste o arquivo para fora da pasta: ele só funciona ao lado do resto do projeto.

### Outras formas de abrir

Para quem prefere o terminal. As duas fazem o mesmo que os dois cliques, e também precisam do uv (passo 1).

#### Pelo terminal, com o caminho da pasta

Depois de baixar e extrair o projeto (passo 2):

1. no **Explorador de Arquivos**, ache a pasta do projeto, a que tem o arquivo `pyproject.toml` **direto dentro dela**;
2. segure a tecla **Shift**, clique com o **botão direito** na pasta e escolha **Copiar como caminho**;
3. no PowerShell, digite `cd`, um espaço, cole (Ctrl+V) e aperte **Enter**. O caminho já vem entre aspas, e a linha fica parecida com esta (no seu computador, o nome de usuário é outro):

```powershell
cd "C:\Users\SeuNome\Documents\laboratorio-ml-master"
```

4. abra o laboratório:

```powershell
uv run laboratorio-ml
```

Para encerrar, volte à janela e aperte **Ctrl+C**. Aparece "Laboratório encerrado."

#### Tudo pelo PowerShell, sem usar o navegador para baixar

O bloco abaixo vai para a pasta **Documentos**, baixa o projeto, extrai, apaga o ZIP, que não serve mais, e entra na pasta do projeto:

```powershell
cd ([Environment]::GetFolderPath("MyDocuments"))
Invoke-WebRequest -Uri "https://github.com/pedroalcides-DataSci/laboratorio-ml/archive/refs/heads/master.zip" -OutFile "laboratorio-ml.zip"
Expand-Archive -Path "laboratorio-ml.zip" -DestinationPath "."
Remove-Item "laboratorio-ml.zip"
cd "laboratorio-ml-master"
```

Confira com o comando `dir`: a lista precisa mostrar `pyproject.toml`. Depois, abra o laboratório:

```powershell
uv run laboratorio-ml
```

Nos próximos dias, não repita o bloco: use os dois cliques ou o caminho da pasta.

### Onde ficam os seus dados

Tudo o que você faz fica **só no seu computador**, dentro da pasta do projeto, em `dados`: o histórico de experimentos (`dados\processados\historico.db`) e os modelos salvos (`dados\processados\modelos`). Antes de apagar a pasta do projeto, baixe o histórico na página **Histórico**, em "Backup do histórico". Para guardar também os modelos, copie **juntos** o arquivo `historico.db` e a pasta `modelos`, com o app fechado. No lugar novo, cole os dois antes de abrir o app pela primeira vez.

### Se algo der errado

| O que aparece | O que fazer |
|---|---|
| A janela diz que não achou o uv | Faça o passo 1. Se acabou de instalar, reinicie o computador e tente de novo. |
| A janela diz que não achou o resto do projeto | Você abriu o arquivo de dentro do ZIP, ou fora da pasta. Extraia o ZIP (passo 2) e abra o arquivo que está na pasta extraída. |
| `uv` não é reconhecido | Feche o PowerShell e abra de novo. Se continuar, repita o passo 1. |
| `winget` não é reconhecido | Use o instalador oficial do uv (a caixa no fim do passo 1). |
| Aparecem duas pastas parecidas, ou uma dentro da outra | A certa é a que tem o `pyproject.toml` direto dentro. A que tem um zíper no ícone é o arquivo ZIP, e pode ser apagada. |
| Vários erros em vermelho dizendo que o arquivo "já existe" | O projeto já tinha sido extraído, e nada foi trocado. Siga em frente: abra com dois cliques (passo 3). |
| `uv run` diz que não encontra o projeto | Você não está na pasta certa. Rode `dir`: precisa listar `pyproject.toml`. Entre nela com o caminho da pasta (em "Outras formas de abrir"). |
| Erro de rede ou de download | Confira a internet e abra o laboratório de novo: ele aproveita o que já foi baixado. Em rede de empresa ou escola, o acesso a `github.com` e `pypi.org` pode estar bloqueado. |
| O navegador não abriu | Abra `http://localhost:8501` (ou o endereço que a janela mostrar). |
| Quer desinstalar | Apague a pasta `laboratorio-ml-master` (se quiser guardar o histórico e os modelos, veja antes "Onde ficam os seus dados"). Para tirar também o uv: `winget uninstall --id=astral-sh.uv`. |

## O que dá para fazer

- **Exemplos** e **Meu CSV:** duas páginas de treino iguais, que mudam só a origem dos dados. Em **Exemplos**, escolha uma base pronta (cinco bases inventadas, com defeitos de dados reais: demanda de uma loja, falha de máquinas, calote no crédito, preço de imóveis e demanda de sorvete; cada uma vem com uma descrição curta). Em **Meu CSV**, envie o seu arquivo. Nas duas, ajuste os parâmetros e veja as notas no treino e no teste.
  - **Chute:** todo treino também treina um modelo "bobo" (a classe mais comum, ou a média), diz o que ele respondeu e mostra a diferença. Se o seu modelo não passa dele, ainda não aprendeu nada.
  - **Réguas:** uma tabela compara o modelo com o chute e com uma árvore de no máximo 3 perguntas, escrita em português. Se o modelo quase não passa dela, o app avisa que talvez não valha a complicação. Em "Pelo tempo" com regressão, há também o chute só das linhas mais recentes.
  - **Validação cruzada:** marque a caixa para treinar várias vezes com divisões diferentes e ver a nota como média ± variação. É mais lento, mas mais confiável com poucos dados.
  - **Separar pelo tempo:** por padrão o app sorteia as linhas para o treino e o teste. Se os dados seguem o tempo (vendas por dia, por exemplo), escolha "Pelo tempo": o modelo treina com o começo e é testado nas linhas mais recentes, usando a ordem do arquivo ou uma coluna de data. A validação cruzada e a busca andam em janelas no tempo.
  - **Explorar os dados:** antes de treinar, veja o resumo de cada coluna (tipo, vazios, mínimo e máximo), o gráfico de uma coluna e quais colunas andam juntas (correlação). Com classificação, o app avisa se as classes são muito desiguais (nesse caso a acurácia engana, olhe o F1).
  - **Preparação dos dados:** escolha como tratar números vazios, a escala dos números e os textos. Cada treino guarda a escolha, e repetir um experimento antigo usa a preparação que ele usou.
  - **Modelos:** Random Forest, XGBoost, árvore de decisão, linear (logística ou Ridge) e KNN (vizinhos mais próximos), além do chute.
  - **Gráficos:** matriz de confusão, importância das colunas (por embaralhamento: quanto a nota cai quando uma coluna é embaralhada, igual para todos os modelos) e curva ROC na classificação. Se o modelo não terminar de se ajustar, aparece um aviso.
  - **Busca de parâmetros:** escolha "Busca de parâmetros", marque quais parâmetros variar e a faixa de cada um. O app testa todas as combinações (no máximo 30) e mostra um ranking e um gráfico. A escolha usa validação cruzada só nos dados de treino; a nota do teste fica guardada só para conferir (escolher olhando o teste faria o teste "viciar"). Cada tentativa vira um experimento no histórico, com o número da busca.
  - **Curva de aprendizado:** depois de um treino, o botão "Calcular curva de aprendizado" mostra a nota com 20%, 40%... 100% dos dados. Serve para saber se o modelo decorou os exemplos ou se mais dados ajudariam. É lenta, por isso só calcula quando você pedir.
  - **Sem vazamento:** o alvo nunca entra nas colunas do treino. Colunas que parecem uma cópia dele (quase a mesma coisa em outra forma, como `nota` e `nota_x10`) ficam de fora por padrão, e aparece um aviso se você as escolher.
  - **Nome da coluna a prever nos exemplos:** cada exemplo tem uma última coluna com nome próprio (`demanda`, `situacao`, `pagamento`, `preco_mil`, `vendas`), e não mais uma coluna chamada `alvo`, que parecia uma variável comum.
- **Salvar e usar o modelo:** no resultado de um treino, "Salvar este modelo" guarda o modelo em `dados/processados/modelos/`. Na página **Prever** você escolhe um modelo salvo, envia um CSV novo com as mesmas colunas e baixa o CSV com a coluna `previsao`. O app só abre modelos que ele mesmo salvou, nunca um arquivo de modelo enviado por alguém, porque esses arquivos podem executar código.
- **Histórico:** veja todos os treinos já feitos, com notas e parâmetros. Eles ficam em `dados/processados/historico.db`, só no seu computador.
  - **Filtro "Busca":** mostra só os treinos únicos ou só as tentativas de uma busca.
  - **Comparar:** marque 2 ou mais linhas da tabela para ver um gráfico das notas e as escolhas lado a lado (o que difere fica destacado).
  - **Repetir:** o botão "Repetir este experimento" volta para a página certa (Exemplos ou Meu CSV) com tudo preenchido. Se os dados eram um CSV, é preciso enviar o arquivo de novo.
  - **Nome e anotações:** dê um nome a cada experimento (antes de treinar ou depois, no Histórico) e, em cada um, escreva uma anotação, crie etiquetas, marque como favorito e filtre por elas. Para apagar há uma confirmação que diz o que será perdido, e dá para marcar várias linhas da tabela e apagar todas de uma vez ("Apagar marcados").
  - **Rever sem treinar:** cada experimento guarda a matriz de confusão, a importância das colunas, o tempo de treino e as versões das bibliotecas.
  - **Ver como código Python:** um script que repete o experimento fora do app, só com pandas, scikit-learn e XGBoost, para estudar ou levar para outro projeto.
  - **Backup:** em "Backup do histórico" você baixa o histórico inteiro (arquivo `.db`) e pode enviar um backup depois. O envio só junta: não apaga nem troca nada, e pula o que já existe.
  - **Baixar:** exporta a tabela em CSV (abre direto no Excel em português).
- **Documentação:** a página **Documentação** do menu explica como usar cada ferramenta, traz um roteiro de treino para cada exemplo, diz o que cada parâmetro faz, mostra as boas práticas e o formato dos dados de cada tela e lista as limitações do app. O botão **Documentação em nova aba**, no menu lateral, abre essa página sem você sair do treino. Os textos ficam em `docs/` (um arquivo `.md` por aba, e as fichas dos modelos em `docs/modelos/`).

O CSV enviado é usado só na memória. O histórico guarda apenas o nome do arquivo, uma "impressão digital" dele (um código curto que muda se o conteúdo mudar), os nomes das colunas e das classes, os resultados (notas, réguas, matriz de confusão, importância) e as versões das bibliotecas.

**Atenção:** a regra da árvore pequena guarda também **alguns valores do seu CSV**, como em `bairro é Jardins?` ou `area_m2 até 72,5?`, e eles vão junto no backup. Se os seus dados são pessoais, pense nisso antes de passar o backup para alguém.

## Como o código se divide

| Pasta | O que tem |
|---|---|
| `src/laboratorio_ml/motor/` | Back-end: dados, modelos, treino e histórico. Não usa o Streamlit. |
| `src/laboratorio_ml/tela/` | Front-end: as páginas e os gráficos, feitos com Streamlit. |
| `tests/` | Testes do motor e da tela. |

### Onde mexer

Os caminhos abaixo ficam dentro de `src/laboratorio_ml/`, menos `docs/`, `tests/` e o `README.md`.

| O que você quer fazer | Arquivos que mudam |
|---|---|
| **Um modelo novo** | `motor/modelos.py` (o nome, `PARAMETROS` e `criar_modelo`), `motor/codigo_python.py` (`_importacoes` e `_argumentos_do_modelo`), uma ficha nova em `docs/modelos/`, a tabela de `docs/03_modelos_e_parametros.md` e as listas de modelos em `docs/02_treinar.md`, `docs/04_preparacao.md` e neste `README.md` (no começo e em "O que dá para fazer"). Se o modelo usa distância, como o KNN, também `tela/pagina_treinar.py` (`_avisar_texto_em_ordem`). |
| **Um parâmetro novo em um modelo** | `motor/modelos.py` (`PARAMETROS`, com a `faixa_da_busca` se for um número, e `criar_modelo`), `motor/codigo_python.py` (`_argumentos_do_modelo`) e a ficha do modelo em `docs/modelos/`. Se for na Árvore de decisão, também `motor/reguas.py` (`PARAMETROS_DA_ARVORE_PEQUENA`): todo treino usa essa árvore como régua. A tela, a busca e o histórico se ajustam sozinhos. |
| **Uma informação nova no histórico** | Sempre: `motor/historico.py` (`COLUNAS_NOVAS` e `CAMPOS_MEDIDOS`, a lista que `montar_registro` usa; se for lista ou dicionário, `COLUNAS_JSON`; se for lista, também `FORMATO_JSON`; se for número, `COLUNAS_NUMERICAS`), `motor/treino.py` e `motor/busca.py` (onde ela é calculada), `tela/pagina_historico.py` (onde ela aparece) e `tests/test_registro_do_historico.py`. Às vezes: `tela/pagina_treinar.py` e `tela/busca_na_tela.py` (se ela for diferente no treino e na busca), `tela/formato.py` e `docs/06_historico_e_prever.md`. |
| **Um gráfico novo** | `tela/graficos.py`, a página que mostra o gráfico e `docs/05_notas_e_graficos.md`. Se ele precisar de um dado novo, também `motor/treino.py`. |

Se você esquecer um lugar, em geral um teste falha. Estes **nenhum teste cobra**, então confira você mesmo:

- as listas de modelos deste `README.md`, de `docs/02_treinar.md` e de `docs/04_preparacao.md`;
- o aviso para modelos que usam distância (`_avisar_texto_em_ordem`);
- `COLUNAS_NUMERICAS`, que confere os números de um backup;
- a informação nova aparecer em `tela/pagina_historico.py`.

## Fiscais de qualidade

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest
```

O `ruff check` também reclama de função com mais de 50 comandos (regra `PLR0915`): divida em funções menores, no mesmo arquivo.

A suíte inteira leva cerca de 6 minutos. No dia a dia, dá para rodar só os testes rápidos (cerca de 2 minutos), que pulam as telas:

```powershell
uv run pytest --ignore=tests/test_tela.py
```

Antes de cada commit, rode a suíte inteira. A cada envio (`git push`), o GitHub roda os mesmos fiscais e testes num Windows limpo: o resultado aparece na aba **Actions** do repositório.

## Identidade visual

O visual "Pergaminho e âmbar" (cores, letras, gráficos e jeito de escrever na tela) está descrito em [IDENTIDADE_VISUAL.md](IDENTIDADE_VISUAL.md), com blocos prontos para reproduzir o mesmo visual em outro app.

## Autor e licença

Criado por **Pedro Alcides** ([pedroalcides-DataSci](https://github.com/pedroalcides-DataSci)).

Licença [MIT](LICENSE): você pode usar, alterar e repassar, desde que mantenha o aviso de autoria.
