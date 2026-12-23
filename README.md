# Laboratório de Machine Learning

Um lugar para estudar, treinar e comparar modelos de aprendizado de máquina (Random Forest, XGBoost, árvore de decisão, linear, KNN) no seu computador.

## Como instalar (Windows)

1. Instale o **uv**, o programa que baixa o Python e as bibliotecas do projeto. No PowerShell:

   ```powershell
   winget install --id=astral-sh.uv -e
   ```

   Depois, feche e abra o PowerShell. Outras formas de instalar: <https://docs.astral.sh/uv/getting-started/installation/>.
2. Nesta página do GitHub, clique em **Code** e em **Download ZIP**, e extraia o arquivo.
3. Abra o PowerShell dentro da pasta extraída e rode o comando abaixo. Na primeira vez, ele baixa o que falta (precisa de internet e demora alguns minutos).

Feito para Windows. No Mac não funciona com a versão atual, porque o pacote do XGBoost usado aqui não existe para Mac.

## Como rodar

```powershell
uv run laboratorio-ml
```

A tela abre no navegador. Para fechar, aperte `Ctrl+C` no terminal.

O visual tem **tema claro e escuro**. Para trocar, clique no menu **⋮** (canto de cima, à direita), em **Settings**, e escolha o tema (ou deixe seguir o do seu Windows).

## O que dá para fazer

- **Exemplos** e **Meu CSV:** duas páginas de treino iguais, que mudam só a origem dos dados. Em **Exemplos**, escolha uma base pronta (cinco bases inventadas, com defeitos de dados reais: demanda de uma loja, falha de máquinas, calote no crédito, preço de imóveis e demanda de sorvete; cada uma vem com uma descrição curta). Em **Meu CSV**, envie o seu arquivo. Nas duas, ajuste os parâmetros e veja as notas no treino e no teste.
  - **Chute:** todo treino também treina um modelo "bobo" (a classe mais comum, ou a média) e mostra a diferença. Se o seu modelo não passa dele, ainda não aprendeu nada.
  - **Validação cruzada:** marque a caixa para treinar várias vezes com divisões diferentes e ver a nota como média ± variação. É mais lento, mas mais confiável com poucos dados.
  - **Explorar os dados:** antes de treinar, veja o resumo de cada coluna (tipo, vazios, mínimo e máximo), o gráfico de uma coluna e quais colunas andam juntas (correlação). Com classificação, o app avisa se as classes são muito desiguais (nesse caso a acurácia engana, olhe o F1).
  - **Preparação dos dados:** escolha como tratar números vazios, a escala dos números e os textos. Cada treino guarda a escolha, e repetir um experimento antigo usa a preparação que ele usou.
  - **Modelos:** Random Forest, XGBoost, árvore de decisão, linear (logística ou Ridge) e KNN (vizinhos mais próximos), além do chute.
  - **Gráficos:** matriz de confusão, importância das colunas (por embaralhamento: quanto a nota cai quando uma coluna é embaralhada, igual para todos os modelos) e curva ROC na classificação. Se o modelo não terminar de se ajustar, aparece um aviso.
  - **Busca de parâmetros:** escolha "Busca de parâmetros", marque quais parâmetros variar e a faixa de cada um. O app testa todas as combinações (no máximo 30) e mostra um ranking e um gráfico. A escolha usa validação cruzada só nos dados de treino; a nota do teste fica guardada só para conferir (escolher olhando o teste faria o teste "viciar"). Cada tentativa vira um experimento no histórico, com o número da busca.
  - **Curva de aprendizado:** depois de um treino, o botão "Calcular curva de aprendizado" mostra a nota com 20%, 40%... 100% dos dados. Serve para saber se o modelo decorou os exemplos ou se mais dados ajudariam. É lenta, por isso só calcula quando você pedir.
  - **Documentação:** a página **Documentação** do menu explica como usar cada ferramenta, o que cada parâmetro faz, as boas práticas e o formato dos dados de cada tela. Os textos ficam em `docs/` (um arquivo `.md` por aba).
  - **Sem vazamento:** o alvo nunca entra nas colunas do treino. Colunas que parecem uma cópia dele (quase a mesma coisa em outra forma, como `nota` e `nota_x10`) ficam de fora por padrão, e aparece um aviso se você as escolher.
  - **Nome da coluna a prever nos exemplos:** cada exemplo tem uma última coluna com nome próprio (`demanda`, `situacao`, `pagamento`, `preco_mil`, `vendas`), e não mais uma coluna chamada `alvo`, que parecia uma variável comum. Experimentos antigos que citam `alvo` continuam abrindo e podem ser repetidos.
  - **Salvar e usar o modelo:** no resultado de um treino, "Salvar este modelo" guarda o modelo em `dados/processados/modelos/`. Na página **Prever** você escolhe um modelo salvo, envia um CSV novo com as mesmas colunas e baixa o CSV com a coluna `previsao`. O app só abre modelos que ele mesmo salvou, nunca um arquivo de modelo enviado por alguém, porque esses arquivos podem executar código.
- **Histórico:** veja todos os treinos já feitos, com notas e parâmetros. Eles ficam em `dados/processados/historico.db`, só no seu computador.
  - **Filtro "Busca":** mostra só os treinos únicos ou só as tentativas de uma busca.
  - **Comparar:** marque 2 ou mais linhas da tabela para ver um gráfico das notas e as escolhas lado a lado (o que difere fica destacado).
  - **Repetir:** o botão "Repetir este experimento" volta para a página certa (Exemplos ou Meu CSV) com tudo preenchido. Se os dados eram um CSV, é preciso enviar o arquivo de novo.
  - **Nome e anotações:** dê um nome a cada experimento (antes de treinar ou depois, no Histórico) e, em cada um, escreva uma anotação, crie etiquetas, marque como favorito e filtre por elas. Para apagar há uma confirmação que diz o que será perdido, e dá para marcar várias linhas da tabela e apagar todas de uma vez ("Apagar marcados").
  - **Backup:** em "Backup do histórico" você baixa o histórico inteiro (arquivo `.db`) e pode enviar um backup depois. O envio só junta: não apaga nem troca nada, e pula o que já existe.
  - **Baixar:** exporta a tabela em CSV (abre direto no Excel em português).

O CSV enviado é usado só na memória. O histórico guarda apenas o nome do arquivo, uma "impressão digital" dele (um código curto que muda se o conteúdo mudar), os nomes das colunas e as notas.

## Como o código se divide

| Pasta | O que tem |
|---|---|
| `src/laboratorio_ml/motor/` | Back-end: dados, modelos, treino e histórico. Não usa o Streamlit. |
| `src/laboratorio_ml/tela/` | Front-end: as páginas e os gráficos, feitos com Streamlit. |
| `tests/` | Testes do motor e da tela. |

## Fiscais de qualidade

```powershell
uv run ruff check .
uv run ruff format .
uv run pytest
```

## Autor e licença

Criado por **Pedro Alcides** ([pedroalcides-DataSci](https://github.com/pedroalcides-DataSci)).

Licença [MIT](LICENSE): você pode usar, alterar e repassar, desde que mantenha o aviso de autoria.
