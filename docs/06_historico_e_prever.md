# Histórico e Prever

O **Histórico** guarda todo treino. **Prever** usa um modelo salvo em dados novos.

## Histórico

Todo treino e toda tentativa de busca ficam salvos em `dados/processados/historico.db`, no seu computador. Fechar o app não apaga nada.

### Tabela

Cada linha é um experimento: número, favorito, nome, data, dados, impressão, alvo, modelo, busca, etiquetas e as notas. O botão **Baixar tabela (CSV)** exporta a tabela, com a anotação, as réguas e o tempo de treino, para abrir no Excel.

**Filtros:** Dados, Tipo de problema, Modelo, Busca, Etiquetas e **Só favoritos**.

### Impressão digital dos dados

É um código de 8 letras calculado a partir dos nomes das colunas e dos valores. O mesmo arquivo dá sempre o mesmo código, mesmo com separadores diferentes.

Se o mesmo nome de dados aparece com códigos diferentes, o app avisa que eles "aparecem com conteúdos diferentes (coluna Impressão)". Significa que o arquivo mudou entre um experimento e outro. **Não compare** as notas deles.

### Comparar experimentos

1. Marque a caixa à esquerda de 2 ou mais linhas.
2. A seção **Comparar** mostra um gráfico da nota escolhida e uma tabela de configurações lado a lado, com as diferenças destacadas.

O app avisa se os dados, o alvo ou a impressão digital forem diferentes. Compare só experimentos com os mesmos dados e o mesmo alvo.

### Detalhes de um experimento

Escolha o **Número do experimento** para ver a configuração completa, as colunas usadas e as notas das réguas e da validação cruzada (se você a marcou). As notas do próprio modelo ficam na tabela do começo da página.

- **O que mais é guardado:** a resposta do chute, as notas das réguas, o tempo de treino e as **versões** do app e das bibliotecas. Experimentos feitos antes disso mostram **não guardado**.
- **Gráficos guardados:** a matriz de confusão e a importância das colunas aparecem sem treinar de novo. A matriz só é guardada com até 30 classes, e as tentativas de uma busca não guardam a importância (a busca ficaria lenta).
- **Ver como código Python:** um script que repete o experimento **fora do app**, só com pandas, scikit-learn e XGBoost, com comentários passo a passo. Ele lê um CSV: nos exemplos, baixe-o ali mesmo; com o seu arquivo, confira no começo do script o nome, o separador e o símbolo decimal. O resto da leitura é igual à do app (por exemplo, números com ponto de milhar, como `1.234,5`). No fim, ele mostra as notas ao lado das que o histórico guardou. A validação cruzada, a importância e as réguas ficam de fora.

- **Nome do experimento:** um nome fácil de reconhecer, de até 60 letras. Dá para escolher antes de treinar (campo **Nome do experimento (opcional)**, ao lado do botão Treinar) ou trocar aqui, junto de **Salvar anotações**. O nome aparece na lista, nas barras da comparação, no aviso de apagar e na escolha do modelo da página Prever. Sem nome, o experimento fica só com o número.
- **Suas anotações:** escreva o que aprendeu, adicione **etiquetas** (digite para criar uma nova) e marque **Favorito**. Clique em **Salvar anotações**.
- **Repetir este experimento:** volta à página de treino com tudo preenchido: **Exemplos** se os dados eram um exemplo, **Meu CSV** se eram um arquivo. Com um exemplo, o treino é igual. Com um CSV, o app pede que você envie o mesmo arquivo de novo (ele não guarda seus arquivos) e avisa se a impressão digital for diferente. Também avisa o que não deu para restaurar (um parâmetro que não existe mais, um valor que deixou de ser aceito) e se as versões das bibliotecas mudaram.
- **Apagar:** pede confirmação e diz o que será perdido: notas, parâmetros, anotação e etiquetas. **Não dá para desfazer.** Apaga também o modelo salvo desse experimento. Para apagar vários de uma vez, marque as linhas na tabela (caixinha à esquerda, em qualquer ordem) e use **Apagar marcados**: o aviso lista todos os que serão apagados.

Experimentos que usam exemplos que já saíram do laboratório (por exemplo, Breast cancer, Diabetes, Iris e Wine) continuam na lista, mas não podem ser repetidos.

### Backup do histórico

Abra **Backup do histórico**.

- **Baixar backup (.db):** baixa o histórico inteiro em um arquivo.
- **Juntar ao histórico:** envie um backup. O app **junta** os experimentos novos e pula os que já existem. Nunca apaga nem troca o que você tem.
  - Os números dos experimentos são refeitos para não bater com os atuais.
  - Dois experimentos são "o mesmo" quando têm a mesma data e hora, dados, modelo, parâmetros, semente e nota do teste.
  - Linhas com dados quebrados são ignoradas, e o app diz quantas.
  - Aceita backups de versões antigas do app.

**O backup não inclui os modelos salvos.** Juntar um backup muda os números dos experimentos, e cada modelo é ligado ao número do seu. Para levar os modelos junto, siga a parte abaixo.

**O backup leva alguns valores do seu CSV:** a regra da árvore pequena cita valores das colunas, como em `bairro é Jardins?`. Se os dados são pessoais, pense nisso antes de passar o arquivo para alguém.

Dica: faça um backup depois de uma sessão longa de testes e antes de atualizar o projeto.

### Mudar de computador ou de pasta com os modelos

1. Feche o app nos dois lugares.
2. Copie **juntos** o arquivo `historico.db` e a pasta `modelos`. Os dois ficam em `dados/processados/`.
3. Cole os dois na pasta `dados/processados/` do lugar novo, **antes de abrir o app lá** pela primeira vez. Se a pasta ainda não existe, crie.

Se o lugar novo já tem um histórico, colar o `historico.db` por cima **apaga o que estava lá**. Nesse caso, junte pelo backup e treine de novo os modelos de que precisa.

Se você copiar só a pasta `modelos`, o app não acha os experimentos dela. Ele muda o nome da pasta para `modelos_sem_historico_` mais a data, sem apagar nada. Para trazer os modelos de volta, feche o app, cole o `historico.db` certo e volte o nome da pasta para `modelos`.

## Prever

Usa um modelo salvo em um arquivo novo, sem o alvo.

### Salvar o modelo

Nas páginas **Exemplos** ou **Meu CSV**, depois de um treino, clique em **Salvar este modelo**. O modelo fica em `dados/processados/modelos/`, ligado ao número do experimento.

Depois de salvar, o app mostra o tamanho do arquivo (um Random Forest com muitos dados pode passar de 100 MB).

O app só abre modelos que ele mesmo salvou. Não aceita arquivos de modelo enviados, porque esses arquivos (formato `pickle`) podem executar código ao abrir. **Abra só modelos criados por você.**

Junto com cada modelo, o app grava uma **impressão digital** do arquivo (um código que muda se qualquer byte mudar). Antes de abrir, ele confere: se o arquivo foi alterado ou estragou, o app não abre. Isso protege contra erros e trocas por engano, mas não contra alguém que tenha acesso à sua pasta e troque o arquivo e a impressão juntos. Modelos salvos antes dessa conferência continuam abrindo, com um aviso.

Ele também confere se o modelo é mesmo do experimento escolhido. Se não for, avisa e não prevê.

### Usar o modelo

1. Abra **Prever** e escolha o **Modelo**. A página mostra o que ele prevê e as **colunas que o arquivo novo precisa ter**.
2. Envie o CSV. O separador e o símbolo decimal começam em **Automático** (o app descobre sozinho); se a tabela sair errada, escolha o formato certo.
3. Clique em **Prever**.
4. A tela mostra as primeiras 200 linhas. **Baixar previsões (CSV)** traz todas.

O arquivo baixado tem todas as suas colunas mais:

| Coluna nova | Quando | O que tem |
|---|---|---|
| `previsao` | Sempre | A categoria (classificação) ou o número (regressão). |
| `probabilidade` | Só na classificação | A probabilidade estimada da classe escolhida (0 a 1). Não é calibrada: 0,8 não quer dizer que o modelo acerta 80% das vezes. |
| `aviso` | Só quando alguma linha tem dado estranho | O que está fora do que o modelo viu no treino, por exemplo `bairro: categoria nova "Lapa"` ou `area = 20000, fora do que o modelo viu (40 a 200)`. Em colunas com casas decimais os números levam ponto de milhar (`renda = 250.000, fora do que o modelo viu (1.200,5 a 98.000)`); em colunas só de inteiros, como um ano, não. Se uma linha tem mais de um aviso, a coluna fica larga o bastante para a frase inteira, e a tabela rola para o lado. Fica vazia nas linhas normais. |

Se o seu arquivo já tem uma coluna `previsao` (ou `aviso`), a nova se chama `previsao_modelo` (ou `aviso_modelo`).

### Dados que o modelo nunca viu

O modelo responde mesmo quando o dado é muito diferente do treino, e a resposta parece tão certa quanto as outras. Por isso o app guarda, junto com o modelo, as categorias e a faixa de cada coluna de números do **treino**. Na hora de prever, ele avisa na tela quantas linhas têm algo fora disso. A previsão sai mesmo assim, mas confira essas linhas antes de usar.

Modelos salvos antes dessa checagem não têm essa informação: a página avisa, e é só treinar e salvar de novo.

### Apagar só o modelo salvo

Na página **Prever**, abaixo da escolha do modelo, aparece o **tamanho do arquivo** e o botão **Apagar este modelo salvo**. Ele pede confirmação e apaga só o arquivo do modelo: o experimento, as notas e as anotações continuam no Histórico. Serve para liberar espaço, ou para tirar um arquivo estragado (que dá o erro "Não consegui abrir o modelo salvo"). Para ter o modelo de novo, use **Repetir este experimento**, treine e clique em **Salvar este modelo**.

Apagar o experimento inteiro no Histórico também apaga o modelo dele.

### O que o arquivo novo pode e não pode ter

| Situação | O que acontece |
|---|---|
| Colunas a mais | Ignoradas, e voltam no arquivo de saída. |
| Ordem das colunas diferente | Sem problema. |
| Falta uma coluna do treino | Erro que lista as colunas que faltam. |
| Uma coluna de números chega como texto | Erro que diz a coluna e mostra um exemplo. Confira o símbolo decimal. |
| Valores vazios | Preenchidos como no treino. |
| Categoria nova em uma coluna de texto | Aceita, com aviso: o modelo nunca viu, então a previsão tem muito menos base. |
| Número fora da faixa do treino | Aceito, com aviso: o modelo está chutando além do que viu. |
| Códigos numéricos onde o treino tinha texto | Lidos como texto, do jeito que estão no arquivo (`01` não vira `1`). Se não baterem, aparece o aviso de categoria nova. |
| Arquivo sem linhas | Erro. |

### Aviso de versão

Junto com o modelo, o app guarda as versões das bibliotecas (scikit-learn, XGBoost, pandas, numpy e Python). Se alguma mudou desde então, aparece um aviso com a lista. No scikit-learn qualquer mudança conta; nas outras, só quando muda a primeira ou a segunda parte do número (por exemplo, 3.4 para 3.5). Se algo parecer estranho, treine e salve de novo.
