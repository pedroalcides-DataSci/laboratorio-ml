# Formato dos dados

O que enviar em cada tela. Em todos os casos os dados são uma **tabela**: uma linha por exemplo e uma coluna por informação.

## Regras gerais do CSV

| Item | Regra |
|---|---|
| **Primeira linha** | Os nomes das colunas. |
| **Linhas** | Cada linha é um exemplo (um dia, um cliente, uma venda). |
| **Separador** | `;` (ponto e vírgula), `,` (vírgula) ou tabulação. O app descobre sozinho (**Automático**), e você pode escolher na mão. |
| **Símbolo decimal** | Vírgula (`1,5`) ou ponto (`1.5`). Também **Automático**. Precisa ser diferente do separador, a não ser que os números estejam entre aspas (`"0,5"`). |
| **Codificação** | UTF-8, o padrão do Excel no Windows ou o "Texto Unicode" dele (UTF-16). O app descobre sozinho. |
| **Tamanho mínimo** | 2 colunas e 10 linhas com o alvo preenchido. |
| **Nomes das colunas** | Curtos e sem repetição. Evite acentos se puder. Espaços no começo e no fim são tirados; nomes repetidos ganham `.1`, `.2`; um nome só com espaços vira `coluna_2` (a posição dela). |
| **Valores vazios** | Deixe a célula vazia. Textos como `NA`, `N/A`, `None` e `null` também são lidos como vazio (o app avisa). Já `-` ou `sem dados` fazem a coluna virar texto. |
| **Números** | Sem unidade e sem símbolo: `12,5`, e não `R$ 12,50` nem `12,5 kg`. De preferência sem separador de milhar. Com o símbolo decimal **vírgula**, `1.234,5` e `1.234` são lidos como 1234,5 e 1234, e o app avisa. Com o símbolo decimal **ponto**, `1.234` é um número com casas (um vírgula 234). |
| **Uma informação por célula** | Não junte duas coisas na mesma célula (como `SP-12`). |

Uma primeira linha `sep=;`, que alguns programas gravam para o Excel, é ignorada.

Uma aspa (`"`) que abre e não fecha junta várias linhas numa célula só. O app avisa quando parece que isso aconteceu.

Separadores sobrando no fim das linhas (`1;2;`) são ignorados, com aviso, também quando sobram na primeira linha. Se as linhas têm mais valores do que há nomes na primeira linha, o app não lê e explica.

Quando a leitura muda alguma coisa (textos virando vazio, nomes repetidos ou com espaços, números com milhar), o app mostra a lista do que mudou.

O app olha só as primeiras linhas para descobrir o formato. Se mesmo assim ele mostrar uma coluna só, o separador está errado. Se números aparecerem como texto, o símbolo decimal está errado. Nos dois casos, escolha o certo nas caixas.

### Exemplo de CSV correto (separador `;`, decimal `,`)

```
dia_da_semana;promocao;preco_relativo;clientes_mil;demanda
sexta;1;0,95;12,4;alta
domingo;0;1,10;;baixa
terça;0;1,03;8,9;baixa
```

A segunda linha tem `clientes_mil` vazio. Isso é permitido em colunas de números: o app preenche.

## Para treinar: classificação

Prevê uma categoria.

- **Alvo:** texto (`alta`, `baixa`) ou poucos números inteiros (`0`, `1`, `2`).
- **Mínimo:** 2 classes, com pelo menos **2 exemplos de cada**. Com tão poucos, a classe raramente cai no teste. O ideal é 20 ou mais por classe.
- **Teste com espaço:** o teste precisa conter todas as classes. Se uma classe rara não caiu no teste, o app **não treina** e explica: aumente a parte usada no teste, junte as classes raras ou use mais dados. Se a classe caiu com poucas linhas (menos de 5), o app avisa que a Precisão e o Recall dela oscilam muito.
- **Classes desiguais:** é normal ter mais exemplos de uma classe. Olhe o F1.
- **Valores escritos de formas diferentes** (`Sim`, `sim`, `SIM`) viram classes diferentes. Padronize antes de enviar.

## Para treinar: regressão

Prevê um número.

- **Alvo:** coluna de números. Texto no alvo dá erro.
- **Valores extremos:** poucos valores enormes puxam o RMSE e o R². Confira o histograma em **Explorar os dados**.
- **Mínimo prático:** várias dezenas de linhas, e mais se houver muitas colunas. Com menos de 5 linhas no teste o app avisa que as notas oscilam muito, e com 1 linha ele não treina (o R² não existe).
- **Alvo que não varia** (todas as linhas com o mesmo valor): o app não treina, porque não há o que prever.

## Colunas que ajudam o modelo (as entradas)

| Tipo de coluna | Como o app trata | Boa prática |
|---|---|---|
| **Número** (`temperatura`) | Usa como está, com a escala escolhida. | Mantenha a unidade igual em todas as linhas. |
| **Texto** (`dia_da_semana`) | Vira colunas de 0 e 1, ou números. | Poucos valores diferentes. O app deixa de fora a coluna com mais de 20; se você incluir, ele guarda até 30 grupos (os valores mais raros são juntados). |
| **Verdadeiro/falso** | Tratado como texto. | Pode usar 0 e 1, que vira número. |
| **Data** | Tratada como texto. | Separe em colunas `dia`, `mes`, `ano`, `dia_da_semana`. Se os dados seguem o tempo, use a data para **ordenar** ("Pelo tempo"): vale `2024-12-31` ou `31/12/2024` (mês/dia/ano não). |
| **Identificador** (nome, CPF, código) | Texto com valores quase únicos. | **Não use.** O app deixa de fora quando passa de 20 valores diferentes. |

**Evite:**

- colunas que só existem depois do resultado (vazamento);
- colunas que são cópia do alvo, mesmo em outra forma (ex.: `nota` e `nota_x10`). O app deixa de fora as que parecem cópia;
- colunas que só são preenchidas para uma parte das classes (ex.: `motivo_do_cancelamento` só para quem cancelou): o vazio já entrega a resposta. O app deixa de fora as que parecem assim;
- linhas repetidas: o app avisa quando são muitas;
- colunas constantes (todas as linhas iguais): não ajudam;
- números de linha ou IDs em número, porque o modelo pode tratá-los como informação. O app deixa de fora inteiros em sequência e colunas com nome como `id` ou `codigo` e valores todos diferentes.

## Para explorar os dados

A seção **Explorar os dados** aceita qualquer tabela.

- **Resumo das colunas:** todas.
- **Distribuição:** a coluna que você escolher. Textos e números inteiros com até 15 valores diferentes mostram uma barra por valor; os outros números, um histograma.
- **Correlação:** só colunas de números, no mínimo 2. Mostra até 25.

## Para a busca de parâmetros

O mesmo formato de treino, mas com **mais linhas**: cada combinação usa 3 dobras do treino (pelo tempo, 3 janelas). Com poucas linhas, os resultados ficam instáveis.

## Para a validação cruzada

O mesmo formato de treino. Cada classe precisa ter exemplos suficientes para as dobras. O app usa menos dobras se a classe mais rara for pequena, e avisa se não der.

## Para Prever

O arquivo precisa ter **as mesmas colunas usadas no treino**, com o **mesmo tipo** (número onde era número, texto onde era texto).

- **Sem o alvo.** Se ele vier no arquivo, é apenas ignorado.
- Os nomes precisam ser **idênticos** (`clientes_mil` ≠ `Clientes_Mil`).
- A ordem das colunas não importa.
- Colunas a mais são ignoradas.
- O separador e o símbolo decimal podem ser outros: o app descobre sozinho. Se ele disser que uma coluna de números chegou com texto, escolha o símbolo decimal certo na caixa.

A página Prever lista as colunas exigidas pelo modelo escolhido.

Exemplo de arquivo para prever (sem a coluna `demanda`):

```
dia_da_semana;promocao;preco_relativo;clientes_mil
sábado;0;1,02;10,1
quarta;1;0,90;7,5
```

## Para o backup do histórico

- Use o arquivo `.db` baixado pelo próprio app em **Backup do histórico**.
- Não edite o arquivo à mão.
- Não é um CSV. Arquivos de outro tipo ou de outro sistema são recusados, com uma mensagem.
- O backup tem só o histórico. Não leva os modelos salvos nem os seus CSVs.

## Checklist antes de enviar

- [ ] A primeira linha tem os nomes das colunas.
- [ ] Cada linha é um exemplo, sem linhas de total no fim.
- [ ] O alvo está preenchido na maioria das linhas.
- [ ] Números sem unidade e com o mesmo símbolo decimal.
- [ ] Vazios deixados em branco.
- [ ] Textos padronizados (mesma grafia e caixa).
- [ ] Datas separadas em colunas.
- [ ] Nenhuma coluna entrega a resposta.
