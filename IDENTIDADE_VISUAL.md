# Identidade visual do Laboratório de ML: "Pergaminho e âmbar"

Este documento explica como o app se parece e dá tudo o que é preciso para **reproduzir** o mesmo visual: as cores, as letras, a forma dos componentes, os gráficos e o jeito de escrever na tela. Vale para outro app feito com Streamlit (há blocos prontos para copiar) e para qualquer outra ferramenta (há uma tabela de "tokens", que são as cores com nome).

Termos usados:
- **Hex:** o código de uma cor, como `#9C4F0B`.
- **Contraste (4,5:1):** quanto duas cores se destacam entre si. Quanto maior o número, mais fácil de ler. A regra de acessibilidade (WCAG) pede pelo menos **4,5:1 para texto** e **3:1 para marcas de gráfico** (barras, linhas, quadros).
- **Daltonismo:** dificuldade de separar certas cores (a mais comum confunde vermelho com verde). A "diferença de cor" citada aqui é medida num modelo que se parece com o olho humano (OKLab, de 0 a 100). A meta é 15 ou mais para quem enxerga normal, e 8 ou mais simulando daltonismo.
- **Token:** um nome para uma cor ("fundo", "acerto") que vale em todo o app. Mudar o token muda o app inteiro.

Todos os valores abaixo são os do código de hoje. Um teste (`tests/test_identidade_visual.py`) avisa se este documento ficar diferente do código.

---

## 1. Resumo em um minuto

**Ideia:** um caderno de laboratório. Papel pergaminho (no tema claro) ou grafite quente (no escuro), texto cor de tinta sépia e **âmbar queimado** como cor de destaque, como o vidro âmbar dos frascos. É uma identidade quente, séria e calma: não lembra "perigo" (vermelho), nem "festa" (laranja vivo, rosa, roxo) nem "tecnologia genérica" (azul).

**As seis regras de ouro:**
1. **Nunca branco puro nem preto puro** no fundo. O claro é `#F6F1E7` (papel) e o escuro é `#1E1B17` (grafite).
2. **Âmbar é a cor da marca** e a única cor de destaque: botões, controles, barras e correlação positiva.
3. **Sem roxo nem azul como cor dominante.** O azul vira verde-petróleo, e o roxo vira framboesa, só como detalhe.
4. **Cada cor tem um significado fixo:** verde = acerto, laranja-avermelhado = erro, mostarda = alerta, verde-petróleo = informação ou correlação negativa, cinza tracejado = o "chute" (referência).
5. **Nunca depender só da cor:** sempre há também número, rótulo, tracejado ou posição.
6. **Contraste medido nos dois temas:** texto com 4,5:1 ou mais, marcas com 3:1 ou mais.

---

## 2. Paleta base (tema claro e tema escuro)

Contraste medido contra o fundo do próprio tema (ou contra a cor indicada).

| Papel | Claro | Escuro | Para que serve |
|---|---|---|---|
| Fundo | `#F6F1E7` | `#1E1B17` | Fundo da página. Luminância 0,88 (claro) e 0,01 (escuro): nenhum dos dois é puro. |
| Fundo secundário | `#ECE5D8` | `#2A2621` | Barra lateral, campos, blocos de código. |
| Texto | `#17120D` (16,53:1) | `#ECE5D8` (13,69:1) | Quase todo o texto. Sobre o fundo secundário: 14,85:1 e 12,00:1. |
| Legenda (texto a 60%) | `#706B64` (4,69:1) | `#9A948B` (5,70:1) | `st.caption`: o Streamlit usa o texto com 60% de opacidade. Sobre o fundo secundário: 4,53:1 e 5,30:1. |
| Borda | `#D3C6B0` (1,50:1) | `#433C33` (1,58:1) | Contorno discreto dos campos e da barra lateral. |
| Borda das tabelas | `#DFD4C2` | `#3A342C` | Linhas das tabelas. |
| Cabeçalho das tabelas | `#E9E0CF` | `#2E2A24` | Fundo da linha de títulos (o texto tem 14,20:1 e 11,38:1). |
| Link | `#8A4408` (6,41:1) | `#EDB15C` (9,02:1) | Links no texto. |
| Código | fundo `#ECE5D8`, texto `#6E4416` (6,70:1) | fundo `#2A2621`, texto `#E8C48C` (9,09:1) | Trechos de código. |
| Cor principal | `#9C4F0B` (5,27:1) | `#A65F08` (3,48:1) | Botão principal, opção marcada, controle deslizante, etiquetas, aba ativa. |

**Por que o texto do claro é tão escuro (`#17120D`).** As legendas usam o texto com 60% de opacidade. Com uma tinta mais clara elas ficavam abaixo de 4,5:1. Com `#17120D` as legendas passam, mesmo sobre o fundo secundário.

**Por que o âmbar do escuro tem duas versões.** O Streamlit sempre escreve o texto do botão principal em **branco**. No escuro, o âmbar vivo `#E39B3B` daria só 2,3:1 com o branco. Por isso o botão e os controles usam `#A65F08` (branco sobre ele: 4,93:1), e só as marcas dos gráficos usam o âmbar vivo `#E39B3B`. No claro, o texto branco sobre `#9C4F0B` tem 5,94:1.

---

## 3. Cores com significado fixo

| Significado | Claro | Escuro | Onde aparece |
|---|---|---|---|
| **Acerto** (verde) | `#17603D` (6,72:1) | `#3E9A66` (4,92:1) | Diagonal da matriz de confusão, ponto perto do real, delta positivo, `st.success`. |
| **Erro** (laranja-avermelhado) | `#D25A2A` (3,56:1) | `#FFA07A` (8,63:1) | Fora da diagonal, ponto longe do real, `st.error`. |
| **Alerta** (mostarda) | `#9A6B00` (4,17:1) | `#E0B53C` (8,86:1) | `st.warning`. |
| **Informação** (verde-petróleo acinzentado) | `#3D6B73` (5,26:1) | `#7FB3B5` (7,37:1) | `st.info`. Não é azul. |
| **Laranja** (secundário) | `#B8611A` (3,92:1) | `#EE9450` (7,34:1) | Detalhes do tema. Não usar para erro. |
| **Framboesa** | `#8E3B64` (6,30:1) | `#D98AB0` (6,71:1) | Detalhes do tema (o "violeta" do Streamlit). Fica só como detalhe. |
| **Chute / referência** (cinza) | `#776F65` (4,39:1) | `#9C9489` (5,73:1) | Linhas e marcas cinza **tracejadas**. Só o chute usa cinza tracejado. |
| **Correlação negativa** (verde-petróleo) | `#1F6E73` (5,28:1) | `#5DB6B3` (7,19:1) | Lado "uma sobe e a outra cai". |
| **Neutro da correlação** | `#E8E1D3` | `#34302A` | Meio da escala (correlação 0). |
| **Linhas que diferem** (âmbar claro) | `rgba(156, 79, 11, 0.24)` (vira `#E0CAB2`) | `rgba(227, 155, 59, 0.24)` (vira `#4D3A20`) | Tabela "Escolhas lado a lado" do Histórico. O texto tem 11,75:1 e 8,63:1. |

**Regra do laranja:** laranja-avermelhado só quer dizer **erro**. A correlação negativa deixou de usar laranja para não parecer erro.

### Caixas de aviso

O fundo automático do Streamlit (10% da cor) quase sumia no pergaminho. Por isso o fundo e o texto de cada caixa são explícitos.

| Caixa | Claro: fundo / texto | Contraste | Escuro: fundo / texto | Contraste |
|---|---|---|---|---|
| Erro (red) | `#F3D0C1` / `#8F3110` | 5,59:1 | `#43271F` / `#FFAD8F` | 7,51:1 |
| Laranja | `#F2D5B8` / `#7E3F0E` | 5,75:1 | `#46301F` / `#F7B07A` | 6,72:1 |
| Alerta (yellow) | `#EFD99B` / `#5C4300` | 6,67:1 | `#3F3418` / `#F0CC6A` | 7,90:1 |
| Sucesso (green) | `#D2E3CF` / `#14532D` | 6,78:1 | `#1F3527` / `#8DD3A6` | 7,52:1 |
| Informação (blue) | `#D3E2DF` / `#24525A` | 6,47:1 | `#22343A` / `#9CCDD0` | 7,44:1 |
| Framboesa (violet) | `#ECD2DD` / `#702A4C` | 6,98:1 | `#3E2833` / `#EBA5C6` | 6,90:1 |
| Cinza (gray) | `#E3DCCF` / `#524B44` | 6,29:1 | `#322E29` / `#C9C1B5` | 7,56:1 |

---

## 4. Cores dos gráficos

### 4.1 Categorias (uma cor por classe)

Seis cores, **sempre na mesma ordem**. Claras e escuras se alternam para as vizinhas se separarem mesmo no daltonismo. Com mais de 6 classes as cores se repetem (a legenda e a dica do mouse dizem qual é qual). Vermelho/laranja (erro) e cinza (chute) ficam de fora.

| # | Cor | Claro | Escuro |
|---|---|---|---|
| 1 | âmbar | `#9C4F0B` (5,27:1) | `#E39B3B` (7,37:1) |
| 2 | framboesa | `#901A57` (7,55:1) | `#DB6397` (5,10:1) |
| 3 | verde | `#3F945B` (3,33:1) | `#2A824A` (3,59:1) |
| 4 | oliva | `#495B03` (6,71:1) | `#92AA50` (6,61:1) |
| 5 | rosa-antigo | `#B54B69` (4,47:1) | `#AE4564` (3,13:1) |
| 6 | mostarda | `#938010` (3,50:1) | `#8D7A11` (4,02:1) |

Menor diferença entre vizinhas (daltonismo protanopia / deuteranopia / tritanopia): 11,6 / 10,1 / 8,3 no claro e 11,4 / 9,8 / 9,9 no escuro. Todas passam da meta de 8.

### 4.2 Sequencial: importância das colunas

Uma cor só (âmbar), do claro ao escuro, em barras. A barra pequena é `fraco`, e a grande é `forte`.

| | Claro | Escuro |
|---|---|---|
| `fraco` (barras pequenas) | `#B27234` (3,49:1) | `#9C6726` (3,58:1) |
| `forte` (barras grandes) | `#9C4F0B` (5,27:1) | `#E39B3B` (7,37:1) |

### 4.3 Divergente: correlação

Vai do verde-petróleo (negativa) ao âmbar (positiva), passando pelo bege neutro, com a mistura calculada em `lab` (assim não aparecem cores estranhas no meio).

| Ponto | Claro | Escuro |
|---|---|---|
| −1 (negativa) | `#1F6E73` | `#5DB6B3` |
| 0 (neutro) | `#E8E1D3` | `#34302A` |
| +1 (positiva) | `#9C4F0B` | `#E39B3B` |

O número dentro da célula é preto ou branco puro, o que tiver mais contraste com ela: no pior caso, 4,58:1 no claro e 4,60:1 no escuro.

Diferença entre negativa e positiva no daltonismo (normal / protan / deutan / tritan): claro 19,2 / 12,7 / 14,2 / 23,0; escuro 19,9 / 14,6 / 16,3 / 25,1.

### 4.4 Matriz de confusão

- O quadro é verde (acerto, na diagonal) ou laranja-avermelhado (erro, fora dela).
- A **força da cor** mostra a fração da **linha** (da classe real): de 6% a 100% de opacidade. Cada linha soma 100%, então uma classe rara não fica apagada.
- Há uma borda de 2 px nos quadros que têm exemplos. O número do quadro aparece escrito, e o tooltip diz "Resultado".
- Acerto contra erro (normal / protan / deutan / tritan): claro 28,3 / 9,2 / 21,0 / 33,3; escuro 26,9 / 9,5 / 19,3 / 28,4.

### 4.5 Texto dentro das células

Em quadros bem fortes, o número troca de cor para continuar legível: `sobre_forte` é `#FBF8F2` no claro (5,60:1 sobre o âmbar) e `#1E1B17` no escuro (7,37:1 sobre o âmbar). Os limites estão no bloco de Python da seção 11 (`LIMITE_TEXTO_CORRELACAO` e `LIMITE_TEXTO_CONFUSAO`), medidos de forma que os dois textos tenham o mesmo contraste.

Na matriz de confusão, os números usam o par `numero` e `numero_forte`. No claro são as mesmas cores do texto; no escuro são branco e preto puros, para nenhum quadro ficar abaixo de 4,5:1.

---

## 5. Letras

O app só usa as fontes que **já vêm dentro do Streamlit** (funciona sem internet):

| Uso | Valor no tema | Fonte |
|---|---|---|
| Texto | `font = "sans-serif"` | Source Sans |
| Títulos | `headingFont = "serif"` | Source Serif |
| Código | `codeFont = "monospace"` | Source Code |

- Tamanho base: **15** (`baseFontSize`).
- Tamanhos dos títulos (do maior ao menor): 2,25 / 1,6 / 1,3 / 1,1 / 1 / 0,9 rem.
- Peso dos títulos: **700** no maior e **600** nos outros.
- Títulos em serifa e texto sem serifa dão o ar de "caderno científico" sem pesar.

---

## 6. Forma e componentes

- **Cantos:** raio de **0,4 rem** nos campos e nos botões. Nada muito redondo nem quadrado.
- **Bordas:** campos e barra lateral têm borda fina (`showWidgetBorder` e `showSidebarBorder` ligados).
- **Layout largo** (`layout="wide"`), com a barra lateral para o menu: Exemplos, Meu CSV, Histórico, Prever, Documentação.
- **Logo:** um frasco de laboratório redondo, com três bolhas subindo (a de cima é verde) e três cubos de dados recortados no líquido. No app, é sempre a versão escura: frasco `#E39B3B` e bolha `#3E9A66` sobre um quadrado `#1E1B17` de cantos redondos. A versão clara (frasco `#9C4F0B`, bolha `#17603D`) fica para uso fora do app, sobre fundo claro. Sem degradê e sem outras cores. Fica no topo do menu, com 44 pixels de altura, e é a mesma nos dois temas.
- **Ícone da aba:** a mesma logo do menu, porque a cor da aba não segue o tema do app. **Título da aba:** "Laboratório de ML".
- **Troca de tema:** `toolbarMode = "viewer"` mostra o menu ⋮ (Sistema, Claro, Escuro) e esconde o botão "Deploy". Uma legenda na barra lateral diz onde clicar.
- **Botão principal:** um por tela (por exemplo, "Treinar"), em âmbar, com texto branco.
- **Resultado desatualizado:** quando os controles mudam, uma caixa de informação avisa.

---

## 7. Marcas dos gráficos (Altair)

| Marca | Valor |
|---|---|
| Barras | `cornerRadiusEnd` 4 (nas pequenas, 2), opacidade 0,85 a 0,9 |
| Quadros (matriz) | `cornerRadius` 4, `opacity=1`, preenchimento pela proporção |
| Linha de referência (chute, "previsão perfeita") | tracejada `[6, 4]`, 2 px, cor `apoio` (cinza) |
| Pontos | círculos de tamanho 70 a 80, opacidade 0,70 a 0,75 |
| Faixa de variação (curvas) | área com opacidade 0,18; na comparação, uma linha de 2 px na cor do texto com contorno de 5 px na cor `sobre_forte` |
| Marca do chute na comparação | traço cinza de 4 px, com um contorno de 8 px na cor `sobre_forte` por baixo para se destacar |
| Altura por linha na correlação | **34 px** (cada linha tem altura garantida) |
| Folga à direita | 20 px (o último número do eixo não encosta na borda) |

**Armadilhas conhecidas:**
- Escrever **`opacity=1`** nas marcas: sem isso o tema do Streamlit as deixa esmaecidas.
- Escrever **`labelOverlap=False`** nos eixos de categorias: senão o gráfico pula nomes que "parecem" se encostar.
- Quando uma camada de "chute" tem cor própria, usar `resolve_scale(color="independent")`, senão ela herda a escala das outras camadas.
- Números no jeito brasileiro (`1.000,5`): a função `_no_formato_brasileiro` do bloco de Python faz isso para todo gráfico.

---

## 8. Como escrever na tela

- **Português simples**, sem jargão. Quando um termo técnico aparece, uma frase explica.
- **Vírgula decimal:** `0,953`. **Ponto de milhar só em colunas com casas decimais** (`6.135,29`); uma coluna de inteiros pode ser ano ou código, e `2.024` ficaria errado.
- **Notas com 3 casas** (`0,953`) e diferenças com sinal (`+0,123`).
- **Nomes de coluna das tabelas, sem acento** (`previsao`, `probabilidade`, `aviso`).
- O **"chute"** é o modelo bobo (a classe mais comum, ou a média) usado como régua: sempre explicado perto de onde aparece.
- Avisos dizem **o que está estranho e o que fazer**, em uma ou duas frases.
- Sem CSS ou JavaScript injetado: tudo vem do tema do Streamlit e do Altair.

---

## 9. Acessibilidade (medida)

- **Texto:** todos os pares de texto e fundo passam de 4,5:1 (tabelas das seções 2 e 3).
- **Marcas de gráfico:** passam de 3:1 contra o fundo, exceto o neutro da correlação e as bordas, que são decorativos.
- **Nunca só a cor:** a matriz tem o número escrito em cada quadro, o chute é tracejado, as curvas por classe têm legenda com nome e AUC, as linhas que diferem têm o valor escrito, e os avisos do Streamlit têm ícone.
- **Daltonismo:** as medidas estão nas seções 4.1, 4.3 e 4.4.

**Limitações conhecidas:**
- No escuro, o número do **controle deslizante** (âmbar `#A65F08` sobre o fundo) tem **3,48:1**. Clarear a cor deixaria o botão principal (texto branco) abaixo de 4,5:1, então ficou assim.
- O menu ⋮ e a caixa de envio de arquivo ("Upload", "200MB per file") aparecem em inglês: o Streamlit não deixa mudar isso por código.
- A cor automática do Streamlit para legendas é o texto a 60% de opacidade (ver seção 2).

---

## 10. O que não fazer

- Usar **roxo ou azul** como cor dominante, ou como cor de botão.
- Fundo **branco puro** (`#FFFFFF`) ou **preto puro** (`#000000`).
- Usar **laranja-avermelhado** para algo que não é erro.
- Usar **cinza tracejado** para algo que não é o chute.
- Deixar uma informação **só na cor**, sem número, rótulo ou forma.
- Deixar marcas de gráfico **esmaecidas** (esquecer `opacity=1`).
- Usar mais de **6 cores categóricas** diferentes sem repetir e sem legenda.
- Pintar texto de azul para parecer link: o link é âmbar escuro.

---

## 11. Como reproduzir

### 11.1 Em outro app Streamlit

1. Em `.streamlit/config.toml`, cole o bloco abaixo (formas, letras e os dois temas) e ligue o menu de tema:

   ```toml
   [client]
   toolbarMode = "viewer"
   ```

2. O bloco completo do tema (copiado do código):

```toml
# Forma e letras (valem para os dois temas)
[theme]
font = "sans-serif"
headingFont = "serif"
codeFont = "monospace"
baseFontSize = 15
headingFontSizes = ["2.25rem", "1.6rem", "1.3rem", "1.1rem", "1rem", "0.9rem"]
headingFontWeights = [700, 600, 600, 600, 600, 600]
baseRadius = "0.4rem"
buttonRadius = "0.4rem"
showWidgetBorder = true
showSidebarBorder = true

# Tema claro: papel pergaminho, tinta sépia e âmbar-queimado.
[theme.light]
primaryColor = "#9C4F0B"
backgroundColor = "#F6F1E7"
secondaryBackgroundColor = "#ECE5D8"
# Bem escuro de propósito: as legendas (st.caption) usam esta cor com 60% de
# opacidade, e com uma tinta mais clara elas ficavam abaixo de 4,5:1 de contraste.
textColor = "#17120D"
borderColor = "#D3C6B0"
dataframeBorderColor = "#DFD4C2"
dataframeHeaderBackgroundColor = "#E9E0CF"
linkColor = "#8A4408"
codeBackgroundColor = "#ECE5D8"
codeTextColor = "#6E4416"
redColor = "#D25A2A"
redBackgroundColor = "#F3D0C1"
redTextColor = "#8F3110"
orangeColor = "#B8611A"
orangeBackgroundColor = "#F2D5B8"
orangeTextColor = "#7E3F0E"
yellowColor = "#9A6B00"
yellowBackgroundColor = "#EFD99B"
yellowTextColor = "#5C4300"
greenColor = "#17603D"
greenBackgroundColor = "#D2E3CF"
greenTextColor = "#14532D"
blueColor = "#3D6B73"
blueBackgroundColor = "#D3E2DF"
blueTextColor = "#24525A"
violetColor = "#8E3B64"
violetBackgroundColor = "#ECD2DD"
violetTextColor = "#702A4C"
grayColor = "#776F65"
grayBackgroundColor = "#E3DCCF"
grayTextColor = "#524B44"
# Cores dos gráficos que não escolhem cor própria (hoje nenhum gráfico do app;
# ficam para manter o padrão se um gráfico novo usar as cores do tema).
chartCategoricalColors = ["#9C4F0B", "#901A57", "#3F945B", "#495B03", "#B54B69", "#938010"]
chartSequentialColors = ["#F1DDBF", "#EAC8A1", "#E2B483", "#D9A066", "#C58449", "#B16A2C", "#9C4F0B", "#864309", "#713708", "#5C2C05"]
chartDivergingColors = ["#0F4F53", "#165D61", "#1D6A6F", "#6A9392", "#BEC7BD", "#DCBFA5", "#BB7E4F", "#954B0A", "#783B08", "#5C2C05"]

# Tema escuro: grafite quente (não é preto) e âmbar.
[theme.dark]
# Mais escuro que o âmbar dos gráficos porque o texto do botão principal é sempre
# branco: com #E39B3B o "Treinar" ficava com 2,3:1.
primaryColor = "#A65F08"
backgroundColor = "#1E1B17"
secondaryBackgroundColor = "#2A2621"
textColor = "#ECE5D8"
borderColor = "#433C33"
dataframeBorderColor = "#3A342C"
dataframeHeaderBackgroundColor = "#2E2A24"
linkColor = "#EDB15C"
codeBackgroundColor = "#2A2621"
codeTextColor = "#E8C48C"
redColor = "#FFA07A"
redBackgroundColor = "#43271F"
redTextColor = "#FFAD8F"
orangeColor = "#EE9450"
orangeBackgroundColor = "#46301F"
orangeTextColor = "#F7B07A"
yellowColor = "#E0B53C"
yellowBackgroundColor = "#3F3418"
yellowTextColor = "#F0CC6A"
greenColor = "#3E9A66"
greenBackgroundColor = "#1F3527"
greenTextColor = "#8DD3A6"
blueColor = "#7FB3B5"
blueBackgroundColor = "#22343A"
blueTextColor = "#9CCDD0"
violetColor = "#D98AB0"
violetBackgroundColor = "#3E2833"
violetTextColor = "#EBA5C6"
grayColor = "#9C9489"
grayBackgroundColor = "#322E29"
grayTextColor = "#C9C1B5"
chartCategoricalColors = ["#E39B3B", "#DB6397", "#2A824A", "#92AA50", "#AE4564", "#8D7A11"]
chartSequentialColors = ["#3A2A18", "#4F361A", "#64421B", "#7A4E1C", "#9C6726", "#BF8030", "#E39B3B", "#EBAD5C", "#F1BF7C", "#F6D29C"]
chartDivergingColors = ["#A7DEDB", "#87CCC9", "#66BAB7", "#548682", "#404B45", "#594630", "#A67538", "#E6A147", "#EFB972", "#F6D29C"]
```

3. Nos gráficos (Altair), use as funções e as cores abaixo. A função `_escolher_cores()` escolhe as cores pelo tema da tela (`st.context.theme.type`), e os gráficos pedem a cor pelo **papel** (`cores["forte"]`, `cores["acerto"]`...), nunca por um hex solto:

```python
# Cores para categorias (uma por classe), na ordem: âmbar, framboesa, verde, oliva,
# rosa-antigo e mostarda. Claras e escuras se alternam para separar no daltonismo
# (conferido nos dois temas). Cada cor tem pelo menos 3:1 de contraste com o fundo.
# Vermelho/laranja (erro) e cinza (chute) ficam de fora. Com mais de 6 classes as
# cores se repetem (a legenda e a dica ao passar o mouse dizem qual é qual).
CATEGORIAS_CLARO = [
    "#9C4F0B", "#901A57", "#3F945B", "#495B03", "#B54B69", "#938010",
]  # fmt: skip
CATEGORIAS_ESCURO = [
    "#E39B3B", "#DB6397", "#2A824A", "#92AA50", "#AE4564", "#8D7A11",
]  # fmt: skip

# Cor do número nas células fracas e nas fortes da correlação. Preto e branco puros: com
# os textos do tema, as células de força média ficavam difíceis de ler.
TEXTOS_DA_CORRELACAO = {
    "claro": ("#000000", "#FFFFFF"),
    "escuro": ("#FFFFFF", "#000000"),
}
# Acima destes valores (positivo, negativo), a célula é forte. São o ponto em que os dois
# textos têm o mesmo contraste, medido em cada tema.
LIMITE_TEXTO_CORRELACAO = {"claro": (0.85, 0.85), "escuro": (0.59, 0.60)}
# Matriz de confusão: acima desta fração da linha (classe real), o número troca para
# "numero_forte". Um limite por resultado, pois o verde e o laranja têm brilhos
# diferentes. Acima de 1 = nunca troca (no tema claro o texto escuro vence em todo
# quadro laranja). Medido com as cores de cada tema.
LIMITE_TEXTO_CONFUSAO = {
    "claro": {"Acerto": 0.75, "Erro": 1.01},
    "escuro": {"Acerto": 0.81, "Erro": 0.55},
}


def _tema_escuro() -> bool:
    return st.context.theme.type == "dark"


def _escolher_cores() -> dict[str, str]:
    """Devolve as cores que combinam com o tema claro ou escuro da tela.

    forte = cor principal (âmbar); negativo = verde-petróleo da correlação;
    fraco = começo da rampa de importância; apoio = cinza das linhas de referência
    (o "chute"); sobre_forte = cor do texto por cima de uma célula forte; numero e
    numero_forte = o mesmo par, só para a matriz de confusão. No escuro são branco e
    preto puros: com os textos do tema, os quadros de força média ficavam difíceis de ler.
    """
    if _tema_escuro():
        return {
            "neutro": "#34302A",
            "acerto": "#3E9A66",  # verde
            "erro": "#FFA07A",  # laranja-salmão (mais claro que o verde: separa no daltonismo)
            "negativo": "#5DB6B3",  # verde-petróleo (correlação negativa)
            "fraco": "#9C6726",
            "forte": "#E39B3B",  # âmbar
            "texto": "#ECE5D8",
            "sobre_forte": "#1E1B17",
            "numero": "#FFFFFF",
            "numero_forte": "#000000",
            "apoio": "#9C9489",  # cinza do chute
        }
    return {
        "neutro": "#E8E1D3",
        "acerto": "#17603D",
        "erro": "#D25A2A",
        "negativo": "#1F6E73",
        "fraco": "#B27234",
        "forte": "#9C4F0B",
        "texto": "#17120D",
        "sobre_forte": "#FBF8F2",
        "numero": "#17120D",
        "numero_forte": "#FBF8F2",
        "apoio": "#776F65",
    }
```

4. Ao fazer cada gráfico, siga as armadilhas da seção 7 (`opacity=1`, `labelOverlap=False`, escala independente do chute).

### 11.2 Em qualquer ferramenta (tokens)

Os mesmos valores, com nomes neutros, para levar a outra tecnologia (variáveis de um sistema de design, estilos do Figma, cores de gráficos no matplotlib ou em slides). Use `claro` e `escuro` como dois conjuntos de cores, e troque o conjunto inteiro, nunca cor por cor.

| Token | Claro | Escuro | Uso |
|---|---|---|---|
| `fundo` | `#F6F1E7` | `#1E1B17` | fundo da página |
| `fundo-secundario` | `#ECE5D8` | `#2A2621` | barra lateral, campos, blocos |
| `texto` | `#17120D` | `#ECE5D8` | texto principal |
| `texto-legenda` | `#706B64` | `#9A948B` | legendas (texto a 60%) |
| `borda` | `#D3C6B0` | `#433C33` | contornos |
| `borda-tabela` | `#DFD4C2` | `#3A342C` | linhas de tabela |
| `cabecalho-tabela` | `#E9E0CF` | `#2E2A24` | linha de títulos |
| `link` | `#8A4408` | `#EDB15C` | links |
| `principal` | `#9C4F0B` | `#A65F08` | botão, controles (texto branco por cima) |
| `principal-grafico` | `#9C4F0B` | `#E39B3B` | barras, linhas, correlação positiva |
| `fraco` | `#B27234` | `#9C6726` | começo da rampa de barras |
| `sobre-forte` | `#FBF8F2` | `#1E1B17` | texto sobre o âmbar |
| `acerto` | `#17603D` | `#3E9A66` | acerto, sucesso |
| `erro` | `#D25A2A` | `#FFA07A` | erro |
| `alerta` | `#9A6B00` | `#E0B53C` | alerta |
| `informacao` | `#3D6B73` | `#7FB3B5` | informação |
| `negativo` | `#1F6E73` | `#5DB6B3` | correlação negativa |
| `neutro` | `#E8E1D3` | `#34302A` | meio da escala divergente |
| `chute` | `#776F65` | `#9C9489` | referência (sempre tracejada) |
| `destaque-linha` | `rgba(156, 79, 11, 0.24)` | `rgba(227, 155, 59, 0.24)` | linhas que diferem |
| `categoria-1` a `6` | `#9C4F0B` `#901A57` `#3F945B` `#495B03` `#B54B69` `#938010` | `#E39B3B` `#DB6397` `#2A824A` `#92AA50` `#AE4564` `#8D7A11` | uma cor por classe, nesta ordem |

**Dicas para outras ferramentas:**
- Texto branco por cima de `principal` (nunca por cima de `principal-grafico` no escuro: o contraste cairia para 2,3:1).
- Em `matplotlib` ou slides, use as seis categorias na ordem e o cinza do `chute` com linha tracejada `(6, 4)`.
- Mantenha a regra "um botão principal por tela" e o raio de 0,4 rem (ou 6 px).
- Antes de aceitar uma cor nova, calcule o contraste (texto 4,5:1, marcas 3:1) nos dois temas.

---

## 12. Onde cada coisa mora no código

| O quê | Arquivo |
|---|---|
| Tema (cores, letras, forma, menu ⋮) | `.streamlit/config.toml` |
| Cores dos gráficos, categorias, limites de texto, marcas | `src/laboratorio_ml/tela/graficos.py` |
| Destaque das linhas que diferem | `src/laboratorio_ml/tela/pagina_historico.py` (`COR_DESTAQUE_CLARO` e `COR_DESTAQUE_ESCURO`) |
| Logo e ícone da aba (desenho e cores) | `src/laboratorio_ml/tela/logo.py` |
| Título da aba, layout, legenda do tema | `src/laboratorio_ml/tela/app.py` |
| Texto explicando as cores ao usuário | `docs/05_notas_e_graficos.md` e `README.md` |

**História:** a primeira identidade era roxa e agora foi trocada. Em 23/12/2026 o usuário pediu uma direção "moderna, científica e profissional, sem roxo nem azul predominantes, com amarelo, laranja, verde, vermelho, rosa, marrom e cinza, fundo do escuro que não seja preto absoluto e fundo do claro que não seja branco absoluto". Um estudo de design comparou três alternativas, e a escolhida foi esta, "Pergaminho e âmbar".
