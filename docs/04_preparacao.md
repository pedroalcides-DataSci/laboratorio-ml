# Preparação dos dados

Antes de chegar ao modelo, os dados passam por três tratamentos: números vazios, escala dos números e textos. Você escolhe cada um em **Preparação dos dados** (passo 3 das páginas Exemplos e Meu CSV).

A preparação aprende só com os dados de **treino**. O teste é tratado com as regras aprendidas no treino, como aconteceria com dados novos. Isso evita vazamento.

## Números vazios

Células vazias em colunas de números. Alguns modelos (Linear e KNN) não aceitam vazios. O app preenche sempre, para todos os modelos serem comparados com os mesmos dados.

| Opção | O que faz | Use quando |
|---|---|---|
| **Preencher com a mediana** (padrão) | Usa o valor do meio da coluna. | Quase sempre. Valores extremos quase não afetam a mediana. |
| **Preencher com a média** | Usa a média da coluna. | A coluna não tem valores extremos. |
| **Preencher com zero** | Usa 0. | O vazio realmente significa "nenhum" (ex.: chuva em mm). |

Exemplo: no exemplo de loja, a coluna `clientes_mil` tem cerca de 5% de vazios. Teste as três opções e compare.

Se uma coluna de números está **toda vazia**, ela fica com valor constante e não ajuda o modelo.

## Escala dos números

Colunas com unidades diferentes têm escalas diferentes. No exemplo de imóveis, `distancia_metro_m` chega a 8000, enquanto `quartos` vai de 1 a 6.

| Opção | O que faz |
|---|---|
| **Nenhuma (como está)** | Mantém os números originais. |
| **Padronizar (média 0, desvio 1)** (padrão) | Centraliza cada coluna em 0 e mede em "desvios". |
| **De 0 a 1** | Leva o menor valor a 0 e o maior a 1. |

Quais modelos dependem da escala:

| Modelo | Escala importa? |
|---|---|
| Random Forest, XGBoost, Árvore de decisão | **Não.** Elas só comparam "maior ou menor". O resultado é praticamente o mesmo: as notas podem mudar um pouco, por arredondamento. |
| **KNN** | **Muito.** Uma coluna com números grandes domina as distâncias. |
| **Linear** | **Sim.** A regularização trata todos os pesos igual, o que só é justo com colunas na mesma escala. |

O padrão é **padronizar**, porque ajuda KNN e Linear e não atrapalha as árvores. Teste no Calote: com o KNN, o F1 sobe de cerca de 0,52 para 0,66 só por padronizar.

## Textos

Colunas de texto (ex.: `dia_da_semana`) precisam virar números.

| Opção | O que faz | Use quando |
|---|---|---|
| **Uma coluna de 0 e 1 por categoria** (padrão) | Cria uma coluna para cada valor (`segunda`, `terça`...) com 1 onde vale. | Quase sempre. Não inventa ordem entre as categorias. |
| **Um número por categoria** | Troca cada categoria por um número (0, 1, 2...), em ordem alfabética. | Com árvores e muitas categorias. |

Cuidados:

- Com **Linear** e **KNN**, "Um número por categoria" cria uma ordem que não existe (`quinta` < `terça` só pela ordem do alfabeto). O app avisa. Prefira colunas de 0 e 1.
- Cada coluna de texto guarda até **30 categorias**. As menos frequentes entram juntas em um grupo "raras".
- Categoria nova (que não existia no treino) não quebra o app. Com colunas de 0 e 1, ela entra no grupo "raras" (ou fica com tudo 0). Com um número por categoria, vira -1.
- Vazio em coluna de texto vira a categoria `(vazio)`.
- Verdadeiro/falso conta como texto.

## O que a preparação não faz

- Não remove valores extremos (outliers).
- Não cria colunas novas (como a razão entre duas colunas). Faça isso no seu arquivo antes de enviar.
- Não junta datas: envie dia, mês e ano como colunas separadas.
