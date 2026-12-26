# KNN

KNN são os "vizinhos mais próximos": para prever uma linha, ele procura as linhas mais parecidas do treino e usa a resposta delas.

**Quando usar:** poucos dados e poucas colunas, quando linhas parecidas têm respostas parecidas.

## Parâmetros

Mexa primeiro em **Número de vizinhos**.

| Parâmetro | O que faz | Se aumentar | A busca começa em | Faixa (padrão) |
|---|---|---|---|---|
| **Número de vizinhos** | Quantas linhas parecidas votam. | Previsão mais suave, que perde detalhes. | 3 a 15 | 1 a 50 (5) |
| **Peso dos vizinhos** | **igual:** todos têm o mesmo voto. **pela distância:** os mais próximos pesam mais. | — | marque os valores | igual |

O número de vizinhos não pode passar do tamanho do treino. O app avisa se passar.

## Boas práticas

- **Sempre** padronize (ou use "De 0 a 1"). Sem isso, a coluna de números grandes, como `renda_mensal` no Calote, decide sozinha quem é vizinho.
- Use poucas colunas. Com muitas, principalmente as de 0 e 1 criadas de textos, todas as linhas ficam "longe" e os vizinhos deixam de ser parecidos.
- Com 2 classes e voto igual, um número **ímpar** de vizinhos evita empate.
- Ele fica lento com muitos dados e não prevê fora do que viu.

## O que olhar

- Só a nota do **teste**. Com **pela distância**, o treino dá quase 100% porque cada linha é vizinha dela mesma: isso não quer dizer nada.

## Sinais de problema

- **Teste baixo e treino bem maior:** aumente o número de vizinhos.
- **As duas notas baixas:** tire colunas que não ajudam, ou diminua os vizinhos.

## Para estudar

- **Comece por este:** Beyer, Goldstein, Ramakrishnan e Shaft (1999), [*When is "nearest neighbor" meaningful?*](https://doi.org/10.1007/3-540-49257-7_15), ICDT.
- **Clássico:** Cover e Hart (1967), [*Nearest neighbor pattern classification*](https://doi.org/10.1109/TIT.1967.1053964), IEEE Transactions on Information Theory.
