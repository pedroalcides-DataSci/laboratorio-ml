# Limitações

O que o laboratório ainda não faz, para você não ser pego de surpresa.

## O que se perde na tela

- **Trocar de página** no menu volta as escolhas (exemplo, alvo, colunas, modelo, parâmetros, filtros do Histórico) para o padrão.
- O arquivo enviado em **Meu CSV** ou em **Prever** também sai: é preciso enviar de novo.
- O resultado do treino continua na tela quando você volta à mesma página, mas com o aviso **Os controles mudaram**, porque as escolhas já não são as dele. Ir de **Exemplos** para **Meu CSV** (ou o contrário) apaga o resultado.
- **Trocar de página durante um treino** o interrompe, e nada é salvo. Espere terminar.
- **Apertar F5** ou fechar a aba do navegador apaga tudo o que está na tela.

O que **não** se perde: os experimentos do **Histórico** e os modelos salvos.

**Para consultar a documentação sem perder nada:** use o botão **Documentação em nova aba**, no menu lateral. Ela abre em outra aba do navegador, e a do treino fica como estava.

## Dados

- Só arquivo **CSV** (não abre Excel), um por vez, de até 200 MB.
- O app não edita os dados: corrija o arquivo antes de enviar.
- Data é tratada como texto. Veja a aba **Formato dos dados**.
- Coluna de texto com mais de 20 valores diferentes fica de fora por padrão.
- Repetir um experimento feito com CSV pede o arquivo de novo.

## Modelos e gráficos

- Só **classificação** e **regressão** em tabelas, com os modelos da lista. Não trabalha com imagens nem com textos longos, e não agrupa dados sem alvo.
- A busca de parâmetros testa no máximo 30 combinações.
- A correlação mostra até 25 colunas de números.
- O gráfico de distribuição de uma coluna de texto mostra os 15 valores mais comuns.
- A matriz de confusão é guardada no Histórico com até 30 classes.

## Validação cruzada

- **Se a validação cruzada falha, o treino não é salvo.** Com a caixa **Validação cruzada** marcada, o app mostra só a mensagem com o motivo: não aparecem notas e nada vai para o Histórico, mesmo que o treino sem ela desse certo.

**Por que acontece:** a validação treina várias vezes, e cada rodada usa só uma parte das linhas, que pode não bastar. São dois casos:

| Caso | Exemplo | Depende de ter poucos dados? |
|---|---|---|
| O modelo pede mais linhas do que a rodada tem | Com 60 linhas e 10% no teste, o treino usa 54 e cada rodada só 48. Um **KNN** com 50 vizinhos funciona no treino e falha na validação. | **Sim.** Com a quantidade de dados que um bom modelo pede, é muito difícil acontecer. |
| Separação **Pelo tempo**, na classificação | A primeira rodada treina só com o começo dos dados. Uma classe que aparece mais tarde ainda não está lá, e o modelo não tem como aprendê-la. | **Não.** Pode acontecer também com um arquivo grande. |

**O que fazer:** se o motivo for o modelo pedir mais linhas, diminua o número de vizinhos. Se for só para salvar o treino, desmarque a **Validação cruzada** e treine de novo. O que já estava salvo não se perde.

### Boas práticas no caso do tempo

Aqui o problema está nos dados, e não no app: corrija o arquivo e envie de novo.

| Saída | Exemplo | Custo e cuidado |
|---|---|---|
| **Começar os dados quando a classe passou a existir** | A loja só aceita Pix desde junho: use as vendas de junho em diante. | Perder as linhas antigas, um custo necessário nesse caso. A classe precisa aparecer logo no começo do que sobrar: a primeira rodada aprende só com o primeiro pedaço (com 5 rodadas, cerca de um sexto das linhas). |
| **Esperar e treinar de novo** | Juntar meses de vendas já com Pix. | Leva tempo. As linhas novas entram no fim, então só funciona quando o primeiro pedaço cresce até alcançar a classe, ou junto com a saída de cima. |
| **Juntar classes**, só em casos muito específicos | "Pix" e "cartão" viram "digital". | Perde-se a diferença entre elas. Só faça se fizer sentido para o que você quer prever, e se uma delas já existir desde o começo. |

**Evite:**

- **Copiar ou mudar de lugar** linhas da classe nova para o começo: o modelo passa a ver o futuro, e a nota engana.
- **Trocar para Sorteio** em dados com datas só para a validação rodar: o modelo também aprende com o futuro, e a nota pode sair melhor do que a realidade.

Anote o que você mudou no arquivo e por quê (no campo **Anotação** do Histórico), para comparar as notas com justiça.

## Onde funciona

- Feito para **Windows 10 ou 11**. No Mac não funciona com a versão atual.
- A tela só abre no próprio computador onde o app está rodando.
