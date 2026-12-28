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

## Onde funciona

- Feito para **Windows 10 ou 11**. No Mac não funciona com a versão atual.
- A tela só abre no próprio computador onde o app está rodando.
