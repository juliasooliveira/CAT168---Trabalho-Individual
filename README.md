# CAT168 – Trabalho Individual

Julia Silva Oliveira – 22.1.1076

Códigos das questões de simulação (5, 6 e 7), escritos em GNU Octave. As redes neurais (PMC) foram implementadas no próprio código, sem toolbox: propagação, backpropagation e treino.

## Conteúdo

| Questão | Script | Dados | Saídas |
| --- | --- | --- | --- |
| 5 – Sensor virtual da posição da bola | `q5_sensor_virtual.m` | `ball_pt.xlsx` | `q5_resultados.png`, `q5_selecao_topologia.csv` |
| 6 – Classificação da pureza do óleo | `q6_pmc_classificacao_oleo.m` | `dadosTrafos.xlsx` | `q6_eqm.png`, `q6_pesos.csv`, `q6_classificacao_teste.csv` |
| 7 – Previsor recursivo de carga elétrica | `q7_previsor_carga.m` | `carga_eletrica.xlsx` | `q7_resultados.png`, `q7_selecao_candidatos.csv`, `q7_teste_cego.csv`, `q7_metricas_por_horizonte.csv` |

As Questões 3 e 4 estão em `artigos/`, e as respostas completas em `relatorio/`.

## Como rodar

As simulações foram feitas utilizando o Octave.

As sementes aleatórias são fixas. Os números podem variar levemente entre versões do Octave, porque o otimizador `fminunc` muda de uma versão para outra. Os resultados do relatório foram obtidos com os arquivos em `resultados/`.

## Resultados principais

- **Q5:** PMC 2-5-1 escolhida pela regra de um desvio-padrão; teste-cego com RMSE = 0,0055 pol. e R² = 0,9999.
- **Q6:** PMC 3-10-1; T1 com 91 épocas (96,7% no treino) e T2 com 396 épocas (100%); as duas redes classificam as 10 amostras novas igualmente (4 em C1, 6 em C2).
- **Q7:** entradas PA(k−1), PA(k−2), PA(k−24), PA(k−168) e hora do dia, 10 neurônios; teste-cego com MAPE = 5,40%, contra 5,82% da persistência.
