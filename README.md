![Python](https://img.shields.io/badge/python-3.14-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-completo-success.svg)

> Status: completo · Par: QQQ/XLK · Período: 2018–2026 · Walk-forward: 12 janelas · Sharpe médio OOS: 0.79

**[📊 Ver relatório visual completo](https://pedromparanhos-sys.github.io/pairs-trading/reports/report.html)**

# Pairs Trading — Mean Reversion com Kalman Filter

![Equity Curve](reports/figures/backtest_equity.png)

## Visão geral

Sistema de pairs trading estatístico que identifica, calibra e testa uma estratégia de mean reversion sobre um par cointegrado. O par operado é **QQQ/XLK** (ETFs de tecnologia), com dados de **2018-01-02 a 2026-06-26**. O hedge ratio entre os dois ativos é estimado dinamicamente via Kalman Filter — não como um coeficiente OLS fixo — porque a relação entre os preços varia ao longo do tempo.

## Motivação

> Este projeto é parte de um portfólio de pesquisa quantitativa. Veja também [orderbook-signal](https://github.com/pedromparanhos-sys/orderbook-signal) — sinal preditivo de microestrutura em L2 order book de BTC/USDT.

> Derivações completas: [MATH.md](MATH.md) — cointegração, Ornstein-Uhlenbeck, Kalman Filter e z-score.

Pairs trading aposta na reversão à média de um spread entre dois ativos correlacionados/cointegrados. A escolha técnica central deste projeto é **Kalman Filter em vez de OLS estático** para o hedge ratio:

- OLS calcula um único coeficiente para todo o período. Em uma janela de 8 anos, isso é insustentável: o hedge ratio observado entre QQQ e XLK variou de **3.8 a 4.5** entre janelas de 2 anos.
- O achado central que justifica essa escolha: testando o spread no histórico completo,
  - spread via **OLS estático** → **não estacionário** (ADF p-value = **0.6306**)
  - spread via **Kalman dinâmico** → **estacionário** (ADF p-value = **0.0111**)

Ou seja, o hedge ratio fixo do OLS mascara uma relação de cointegração que só fica visível quando o beta é tratado como variável latente que evolui no tempo.

## Arquitetura do pipeline

```
data/loader.py
      │  preços ajustados (Adj Close), cache Parquet 24h
      ▼
selection/correlation.py
      │  filtro grosso: correlação de retornos log >= 0.80
      ▼
selection/cointegration.py
      │  Engle-Granger + Johansen + half-life (histórico completo E janelas rolantes)
      │  → QQQ/XLK emerge como o par mais estável nas janelas rolantes
      ▼
kalman/filter.py
      │  hedge ratio dinâmico (Kalman + EM), spread, z-score
      ▼
signals/zscore.py
      │  máquina de estados: entry/exit/stop -> sinais (+1/0/-1)
      ▼
backtest/engine.py
      │  simulação com custos reais (comissão + slippage) -> métricas in-sample
      ▼
backtest/walk_forward.py
      │  Kalman re-treinado por janela, sem look-ahead -> métricas out-of-sample
```

## Metodologia

### `data/loader.py`
Baixa preços ajustados de fechamento via `yfinance` para um universo fixo de 20 tickers (energy, banks, retail, tech, etfs) e cacheia em `data/raw/prices.parquet` por 24h, evitando chamadas repetidas à API. Aplica forward-fill limitado a 2 dias (feriados) e descarta linhas totalmente vazias.

### `selection/correlation.py`
Primeiro filtro, deliberadamente barato: correlação de Pearson sobre **retornos logarítmicos diários** (não sobre preços — preços em tendência geram correlação espúria). Mantém pares com correlação ≥ 0.80. Reduz drasticamente o espaço de busca antes dos testes estatísticos pesados.

### `selection/cointegration.py`
Aplica Engle-Granger (`statsmodels.tsa.stattools.coint`) e Johansen (`coint_johansen`) aos pares correlacionados, além de calcular o half-life de reversão via regressão `Δspread ~ spread_lag`. Critério de aprovação: `eg_pvalue < 0.05`, Johansen aprovado, half-life entre 5 e 126 dias.

**Resultado relevante**: no histórico completo (2018–2026), **nenhum par passou os dois testes simultaneamente** — inclusive QQQ/XLK. Isso motivou a implementação de `find_rolling_pairs()`: janelas de treino de 504 dias / teste de 63 dias, deslizando 63 dias por vez, relaxando a exigência de Johansen. QQQ-XLK e MSFT-XLK emergiram como os pares mais recorrentes (6 e 5 janelas, respectivamente), com half-life consistente de 11–17 dias — evidência de que a cointegração existe, mas é **instável no tempo**, não detectável em uma única janela longa.

### `kalman/filter.py`
Modelo de espaço de estados com `pykalman.KalmanFilter`:
- Observação: `price_a[t] = beta[t] * price_b[t] + alpha[t] + epsilon[t]`
- Estado: `[beta[t], alpha[t]] = [beta[t-1], alpha[t-1]] + noise[t]`

As covariâncias de transição e observação são estimadas via **EM (n_iter=10)**; a matriz de observação é variável no tempo (depende de `price_b[t]`) e por isso é fornecida diretamente, não estimada. O z-score foi inicialmente calculado com janela de **60 dias** e testado também com 20 e 30 dias na análise de sensibilidade — a **janela de 30 dias foi adotada como configuração final** por produzir o melhor equilíbrio entre aquecimento rápido e estabilidade estatística.

### `signals/zscore.py`
Máquina de estados processada **tick a tick** (loop explícito, não vetorizado) para eliminar look-ahead bias:
- Sem posição: entra long se `z < -entry`, short se `z > +entry`
- Posição ativa: sai por reversão (`|z| < exit`) ou por stop loss (`|z| > stop`)

**Configuração final adotada** (após análise de sensibilidade com `zscore_window` ∈ {20, 30, 60} e `exit_threshold` ∈ {0.5, 1.0}): `zscore_window=30`, `entry_threshold=2.0`, `exit_threshold=0.5`, `stop_threshold=3.5`. Todos os resultados reportados (gross 13.21%, net 5.03%, Sharpe 1.01, etc.) foram gerados com esses parâmetros.

### `backtest/engine.py`
Simula a estratégia com custos reais: comissão de **$0.005/ação/lado** + slippage de **0.05%** do valor da operação por lado. Cada trade dimensiona posições inteiras (`int()`) usando capital fixo de **$100.000**, sem reinvestimento — o tamanho do trade nunca cresce com os lucros acumulados.

> **Nota sobre contagem de trades:** a máquina de estados gera **84 sinais de entrada** ao longo do histórico completo. Desses, **74 resultaram em trades fechados com PnL realizado** dentro do período simulado — os 10 restantes correspondem a posições abertas próximas ao final do histórico que não chegaram a cruzar o threshold de saída antes do último dia.

### `backtest/walk_forward.py`
O teste de robustez definitivo: o Kalman é **re-treinado em cada janela** (504 dias de treino), nunca reaproveitando o filtro do histórico completo. O hedge ratio do período de teste (126 dias) é obtido continuando o filtro para frente (`filter_update`, online, sem reestimar covariâncias) — e o z-score de teste é normalizado com **mean/std do spread de treino**, nunca do próprio teste. Step de 126 dias (6 meses).

## Resultados

### Backtest in-sample (histórico completo, QQQ/XLK)

> Parâmetros: `zscore_window=30`, `entry=2.0`, `exit=0.5`, `stop=3.5`, `capital=$100k`

| Métrica | Valor |
|---|---|
| Gross return | 13.21% |
| Net return | 5.03% |
| Sharpe ratio | 1.01 |
| Sortino ratio | 4.77 |
| Max drawdown | -0.28% |
| Win rate | 70.3% |
| Total costs | $8,175.11 |
| Profit factor | 8.24 |
| Sinais de entrada | 84 |
| Trades fechados (PnL realizado) | 74 |

### Walk-forward out-of-sample (12 janelas, treino=504d / teste=126d)

| train_end | test_start | test_end | sharpe | return | win_rate | n_trades |
|---|---|---|---|---|---|---|
| 2020-01-02 | 2020-01-03 | 2020-07-02 | 1.20 | 0.56% | 81.8% | 11 |
| 2020-07-02 | 2020-07-06 | 2020-12-31 | 2.05 | 0.47% | 100.0% | 5 |
| 2020-12-31 | 2021-01-04 | 2021-07-02 | 0.52 | 0.05% | 100.0% | 2 |
| 2021-07-02 | 2021-07-06 | 2021-12-31 | -0.32 | -0.02% | 0.0% | 1 |
| 2021-12-31 | 2022-01-03 | 2022-07-05 | 1.90 | 0.51% | 100.0% | 5 |
| 2022-07-05 | 2022-07-06 | 2023-01-03 | 1.04 | 0.17% | 100.0% | 4 |
| 2023-01-03 | 2023-01-04 | 2023-07-06 | 0.23 | 0.01% | 100.0% | 1 |
| 2023-07-06 | 2023-07-07 | 2024-01-04 | 0.10 | 0.01% | 33.3% | 3 |
| 2024-01-04 | 2024-01-05 | 2024-07-08 | 0.17 | 0.02% | 66.7% | 3 |
| 2024-07-08 | 2024-07-09 | 2025-01-06 | 1.00 | 0.19% | 85.7% | 7 |
| 2025-01-06 | 2025-01-07 | 2025-07-10 | 1.07 | 0.24% | 57.1% | 7 |
| 2025-07-10 | 2025-07-11 | 2026-01-08 | 0.48 | 0.03% | 100.0% | 1 |

**Agregados**: Sharpe médio = **0.79** · janelas com retorno positivo = **91.7%** (11/12) · retorno acumulado out-of-sample = **2.33%**.

## Limitações honestas

- **Custos consomem 62% do alpha bruto.** Gross return de 13.21% cai para 5.03% net — $8,175.11 em custos de transação ao longo de 74 trades fechados. O edge estatístico existe, mas boa parte é devorada pela fricção operacional.
- **Holding médio de 1.65 dias contra um half-life observado de ~13 dias.** O ruído diário do spread (std ≈ 0.42) é maior que o desvio padrão móvel de 30 dias usado no z-score (≈ 0.25) — um único dia de ruído já cruza a banda de saída, gerando saídas prematuras antes que a reversão "de verdade" se desenvolva. Testado com janelas de 20/30/60 dias e `exit_threshold` de 0.5/1.0: nenhuma combinação chegou perto de 13 dias de holding (todas entre 1.5–1.7 dias).
- **Frequência de trades cai nas janelas recentes.** Entre 2021 e 2026, as janelas walk-forward de 6 meses geram apenas 1–3 trades fechados (contra 5–11 em 2020) — sinal de que o regime de volatilidade/cointegração do par mudou e o spread cruza os thresholds com menos frequência.
- **Johansen falhou em todos os 18 pares correlacionados no histórico completo.** A cointegração só ficou visível em `find_rolling_pairs()`, com a exigência de Johansen relaxada e janelas de 2 anos — isto é, o sinal estatístico é frágil e dependente da janela escolhida, não uma propriedade estrutural estável do par.
- **O retorno acumulado out-of-sample é ilustrativo, não uma curva de patrimônio real.** Cada janela de teste no walk-forward reinicia o capital em $100k (sem compounding entre janelas). O gráfico de retorno acumulado encadeia os retornos diários percentuais de cada janela em sequência, útil para avaliar consistência, mas não representa uma única conta operando continuamente.

## Como rodar

```bash
pip install -r requirements.txt

python -m data.loader              # baixa/cacheia precos
python -m selection.correlation    # filtro de correlacao
python -m selection.cointegration  # engle-granger + johansen + rolling pairs
python -m kalman.filter            # hedge ratio dinamico + analise
python -m signals.zscore           # geracao de sinais + sensibilidade
python -m backtest.engine          # backtest in-sample
python -m backtest.walk_forward    # walk-forward out-of-sample
```

## Stack

| Biblioteca | Propósito |
|---|---|
| `pandas` | manipulação de séries temporais e DataFrames |
| `numpy` | operações numéricas, álgebra linear |
| `yfinance` | download de preços históricos |
| `pyarrow` | leitura/escrita do cache em Parquet |
| `matplotlib` | visualizações (heatmaps, equity curve, sinais) |
| `statsmodels` | OLS, Engle-Granger, Johansen, ADF |
| `pykalman` | Kalman Filter com EM para hedge ratio dinâmico |


## Próximos passos

- Suavização do spread antes do z-score (EMA de 3–5 dias) para reduzir saídas prematuras por ruído
- Teste com pares adicionais: MSFT/XLK como par secundário já identificado nas janelas rolantes
- Mark-to-market diário no backtest para Sharpe mais comparável com benchmarks da indústria
- Expansão do universo para S&P 500 completo com seleção sistemática de pares por setor
