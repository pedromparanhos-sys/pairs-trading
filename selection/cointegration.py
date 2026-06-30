"""Testes de cointegracao (Engle-Granger + Johansen) sobre pares correlacionados."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from data.loader import load_prices
from selection.correlation import get_correlated_pairs

logger = logging.getLogger(__name__)

JOHANSEN_TRACE_CRIT_COL = 1  # coluna 1 = critical value a 95% na tabela do statsmodels
ZSCORE_WINDOW = 60


def _engle_granger(price_a: pd.Series, price_b: pd.Series) -> tuple:
    """Roda o teste de Engle-Granger e a regressao OLS para obter o hedge ratio.

    Returns:
        Tupla (eg_pvalue, eg_stat, hedge_ratio_ols).
    """
    eg_stat, eg_pvalue, _ = coint(price_a, price_b)

    x = sm.add_constant(price_b)
    model = sm.OLS(price_a, x).fit()
    hedge_ratio = model.params[price_b.name]

    return eg_pvalue, eg_stat, hedge_ratio


def _johansen_passed(price_a: pd.Series, price_b: pd.Series) -> bool:
    """Roda o teste de Johansen e verifica se o trace statistic no nivel 0 supera o critical value a 95%."""
    data = pd.concat([price_a, price_b], axis=1)
    result = coint_johansen(data, det_order=0, k_ar_diff=1)

    trace_stat = result.lr1[0]
    crit_value_95 = result.cvt[0, JOHANSEN_TRACE_CRIT_COL]

    return bool(trace_stat > crit_value_95)


def _half_life(spread: pd.Series) -> float:
    """Calcula o half-life de reversao a media via regressao Delta_spread ~ spread_lag.

    half_life = -log(2) / coeficiente da regressao.
    """
    spread_lag = spread.shift(1)
    delta_spread = spread - spread_lag

    df = pd.concat([spread_lag, delta_spread], axis=1).dropna()
    df.columns = ["spread_lag", "delta_spread"]

    x = sm.add_constant(df["spread_lag"])
    model = sm.OLS(df["delta_spread"], x).fit()
    coef = model.params["spread_lag"]

    if coef >= 0:
        return np.inf

    return -np.log(2) / coef


def _compute_raw_results(
    prices: pd.DataFrame,
    pairs: pd.DataFrame,
    max_pvalue: float,
    halflife_range: tuple,
    require_johansen: bool = True,
) -> pd.DataFrame:
    """Roda os testes de cointegracao para todos os pares, sem filtrar os resultados.

    Args:
        require_johansen: se True, o criterio de aprovacao ('passed') exige
            johansen_passed=True alem de eg_pvalue e half-life. Se False,
            'passed' considera apenas eg_pvalue e half-life (usado na
            selecao dinamica por janela deslizante).

    Returns:
        DataFrame com uma linha por par testado com sucesso, incluindo a
        coluna booleana 'passed' indicando se o par atende aos criterios.
    """
    results = []
    rejected_halflife = 0
    eg_passed = 0
    johansen_passed_count = 0

    for _, row in pairs.iterrows():
        ticker_a, ticker_b, correlation = row["ticker_a"], row["ticker_b"], row["correlation"]

        try:
            price_a = prices[ticker_a].dropna()
            price_b = prices[ticker_b].dropna()
            aligned = pd.concat([price_a, price_b], axis=1).dropna()
            price_a, price_b = aligned[ticker_a], aligned[ticker_b]

            eg_pvalue, eg_stat, hedge_ratio = _engle_granger(price_a, price_b)
            if eg_pvalue < max_pvalue:
                eg_passed += 1

            johansen_ok = _johansen_passed(price_a, price_b)
            if johansen_ok:
                johansen_passed_count += 1

            spread = price_a - hedge_ratio * price_b
            half_life = _half_life(spread)

            halflife_ok = halflife_range[0] <= half_life <= halflife_range[1]
            eg_ok = eg_pvalue < max_pvalue
            passes_filters = eg_ok and halflife_ok and (johansen_ok if require_johansen else True)

            if eg_ok and johansen_ok and not halflife_ok:
                rejected_halflife += 1
                logger.warning(
                    "Par %s-%s rejeitado por half-life fora do range (%.1f dias)",
                    ticker_a, ticker_b, half_life,
                )

            results.append({
                "ticker_a": ticker_a,
                "ticker_b": ticker_b,
                "correlation": correlation,
                "eg_pvalue": eg_pvalue,
                "eg_stat": eg_stat,
                "hedge_ratio_ols": hedge_ratio,
                "johansen_passed": johansen_ok,
                "half_life": half_life,
                "spread_mean": spread.mean(),
                "spread_std": spread.std(),
                "passed": passes_filters,
            })

        except Exception as exc:
            logger.warning("Falha ao testar par %s-%s: %s", ticker_a, ticker_b, exc)
            continue

    logger.info("Pares testados: %d", len(pairs))
    logger.info("Aprovados em Engle-Granger (p < %.2f): %d", max_pvalue, eg_passed)
    logger.info("Aprovados em Johansen: %d", johansen_passed_count)
    logger.info("Rejeitados por half-life fora do range %s: %d", halflife_range, rejected_halflife)
    logger.info("Pares finais aprovados: %d", sum(r["passed"] for r in results))

    columns = [
        "ticker_a", "ticker_b", "correlation", "eg_pvalue", "eg_stat",
        "hedge_ratio_ols", "johansen_passed", "half_life", "spread_mean", "spread_std", "passed",
    ]
    if not results:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(results)[columns]


def test_cointegration(
    prices: pd.DataFrame,
    pairs: pd.DataFrame,
    max_pvalue: float = 0.05,
    halflife_range: tuple = (5, 126),
    lookback_days: int = None,
) -> pd.DataFrame:
    """Testa cointegracao (Engle-Granger + Johansen) e half-life para cada par candidato.

    Para cada par, roda o teste de Engle-Granger (com a regressao OLS para
    obter o hedge ratio), o teste de Johansen, e calcula o half-life do
    spread. Mantem apenas pares com eg_pvalue < max_pvalue, johansen
    aprovado, e half-life dentro de halflife_range.

    Args:
        prices: DataFrame de precos ajustados, indice Date, colunas = tickers.
        pairs: DataFrame com colunas ticker_a, ticker_b, correlation (saida
            de get_correlated_pairs).
        max_pvalue: p-value maximo do teste de Engle-Granger para aprovacao.
        halflife_range: (min, max) de half-life em dias para o par ser operavel.
        lookback_days: se fornecido, usa apenas os ultimos N pregoes do
            historico de precos para rodar os testes. Se None, usa o
            historico completo.

    Returns:
        DataFrame com colunas ticker_a, ticker_b, correlation, eg_pvalue,
        eg_stat, hedge_ratio_ols, johansen_passed, half_life, spread_mean,
        spread_std, ordenado por eg_pvalue crescente. Contem apenas os
        pares que passaram todos os filtros.
    """
    if lookback_days is not None:
        prices = prices.tail(lookback_days)

    raw = _compute_raw_results(prices, pairs, max_pvalue, halflife_range)

    columns = [
        "ticker_a", "ticker_b", "correlation", "eg_pvalue", "eg_stat",
        "hedge_ratio_ols", "johansen_passed", "half_life", "spread_mean", "spread_std",
    ]
    out = raw[raw["passed"]] if not raw.empty else raw
    out = out.sort_values("eg_pvalue", ascending=True).reset_index(drop=True)
    return out[columns] if not out.empty else pd.DataFrame(columns=columns)


def find_rolling_pairs(
    prices: pd.DataFrame,
    pairs: pd.DataFrame,
    train_days: int = 504,
    test_days: int = 63,
    step_days: int = 63,
    max_pvalue: float = 0.05,
    halflife_range: tuple = (5, 126),
) -> pd.DataFrame:
    """Selecao dinamica de pares com janela deslizante (walk-forward).

    Para cada janela de treino de train_days pregoes, roda o teste de
    Engle-Granger e o calculo de half-life (sem exigir Johansen) e registra
    os pares aprovados, junto com o periodo de teste (test_days pregoes
    seguintes) em que esses pares seriam operados. A janela desliza
    step_days pregoes a cada iteracao, simulando como um trader re-seleciona
    pares periodicamente em producao.

    Args:
        prices: DataFrame de precos ajustados, indice Date, colunas = tickers.
        pairs: DataFrame com colunas ticker_a, ticker_b, correlation (saida
            de get_correlated_pairs).
        train_days: numero de pregoes na janela de treino.
        test_days: numero de pregoes na janela de teste (periodo de operacao).
        step_days: passo de deslizamento da janela entre iteracoes.
        max_pvalue: p-value maximo do teste de Engle-Granger para aprovacao.
        halflife_range: (min, max) de half-life em dias para o par ser operavel.

    Returns:
        DataFrame com colunas window_start, window_end, test_start, test_end,
        ticker_a, ticker_b, eg_pvalue, half_life, hedge_ratio_ols — uma linha
        por par aprovado em cada janela.
    """
    records = []
    n = len(prices)
    n_windows = 0

    start = 0
    while start + train_days + test_days <= n:
        train_slice = prices.iloc[start: start + train_days]
        test_slice = prices.iloc[start + train_days: start + train_days + test_days]
        n_windows += 1

        raw = _compute_raw_results(
            train_slice, pairs, max_pvalue, halflife_range, require_johansen=False
        )
        approved = raw[raw["passed"]] if not raw.empty else raw

        for _, row in approved.iterrows():
            records.append({
                "window_start": train_slice.index.min(),
                "window_end": train_slice.index.max(),
                "test_start": test_slice.index.min(),
                "test_end": test_slice.index.max(),
                "ticker_a": row["ticker_a"],
                "ticker_b": row["ticker_b"],
                "eg_pvalue": row["eg_pvalue"],
                "half_life": row["half_life"],
                "hedge_ratio_ols": row["hedge_ratio_ols"],
            })

        start += step_days

    logger.info("Janelas testadas: %d (train=%d, test=%d, step=%d)", n_windows, train_days, test_days, step_days)
    logger.info("Total de selecoes par-janela: %d", len(records))

    columns = [
        "window_start", "window_end", "test_start", "test_end",
        "ticker_a", "ticker_b", "eg_pvalue", "half_life", "hedge_ratio_ols",
    ]
    if not records:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(records)[columns]


def summarize_pair(prices: pd.DataFrame, ticker_a: str, ticker_b: str, hedge_ratio: float) -> None:
    """Plota precos normalizados, spread e z-score do spread (janela de 60 dias) para um par.

    Args:
        prices: DataFrame de precos ajustados, indice Date, colunas = tickers.
        ticker_a: ticker do primeiro ativo.
        ticker_b: ticker do segundo ativo.
        hedge_ratio: coeficiente usado para calcular o spread = price_a - hedge_ratio * price_b.
    """
    aligned = prices[[ticker_a, ticker_b]].dropna()
    price_a, price_b = aligned[ticker_a], aligned[ticker_b]

    normalized = aligned / aligned.iloc[0]
    spread = price_a - hedge_ratio * price_b

    rolling_mean = spread.rolling(ZSCORE_WINDOW).mean()
    rolling_std = spread.rolling(ZSCORE_WINDOW).std()
    zscore = (spread - rolling_mean) / rolling_std

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(normalized.index, normalized[ticker_a], label=ticker_a)
    axes[0].plot(normalized.index, normalized[ticker_b], label=ticker_b)
    axes[0].set_title(f"Precos normalizados: {ticker_a} vs {ticker_b}")
    axes[0].legend()

    axes[1].plot(spread.index, spread.values, color="tab:purple")
    axes[1].axhline(spread.mean(), color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title(f"Spread = {ticker_a} - {hedge_ratio:.3f} * {ticker_b}")

    axes[2].plot(zscore.index, zscore.values, color="tab:green")
    axes[2].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[2].axhline(2, color="red", linestyle=":", linewidth=0.8)
    axes[2].axhline(-2, color="red", linestyle=":", linewidth=0.8)
    axes[2].set_title(f"Z-score do spread (janela de {ZSCORE_WINDOW} dias)")

    fig.tight_layout()
    plt.show()


def _build_comparison(full_raw: pd.DataFrame, lookback_raw: pd.DataFrame) -> pd.DataFrame:
    """Monta a tabela comparativa de eg_pvalue/half_life entre historico completo e janela curta."""
    full_idx = full_raw.set_index(["ticker_a", "ticker_b"])
    lookback_idx = lookback_raw.set_index(["ticker_a", "ticker_b"])

    rows = []
    for key in full_idx.index:
        rows.append({
            "ticker_a": key[0],
            "ticker_b": key[1],
            "eg_pvalue_full": full_idx["eg_pvalue"].get(key, np.nan),
            "eg_pvalue_2yr": lookback_idx["eg_pvalue"].get(key, np.nan),
            "half_life_full": full_idx["half_life"].get(key, np.nan),
            "half_life_2yr": lookback_idx["half_life"].get(key, np.nan),
            "passed_full": bool(full_idx["passed"].get(key, False)),
            "passed_2yr": bool(lookback_idx["passed"].get(key, False)),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    prices = load_prices()
    correlated_pairs = get_correlated_pairs(prices)

    raw_full = _compute_raw_results(prices, correlated_pairs, max_pvalue=0.05, halflife_range=(5, 126))
    cointegrated_full = test_cointegration(prices, correlated_pairs)
    print("Pares aprovados (historico completo):")
    print(cointegrated_full.to_string(index=False))

    prices_2yr = prices.tail(504)
    raw_2yr = _compute_raw_results(prices_2yr, correlated_pairs, max_pvalue=0.05, halflife_range=(5, 126))
    cointegrated_2yr = test_cointegration(prices, correlated_pairs, lookback_days=504)
    print("\nPares aprovados (ultimos 2 anos / 504 pregoes):")
    print(cointegrated_2yr.to_string(index=False))

    comparison = _build_comparison(raw_full, raw_2yr)
    print("\nComparativo full vs 2yr:")
    print(comparison.to_string(index=False))

    rolling = find_rolling_pairs(prices, correlated_pairs)

    n_windows = rolling[["window_start", "window_end"]].drop_duplicates().shape[0]
    print(f"\nJanelas testadas: {n_windows}")

    if not rolling.empty:
        freq = (
            rolling.groupby(["ticker_a", "ticker_b"])
            .size()
            .sort_values(ascending=False)
            .rename("n_janelas")
        )
        print("\nPares mais frequentes nas janelas:")
        print(freq.to_string())

        per_window = rolling.groupby(["window_start", "window_end"]).size().sort_values(ascending=False)
        print("\nJanela com mais pares selecionados:")
        print(per_window.head(1).to_string())
    else:
        print("\nNenhum par aprovado em nenhuma janela.")

    print("\nTabela completa de selecoes por janela:")
    print(rolling.to_string(index=False))

    best_source = cointegrated_2yr if not cointegrated_2yr.empty else cointegrated_full
    if not best_source.empty:
        best = best_source.iloc[0]
        summarize_pair(prices, best["ticker_a"], best["ticker_b"], best["hedge_ratio_ols"])
