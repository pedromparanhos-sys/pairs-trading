"""Walk-forward (janela deslizante) para validar a robustez out-of-sample da estrategia."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.engine import compute_metrics, run_backtest
from data.loader import load_prices
from kalman.filter import compute_spread, fit_kalman
from signals.zscore import generate_signals

logger = logging.getLogger(__name__)

TRAIN_DAYS = 504
TEST_DAYS = 126
STEP_DAYS = 126
FIGURES_DIR = Path("reports/figures")


def _filter_forward(kf, last_mean, last_cov, price_a_test: pd.Series, price_b_test: pd.Series) -> pd.Series:
    """Continua o Kalman Filter ja treinado para frente, atualizando passo a passo no periodo de teste.

    Usa kf.filter_update tick a tick, sem reestimar as covariancias (essas
    foram fixadas via EM no treino) — garante que o hedge ratio de teste e
    calculado apenas com informacao disponivel até aquele instante,
    continuando o estado a partir do ultimo instante do treino.

    Args:
        kf: KalmanFilter ja treinado (via fit_kalman) no periodo de treino.
        last_mean: ultimo estado filtrado/suavizado do treino ([beta, alpha]).
        last_cov: ultima covariancia do estado do treino.
        price_a_test: precos do ativo dependente no periodo de teste.
        price_b_test: precos do ativo independente no periodo de teste.

    Returns:
        Series com o hedge ratio beta[t] para cada timestamp do teste.
    """
    aligned = pd.concat([price_a_test, price_b_test], axis=1).dropna()
    obs = aligned.iloc[:, 0].values
    regressor = aligned.iloc[:, 1].values

    state_mean, state_cov = last_mean, last_cov
    betas = []

    for t in range(len(obs)):
        observation_matrix = np.array([[regressor[t], 1.0]])
        state_mean, state_cov = kf.filter_update(
            state_mean, state_cov,
            observation=obs[t],
            observation_matrix=observation_matrix,
        )
        betas.append(state_mean[0])

    return pd.Series(betas, index=aligned.index, name="hedge_ratio")


def walk_forward_backtest(
    price_a: pd.Series,
    price_b: pd.Series,
    train_days: int = TRAIN_DAYS,
    test_days: int = TEST_DAYS,
    step_days: int = STEP_DAYS,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_threshold: float = 3.5,
    initial_capital: float = 100_000,
) -> pd.DataFrame:
    """Roda o backtest de pairs trading em janelas deslizantes treino/teste (walk-forward).

    Para cada janela: ajusta o Kalman Filter apenas com os dados de treino
    (train_days pregoes), calcula o hedge ratio medio e o spread mean/std do
    treino, e continua o Kalman para frente (sem reestimar) sobre o periodo
    de teste (test_days pregoes) para obter o hedge ratio out-of-sample. O
    z-score de teste e normalizado com o mean/std do spread de TREINO
    (nunca com estatisticas do teste), eliminando look-ahead. Gera sinais e
    roda run_backtest() em cada janela de teste, deslizando step_days
    pregoes a cada iteracao.

    Args:
        price_a: serie de precos do ativo dependente (QQQ).
        price_b: serie de precos do ativo independente (XLK).
        train_days: numero de pregoes na janela de treino.
        test_days: numero de pregoes na janela de teste (out-of-sample).
        step_days: passo de deslizamento da janela entre iteracoes.
        entry_threshold, exit_threshold, stop_threshold: parametros de
            generate_signals, fixos em todas as janelas.
        initial_capital: capital base usado em cada janela de teste
            (independente entre janelas, sem reinvestimento entre elas).

    Returns:
        DataFrame com uma linha por janela: train_start, train_end,
        test_start, test_end, sharpe, total_return_pct, win_rate, n_trades,
        total_costs. O atributo .attrs["oos_daily"] contem o DataFrame
        diario concatenado de todas as janelas de teste (com a coluna
        window_id), usado por plot_walk_forward.
    """
    aligned = pd.concat([price_a, price_b], axis=1).dropna()
    aligned.columns = ["price_a", "price_b"]
    n = len(aligned)

    records = []
    oos_daily_frames = []
    window_id = 0
    start = 0

    while start + train_days + test_days <= n:
        train = aligned.iloc[start: start + train_days]
        test = aligned.iloc[start + train_days: start + train_days + test_days]

        kf, means, covariances = fit_kalman(train["price_a"], train["price_b"])
        hedge_ratio_train = pd.Series(means[:, 0], index=train.index, name="hedge_ratio")
        spread_train = compute_spread(train["price_a"], train["price_b"], hedge_ratio_train)
        spread_mean = spread_train.mean()
        spread_std = spread_train.std()

        hedge_ratio_test = _filter_forward(kf, means[-1], covariances[-1], test["price_a"], test["price_b"])
        spread_test = compute_spread(test["price_a"], test["price_b"], hedge_ratio_test)
        zscore_test = (spread_test - spread_mean) / spread_std

        signals_test = generate_signals(
            zscore_test,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
            stop_threshold=stop_threshold,
        )

        results_test = run_backtest(
            test["price_a"], test["price_b"], signals_test, hedge_ratio_test, initial_capital=initial_capital
        )
        metrics_test = compute_metrics(results_test)
        n_trades = int((results_test["trade_pnl"] != 0).sum())

        records.append({
            "train_start": train.index.min(),
            "train_end": train.index.max(),
            "test_start": test.index.min(),
            "test_end": test.index.max(),
            "sharpe": metrics_test["sharpe_ratio"],
            "total_return_pct": metrics_test["total_return_pct"],
            "win_rate": metrics_test["win_rate"],
            "n_trades": n_trades,
            "total_costs": metrics_test["total_costs"],
        })

        daily = results_test[["date", "daily_return"]].copy()
        daily["window_id"] = window_id
        oos_daily_frames.append(daily)

        window_id += 1
        start += step_days

    logger.info("Janelas walk-forward testadas: %d", len(records))

    columns = [
        "train_start", "train_end", "test_start", "test_end",
        "sharpe", "total_return_pct", "win_rate", "n_trades", "total_costs",
    ]
    window_results = pd.DataFrame(records)[columns] if records else pd.DataFrame(columns=columns)

    oos_daily = pd.concat(oos_daily_frames, ignore_index=True) if oos_daily_frames else pd.DataFrame(
        columns=["date", "daily_return", "window_id"]
    )
    oos_daily["cumulative_return"] = (1 + oos_daily["daily_return"]).cumprod() - 1
    window_results.attrs["oos_daily"] = oos_daily

    return window_results


def plot_walk_forward(window_results: pd.DataFrame) -> None:
    """Plota o Sharpe ratio por janela de teste e o retorno acumulado out-of-sample.

    Subplots: (1) Sharpe ratio por janela (barras, com linha tracejada em
    Sharpe=0), (2) retorno acumulado out-of-sample, concatenando os retornos
    diarios de todas as janelas de teste em sequencia.

    Args:
        window_results: DataFrame retornado por walk_forward_backtest (deve
            conter o atributo .attrs["oos_daily"]).
    """
    oos_daily = window_results.attrs["oos_daily"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    window_labels = [f"{i}" for i in range(len(window_results))]
    colors = ["green" if s > 0 else "red" for s in window_results["sharpe"]]
    axes[0].bar(window_labels, window_results["sharpe"], color=colors)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_title("Sharpe ratio por janela de teste (out-of-sample)")
    axes[0].set_xlabel("Janela")

    axes[1].plot(oos_daily["date"], oos_daily["cumulative_return"] * 100, color="tab:blue")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("Retorno acumulado out-of-sample (%)")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "walk_forward_results.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    prices = load_prices()
    ticker_a, ticker_b = "QQQ", "XLK"
    price_a, price_b = prices[ticker_a], prices[ticker_b]

    window_results = walk_forward_backtest(price_a, price_b)

    print(f"Resultados walk-forward - {ticker_a}/{ticker_b}")
    print(window_results.to_string(index=False))

    print("\nMetricas agregadas:")
    print(f"  Sharpe medio: {window_results['sharpe'].mean():.4f}")
    pct_positive = (window_results["total_return_pct"] > 0).mean() * 100
    print(f"  % de janelas com retorno positivo: {pct_positive:.2f}%")
    oos_daily = window_results.attrs["oos_daily"]
    total_oos_return = (oos_daily["cumulative_return"].iloc[-1]) * 100
    print(f"  Retorno total out-of-sample acumulado: {total_oos_return:.2f}%")

    plot_walk_forward(window_results)
