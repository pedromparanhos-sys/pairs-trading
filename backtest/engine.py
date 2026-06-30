"""Simulacao de backtest da estrategia de pairs trading com custos de transacao reais."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.loader import load_prices
from kalman.filter import compute_spread, compute_zscore, get_dynamic_hedge_ratio
from signals.zscore import generate_signals

logger = logging.getLogger(__name__)

COMMISSION_PER_SHARE = 0.005
SLIPPAGE_RATE = 0.0005
FIGURES_DIR = Path("reports/figures")


def run_backtest(
    prices_a: pd.Series,
    prices_b: pd.Series,
    signals: pd.Series,
    hedge_ratio: pd.Series,
    initial_capital: float = 100_000,
) -> pd.DataFrame:
    """Simula a estrategia de pairs trading dia a dia, com custos reais de transacao.

    Quando o sinal passa de 0 para +-1, abre uma posicao (1 unidade de A e
    int(shares_a * hedge_ratio) unidades de B, dimensionadas para usar o
    capital base fixo de initial_capital). Quando o sinal volta a 0, fecha a
    posicao e realiza o PnL do trade. O capital nao e reinvestido: toda
    nova posicao e dimensionada com base em initial_capital, nao no
    portfolio_value corrente.

    PnL bruto do trade = variacao do spread (price_a - hedge_ratio[t]*price_b)
    entre entrada e saida, multiplicada pelo numero de acoes de A e pela
    direcao do trade. PnL liquido = PnL bruto - custo de entrada - custo de
    saida.

    Custos por lado: comissao de $0.005/acao + slippage de 0.05% do valor
    da operacao.

    Args:
        prices_a: serie de precos do ativo dependente.
        prices_b: serie de precos do ativo independente.
        signals: serie de sinais (+1/0/-1), mesmo indice dos precos.
        hedge_ratio: serie do hedge ratio dinamico (Kalman), mesmo indice.
        initial_capital: capital base fixo usado para dimensionar cada trade.

    Returns:
        DataFrame com colunas date, portfolio_value, daily_return,
        trade_pnl, costs, position. trade_pnl e costs sao zero nos dias sem
        evento de entrada/saida.
    """
    aligned = pd.concat([prices_a, prices_b, signals, hedge_ratio], axis=1).dropna()
    aligned.columns = ["price_a", "price_b", "signal", "hedge_ratio"]
    aligned["spread"] = compute_spread(prices_a, prices_b, hedge_ratio).reindex(aligned.index)

    n = len(aligned)
    portfolio_value = np.empty(n)
    trade_pnl = np.zeros(n)
    costs = np.zeros(n)

    capital = initial_capital
    prev_signal = 0
    direction = 0
    shares_a = shares_b = 0
    entry_spread = 0.0
    entry_cost = 0.0

    for i in range(n):
        sig = aligned["signal"].iat[i]
        price_a_t = aligned["price_a"].iat[i]
        price_b_t = aligned["price_b"].iat[i]
        hr_t = aligned["hedge_ratio"].iat[i]
        spread_t = aligned["spread"].iat[i]

        if prev_signal == 0 and sig != 0:
            direction = sig
            shares_a = int(initial_capital / (price_a_t + hr_t * price_b_t))
            shares_b = int(shares_a * hr_t)
            entry_spread = spread_t
            entry_cost = COMMISSION_PER_SHARE * (shares_a + shares_b) + SLIPPAGE_RATE * (
                shares_a * price_a_t + shares_b * price_b_t
            )
            costs[i] += entry_cost
            capital -= entry_cost

        elif prev_signal != 0 and sig == 0:
            exit_cost = COMMISSION_PER_SHARE * (shares_a + shares_b) + SLIPPAGE_RATE * (
                shares_a * price_a_t + shares_b * price_b_t
            )
            gross_pnl = direction * shares_a * (spread_t - entry_spread)
            net_pnl = gross_pnl - entry_cost - exit_cost

            trade_pnl[i] = net_pnl
            costs[i] += exit_cost
            capital += gross_pnl - exit_cost

            shares_a = shares_b = 0
            direction = 0

        portfolio_value[i] = capital
        prev_signal = sig

    results = pd.DataFrame({
        "portfolio_value": portfolio_value,
        "trade_pnl": trade_pnl,
        "costs": costs,
        "position": aligned["signal"].values,
    }, index=aligned.index)
    results.index.name = "date"
    results["daily_return"] = results["portfolio_value"].pct_change().fillna(0)
    results = results.reset_index()[
        ["date", "portfolio_value", "daily_return", "trade_pnl", "costs", "position"]
    ]
    results.attrs["initial_capital"] = initial_capital

    n_trades = int((results["trade_pnl"] != 0).sum())
    logger.info("Backtest concluido: %d trades fechados, custo total $%.2f", n_trades, costs.sum())

    return results


def compute_metrics(results_df: pd.DataFrame) -> dict:
    """Calcula metricas de performance a partir do resultado de run_backtest.

    Args:
        results_df: DataFrame retornado por run_backtest.

    Returns:
        Dict com total_return_pct, annualized_return, sharpe_ratio,
        sortino_ratio, max_drawdown_pct, win_rate, profit_factor,
        total_costs, gross_return_pct.
    """
    initial_capital = results_df.attrs.get("initial_capital", results_df["portfolio_value"].iloc[0])
    final_value = results_df["portfolio_value"].iloc[-1]

    total_return_pct = (final_value - initial_capital) / initial_capital * 100

    n_days = len(results_df)
    years = n_days / 252
    annualized_return = ((1 + total_return_pct / 100) ** (1 / years) - 1) * 100 if years > 0 else 0.0

    daily_returns = results_df["daily_return"]
    sharpe_ratio = (
        daily_returns.mean() / daily_returns.std() * np.sqrt(252) if daily_returns.std() > 0 else 0.0
    )

    downside_returns = daily_returns[daily_returns < 0]
    downside_std = downside_returns.std()
    sortino_ratio = (
        daily_returns.mean() / downside_std * np.sqrt(252) if downside_std and downside_std > 0 else 0.0
    )

    running_max = results_df["portfolio_value"].cummax()
    drawdown = (results_df["portfolio_value"] - running_max) / running_max
    max_drawdown_pct = drawdown.min() * 100

    closed_trades = results_df.loc[results_df["trade_pnl"] != 0, "trade_pnl"]
    win_rate = (closed_trades > 0).mean() * 100 if len(closed_trades) else 0.0

    gains = closed_trades[closed_trades > 0].sum()
    losses = closed_trades[closed_trades < 0].sum()
    profit_factor = gains / abs(losses) if losses != 0 else np.inf

    total_costs = results_df["costs"].sum()
    gross_return_pct = total_return_pct + total_costs / initial_capital * 100

    return {
        "total_return_pct": total_return_pct,
        "annualized_return": annualized_return,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "max_drawdown_pct": max_drawdown_pct,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "total_costs": total_costs,
        "gross_return_pct": gross_return_pct,
    }


def plot_backtest(results_df: pd.DataFrame, ticker_a: str, ticker_b: str) -> None:
    """Plota a curva de equity, o drawdown e o PnL acumulado por trade.

    Subplots: (1) portfolio_value ao longo do tempo, (2) drawdown em
    percentual, (3) PnL liquido por trade em barras (verde positivo,
    vermelho negativo).

    Args:
        results_df: DataFrame retornado por run_backtest.
        ticker_a: nome do ativo dependente (para titulos).
        ticker_b: nome do ativo independente (para titulos).
    """
    running_max = results_df["portfolio_value"].cummax()
    drawdown = (results_df["portfolio_value"] - running_max) / running_max * 100

    trades = results_df[results_df["trade_pnl"] != 0]
    colors = ["green" if pnl > 0 else "red" for pnl in trades["trade_pnl"]]

    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=False)

    axes[0].plot(results_df["date"], results_df["portfolio_value"], color="tab:blue")
    axes[0].set_title(f"Curva de equity - {ticker_a}/{ticker_b}")

    axes[1].fill_between(results_df["date"], drawdown, 0, color="tab:red", alpha=0.4)
    axes[1].set_title("Drawdown (%)")

    axes[2].bar(trades["date"], trades["trade_pnl"], color=colors, width=2)
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("PnL liquido por trade")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "backtest_equity.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    prices = load_prices()
    ticker_a, ticker_b = "QQQ", "XLK"
    price_a, price_b = prices[ticker_a], prices[ticker_b]

    hedge_ratio = get_dynamic_hedge_ratio(price_a, price_b)
    spread = compute_spread(price_a, price_b, hedge_ratio)
    zscore = compute_zscore(spread, window=30)
    signals = generate_signals(zscore, entry_threshold=2.0, exit_threshold=0.5, stop_threshold=3.5)

    results = run_backtest(price_a, price_b, signals, hedge_ratio, initial_capital=100_000)
    metrics = compute_metrics(results)

    print(f"Metricas de backtest - {ticker_a}/{ticker_b}")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    plot_backtest(results, ticker_a, ticker_b)
