"""Geracao de sinais de entrada/saida a partir do z-score do spread."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from kalman.filter import compute_spread, compute_zscore, get_dynamic_hedge_ratio
from data.loader import load_prices

logger = logging.getLogger(__name__)

ENTRY_THRESHOLD = 2.0
EXIT_THRESHOLD = 0.5
STOP_THRESHOLD = 3.5
FIGURES_DIR = Path("reports/figures")


def generate_signals(
    zscore: pd.Series,
    entry_threshold: float = ENTRY_THRESHOLD,
    exit_threshold: float = EXIT_THRESHOLD,
    stop_threshold: float = STOP_THRESHOLD,
) -> pd.Series:
    """Gera sinais de posicao (+1 long, -1 short, 0 sem posicao) a partir do z-score.

    Implementado como maquina de estados processada tick a tick (sem
    vetorizacao), para garantir que a decisao em cada timestamp depende
    apenas do estado anterior e do z-score atual — sem look-ahead.

    Regras:
        Sem posicao: entra long (+1) se z < -entry_threshold;
                     entra short (-1) se z > +entry_threshold.
        Long ativo:  sai (0) se z > -exit_threshold;
                     stop loss (0) se z < -stop_threshold.
        Short ativo: sai (0) se z < +exit_threshold;
                     stop loss (0) se z > +stop_threshold.

    Args:
        zscore: serie do z-score do spread (pode conter NaNs no inicio,
            durante a janela de aquecimento).
        entry_threshold: |z| acima do qual uma nova posicao e aberta.
        exit_threshold: |z| abaixo do qual uma posicao aberta e encerrada
            por reversao a media.
        stop_threshold: |z| acima do qual uma posicao aberta e encerrada
            por stop loss.

    Returns:
        Series de sinais (+1/0/-1), mesmo indice de zscore.
    """
    position = 0
    signals = []

    for z in zscore.values:
        if pd.isna(z):
            signals.append(0)
            continue

        if position == 0:
            if z < -entry_threshold:
                position = 1
            elif z > entry_threshold:
                position = -1
        elif position == 1:
            if z < -stop_threshold:
                position = 0
            elif z > -exit_threshold:
                position = 0
        elif position == -1:
            if z > stop_threshold:
                position = 0
            elif z < exit_threshold:
                position = 0

        signals.append(position)

    return pd.Series(signals, index=zscore.index, name="signal")


def compute_position_series(
    signals: pd.Series,
    price_a: pd.Series,
    price_b: pd.Series,
    hedge_ratio: pd.Series,
) -> pd.DataFrame:
    """Converte sinais em posicoes reais nos dois ativos do par.

    Long (+1): compra 1 unidade de A, vende hedge_ratio unidades de B.
    Short (-1): vende 1 unidade de A, compra hedge_ratio unidades de B.

    Args:
        signals: Series de sinais (+1/0/-1).
        price_a: serie de precos do ativo dependente (apenas para alinhar indice).
        price_b: serie de precos do ativo independente (apenas para alinhar indice).
        hedge_ratio: serie (ou escalar) do hedge ratio.

    Returns:
        DataFrame com colunas signal, position_a, position_b, indexado pela
        intersecao dos indices de entrada.
    """
    aligned = pd.concat([signals, price_a, price_b], axis=1).dropna()
    aligned.columns = ["signal", "price_a", "price_b"]

    if isinstance(hedge_ratio, pd.Series):
        aligned = aligned.join(hedge_ratio.rename("hedge_ratio"), how="inner")
    else:
        aligned["hedge_ratio"] = hedge_ratio

    aligned["position_a"] = aligned["signal"]
    aligned["position_b"] = -aligned["signal"] * aligned["hedge_ratio"]

    return aligned[["signal", "position_a", "position_b"]]


def summarize_signals(
    signals: pd.Series, zscore: pd.Series, stop_threshold: float = STOP_THRESHOLD
) -> dict:
    """Calcula estatisticas descritivas sobre os trades gerados pelos sinais.

    Args:
        signals: Series de sinais (+1/0/-1).
        zscore: serie do z-score do spread, mesmo indice de signals.
        stop_threshold: usado para classificar se uma saida foi por stop
            loss (deve ser igual ao stop_threshold usado em generate_signals).

    Returns:
        Dict com n_trades, n_long, n_short, n_stops, avg_holding_days,
        pct_time_invested.
    """
    signals = signals.reindex(zscore.index).fillna(0)

    trades = []
    current_direction = 0
    entry_idx = None

    positions = list(zip(signals.index, signals.values, zscore.values))

    for i, (ts, sig, z) in enumerate(positions):
        prev_direction = current_direction

        if prev_direction == 0 and sig != 0:
            entry_idx = i
        elif prev_direction != 0 and sig == 0:
            was_stop = (prev_direction == 1 and z < -stop_threshold) or (
                prev_direction == -1 and z > stop_threshold
            )
            holding_days = (ts - positions[entry_idx][0]).days
            trades.append({
                "direction": prev_direction,
                "holding_days": holding_days,
                "was_stop": was_stop,
            })

        current_direction = sig

    n_trades = len(trades)
    n_long = sum(1 for t in trades if t["direction"] == 1)
    n_short = sum(1 for t in trades if t["direction"] == -1)
    n_stops = sum(1 for t in trades if t["was_stop"])
    avg_holding_days = sum(t["holding_days"] for t in trades) / n_trades if n_trades else 0.0
    pct_time_invested = (signals != 0).mean() * 100

    return {
        "n_trades": n_trades,
        "n_long": n_long,
        "n_short": n_short,
        "n_stops": n_stops,
        "avg_holding_days": avg_holding_days,
        "pct_time_invested": pct_time_invested,
    }


def plot_signals(
    price_a: pd.Series,
    price_b: pd.Series,
    zscore: pd.Series,
    signals: pd.Series,
    ticker_a: str,
    ticker_b: str,
    entry_threshold: float = ENTRY_THRESHOLD,
    stop_threshold: float = STOP_THRESHOLD,
) -> None:
    """Plota precos normalizados com marcacoes de entrada/saida, z-score e posicao.

    Subplots: (1) precos normalizados com marcadores de entrada/saida,
    (2) z-score com bandas em +-entry_threshold e +-stop_threshold, com o
    fundo colorido pela posicao ativa (verde=long, vermelho=short),
    (3) posicao ao longo do tempo (+1/0/-1).

    Args:
        price_a: serie de precos do ativo dependente.
        price_b: serie de precos do ativo independente.
        zscore: serie do z-score do spread.
        signals: serie de sinais (+1/0/-1).
        ticker_a: nome do ativo dependente.
        ticker_b: nome do ativo independente.
        entry_threshold: usado para desenhar as bandas de entrada.
        stop_threshold: usado para desenhar as bandas de stop loss.
    """
    aligned = pd.concat([price_a, price_b, zscore, signals], axis=1).dropna()
    aligned.columns = [ticker_a, ticker_b, "zscore", "signal"]
    normalized = aligned[[ticker_a, ticker_b]] / aligned[[ticker_a, ticker_b]].iloc[0]

    prev_signal = aligned["signal"].shift(1).fillna(0)
    entries = aligned[(prev_signal == 0) & (aligned["signal"] != 0)]
    exits = aligned[(prev_signal != 0) & (aligned["signal"] == 0)]
    long_entries = entries[entries["signal"] == 1]
    short_entries = entries[entries["signal"] == -1]

    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)

    axes[0].plot(normalized.index, normalized[ticker_a], label=ticker_a, color="tab:blue")
    axes[0].plot(normalized.index, normalized[ticker_b], label=ticker_b, color="tab:orange")
    axes[0].scatter(long_entries.index, normalized.loc[long_entries.index, ticker_a],
                     marker="^", color="green", s=60, label="Entrada long", zorder=5)
    axes[0].scatter(short_entries.index, normalized.loc[short_entries.index, ticker_a],
                     marker="v", color="red", s=60, label="Entrada short", zorder=5)
    axes[0].scatter(exits.index, normalized.loc[exits.index, ticker_a],
                     marker="x", color="black", s=50, label="Saida", zorder=5)
    axes[0].set_title(f"Precos normalizados: {ticker_a} vs {ticker_b}")
    axes[0].legend(loc="upper left", fontsize=8)

    axes[1].plot(aligned.index, aligned["zscore"], color="tab:purple", linewidth=1)
    for level, style in [(entry_threshold, ":"), (-entry_threshold, ":"), (stop_threshold, "-."), (-stop_threshold, "-.")]:
        axes[1].axhline(level, color="red", linestyle=style, linewidth=0.8)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.6)

    in_long = aligned["signal"] == 1
    in_short = aligned["signal"] == -1
    axes[1].fill_between(aligned.index, axes[1].get_ylim()[0], axes[1].get_ylim()[1],
                          where=in_long, color="green", alpha=0.1)
    axes[1].fill_between(aligned.index, axes[1].get_ylim()[0], axes[1].get_ylim()[1],
                          where=in_short, color="red", alpha=0.1)
    axes[1].set_title("Z-score com bandas de entrada (pontilhado) e stop (tracejado)")

    axes[2].step(aligned.index, aligned["signal"], where="post", color="tab:blue")
    axes[2].set_yticks([-1, 0, 1])
    axes[2].set_title("Posicao ao longo do tempo")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "signals_overview.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    prices = load_prices()
    ticker_a, ticker_b = "QQQ", "XLK"
    price_a, price_b = prices[ticker_a], prices[ticker_b]

    hedge_ratio = get_dynamic_hedge_ratio(price_a, price_b)
    spread = compute_spread(price_a, price_b, hedge_ratio)
    zscore = compute_zscore(spread, window=60)

    signals = generate_signals(zscore)
    positions = compute_position_series(signals, price_a, price_b, hedge_ratio)
    stats = summarize_signals(signals, zscore)

    print(f"Estatisticas de sinais - {ticker_a}/{ticker_b}")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    target_half_life = 13
    entry_threshold = ENTRY_THRESHOLD
    stop_threshold = STOP_THRESHOLD
    sensitivity_rows = []

    for zscore_window in (20, 30, 60):
        zscore_w = compute_zscore(spread, window=zscore_window)
        for exit_threshold in (0.5, 1.0):
            signals_w = generate_signals(
                zscore_w,
                entry_threshold=entry_threshold,
                exit_threshold=exit_threshold,
                stop_threshold=stop_threshold,
            )
            stats_w = summarize_signals(signals_w, zscore_w, stop_threshold=stop_threshold)
            sensitivity_rows.append({
                "window": zscore_window,
                "exit_thresh": exit_threshold,
                "n_trades": stats_w["n_trades"],
                "n_stops": stats_w["n_stops"],
                "avg_holding_days": stats_w["avg_holding_days"],
                "pct_time_invested": stats_w["pct_time_invested"],
            })

    sensitivity = pd.DataFrame(sensitivity_rows)
    print("\nAnalise de sensibilidade (window x exit_threshold):")
    print(sensitivity.to_string(index=False))

    sensitivity["halflife_diff"] = (sensitivity["avg_holding_days"] - target_half_life).abs()
    closest = sensitivity[sensitivity["halflife_diff"] == sensitivity["halflife_diff"].min()]
    best = closest.sort_values("pct_time_invested", ascending=False).iloc[0]

    print(
        f"\nMelhor combinacao (avg_holding_days mais proximo de {target_half_life} dias, "
        f"maior pct_time_invested entre os empates):"
    )
    print(
        f"  window={best['window']}, exit_thresh={best['exit_thresh']}, "
        f"avg_holding_days={best['avg_holding_days']:.2f}, pct_time_invested={best['pct_time_invested']:.2f}%"
    )

    plot_signals(price_a, price_b, zscore, signals, ticker_a, ticker_b)
