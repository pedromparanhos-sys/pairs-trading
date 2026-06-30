"""Filtragem inicial de pares por correlacao de retornos log antes dos testes estatisticos."""

import logging
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.loader import get_universe, load_prices

logger = logging.getLogger(__name__)

SECTOR_COLORS = {
    "energy": "tab:orange",
    "banks": "tab:blue",
    "retail": "tab:green",
    "tech": "tab:purple",
    "etfs": "tab:red",
}


def _log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calcula retornos logaritmicos diarios a partir dos precos ajustados."""
    return np.log(prices / prices.shift(1)).dropna()


def get_correlated_pairs(prices: pd.DataFrame, min_corr: float = 0.80) -> pd.DataFrame:
    """Encontra pares de tickers com correlacao de Pearson acima de um limiar.

    A correlacao e calculada sobre os retornos logaritmicos diarios (nao sobre
    os precos), pois precos em tendencia geram correlacao espuria.

    Args:
        prices: DataFrame de precos ajustados, indice Date, colunas = tickers.
        min_corr: correlacao minima (absoluta de Pearson) para um par ser mantido.

    Returns:
        DataFrame com colunas ticker_a, ticker_b, correlation, ordenado por
        correlation decrescente.
    """
    returns = _log_returns(prices)
    corr_matrix = returns.corr(method="pearson")

    tickers = corr_matrix.columns.tolist()
    records = []
    for ticker_a, ticker_b in combinations(tickers, 2):
        records.append((ticker_a, ticker_b, corr_matrix.loc[ticker_a, ticker_b]))

    pairs = pd.DataFrame(records, columns=["ticker_a", "ticker_b", "correlation"])
    total_candidates = len(pairs)

    filtered = pairs[pairs["correlation"] >= min_corr].sort_values(
        "correlation", ascending=False
    ).reset_index(drop=True)

    logger.info("Pares candidatos: %d", total_candidates)
    logger.info("Pares com correlacao >= %.2f: %d", min_corr, len(filtered))
    logger.info("Top 10 pares por correlacao:\n%s", filtered.head(10).to_string(index=False))

    return filtered


def plot_correlation_matrix(prices: pd.DataFrame) -> None:
    """Plota um heatmap da matriz de correlacao dos retornos log, agrupado por setor.

    Os tickers sao reordenados por setor (conforme UNIVERSE) e os rotulos dos
    eixos sao coloridos de acordo com a cor do respectivo setor.

    Args:
        prices: DataFrame de precos ajustados, indice Date, colunas = tickers.
    """
    universe = get_universe()
    ordered_tickers = [t for sector_tickers in universe.values() for t in sector_tickers if t in prices.columns]
    ticker_sector = {t: sector for sector, tickers in universe.items() for t in tickers}

    returns = _log_returns(prices)
    corr_matrix = returns.corr(method="pearson").loc[ordered_tickers, ordered_tickers]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(ordered_tickers)))
    ax.set_yticks(range(len(ordered_tickers)))
    ax.set_xticklabels(ordered_tickers, rotation=90)
    ax.set_yticklabels(ordered_tickers)

    for tick_label, ticker in zip(ax.get_xticklabels(), ordered_tickers):
        tick_label.set_color(SECTOR_COLORS.get(ticker_sector.get(ticker), "black"))
    for tick_label, ticker in zip(ax.get_yticklabels(), ordered_tickers):
        tick_label.set_color(SECTOR_COLORS.get(ticker_sector.get(ticker), "black"))

    # Linhas separando os setores
    boundary = 0
    for sector_tickers in universe.values():
        boundary += len([t for t in sector_tickers if t in ordered_tickers])
        ax.axhline(boundary - 0.5, color="black", linewidth=0.8)
        ax.axvline(boundary - 0.5, color="black", linewidth=0.8)

    fig.colorbar(im, ax=ax, label="Correlacao (Pearson)")
    ax.set_title("Matriz de correlacao - retornos log diarios (agrupado por setor)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    prices = load_prices()
    pairs = get_correlated_pairs(prices)

    print(f"Top 10 pares por correlacao:")
    print(pairs.head(10).to_string(index=False))

    plot_correlation_matrix(prices)
