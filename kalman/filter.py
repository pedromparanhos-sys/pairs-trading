"""Kalman Filter para hedge ratio dinamico entre dois ativos cointegrados."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pykalman import KalmanFilter
from statsmodels.tsa.stattools import adfuller

from data.loader import load_prices

logger = logging.getLogger(__name__)

DELTA = 1e-5
ZSCORE_WINDOW = 60
EM_N_ITER = 10
FIGURES_DIR = Path("reports/figures")


def fit_kalman(price_a: pd.Series, price_b: pd.Series) -> tuple:
    """Ajusta um Kalman Filter via EM para o par (price_a, price_b).

    Modelo de espaco de estados:
        Observacao: price_a[t] = beta[t] * price_b[t] + alpha[t] + epsilon[t]
        Estado:     [beta[t], alpha[t]] = [beta[t-1], alpha[t-1]] + noise[t]

    A matriz de observacao e variavel no tempo (depende de price_b), entao o
    EM e usado para estimar as covariancias de transicao e de observacao
    (n_iter=10), que governam o quanto o estado [beta, alpha] pode se mover
    a cada passo e o quanto de ruido existe na observacao.

    Args:
        price_a: serie de precos do ativo dependente (eixo y da regressao).
        price_b: serie de precos do ativo independente (eixo x da regressao).

    Returns:
        Tupla (kf, means, covariances):
            kf: objeto KalmanFilter treinado.
            means: array (n_timesteps, 2) com os estados suavizados [beta, alpha].
            covariances: array (n_timesteps, 2, 2) com as covariancias suavizadas.
    """
    aligned = pd.concat([price_a, price_b], axis=1).dropna()
    obs = aligned.iloc[:, 0].values
    regressor = aligned.iloc[:, 1].values
    n = len(obs)

    observation_matrices = np.array([[[regressor[t], 1.0]] for t in range(n)])
    transition_covariance = DELTA / (1 - DELTA) * np.eye(2)

    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=2,
        initial_state_mean=np.zeros(2),
        initial_state_covariance=np.ones((2, 2)),
        transition_matrices=np.eye(2),
        observation_matrices=observation_matrices,
        observation_covariance=1.0,
        transition_covariance=transition_covariance,
        em_vars=["transition_covariance", "observation_covariance"],
    )
    kf = kf.em(obs, n_iter=EM_N_ITER)
    means, covariances = kf.smooth(obs)

    return kf, means, covariances


def get_dynamic_hedge_ratio(price_a: pd.Series, price_b: pd.Series) -> pd.Series:
    """Calcula o hedge ratio dinamico beta[t] via Kalman Filter.

    Args:
        price_a: serie de precos do ativo dependente.
        price_b: serie de precos do ativo independente.

    Returns:
        Series com beta[t] para cada timestamp, indexada pelas datas comuns
        a price_a e price_b.
    """
    aligned = pd.concat([price_a, price_b], axis=1).dropna()
    _, means, _ = fit_kalman(price_a, price_b)
    return pd.Series(means[:, 0], index=aligned.index, name="hedge_ratio")


def compute_spread(price_a: pd.Series, price_b: pd.Series, hedge_ratio: pd.Series) -> pd.Series:
    """Calcula o spread = price_a[t] - hedge_ratio[t] * price_b[t].

    Args:
        price_a: serie de precos do ativo dependente.
        price_b: serie de precos do ativo independente.
        hedge_ratio: serie (ou escalar) do hedge ratio, alinhada por indice
            quando for Series.

    Returns:
        Series com o spread, indexada pela intersecao dos indices.
    """
    aligned = pd.concat([price_a, price_b], axis=1).dropna()
    aligned.columns = ["price_a", "price_b"]

    if isinstance(hedge_ratio, pd.Series):
        aligned = aligned.join(hedge_ratio.rename("hedge_ratio"), how="inner")
        spread = aligned["price_a"] - aligned["hedge_ratio"] * aligned["price_b"]
    else:
        spread = aligned["price_a"] - hedge_ratio * aligned["price_b"]

    return spread.rename("spread")


def compute_zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """Calcula o z-score do spread usando media e desvio padrao moveis.

    Os primeiros (window - 1) valores ficam NaN (janela de aquecimento),
    pois nao ha dados suficientes para estimar media/desvio moveis.

    Args:
        spread: serie do spread.
        window: tamanho da janela movel em dias.

    Returns:
        Series com o z-score, mesmo indice de spread.
    """
    rolling_mean = spread.rolling(window).mean()
    rolling_std = spread.rolling(window).std()
    return ((spread - rolling_mean) / rolling_std).rename("zscore")


def _static_ols_hedge_ratio(price_a: pd.Series, price_b: pd.Series) -> float:
    """Calcula o hedge ratio estatico via OLS (price_a ~ price_b) para comparacao."""
    aligned = pd.concat([price_a, price_b], axis=1).dropna()
    x = sm.add_constant(aligned.iloc[:, 1])
    model = sm.OLS(aligned.iloc[:, 0], x).fit()
    return model.params[aligned.columns[1]]


def plot_kalman_analysis(price_a: pd.Series, price_b: pd.Series, ticker_a: str, ticker_b: str) -> None:
    """Plota 4 subplots comparando o Kalman Filter com o hedge ratio OLS estatico.

    Subplots: (1) precos normalizados, (2) hedge ratio dinamico vs OLS
    estatico, (3) spread Kalman vs spread OLS, (4) z-score do spread Kalman
    com linhas em +-2 e +-3.5 desvios.

    Args:
        price_a: serie de precos do ativo dependente.
        price_b: serie de precos do ativo independente.
        ticker_a: nome do ativo dependente (para titulos/legendas).
        ticker_b: nome do ativo independente (para titulos/legendas).
    """
    aligned = pd.concat([price_a, price_b], axis=1).dropna()
    aligned.columns = [ticker_a, ticker_b]
    normalized = aligned / aligned.iloc[0]

    dynamic_hedge = get_dynamic_hedge_ratio(price_a, price_b)
    static_hedge = _static_ols_hedge_ratio(price_a, price_b)

    spread_kalman = compute_spread(price_a, price_b, dynamic_hedge)
    spread_ols = compute_spread(price_a, price_b, static_hedge)
    zscore_kalman = compute_zscore(spread_kalman, window=ZSCORE_WINDOW)

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)

    axes[0].plot(normalized.index, normalized[ticker_a], label=ticker_a)
    axes[0].plot(normalized.index, normalized[ticker_b], label=ticker_b)
    axes[0].set_title(f"Precos normalizados: {ticker_a} vs {ticker_b}")
    axes[0].legend()

    axes[1].plot(dynamic_hedge.index, dynamic_hedge.values, label="Kalman (dinamico)", color="tab:blue")
    axes[1].axhline(static_hedge, color="tab:orange", linestyle="--", label=f"OLS (estatico) = {static_hedge:.3f}")
    axes[1].set_title("Hedge ratio: Kalman dinamico vs OLS estatico")
    axes[1].legend()

    axes[2].plot(spread_kalman.index, spread_kalman.values, label="Spread Kalman", color="tab:blue")
    axes[2].plot(spread_ols.index, spread_ols.values, label="Spread OLS", color="tab:orange", alpha=0.7)
    axes[2].set_title("Spread: Kalman vs OLS")
    axes[2].legend()

    axes[3].plot(zscore_kalman.index, zscore_kalman.values, color="tab:green")
    axes[3].axhline(0, color="black", linestyle="--", linewidth=0.8)
    for level, style in [(2, ":"), (-2, ":"), (3.5, "-."), (-3.5, "-.")]:
        axes[3].axhline(level, color="red", linestyle=style, linewidth=0.8)
    axes[3].set_title(f"Z-score do spread Kalman (janela de {ZSCORE_WINDOW} dias)")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "kalman_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    prices = load_prices()
    ticker_a, ticker_b = "QQQ", "XLK"
    price_a, price_b = prices[ticker_a], prices[ticker_b]

    plot_kalman_analysis(price_a, price_b, ticker_a, ticker_b)

    dynamic_hedge = get_dynamic_hedge_ratio(price_a, price_b)
    static_hedge = _static_ols_hedge_ratio(price_a, price_b)

    spread_kalman = compute_spread(price_a, price_b, dynamic_hedge)
    spread_ols = compute_spread(price_a, price_b, static_hedge)
    zscore_kalman = compute_zscore(spread_kalman, window=ZSCORE_WINDOW).dropna()

    adf_kalman = adfuller(spread_kalman.dropna())
    adf_ols = adfuller(spread_ols.dropna())
    pct_opportunities = (zscore_kalman.abs() > 2).mean() * 100

    print(f"\nEstatisticas do spread - {ticker_a}/{ticker_b}")
    print(f"{'':20s} {'Kalman':>15s} {'OLS':>15s}")
    print(f"{'media':20s} {spread_kalman.mean():15.4f} {spread_ols.mean():15.4f}")
    print(f"{'std':20s} {spread_kalman.std():15.4f} {spread_ols.std():15.4f}")
    print(f"{'ADF p-value':20s} {adf_kalman[1]:15.4f} {adf_ols[1]:15.4f}")
    print(f"\n% do tempo com |z-score| > 2 (Kalman): {pct_opportunities:.2f}%")
