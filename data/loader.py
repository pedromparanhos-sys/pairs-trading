"""Download e cache local de precos historicos para o universo de pairs trading."""

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

UNIVERSE = {
    "energy": ["XOM", "CVX", "COP", "EOG"],
    "banks": ["JPM", "BAC", "GS", "MS"],
    "retail": ["WMT", "TGT", "COST", "BJ"],
    "tech": ["MSFT", "GOOGL", "AMD", "NVDA"],
    "etfs": ["SPY", "IVV", "QQQ", "XLK"],
}

CACHE_PATH = Path("data/raw/prices.parquet")
CACHE_TTL_HOURS = 24
START_DATE = "2018-01-01"
MISSING_DATA_WARN_THRESHOLD = 0.05


def get_universe() -> dict[str, list[str]]:
    """Retorna o dicionario de setores e tickers que compoem o universo de ativos."""
    return UNIVERSE


def get_tickers() -> list[str]:
    """Retorna a lista plana de todos os tickers do universo, agrupados por setor."""
    tickers = []
    for sector_tickers in UNIVERSE.values():
        tickers.extend(sector_tickers)
    return tickers


def _cache_is_fresh(path: Path, ttl_hours: int) -> bool:
    """Verifica se o arquivo de cache existe e foi modificado dentro do TTL definido."""
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return datetime.now() - mtime < timedelta(hours=ttl_hours)


def _download_prices(tickers: list[str], start: str) -> pd.DataFrame:
    """Baixa o Adj Close de todos os tickers via yfinance em uma unica chamada batch.

    Tickers que falharem completamente ficam com a coluna toda NaN, mas nao
    interrompem o pipeline.
    """
    logger.info("Baixando dados via API para %d tickers a partir de %s", len(tickers), start)
    try:
        raw = yf.download(
            tickers,
            start=start,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
        )
    except Exception as exc:
        raise RuntimeError(f"Falha ao baixar dados via yfinance: {exc}") from exc

    if isinstance(raw.columns, pd.MultiIndex):
        adj_close = pd.DataFrame({t: raw[t]["Adj Close"] for t in tickers if t in raw.columns.get_level_values(0)})
    else:
        # Caso de ticker unico: colunas simples (Open, High, Low, Close, Adj Close, Volume)
        adj_close = pd.DataFrame({tickers[0]: raw["Adj Close"]})

    # Garante que todos os tickers esperados existam, mesmo que tenham falhado por completo
    for ticker in tickers:
        if ticker not in adj_close.columns:
            logger.warning("Ticker %s nao retornou nenhum dado no download", ticker)
            adj_close[ticker] = pd.NA

    adj_close = adj_close[tickers]

    failed = [t for t in tickers if adj_close[t].isna().all()]
    for ticker in failed:
        logger.warning("Ticker %s falhou no download (100%% de dados ausentes)", ticker)

    return adj_close


def _process(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica limpeza padrao: indice datetime, remove linhas totalmente vazias, ffill curto."""
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.dropna(how="all")
    df = df.ffill(limit=2)
    return df


def _log_missing_data(df: pd.DataFrame) -> None:
    """Loga warning para tickers com mais de 5% de dados faltantes."""
    missing_pct = df.isna().mean()
    for ticker, pct in missing_pct.items():
        if pct > MISSING_DATA_WARN_THRESHOLD:
            logger.warning("Ticker %s tem %.1f%% de dados faltantes", ticker, pct * 100)


def load_prices(force_refresh: bool = False) -> pd.DataFrame:
    """Carrega precos ajustados de fechamento para todo o universo de ativos.

    Usa cache local em Parquet (data/raw/prices.parquet) valido por 24h. Se o
    cache estiver ausente, desatualizado, ou force_refresh=True, baixa os
    dados via yfinance, processa e atualiza o cache.

    Args:
        force_refresh: se True, ignora o cache e forca um novo download.

    Returns:
        DataFrame com indice datetime64 (Date) e uma coluna por ticker.
    """
    tickers = get_tickers()

    if not force_refresh and _cache_is_fresh(CACHE_PATH, CACHE_TTL_HOURS):
        df = pd.read_parquet(CACHE_PATH)
        logger.info("Precos carregados do cache (%s)", CACHE_PATH)
        logger.info("Periodo: %s a %s | shape: %s", df.index.min(), df.index.max(), df.shape)
        _log_missing_data(df)
        return df

    today = datetime.now().strftime("%Y-%m-%d")
    raw = _download_prices(tickers, START_DATE)
    df = _process(raw)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE_PATH)

    logger.info("Precos baixados da API e cacheados em %s", CACHE_PATH)
    logger.info("Tickers: %s", tickers)
    logger.info("Periodo: %s a %s | shape: %s", START_DATE, today, df.shape)
    _log_missing_data(df)

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = load_prices()

    print(f"Shape: {df.shape}")
    print(f"Periodo: {df.index.min()} ate {df.index.max()}")
    print(df.head())

    missing = df.isna().mean()
    missing = missing[missing > 0]
    if not missing.empty:
        print("\nTickers com dados faltantes:")
        print(missing.sort_values(ascending=False))
    else:
        print("\nNenhum dado faltante.")
