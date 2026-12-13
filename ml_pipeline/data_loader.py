from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from ml_pipeline.config import (
    CACHE_TTL_HOURS,
    CRYPTO_TICKERS,
    DATA_CACHE_DIR,
    LOOKBACK_YEARS,
    TICKER_PATTERN,
    YFINANCE_BACKOFF_BASE,
    YFINANCE_MAX_RETRIES,
    PipelineConfig,
)

logger = logging.getLogger(__name__)
NY_TZ = ZoneInfo("America/New_York")
TICKER_RE = re.compile(TICKER_PATTERN)
REQUIRED_COLS = ("Open", "High", "Low", "Close", "Volume")


@dataclass(frozen=True)
class MarketDataset:
    """Aligned cross-market dataset indexed by the target's NYSE trading dates."""

    ticker: str
    target: pd.DataFrame
    equities: dict[str, pd.DataFrame]
    crypto_raw: dict[str, pd.DataFrame]
    crypto_aligned_open: dict[str, pd.DataFrame]
    next_trading_date: pd.Timestamp
    as_of_utc: datetime


def sanitize_ticker(ticker: str) -> str:
    """Validate and normalize a ticker symbol."""
    cleaned = ticker.strip().upper()
    if not cleaned or not TICKER_RE.match(cleaned):
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")
    return cleaned


def _cache_path(ticker: str, cache_dir: Path) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", ticker)
    return cache_dir / f"{safe}.parquet"


def _normalize_yf_frame(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=list(REQUIRED_COLS))

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.loc[:, ~df.columns.duplicated()]
    for col in REQUIRED_COLS:
        if col not in df.columns:
            df[col] = 0.0 if col == "Volume" else df.get("Close", 0.0)

    df = df[list(REQUIRED_COLS)].copy()
    for col in REQUIRED_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Volume"] = df["Volume"].fillna(0.0)
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0.0]

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def _is_cache_valid(path: Path, start_date: date, end_date: date) -> bool:
    if not path.exists():
        return False
    age_seconds = time.time() - path.stat().st_mtime
    if age_seconds > CACHE_TTL_HOURS * 3600:
        return False
    try:
        cached = pd.read_parquet(path)
    except Exception:
        return False
    if cached.empty:
        return False
    min_dt = pd.Timestamp(cached.index.min()).date()
    max_dt = pd.Timestamp(cached.index.max()).date()
    return min_dt <= (start_date + timedelta(days=10)) and max_dt >= (end_date - timedelta(days=5))


def fetch_ohlcv(
    ticker: str,
    start_date: date,
    end_date: date,
    cache_dir: Path = DATA_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch daily OHLCV from parquet cache or yfinance with exponential backoff."""
    sym = sanitize_ticker(ticker)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(sym, cache_dir)

    if not force_refresh and _is_cache_valid(path, start_date, end_date):
        df = pd.read_parquet(path)
        return df.loc[(df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))]

    last_exc: Exception | None = None
    for attempt in range(YFINANCE_MAX_RETRIES):
        try:
            raw = yf.download(
                sym,
                start=start_date.isoformat(),
                end=(end_date + timedelta(days=1)).isoformat(),
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            df = _normalize_yf_frame(raw)
            if not df.empty:
                tmp_path = path.with_suffix(".parquet.tmp")
                df.to_parquet(tmp_path)
                tmp_path.replace(path)
                return df
            last_exc = ValueError(f"Empty dataframe returned for {sym}")
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "yfinance fetch failed for %s (attempt %d/%d): %s",
                sym,
                attempt + 1,
                YFINANCE_MAX_RETRIES,
                exc,
            )

        if attempt < YFINANCE_MAX_RETRIES - 1:
            time.sleep(YFINANCE_BACKOFF_BASE * (2**attempt))

    if path.exists():
        logger.warning("Falling back to stale cache for %s after download error: %s", sym, last_exc)
        df = pd.read_parquet(path)
        return df.loc[(df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))]

    raise RuntimeError(f"Failed to fetch data for {sym}: {last_exc}")


def validate_ticker_exists(ticker: str, cache_dir: Path = DATA_CACHE_DIR) -> bool:
    """Check whether a ticker passes format validation and has market history."""
    sym = sanitize_ticker(ticker)
    path = _cache_path(sym, cache_dir)
    if path.exists():
        try:
            df = pd.read_parquet(path)
            if not df.empty:
                return True
        except Exception:
            pass

    try:
        hist = yf.Ticker(sym).history(period="5d", auto_adjust=True)
        return not hist.empty
    except Exception:
        return False


def _next_weekday(dt: pd.Timestamp) -> pd.Timestamp:
    candidate = pd.Timestamp(dt).normalize() + pd.Timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += pd.Timedelta(days=1)
    return candidate


def _nyse_open_utc(dates: pd.DatetimeIndex) -> pd.Series:
    ny_times = [
        datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY_TZ).astimezone(UTC)
        for d in dates
    ]
    return pd.Series(pd.DatetimeIndex(ny_times), index=dates, name="nyse_open_utc")


def align_crypto_before_us_open(
    crypto_df: pd.DataFrame,
    nyse_dates: pd.DatetimeIndex,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Map each NYSE trading date to the last closed crypto UTC candle before 09:30 ET open."""
    if crypto_df.empty or len(nyse_dates) == 0:
        return pd.DataFrame(index=nyse_dates, columns=crypto_df.columns, dtype=float)

    ref_now = pd.Timestamp(now_utc or datetime.now(UTC))
    if ref_now.tzinfo is None:
        ref_now = ref_now.tz_localize(UTC)
    c_df = crypto_df.sort_index().copy()
    close_utc = (pd.to_datetime(c_df.index, utc=True) + pd.Timedelta(days=1)).astype("datetime64[ns, UTC]")
    c_df["_close_utc"] = close_utc
    c_df = c_df[c_df["_close_utc"] <= ref_now].reset_index(drop=True)

    if c_df.empty:
        return pd.DataFrame(index=nyse_dates, columns=crypto_df.columns, dtype=float)

    open_utc = _nyse_open_utc(nyse_dates)
    left = pd.DataFrame(
        {
            "_nyse_date": nyse_dates,
            "_open_utc": pd.to_datetime(open_utc.to_list(), utc=True).astype("datetime64[ns, UTC]"),
        }
    ).sort_values("_open_utc")
    merged = pd.merge_asof(
        left,
        c_df.sort_values("_close_utc"),
        left_on="_open_utc",
        right_on="_close_utc",
        direction="backward",
    )
    merged = merged.set_index("_nyse_date").reindex(nyse_dates)
    return merged.drop(columns=["_open_utc", "_close_utc"])


def align_market_frames(
    target_df: pd.DataFrame,
    cross_frames: dict[str, pd.DataFrame],
    ticker: str,
    now_utc: datetime | None = None,
) -> MarketDataset:
    """Align cross-asset frames onto target NYSE trading dates without lookahead leakage."""
    sym = sanitize_ticker(ticker)
    target = target_df.sort_index().copy()
    nyse_dates = pd.DatetimeIndex(target.index)
    next_dt = _next_weekday(nyse_dates[-1])
    extended_dates = nyse_dates.append(pd.DatetimeIndex([next_dt]))

    equities: dict[str, pd.DataFrame] = {}
    crypto_raw: dict[str, pd.DataFrame] = {}
    crypto_aligned_open: dict[str, pd.DataFrame] = {}

    ref_now = now_utc or datetime.now(UTC)
    for asset, df in cross_frames.items():
        if asset in CRYPTO_TICKERS:
            c_clean = df.sort_index().copy()
            c_close_utc = pd.to_datetime(c_clean.index).tz_localize(UTC) + pd.Timedelta(days=1)
            c_clean = c_clean[c_close_utc <= pd.Timestamp(ref_now)]
            crypto_raw[asset] = c_clean
            crypto_aligned_open[asset] = align_crypto_before_us_open(c_clean, extended_dates, now_utc=ref_now)
        else:
            reindexed = df.sort_index().reindex(nyse_dates).ffill(limit=3)
            equities[asset] = reindexed

    return MarketDataset(
        ticker=sym,
        target=target,
        equities=equities,
        crypto_raw=crypto_raw,
        crypto_aligned_open=crypto_aligned_open,
        next_trading_date=next_dt,
        as_of_utc=ref_now,
    )


def load_cross_market_data(
    config: PipelineConfig,
    force_refresh: bool = False,
    end_date: date | None = None,
) -> MarketDataset:
    """Fetch and align target and all cross-market assets for at least 7+ years."""
    sym = sanitize_ticker(config.ticker)
    end_dt = end_date or datetime.now(NY_TZ).date()
    years = max(config.lookback_years, LOOKBACK_YEARS)
    start_dt = end_dt - timedelta(days=int(years * 365.25) + 90)

    target_df = fetch_ohlcv(sym, start_dt, end_dt, cache_dir=config.cache_dir, force_refresh=force_refresh)
    if len(target_df) < 252 * 5:
        raise ValueError(f"Insufficient history for {sym}: {len(target_df)} rows")

    cross_frames: dict[str, pd.DataFrame] = {}
    for asset in config.all_cross_tickers:
        cross_frames[asset] = fetch_ohlcv(
            asset,
            start_dt - timedelta(days=14),
            end_dt,
            cache_dir=config.cache_dir,
            force_refresh=force_refresh,
        )

    return align_market_frames(target_df, cross_frames, ticker=sym)
