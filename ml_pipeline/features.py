from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ml_pipeline.config import CORR_DROP_THRESHOLD, TARGET_VOL_MULTIPLIER, TARGET_VOL_WINDOW
from ml_pipeline.data_loader import MarketDataset, align_crypto_before_us_open

RETURN_WINDOWS: tuple[int, ...] = (1, 3, 5, 10)


@dataclass(frozen=True)
class FeatureDataset:
    """Model-ready feature matrix, binary target, and aligned metadata."""

    X: pd.DataFrame
    y: pd.Series
    source_return: pd.Series
    close: pd.Series
    latest_X: pd.DataFrame
    latest_date: pd.Timestamp


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop highly correlated redundant features fit strictly on training folds."""

    def __init__(self, threshold: float = CORR_DROP_THRESHOLD) -> None:
        self.threshold = threshold
        self.keep_columns_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> CorrelationFilter:
        """Identify columns to keep with pairwise absolute correlation <= threshold."""
        df = pd.DataFrame(X)
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        to_drop = {col for col in upper.columns if (upper[col] > self.threshold).any()}
        self.keep_columns_ = [col for col in df.columns if col not in to_drop]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select retained feature columns."""
        df = pd.DataFrame(X)
        return df[self.keep_columns_].copy()


def _safe_slug(asset: str) -> str:
    return asset.lower().replace("^", "").replace("-usd", "").replace("dx-y.nyb", "dxy").replace("-", "_")


def _compute_log_returns(close: pd.Series, prefix: str) -> pd.DataFrame:
    out: dict[str, pd.Series] = {}
    safe_close = close.where(close > 0.0)
    for w in RETURN_WINDOWS:
        out[f"{prefix}_ret_{w}d"] = np.log(safe_close / safe_close.shift(w))
    return pd.DataFrame(out, index=close.index)


def _compute_volume_zscore(volume: pd.Series, prefix: str, window: int = 20) -> pd.Series:
    log_vol = np.log1p(volume.clip(lower=0.0))
    mean = log_vol.rolling(window=window, min_periods=window).mean()
    std = log_vol.rolling(window=window, min_periods=window).std().replace(0.0, np.nan)
    return ((log_vol - mean) / std).rename(f"{prefix}_vol_z_{window}d")


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0.0, 100.0).rename("target_rsi_14")


def _compute_target_technicals(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    open_ = df["Open"]

    ret_1d = np.log(close / close.shift(1))
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist_norm = (macd - macd_signal) / close.replace(0.0, np.nan)

    ma_20 = close.rolling(20, min_periods=20).mean()
    std_20 = close.rolling(20, min_periods=20).std()
    ma_50 = close.rolling(50, min_periods=50).mean()
    bb_width = (4.0 * std_20) / ma_20.replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    return pd.DataFrame(
        {
            "target_rsi_14": _compute_rsi(close, 14),
            "target_macd_hist": macd_hist_norm,
            "target_bb_width": bb_width,
            "target_atr_pct": atr_14 / close.replace(0.0, np.nan),
            "target_gap_pct": (open_ - prev_close) / prev_close.replace(0.0, np.nan),
            "target_dist_ma20": (close - ma_20) / ma_20.replace(0.0, np.nan),
            "target_dist_ma50": (close - ma_50) / ma_50.replace(0.0, np.nan),
            "target_realized_vol_20d": ret_1d.rolling(20, min_periods=20).std(),
        },
        index=df.index,
    )


def _compute_calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    bday_next = dates + pd.offsets.BDay(1)
    return pd.DataFrame(
        {
            "cal_dow": dates.dayofweek.astype(float),
            "cal_month_end": (bday_next.month != dates.month).astype(float),
        },
        index=dates,
    )


def build_features(
    dataset: MarketDataset,
    vol_window: int = TARGET_VOL_WINDOW,
    vol_mult: float = TARGET_VOL_MULTIPLIER,
) -> FeatureDataset:
    """Build strictly causal cross-market features and volatility-adjusted targets."""
    target_df = dataset.target.sort_index()
    nyse_dates = pd.DatetimeIndex(target_df.index)
    extended_dates = nyse_dates.append(pd.DatetimeIndex([dataset.next_trading_date]))

    # 1. Equity and macro features computed on NYSE dates, then shifted by 1 bar.
    equity_blocks: list[pd.DataFrame] = [
        _compute_log_returns(target_df["Close"], "target"),
        _compute_volume_zscore(target_df["Volume"], "target", window=20).to_frame(),
        _compute_target_technicals(target_df),
    ]

    for asset, df in dataset.equities.items():
        slug = _safe_slug(asset)
        equity_blocks.append(_compute_log_returns(df["Close"], slug))
        if asset == "^VIX":
            equity_blocks.append(df["Close"].diff(1).rename("vix_change_1d").to_frame())
        if asset == "^TNX":
            equity_blocks.append(df["Close"].diff(1).rename("yield_change_1d").to_frame())
            equity_blocks.append(df["Close"].diff(5).rename("yield_change_5d").to_frame())

    # Cross-asset rolling correlations on NYSE dates before shift(1).
    target_ret1 = np.log(target_df["Close"] / target_df["Close"].shift(1))
    corr_dict: dict[str, pd.Series] = {}

    if "BTC-USD" in dataset.crypto_aligned_open:
        btc_nyse_close = dataset.crypto_aligned_open["BTC-USD"].reindex(nyse_dates)["Close"]
        btc_nyse_ret1 = np.log(btc_nyse_close / btc_nyse_close.shift(1))
        for w in (14, 30):
            corr_dict[f"corr_target_btc_{w}d"] = target_ret1.rolling(w, min_periods=w).corr(btc_nyse_ret1)

    for asset, slug in (("DX-Y.NYB", "dxy"), ("^VIX", "vix")):
        if asset in dataset.equities:
            asset_close = dataset.equities[asset]["Close"]
            asset_ret1 = np.log(asset_close / asset_close.shift(1))
            for w in (14, 30):
                corr_dict[f"corr_target_{slug}_{w}d"] = target_ret1.rolling(w, min_periods=w).corr(asset_ret1)

    if corr_dict:
        equity_blocks.append(pd.DataFrame(corr_dict, index=nyse_dates))

    nyse_raw_features = pd.concat(equity_blocks, axis=1)
    shifted_nyse_features = nyse_raw_features.reindex(extended_dates).shift(1)

    # 2. Crypto features computed on 7d candles, mapped to last closed candle before US open (< t 09:30 ET).
    crypto_blocks: list[pd.DataFrame] = []
    for asset, c_df in dataset.crypto_raw.items():
        slug = _safe_slug(asset)
        parts = [_compute_log_returns(c_df["Close"], slug)]
        if asset == "BTC-USD":
            parts.append(_compute_volume_zscore(c_df["Volume"], "btc", window=20).to_frame())
            btc_ret1 = np.log(c_df["Close"] / c_df["Close"].shift(1))
            parts.append(btc_ret1.rolling(5, min_periods=5).std().rename("btc_vol_5d").to_frame())
        c_feat = pd.concat(parts, axis=1)
        aligned_c = align_crypto_before_us_open(c_feat, extended_dates, now_utc=dataset.as_of_utc)
        crypto_blocks.append(aligned_c)

    all_blocks = [shifted_nyse_features, *crypto_blocks]
    combined = pd.concat(all_blocks, axis=1)

    # Cross-asset momentum spread using already-causal shifted DXY and pre-open BTC.
    if "btc_ret_5d" in combined.columns and "dxy_ret_5d" in combined.columns:
        combined["btc_minus_dxy_mom_5d"] = combined["btc_ret_5d"] - combined["dxy_ret_5d"]
    if "btc_ret_10d" in combined.columns and "dxy_ret_10d" in combined.columns:
        combined["btc_minus_dxy_mom_10d"] = combined["btc_ret_10d"] - combined["dxy_ret_10d"]

    cal_df = _compute_calendar_features(extended_dates)
    combined = pd.concat([combined, cal_df], axis=1)
    combined = combined.replace([np.inf, -np.inf], np.nan)

    # 3. Target construction: y_t = 1 if r_t > 0.5 * sigma_{t-1}, else 0.
    source_return = target_df["Close"].pct_change()
    rolling_sigma_prev = source_return.rolling(vol_window, min_periods=vol_window).std().shift(1)
    valid_target_mask = source_return.notna() & rolling_sigma_prev.notna()

    # Keep rows once core 50d warmup on target is available; leave remaining sporadic NaNs for CV imputers.
    warmup_ready = combined.loc[nyse_dates, "target_dist_ma50"].notna()
    train_mask = valid_target_mask & warmup_ready

    X = combined.loc[nyse_dates[train_mask]].copy()
    src_ret = source_return.loc[X.index].astype(float)
    sigma_prev = rolling_sigma_prev.loc[X.index].astype(float)
    y = (src_ret > (vol_mult * sigma_prev)).astype(int)
    close = target_df.loc[X.index, "Close"].astype(float)

    latest_date = dataset.next_trading_date
    latest_X = combined.loc[[latest_date]].copy()

    return FeatureDataset(
        X=X,
        y=y,
        source_return=src_ret,
        close=close,
        latest_X=latest_X,
        latest_date=latest_date,
    )
