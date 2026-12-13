from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR: Path = Path(os.getenv("DATA_CACHE_DIR", str(PROJECT_ROOT / "data_cache")))
MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))

SEED: int = 42
MODEL_VERSION: str = "1.0.0"

DEFAULT_TICKER: str = "QQQ"
CROSS_TICKERS: tuple[str, ...] = ("BTC-USD", "ETH-USD", "DX-Y.NYB", "^TNX", "^VIX")
CRYPTO_TICKERS: frozenset[str] = frozenset({"BTC-USD", "ETH-USD"})
MARKET_PROXY: str = "SPY"

LOOKBACK_YEARS: int = 8
CACHE_TTL_HOURS: int = 12
YFINANCE_MAX_RETRIES: int = 4
YFINANCE_BACKOFF_BASE: float = 1.5

PURGE_EMBARGO_DAYS: int = 15
N_OUTER_FOLDS: int = 5
N_INNER_FOLDS: int = 3
HOLDOUT_FRACTION: float = 0.15
CALIBRATION_FRACTION: float = 0.12

OPTUNA_XGB_TRIALS: int = 16
OPTUNA_LGBM_TRIALS: int = 16
OPTUNA_LOGREG_TRIALS: int = 8

CORR_DROP_THRESHOLD: float = 0.95
TARGET_VOL_WINDOW: int = 20
TARGET_VOL_MULTIPLIER: float = 0.5

THRESHOLD_MIN: float = 0.50
THRESHOLD_MAX: float = 0.85
THRESHOLD_STEP: float = 0.01
PRECISION_FLOOR: float = 0.60

TICKER_PATTERN: str = r"^[A-Z0-9\.\-\^]{1,12}$"


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration container for training and inference."""

    ticker: str = DEFAULT_TICKER
    lookback_years: int = LOOKBACK_YEARS
    seed: int = SEED
    purge_embargo_days: int = PURGE_EMBARGO_DAYS
    n_outer_folds: int = N_OUTER_FOLDS
    n_inner_folds: int = N_INNER_FOLDS
    holdout_fraction: float = HOLDOUT_FRACTION
    calibration_fraction: float = CALIBRATION_FRACTION
    corr_drop_threshold: float = CORR_DROP_THRESHOLD
    target_vol_window: int = TARGET_VOL_WINDOW
    target_vol_multiplier: float = TARGET_VOL_MULTIPLIER
    precision_floor: float = PRECISION_FLOOR
    cache_dir: Path = DATA_CACHE_DIR
    models_dir: Path = MODELS_DIR

    @property
    def all_cross_tickers(self) -> tuple[str, ...]:
        """Return cross-asset tickers plus SPY if target is not SPY."""
        if self.ticker.upper() == MARKET_PROXY:
            return CROSS_TICKERS
        return (*CROSS_TICKERS, MARKET_PROXY)
