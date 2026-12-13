# Cross-Market Stock Trend Predictor

Production-grade next-day directional equity signal engine combining target technicals with cross-market **BTC-USD, ETH-USD, US Dollar Index (`DX-Y.NYB`), 10Y Treasury Yield (`^TNX`), Volatility (`^VIX`), and `SPY`** signals under strict zero-leakage validation.

> **Disclaimer:** Educational use, not financial advice.

## Directory Tree

```text
cross-market-predictor/
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── backend.Dockerfile
├── ml_pipeline/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
├── backend/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   ├── services.py
│   └── cache.py
├── frontend/
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── index.css
│       ├── api/
│       │   └── client.ts
│       ├── types/
│       │   └── api.ts
│       └── components/
│           ├── Header.tsx
│           ├── SignalCard.tsx
│           ├── ScoreCards.tsx
│           ├── PriceOverlayChart.tsx
│           ├── FeatureImportanceChart.tsx
│           ├── ConfusionMatrix.tsx
│           ├── PRCurve.tsx
│           ├── ThresholdSlider.tsx
│           ├── ErrorBanner.tsx
│           └── Skeletons.tsx
├── tests/
│   ├── __init__.py
│   ├── test_ml_pipeline.py
│   └── test_backend.py
├── data_cache/
└── models/
```

## Architecture & Leakage Safeguards

- **Causal Alignment:** All equity/macro series are reindexed to the target's NYSE trading dates (`ffill(limit=3)` only), while 24/7 crypto candles (`BTC-USD`, `ETH-USD`) use `merge_asof` to map each NYSE trading day `t` strictly to the last closed UTC candle before `09:30 America/New_York` on day `t`. All equity/macro indicators are `.shift(1)`'d so features at day `t` only use information prior to `t`.
- **Target:** Binary volatility-adjusted next-day move: `y_t = 1` if `return_t > 0.5 * rolling_20d_sigma_{t-1}`, else `0`.
- **Model:** Stacked ensemble (`XGBoost` + `LightGBM` + elastic-net `LogisticRegression` inside `SimpleImputer(median)` + `RobustScaler` pipelines) with a strictly out-of-fold logistic meta-learner and `IsotonicRegression` calibration fit on a time-ordered calibration block.
- **Validation:** 5-fold expanding-window walk-forward CV with a 15-trading-day purge+embargo gap, Optuna hyperparameter search (`<= 40` trials optimizing inner PR-AUC), OOF threshold optimization (`max F1` s.t. `precision >= 0.60`, fallback `max F0.5`), and a single untouched final 15% holdout evaluation compared against `always_bullish`, `majority_class`, and `logistic_only` baselines.

## Quickstart: Docker

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Build and start the stack:
   ```bash
   docker compose up --build -d
   ```
3. Access services:
   - **Frontend Dashboard:** http://localhost:3000
   - **Backend API & OpenAPI Docs:** http://localhost:8000/docs
   - **Health Check:** http://localhost:8000/api/health

## Native Local Setup

### Backend & ML Pipeline (Python 3.11)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train default QQQ model
python -m ml_pipeline.train --ticker QQQ

# Run backend API
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Run lint & tests
ruff check ml_pipeline backend tests
pytest -v
```

### Frontend (Node 20+)

```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173 (Vite proxies `/api` requests to `http://localhost:8000`).

## API Examples

```bash
# Health check
curl http://localhost:8000/api/health

# Trigger async training for QQQ
curl -X POST http://localhost:8000/api/train \
  -H "Content-Type: application/json" \
  -d '{"ticker":"QQQ","force_refresh":false}'

# Poll training job status
curl http://localhost:8000/api/train/status/<job_id>

# Next-day prediction + top-8 SHAP drivers (returns 202 with job_id if unbuilt)
curl http://localhost:8000/api/predict/QQQ

# Recompute OOF & holdout metrics live at threshold 0.65
curl "http://localhost:8000/api/metrics/QQQ?threshold=0.65"

# Aligned 90-day historical stock, BTC, DXY, and signal overlay
curl "http://localhost:8000/api/historical/QQQ?days=90"
```

## Limitations

- **Market Noise & Non-Stationarity:** Daily cross-asset equity returns have a low signal-to-noise ratio. Macroeconomic regimes, interest-rate cycles, and crypto-equity correlations shift over time; out-of-sample CV performance does not guarantee future generalization.
- **No Guarantee of Profit:** Backtest and holdout metrics omit transaction costs, slippage, bid-ask spreads, borrow costs, and market impact. A high-confidence directional probability is a statistical estimate, not an investment recommendation. **Educational use, not financial advice.**
- **`yfinance` Data Quirks:** Yahoo Finance daily bars are subject to retroactive dividend/split adjustments (`auto_adjust=True`), occasional missing bars or rate limits, and partial/in-progress UTC candles on 24/7 crypto tickers (mitigated via strict UTC close cutoffs and Parquet caching, but unsuitable for institutional live execution without a primary market-data feed).
