# 📈 S&P 500 Real-Time Analytics Pipeline

A production-grade, fully async data engineering pipeline that ingests, cleans, enriches, and scores every S&P 500 constituent in real time — with a live Streamlit dashboard for market intelligence.

![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/Storage-SQLite-lightblue?logo=sqlite)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🧠 What It Does

Every 60 seconds during NYSE market hours (09:30–16:00 ET), the pipeline:

1. **Concurrently fetches** 1-minute intraday OHLCV data for all 500+ S&P 500 tickers from Yahoo Finance, using an async semaphore-controlled HTTP pool (20 concurrent workers)
2. **Cleans and validates** each payload through a silver layer — type coercion, null-filling, and schema enforcement
3. **Engineers features** — rolling returns, volatility windows (5m/15m/30m), volume Z-scores, momentum, SMA deviation, and trend direction
4. **Scores each symbol** with an Isolation Forest anomaly model and generates short-horizon price forecasts via a Ridge regression pipeline
5. **Persists results** to a tiered SQLite store (bronze → silver → gold) with automated lifecycle management, archival to Parquet, and VACUUM on startup
6. **Displays everything** in a live Streamlit dashboard with auto-refresh, full filtering, and CSV export

---

## 🏗️ Architecture

```
Yahoo Finance API
      │
      ▼  (asyncio + semaphore, 20 concurrent)
┌─────────────────────┐
│   Ingestion Layer   │  YahooAPIClient — fetch all 500+ symbols per cycle
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Bronze Layer      │  Raw payload storage (sp500_pipeline.db → bronze_raw)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Silver Layer      │  DataCleaner — validate, unroll, type-cast
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Feature Engine    │  Rolling stats, volatility, momentum, volume Z-score
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   ML Layer          │  IsolationForest (anomaly) + Ridge (price forecast)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Gold Layer        │  gold_ml table — clean, enriched, ML-scored records
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Streamlit UI      │  7-page live dashboard (market map, anomalies, ML, etc.)
└─────────────────────┘
```

### Storage Tiers

| Layer  | Table           | Retention | Format  |
|--------|-----------------|-----------|---------|
| Bronze | `bronze_raw`    | 7 days    | SQLite  |
| Silver | `silver_cleaned`| 30 days   | SQLite  |
| Gold   | `gold_ml`       | 90 days   | SQLite → Parquet archive |

---

## ✨ Features

### Pipeline
- **Fully async** ingestion with `asyncio.gather` — all 500+ tickers fetched in a single concurrent batch
- **Adaptive polling** — backs off automatically when queue depth exceeds the backpressure threshold
- **Market-aware scheduler** — only runs during NYSE hours, sleeps otherwise
- **Background ML retraining** — re-trains anomaly and prediction models every N batches on latest gold data
- **Graceful shutdown** — SIGINT/SIGTERM handling with queue drain and DB maintenance
- **Structured logging** via Loguru with rotating file output and JSON health snapshots

### Machine Learning
- **Anomaly Detection** — Isolation Forest (5% contamination) on 5 features: returns, 15m volatility, volume Z-score, SMA deviation, trend direction
- **Price Forecasting** — Ridge regression pipeline (StandardScaler + Ridge) predicting 3-minute forward close
- **Bootstrap fitting** — models self-initialize on first batch if no saved checkpoint exists
- **Version-safe checkpointing** — dry-run validation on load catches sklearn version mismatches before they crash production

### Dashboard (7 Pages)

| Page | What You See |
|------|-------------|
| 🏠 Market Overview | Live KPIs, S&P 500 treemap heatmap, sector returns, anomaly scatter, ML forecast edge |
| 📋 All 500 Symbols | Searchable, filterable full-index table with CSV export |
| 🔎 Symbol Deep-Dive | Per-ticker price chart with Bollinger Bands, ML forecast overlay, anomaly markers, volume regime |
| 🚨 Anomaly Monitor | Live anomaly feed, score distribution, sector anomaly rate heatmap |
| 🏭 Sector Deep-Dive | Sector-level risk-return scatter, volatility distribution, ML forecast comparison |
| 🤖 ML Intelligence | Forecast edge distribution, best/worst predicted movers, actual vs. forecast scatter |
| 🔧 Pipeline Health | Uptime, latency, DB stats, per-symbol data freshness tracker |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12+
- An internet connection (Yahoo Finance API — no API key required)

### Installation

```bash
git clone https://github.com/your-username/sp500_realtime_pipeline.git
cd sp500_realtime_pipeline

pip install -r requirements.txt
```

### Run the Pipeline

```bash
# Start data ingestion (runs during NYSE hours: 09:30–16:00 ET)
python -m src.main
```

### Launch the Dashboard

```bash
# In a separate terminal
streamlit run src/dashboard.py
```

The dashboard will be available at `http://localhost:8501`.

---

## ⚙️ Configuration

All settings are in `config/settings.yaml`. Key options:

```yaml
api:
  polling_interval_sec: 60       # How often to fetch all symbols
  max_concurrent_fetches: 20     # Async concurrency limit

stream:
  adaptive_polling_enabled: true # Back off under backpressure
  market_hours:
    open: "09:30"
    close: "16:00"
    tz: "America/New_York"

features:
  rolling_windows: [5, 15, 30]   # Windows (in minutes) for rolling stats
  prediction_horizon: 3          # Minutes ahead to forecast

ml:
  anomaly_model: isolation_forest
  train_window: 300              # Rows of gold data used for retraining
  retrain_batch_threshold: 50    # Retrain every N batches

storage:
  retention:
    bronze_days: 7
    silver_days: 30
    gold_days: 90
```

---

## 📁 Project Structure

```
sp500_realtime_pipeline/
├── src/
│   ├── main.py            # Pipeline orchestrator (async event loop)
│   ├── ingestion.py       # Yahoo Finance API client (async, batched)
│   ├── stream.py          # Queue manager & market scheduler
│   ├── cleaning.py        # Silver layer — validation & cleaning
│   ├── features.py        # Feature engineering engine
│   ├── ml_layer.py        # IsolationForest + Ridge ML manager
│   ├── storage.py         # DB manager (bronze/silver/gold)
│   ├── monitoring.py      # Health checks & alert logging
│   ├── dashboard.py       # Streamlit 7-page dashboard
│   ├── symbols.py         # S&P 500 tickers, names, sector mapping
│   ├── config.py          # Pydantic settings model
│   └── logging_config.py  # Loguru setup
│   └── storage/
│       ├── gold.py        # Gold table operations
│       ├── lifecycle.py   # Retention & archival logic
│       └── optimizer.py   # VACUUM, PRAGMA tuning
├── config/
│   └── settings.yaml      # All configuration
├── data/
│   ├── sp500_pipeline.db  # SQLite database
│   ├── models/            # Saved ML model checkpoints
│   └── archive/           # Parquet archives
├── logs/
│   ├── pipeline.log       # Rotating log file
│   └── health.json        # Pipeline health snapshot
├── tests/
│   └── test_config.py
└── requirements.txt
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `requests` | HTTP client for Yahoo Finance |
| `pandas` / `numpy` | Data manipulation |
| `scikit-learn` | IsolationForest + Ridge ML models |
| `joblib` | Model serialization |
| `streamlit` | Dashboard UI |
| `plotly` | Interactive charts |
| `pydantic-settings` | Config validation |
| `loguru` | Structured logging |
| `PyYAML` | Config file parsing |

---

## 🧪 Testing

```bash
pytest tests/
```

---

## ⚠️ Disclaimer

This project is built for **educational and portfolio purposes only**. It is not financial advice. Do not use this system to make real investment decisions.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.