import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from loguru import logger
from ..config import Settings
import time

class FeatureEngineer:
    """Vectorized, streaming-aware feature computation with validation."""
    
    def __init__(self, config: Settings):
        self.config = config
        self.max_window = max(config.features.rolling_windows)
        self.expected_cols = []

    def _build_context(self, current_df: pd.DataFrame, historical_df: pd.DataFrame) -> pd.DataFrame:
        """Combines recent history with new batch for seamless rolling computation."""
        if historical_df.empty:
            return current_df.copy()
        # Ensure consistent schema & types
        cols = historical_df.columns.intersection(current_df.columns)
        return pd.concat([historical_df[cols], current_df], ignore_index=True).sort_values("timestamp_utc")

    def compute(self, df: pd.DataFrame, batch_id: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Computes rolling, time-based, and derived features. Returns new Gold rows + metrics."""
        start_ns = time.monotonic_ns()
        df = df.copy()
        df.sort_values("timestamp_utc", inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        try:
            # 1. Returns & Log Returns
            df["returns"] = df["close"].pct_change()
            df["log_returns"] = np.log(df["close"]).diff()
            
            # 2. Rolling Windows (Price, Volatility, Volume)
            for w in self.config.features.rolling_windows:
                df[f"close_sma_{w}"] = df["close"].rolling(window=w, min_periods = 1).mean()
                df[f"volatility_{w}"] = df["returns"].rolling(window=w, min_periods = 1).std(ddof=0)
                df[f"volume_sma_{w}"] = df["volume"].rolling(window=w, min_periods = 1).mean()
            
            # 3. Volume Z-Score (Liquidity/Activity Signal)
            vol_window = self.config.features.rolling_windows[-1]  # Largest window
            vol_mean = df[f"volume_sma_{vol_window}"]
            vol_std = df["volume"].rolling(window=vol_window).std(ddof=0)
            df["volume_zscore"] = (df["volume"] - vol_mean) / vol_std.replace(0, np.nan)
            
            # 4. Trend & Momentum
            max_w = self.max_window
            df["price_dist_from_sma_max"] = (df["close"] / df[f"close_sma_{max_w}"]) - 1
            df["momentum_5"] = df["close"].diff(5)
            df["trend_direction"] = np.sign(df["momentum_5"])
            
            # 5. Time-based Features
            df["minute_of_day"] = df["timestamp_utc"].dt.hour * 60 + df["timestamp_utc"].dt.minute
            df["is_opening"] = df["minute_of_day"].between(0, 30).astype(int)
            df["is_closing"] = df["minute_of_day"].between(330, 390).astype(int)
            df["day_of_week"] = df["timestamp_utc"].dt.dayofweek
            
            # 6. Regime Flags
            df["high_vol_regime"] = (df[f"volatility_{max_w}"] > df[f"volatility_{max_w}"].quantile(0.85)).astype(int)
            df["volume_spike"] = (df["volume_zscore"] > 2.0).astype(int)
            
            # 7. Cleanup & Warmup Trimming
            # Drop rows where rolling windows haven't filled
            df = df.iloc[self.max_window:].copy()
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            df.dropna(inplace=True)
            
            # Validation
            self._validate_features(df, batch_id)
            
            latency_ms = (time.monotonic_ns() - start_ns) / 1_000_000
            self.expected_cols = df.columns.tolist()
            
            metrics = {
                "batch_id": batch_id,
                "rows_computed": len(df),
                "feature_count": len([c for c in df.columns if c not in {"timestamp_utc", "symbol", "open", "high", "low", "close", "volume"}]),
                "latency_ms": round(latency_ms, 2)
            }
            return df, metrics
            
        except Exception as e:
            logger.error(f"❌ Feature computation failed: {e}")
            raise

    def _validate_features(self, df: pd.DataFrame, batch_id: str) -> None:
        """Ensures feature integrity before storage."""
        if df.empty:
            logger.warning(f"Features empty after computation for batch {batch_id[:8]}...")
            return
            
        # Check monotonic timestamps
        if not df["timestamp_utc"].is_monotonic_increasing:
            raise ValueError("Feature timestamps are not monotonically increasing.")
            
        # Check for invalid financial values
        if (df["close"] <= 0).any() or (df["volume"] < 0).any():
            raise ValueError("Invalid financial values detected in feature set.")
            
        # Check expected column presence
        required = {"close_sma_5", "volatility_15", "volume_zscore", "minute_of_day", "trend_direction"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing expected features: {missing}")
            
        logger.debug(f"✅ Feature validation passed for batch {batch_id[:8]}... | Rows: {len(df)}")