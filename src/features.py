import pandas as pd
import numpy as np
from typing import Tuple, Dict
from loguru import logger
from .config import Settings

class FeatureEngine:
    REQUIRED_COLS = ["timestamp_utc", "open", "high", "low", "close", "volume"]

    def __init__(self, config: Settings):
        self.config = config
        self.max_w = max(config.features.rolling_windows)

    # ✅ Central schema enforcement
    def _ensure_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        for col in self.REQUIRED_COLS:
            if col not in df.columns:
                if col == "volume":
                    df[col] = 0
                else:
                    df[col] = np.nan

        return df[self.REQUIRED_COLS]

    def build_context(self, new_df: pd.DataFrame, hist_df: pd.DataFrame) -> pd.DataFrame:
        if hist_df.empty:
            return self._ensure_schema(new_df)

        hist_df = self._ensure_schema(hist_df)
        new_df = self._ensure_schema(new_df)

        return (
            pd.concat([hist_df, new_df], ignore_index=True)
            .sort_values("timestamp_utc")
            .reset_index(drop=True)
        )

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        df = self._ensure_schema(df)

        df = df.copy()

        # ✅ Core features
        df["returns"] = df["close"].pct_change()
        df["log_returns"] = np.log(df["close"]).diff()

        for w in self.config.features.rolling_windows:
            df[f"close_sma_{w}"] = df["close"].rolling(w, min_periods=1).mean()
            df[f"volatility_{w}"] = df["returns"].rolling(w, min_periods=1).std(ddof=0)
            df[f"volume_sma_{w}"] = df["volume"].rolling(w, min_periods=1).mean()

        lw = self.config.features.rolling_windows[-1]

        # ✅ Safer z-score
        vol_std = df["volume"].rolling(lw, min_periods=1).std(ddof=0)
        vol_std = vol_std.replace(0, np.nan)

        df["volume_zscore"] = (df["volume"] - df[f"volume_sma_{lw}"]) / vol_std

        # ✅ Price features
        df["price_dist_from_sma_max"] = (
            df["close"] / df[f"close_sma_{self.max_w}"] - 1
        )

        df["momentum_5"] = df["close"].diff(5)
        df["trend_direction"] = np.sign(df["momentum_5"])

        # ✅ Drop warmup rows safely — only trim if we have more rows than the window,
        # so symbols with sparse data still produce output instead of an empty df.
        if len(df) > self.max_w:
            df = df.iloc[-(len(df) - self.max_w):].copy()

        # ✅ Final cleanup
        df = df.dropna(subset=["returns"])

        return df.reset_index(drop=True)