import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from loguru import logger

class DataCleaner:
    @staticmethod
    def unroll(payload: Dict[str, Any]) -> Tuple[pd.DataFrame, str]:
        try:
            if "timestamp" in payload:
                ts = pd.to_datetime(payload["timestamp"], unit="s", utc=True)

                df = pd.DataFrame({
                    "timestamp_utc": ts,
                    "open": payload.get("open"),
                    "high": payload.get("high"),
                    "low": payload.get("low"),
                    "close": payload.get("close"),
                    "volume": payload.get("volume"),
                })

                df["symbol"] = payload.get("symbol", "UNKNOWN")


                return df, payload.get("symbol", "UNKNOWN")

            r = payload["chart"]["result"][0]
            ts = pd.to_datetime(r["timestamp"], unit="s", utc=True)
            q = r["indicators"]["quote"][0]
            df = pd.DataFrame({
                "timestamp_utc": ts,
                "open": q.get("open"), "high": q.get("high"),
                "low": q.get("low"), "close": q.get("close"), "volume": q.get("volume")
            })
            return df, r["meta"].get("symbol", "UNKNOWN")
        except Exception as e:
            raise ValueError(f"Unroll failed: {e}")

    @staticmethod
    def validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        # ✅ FIX: Ensure volume column exists
        if "volume" not in df.columns:
            df["volume"] = 0

        # Dedup
        df = df.drop_duplicates(subset=["timestamp_utc"], keep="last")

        # OHLC Logic
        valid = (
            (df["high"] >= df[["open","high","low","close"]].max(axis=1)) &
            (df["low"] <= df[["open","high","low","close"]].min(axis=1)) &
            (df["close"] > 0) &
            (df["volume"].fillna(-1) >= 0)
        )
        df = df[valid].copy()

        # Impute
        df["synthetic_fill"] = df[["open","high","low","close"]].isnull().any(axis=1)
        df[["open","high","low","close"]] = df[["open","high","low","close"]].ffill()
        df["volume"] = df["volume"].fillna(0).astype(int)

        df.sort_values("timestamp_utc", inplace=True)
        return df