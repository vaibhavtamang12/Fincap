import sqlite3
import pandas as pd
from typing import Dict, Any
from loguru import logger
from ..config import Settings

class GoldStorage:
    """Analytics & ML-ready feature layer with schema evolution tracking."""
    
    def __init__(self, config: Settings):
        self.db_path = config.database.sqlite_path
        self.feature_version = "v1.0"
        self._init_schema()

    def _init_schema(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            # Dynamic column creation via SQL is handled via INSERT OR REPLACE
            # We use a flexible schema with explicit feature version tracking
            conn.execute("""
                CREATE TABLE IF NOT EXISTS gold_features (
                    timestamp_utc TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    returns REAL, log_returns REAL,
                    close_sma_5 REAL, close_sma_15 REAL, close_sma_30 REAL,
                    volatility_5 REAL, volatility_15 REAL, volatility_30 REAL,
                    volume_sma_5 REAL, volume_sma_15 REAL, volume_sma_30 REAL,
                    volume_zscore REAL,
                    price_dist_from_sma_max REAL, momentum_5 REAL, trend_direction REAL,
                    minute_of_day INTEGER, is_opening INTEGER, is_closing INTEGER, day_of_week INTEGER,
                    high_vol_regime INTEGER, volume_spike INTEGER,
                    computed_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_gold_time ON gold_features(timestamp_utc DESC);")
        logger.debug("Gold schema verified.")

    def upsert_features(self, df: pd.DataFrame, version: str = "v1.0") -> int:
        """Inserts/updates computed features. Handles dynamic column mapping."""
        if df.empty:
            return 0
            
        df = df.copy()
        df["feature_version"] = version
        df["computed_at"] = pd.Timestamp.utcnow().isoformat()
        
        # Map pandas NaN to None for SQLite
        df = df.where(pd.notnull(df), None)
        records = df.to_dict(orient="records")
        cols = list(records[0].keys())
        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join([f'"{c}"' for c in cols])
        update_clause = ", ".join([f'"{c}"=excluded."{c}"' for c in cols if c != "timestamp_utc"])
        
        query = f"""
            INSERT INTO gold_features ({col_names})
            VALUES ({placeholders})
            ON CONFLICT(timestamp_utc) DO UPDATE SET {update_clause}
        """
        
        values = [tuple(r.values()) for r in records]
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.executemany(query, values)
            affected = cur.rowcount
            
        logger.debug(f"🥇 Gold upsert complete | Version: {version} | Rows affected: {affected}")
        return affected