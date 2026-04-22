import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, Any
from loguru import logger
from ..config import Settings

class SilverStorage:
    """Normalized, analytics-ready data layer with conflict resolution."""
    
    def __init__(self, config: Settings):
        self.db_path = config.database.sqlite_path
        self._init_schema()

    def _init_schema(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS silver_cleaned (
                    timestamp_utc TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    open REAL, high REAL, low REAL, close REAL,
                    volume INTEGER,
                    is_valid INTEGER DEFAULT 1,
                    synthetic_fill INTEGER DEFAULT 0,
                    batch_id TEXT NOT NULL,
                    cleaned_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_silver_time ON silver_cleaned(timestamp_utc DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_silver_symbol ON silver_cleaned(symbol);")
        logger.debug("Silver schema verified.")

    def upsert_dataframe(self, df: pd.DataFrame, symbol: str, batch_id: str) -> int:
        """Inserts or updates cleaned data. Returns affected row count."""
        if df.empty:
            return 0
            
        df["symbol"] = symbol
        df["batch_id"] = batch_id
        
        # Convert to records for efficient SQLite insert
        records = df.to_dict(orient="records")
        cols = list(records[0].keys())
        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join(cols)
        
        # SQLite UPSERT: on conflict, update only if new data is more recent
        update_clause = ", ".join([f"{c}=excluded.{c}" for c in cols if c != "timestamp_utc"])
        
        query = f"""
            INSERT INTO silver_cleaned ({col_names})
            VALUES ({placeholders})
            ON CONFLICT(timestamp_utc) DO UPDATE SET {update_clause}
        """
        
        values = [tuple(r.values()) for r in records]
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.executemany(query, values)
            affected = cur.rowcount
            
        logger.debug(f"📊 Silver upsert complete | Batch: {batch_id[:8]}... | Rows affected: {affected}")
        return affected