import sqlite3
import pandas as pd
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional
from loguru import logger
from ..config import Settings

class DataLifecycleManager:
    """Handles retention, archival, and storage optimization for time-series data."""
    
    LAYERS = {
        "bronze_raw_data": "fetched_at",
        "silver_cleaned": "timestamp_utc",
        "gold_features": "timestamp_utc"
    }
    
    def __init__(self, config: Settings):
        self.config = config
        self.db_path = config.database.sqlite_path
        self.archive_dir = Path(config.storage.archive.path)
        if config.storage.archive.enabled:
            self.archive_dir.mkdir(parents=True, exist_ok=True)

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        cache_kb = self.config.storage.performance.get("cache_size_mb", 8) * 1024
        conn.execute(f"PRAGMA cache_size=-{cache_kb};")
        return conn

    def apply_retention(self) -> Dict[str, int]:
        """Purges expired rows after archival."""
        results = {}
        now = datetime.now(timezone.utc)

        for table, date_col in self.LAYERS.items():
            layer_key = table.split("_")[0]
            days = getattr(self.config.storage.retention, f"{layer_key}_days", 30)
            cutoff = (now - timedelta(days=days)).isoformat()

            try:
                with self._get_conn() as conn:
                    count = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {date_col} < ?", (cutoff,)).fetchone()[0]
                    
                    if count > 0:
                        logger.info(f"🗑️ Retention triggered: {count} rows in {table} older than {days} days")
                        if self.config.storage.archive.enabled:
                            self._archive(table, date_col, cutoff, conn)
                        conn.execute(f"DELETE FROM {table} WHERE {date_col} < ?", (cutoff,))
                        logger.info(f"✅ Purged {count} rows from {table}")
                        results[table] = count
                    else:
                        results[table] = 0
            except Exception as e:
                logger.error(f"Retention failed for {table}: {e}")
                results[table] = -1
                
        return results

    def _archive(self, table: str, date_col: str, cutoff: str, conn: sqlite3.Connection) -> None:
        """Exports rows to Parquet/CSV before deletion."""
        try:
            df = pd.read_sql_query(f"SELECT * FROM {table} WHERE {date_col} < ?", conn, parse_dates=[date_col])
            if df.empty:
                return
                
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
            ext = self.config.storage.archive.format
            path = self.archive_dir / f"{table}_{ts}.{ext}"
            
            if ext == "parquet":
                df.to_parquet(path, index=False, engine="pyarrow")
            else:
                df.to_csv(path, index=False)
            logger.info(f"📦 Archived {len(df)} rows to {path}")
        except ImportError:
            logger.warning("pyarrow not installed. Falling back to CSV archival.")
            df.to_csv(path.with_suffix(".csv"), index=False)
        except Exception as e:
            logger.error(f"Archival failed for {table}: {e}")