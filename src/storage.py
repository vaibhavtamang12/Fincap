import sqlite3
import threading
import pandas as pd
from pathlib import Path
from typing import Dict
from datetime import datetime, timezone, timedelta
from loguru import logger
from .config import Settings


class DBManager:
    def __init__(self, config: Settings):
        self.config = config
        self.db_path = config.database.sqlite_path

        # Single write connection shared across all threads, protected by a lock.
        # This eliminates "database is locked" — SQLite allows only one writer at a time,
        # so serialising all writes through one connection + lock is the correct model.
        self._write_lock = threading.Lock()
        self._write_conn  = sqlite3.connect(
            self.db_path,
            check_same_thread=False,   # we guard access ourselves via _write_lock
            timeout=30,
        )
        self._write_conn.execute("PRAGMA journal_mode=WAL;")
        self._write_conn.execute("PRAGMA synchronous=NORMAL;")
        self._write_conn.execute("PRAGMA busy_timeout=15000;")  # 15 s retry window
        self._write_conn.commit()

        self._init_schema()

    @staticmethod
    def _get_pk_columns(conn, table):
        """Return PRIMARY KEY column names for a table."""
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return [r[1] for r in rows if r[5] > 0]

    def _migrate_table(self, conn, table, create_sql, index_sqls, expected_pk):
        """If table exists with wrong PK, rename→recreate→copy→drop. Else create fresh."""
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        if exists:
            current_pk = self._get_pk_columns(conn, table)
            if current_pk == expected_pk:
                return
            logger.warning(
                f"⚠️  {table}: PK mismatch {current_pk} → {expected_pk}. "
                "Auto-migrating — existing rows will be preserved."
            )
            conn.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
        conn.execute(create_sql)
        for idx_sql in index_sqls:
            conn.execute(idx_sql)
        if exists:
            old_cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table}_old)").fetchall()}
            new_cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
            shared   = [c for c in new_cols if c in old_cols]
            col_csv  = ", ".join(shared)
            if "symbol" in new_cols and "symbol" not in old_cols:
                conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({col_csv}, symbol) "
                    f"SELECT {col_csv}, 'UNKNOWN' FROM {table}_old"
                )
            else:
                conn.execute(
                    f"INSERT OR REPLACE INTO {table} ({col_csv}) "
                    f"SELECT {col_csv} FROM {table}_old"
                )
            migrated = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            conn.execute(f"DROP TABLE {table}_old")
            logger.info(f"✅ {table}: schema migrated, {migrated} rows preserved.")

    def _init_schema(self):
        with self._write_lock:
            conn = self._write_conn
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS bronze_raw (
                    id TEXT PRIMARY KEY,
                    fetched_at TEXT,
                    payload TEXT
                )
            """)
            self._migrate_table(
                conn, "silver_cleaned",
                create_sql="""
                    CREATE TABLE silver_cleaned (
                        timestamp_utc TEXT NOT NULL,
                        symbol        TEXT NOT NULL,
                        open  REAL, high REAL, low REAL, close REAL,
                        volume INT, synthetic_fill INT,
                        PRIMARY KEY (timestamp_utc, symbol)
                    )
                """,
                index_sqls=[
                    "CREATE INDEX IF NOT EXISTS idx_silver_sym_t ON silver_cleaned(symbol, timestamp_utc DESC)"
                ],
                expected_pk=["timestamp_utc", "symbol"],
            )
            self._migrate_table(
                conn, "gold_ml",
                create_sql="""
                    CREATE TABLE gold_ml (
                        timestamp_utc   TEXT NOT NULL,
                        symbol          TEXT NOT NULL,
                        close           REAL, returns REAL, volatility_15 REAL,
                        volume_zscore   REAL, trend_direction REAL,
                        anomaly_score   REAL, is_anomaly INT,
                        predicted_close REAL, pred_horizon INT,
                        PRIMARY KEY (timestamp_utc, symbol)
                    )
                """,
                index_sqls=[
                    "CREATE INDEX IF NOT EXISTS idx_gold_sym_t ON gold_ml(symbol, timestamp_utc DESC)",
                    "CREATE INDEX IF NOT EXISTS idx_gold_t ON gold_ml(timestamp_utc DESC)",
                ],
                expected_pk=["timestamp_utc", "symbol"],
            )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_versions (
                    version INT PRIMARY KEY, desc TEXT
                )
            """)
            conn.commit()
            logger.debug("📦 Storage schema verified.")

    def _new_read_conn(self) -> sqlite3.Connection:
        """Opens a fresh read-only connection. Reads are non-blocking in WAL mode."""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA query_only=ON;")
        return conn

    def insert(self, table: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0

        df = df.copy()

        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
            elif df[col].dtype == "object":
                df[col] = df[col].apply(
                    lambda x: x.strftime("%Y-%m-%d %H:%M:%S")
                    if isinstance(x, pd.Timestamp) else x
                )

        df = df.where(pd.notnull(df), None)
        records = df.to_dict(orient="records")
        if not records:
            return 0

        cols = list(records[0].keys())
        placeholders = ", ".join(["?"] * len(cols))
        col_names = ", ".join([f'"{c}"' for c in cols])

        # Composite PK for silver and gold (timestamp_utc + symbol)
        # ON CONFLICT requires a parenthesised column list — always use parens
        _PK = {
            "bronze_raw":     "(id)",
            "silver_cleaned": "(timestamp_utc, symbol)",
            "gold_ml":        "(timestamp_utc, symbol)",
        }
        pk = _PK.get(table, "(timestamp_utc, symbol)")

        update_clause = ", ".join([
            f'"{c}" = excluded."{c}"'
            for c in cols
            if c not in ("timestamp_utc", "symbol", "id")
        ])

        query = f"""
            INSERT INTO {table} ({col_names})
            VALUES ({placeholders})
            ON CONFLICT {pk} DO UPDATE SET {update_clause}
        """

        with self._write_lock:
            cur = self._write_conn.executemany(
                query,
                [tuple(r[c] for c in cols) for r in records]
            )
            self._write_conn.commit()
            return cur.rowcount

    def fetch_recent_gold(self, limit: int) -> pd.DataFrame:
        """Fetch the most recent `limit` rows across all symbols."""
        query = f"SELECT * FROM gold_ml ORDER BY timestamp_utc DESC LIMIT {limit}"
        with self._new_read_conn() as conn:
            df = pd.read_sql_query(query, conn)
        if not df.empty and "timestamp_utc" in df.columns:
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return df if not df.empty else pd.DataFrame()

    def fetch_recent_gold_for_symbol(self, symbol: str, limit: int) -> pd.DataFrame:
        """Fetch the most recent `limit` rows for a specific symbol."""
        query = """
            SELECT * FROM gold_ml
            WHERE symbol = ?
            ORDER BY timestamp_utc DESC
            LIMIT ?
        """
        with self._new_read_conn() as conn:
            df = pd.read_sql_query(query, conn, params=[symbol, limit])
        if not df.empty and "timestamp_utc" in df.columns:
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return df if not df.empty else pd.DataFrame()

    def fetch_latest_per_symbol(self) -> pd.DataFrame:
        """
        Returns the single most-recent gold row per symbol.
        Used by the dashboard summary table.
        """
        query = """
            SELECT g.*
            FROM gold_ml g
            INNER JOIN (
                SELECT symbol, MAX(timestamp_utc) AS max_ts
                FROM gold_ml
                GROUP BY symbol
            ) latest ON g.symbol = latest.symbol
                    AND g.timestamp_utc = latest.max_ts
            ORDER BY g.symbol ASC
        """
        with self._new_read_conn() as conn:
            df = pd.read_sql_query(query, conn)
        return df if not df.empty else pd.DataFrame()

    def fetch_symbol_history(self, symbol: str, limit: int = 200) -> pd.DataFrame:
        """Full history for one symbol — used by the per-ticker drill-down."""
        query = """
            SELECT * FROM gold_ml
            WHERE symbol = ?
            ORDER BY timestamp_utc ASC
            LIMIT ?
        """
        with self._new_read_conn() as conn:
            df = pd.read_sql_query(query, conn, params=[symbol, limit])
        return df if not df.empty else pd.DataFrame()

    def run_retention(self):
        now = datetime.now(timezone.utc)
        for table, days in [
            ("silver_cleaned", self.config.storage.retention["silver_days"]),
            ("gold_ml",        self.config.storage.retention["gold_days"]),
        ]:
            cutoff = (now - timedelta(days=days)).isoformat()
            with self._write_lock:
                deleted = self._write_conn.execute(
                    f"DELETE FROM {table} WHERE timestamp_utc < ?", (cutoff,)
                ).rowcount
                self._write_conn.commit()
                if deleted > 0:
                    logger.info(f"🗑️ Purged {deleted} rows from {table}")

    def run_maintenance(self):
        # WAL checkpoint must run on the write connection
        with self._write_lock:
            self._write_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            self._write_conn.commit()
        if self.config.storage.vacuum_on_startup:
            # VACUUM cannot run inside a transaction; use a separate connection
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("VACUUM;")