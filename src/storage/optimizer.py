import sqlite3
from queue import Queue
from typing import Generator
from loguru import logger
from ..config import Settings

class DBPool:
    """Thread-safe connection pool for SQLite."""
    def __init__(self, db_path: str, pool_size: int = 5):
        self.db_path = db_path
        self._queue = Queue(maxsize=pool_size)
        self._init_pool()
        
    def _init_pool(self):
        for _ in range(self._queue.maxsize):
            self._queue.put(self._create_conn())
            
    def _create_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn
        
    def get(self) -> sqlite3.Connection:
        return self._queue.get()
        
    def put(self, conn: sqlite3.Connection) -> None:
        self._queue.put(conn)
        
    def close_all(self) -> None:
        while not self._queue.empty():
            try:
                conn = self._queue.get_nowait()
                conn.close()
            except Exception:
                pass
        logger.info("🔌 DB pool closed.")

class StorageOptimizer:
    """Applies indexes, WAL checkpointing, and VACUUM for analytics readiness."""
    
    INDEXES = [
        "idx_bronze_symbol_fetch ON bronze_raw_data(symbol, fetched_at DESC)",
        "idx_silver_time ON silver_cleaned(timestamp_utc DESC)",
        "idx_gold_ml_ready ON gold_features(timestamp_utc, volatility_15, trend_direction, high_vol_regime)"
    ]
    
    def __init__(self, config: Settings):
        self.db_path = config.database.sqlite_path
        self._init_schema_tracking()
        self._apply_indexes()
        if config.storage.performance.get("vacuum_on_startup", False):
            self.run_vacuum()
            
    def _init_schema_tracking(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_versions (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    description TEXT
                )
            """)
            
    def _apply_indexes(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            current_ver = conn.execute("SELECT MAX(version) FROM schema_versions").fetchone()[0] or 0
            for i, idx_sql in enumerate(self.INDEXES, start=1):
                if i > current_ver:
                    try:
                        conn.execute(f"CREATE INDEX IF NOT EXISTS {idx_sql}")
                        conn.execute("INSERT INTO schema_versions (version, description) VALUES (?, ?)",
                                     (i, f"Applied index {idx_sql}"))
                        logger.info(f"🔧 Applied index v{i}: {idx_sql}")
                    except sqlite3.OperationalError as e:
                        logger.warning(f"Index v{i} skipped: {e}")
                        
    def run_checkpoint(self) -> None:
        """Triggers WAL checkpoint to move data from WAL to main DB."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                logger.debug("💾 WAL checkpoint complete.")
        except Exception as e:
            logger.warning(f"WAL checkpoint failed: {e}")
            
    def run_vacuum(self) -> None:
        """Reclaims disk space after bulk deletes/archival."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("VACUUM;")
                logger.info("✨ VACUUM complete. Storage reclaimed.")
        except Exception as e:
            logger.error(f"VACUUM failed: {e}")