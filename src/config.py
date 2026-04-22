from pathlib import Path
from typing import List, Literal, Dict
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from loguru import logger
import yaml

class PipelineConfig(BaseModel):
    name: str
    environment: Literal["development", "staging", "production"]

class MarketHoursConfig(BaseModel):
    tz: str
    open: str
    close: str

class APIConfig(BaseModel):
    base_url: str
    symbol: str
    polling_interval_sec: int = Field(ge=30, le=300)
    max_retries: int = Field(ge=1, le=10)
    timeout_sec: int = Field(ge=5, le=60)
    headers: dict

class DBConfig(BaseModel):
    type: Literal["sqlite"]
    sqlite_path: str
    performance: Dict[str, int]

class StreamConfig(BaseModel):
    max_queue_size: int
    backpressure_threshold: int
    adaptive_polling_enabled: bool
    base_polling_interval_sec: int
    market_hours: MarketHoursConfig

class FeatureConfig(BaseModel):
    rolling_windows: List[int]
    prediction_horizon: int = Field(ge=1, le=60)
    warmup_rows: int = Field(ge=30, le=500)

class MLConfig(BaseModel):
    anomaly_model: Literal["isolation_forest"]
    train_window: int
    retrain_batch_threshold: int
    feature_cols: List[str]
    model_dir: str

class ArchiveConfig(BaseModel):
    enabled: bool
    format: str
    path: str

class StorageConfig(BaseModel):
    retention: dict
    archive: ArchiveConfig
    vacuum_on_startup: bool

class MonitoringConfig(BaseModel):
    log_level: str
    log_dir: str
    max_log_size_mb: int
    log_backup_count: int

class Settings(BaseSettings):
    pipeline: PipelineConfig
    api: APIConfig
    database: DBConfig
    stream: StreamConfig
    features: FeatureConfig
    ml: MLConfig
    storage: StorageConfig
    monitoring: MonitoringConfig

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        def yaml_config_settings():
            path = Path("config/settings.yaml")
            if path.exists():
                with open(path, "r") as f:
                    return yaml.safe_load(f)
            return {}

        return (
            init_settings,
            yaml_config_settings,   # 👈 THIS is the missing piece
            env_settings,
            dotenv_settings,
            file_secret_settings,
        )

    @field_validator("api", mode="after")
    def _validate_symbol(cls, v):
        allowed = {"^GSPC", "^DJI", "^IXIC", "^VIX", "NSEI"}
        if v.symbol not in allowed:
            logger.warning(f"Symbol {v.symbol} not in recommended set.")
        return v

def load_config() -> Settings:
    cfg = Settings()
    for d in [cfg.monitoring.log_dir, Path(cfg.database.sqlite_path).parent, cfg.ml.model_dir, cfg.storage.archive.path]:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info(f"✅ Config loaded | Env: {cfg.pipeline.environment}")
    return cfg