import sys
from loguru import logger
from .config import Settings

def setup_logging(config: Settings) -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=config.monitoring.log_level.upper(),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        backtrace=True, diagnose=False
    )
    logger.add(
        f"{config.monitoring.log_dir}/pipeline.log",
        rotation=f"{config.monitoring.max_log_size_mb} MB",
        retention=config.monitoring.log_backup_count,
        level="DEBUG",
        enqueue=True,
        compression="zip"
    )