import asyncio
import signal
import time
import sys
from pathlib import Path
from typing import Dict
import pandas as pd
from loguru import logger

from .config import load_config
from .logging_config import setup_logging
from .ingestion import YahooAPIClient
from .stream import StreamQueueManager, MarketScheduler
from .cleaning import DataCleaner
from .features import FeatureEngine
from .ml_layer import MLManager
from .storage import DBManager
from .monitoring import PipelineMonitor


async def ml_retrain_task(ml: MLManager, storage: DBManager, config, stop_event: asyncio.Event):
    """Background scheduler for ML model retraining."""
    while not stop_event.is_set():
        await asyncio.sleep(180)
        if ml.batches_since_train < config.ml.retrain_batch_threshold:
            continue
        try:
            recent = await asyncio.to_thread(storage.fetch_recent_gold, config.ml.train_window)
            if len(recent) >= config.ml.train_window:
                success = await asyncio.to_thread(ml.train, recent)
                if success:
                    logger.info("🧠 Background ML retraining complete.")
                    storage.run_maintenance()
        except Exception as e:
            logger.warning(f"ML retrain check failed: {e}")


async def process_symbol(
    payload: Dict,
    cleaner: DataCleaner,
    engine: FeatureEngine,
    ml: MLManager,
    storage: DBManager,
    monitor: PipelineMonitor,
    config,
    batch_start: int,
) -> bool:
    """
    Full bronze → silver → features → ML → gold pipeline for one symbol payload.
    Returns True on success, False on skip/error.
    """
    try:
        symbol = payload.get("symbol", "UNKNOWN")

        # 1. Bronze
        await asyncio.to_thread(
            storage.insert,
            "bronze_raw",
            pd.DataFrame([{
                "id": f"{symbol}_{time.time()}",
                "fetched_at": pd.Timestamp.utcnow().isoformat(),
                "payload": str(payload),
            }])
        )

        # 2. Silver
        df_silver, sym = await asyncio.to_thread(cleaner.unroll, payload)
        df_silver = await asyncio.to_thread(cleaner.validate_and_clean, df_silver)
        if df_silver.empty:
            return False

        await asyncio.to_thread(storage.insert, "silver_cleaned", df_silver.assign(symbol=sym))

        # 3. Features
        hist = await asyncio.to_thread(storage.fetch_recent_gold_for_symbol, sym, config.features.warmup_rows)
        if hist.empty:
            context = engine.build_context(df_silver, pd.DataFrame())
        else:
            context = engine.build_context(df_silver, hist)

        df_features = await asyncio.to_thread(engine.compute, context)
        if df_features.empty:
            return False

        # 4. ML
        df_ml = await asyncio.to_thread(ml.predict, df_features)

        # 5. Gold
        gold_cols = [
            "timestamp_utc", "symbol", "close", "returns", "volatility_15",
            "volume_zscore", "trend_direction", "anomaly_score", "is_anomaly",
            "predicted_close", "pred_horizon",
        ]
        df_out = df_ml.assign(symbol=sym)[gold_cols]

        batch_latency_ms = (time.monotonic_ns() - batch_start) / 1e6
        monitor.evaluate(df_out, batch_latency_ms)

        await asyncio.to_thread(storage.insert, "gold_ml", df_out)

        anomalies = df_out[df_out["is_anomaly"] == 1]
        if len(anomalies) > 0:
            logger.warning(
                f"🚨 [{sym}] Anomalies: {len(anomalies)} | "
                f"Scores: {anomalies['anomaly_score'].tolist()[:3]}"
            )

        return True

    except Exception as e:
        logger.error(f"❌ [{payload.get('symbol','?')}] processing failed: {e}")
        return False


async def pipeline_orchestrator(config):
    """Main async event loop — fetches all S&P 500 symbols each cycle."""
    logger.info("🔌 Initializing pipeline components...")

    api      = YahooAPIClient(config)
    queue    = StreamQueueManager(config)
    scheduler = MarketScheduler(config)
    cleaner  = DataCleaner()
    engine   = FeatureEngine(config)
    storage  = DBManager(config)
    ml       = MLManager(config)
    monitor  = PipelineMonitor(config)

    stop_event = asyncio.Event()

    def _handle_signal(sig):
        logger.info(f"🛑 Signal {sig.name} received. Graceful shutdown…")
        stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _handle_signal, sig)

    asyncio.create_task(ml_retrain_task(ml, storage, config, stop_event))
    logger.info("🚀 Pipeline active — S&P 500 multi-symbol mode. Awaiting market open…")

    try:
        while not stop_event.is_set():
            if not scheduler.is_open():
                await asyncio.sleep(30)
                continue

            batch_start = time.monotonic_ns()

            # Fetch all 500+ symbols concurrently
            payloads = await api.fetch_all_sp500()

            if not payloads:
                logger.warning("⚠️ No data returned for any symbol this cycle.")
                await asyncio.sleep(scheduler.next_sleep(queue.depth))
                continue

            # Process all symbols concurrently (CPU-bound parts run in thread pool)
            tasks = [
                process_symbol(p, cleaner, engine, ml, storage, monitor, config, batch_start)
                for p in payloads
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            ok    = sum(1 for r in results if r is True)
            skipped = len(results) - ok
            elapsed_ms = (time.monotonic_ns() - batch_start) / 1e6

            logger.info(
                f"✅ Cycle complete | Symbols: {ok} ok / {skipped} skipped | "
                f"Latency: {elapsed_ms:.0f}ms | Queue: {queue.depth}"
            )

            await asyncio.sleep(scheduler.next_sleep(queue.depth))

    except asyncio.CancelledError:
        logger.info("Pipeline cancelled by event loop.")
    finally:
        await queue.stop()
        storage.run_maintenance()
        logger.success("✨ Pipeline shutdown complete.")


def main():
    cfg = load_config()
    setup_logging(cfg)
    try:
        asyncio.run(pipeline_orchestrator(cfg))
    except KeyboardInterrupt:
        pass
    except Exception as e:
        logger.critical(f"Fatal pipeline error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()