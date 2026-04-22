import asyncio
import time
import random
from datetime import datetime, timezone
from typing import Dict, Any, AsyncGenerator
from pytz import timezone as pytz_tz
from loguru import logger
from .config import Settings

class StreamQueueManager:
    def __init__(self, config: Settings):
        self.config = config
        self.queue = asyncio.Queue(maxsize=config.stream.max_queue_size)
        self._metrics = {"enqueued": 0, "consumed": 0, "dropped": 0}

    async def enqueue(self, payload: Dict[str, Any]) -> bool:
        if self.queue.full():
            self._metrics["dropped"] += 1
            return False
        envelope = {
            "payload": payload,
            "meta": {"ingested_at": time.monotonic_ns(), "batch_id": f"b_{int(time.time())}_{random.randint(1000,9999)}"}
        }
        try:
            await self.queue.put(envelope)
            self._metrics["enqueued"] += 1
            return True
        except Exception as e:
            logger.error(f"Enqueue failed: {e}")
            return False

    async def dequeue(self, timeout_sec: float = 2.0) -> AsyncGenerator[Dict[str, Any], None]:
        while True:
            try:
                item = await asyncio.wait_for(self.queue.get(), timeout=timeout_sec)
                item["meta"]["queue_latency_ms"] = round((time.monotonic_ns() - item["meta"]["ingested_at"]) / 1e6, 2)
                yield item
                self._metrics["consumed"] += 1
                self.queue.task_done()
            except asyncio.TimeoutError:
                continue

    @property
    def depth(self) -> int: return self.queue.qsize()
    
    async def stop(self):
        await self.queue.join()

class MarketScheduler:
    def __init__(self, config: Settings):
        self.config = config
        self.tz = pytz_tz(config.stream.market_hours.tz)

    def is_open(self) -> bool:
        now = datetime.now(self.tz).time()
        o = datetime.strptime(self.config.stream.market_hours.open, "%H:%M").time()
        c = datetime.strptime(self.config.stream.market_hours.close, "%H:%M").time()
        return o <= now <= c

    def next_sleep(self, depth: int) -> float:
        base = self.config.stream.base_polling_interval_sec
        if self.config.stream.adaptive_polling_enabled and depth > self.config.stream.backpressure_threshold:
            return min(base * 2, 300)
        return base * random.uniform(0.85, 1.15)