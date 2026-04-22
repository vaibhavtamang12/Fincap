import asyncio
import time
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from functools import partial
import requests
from loguru import logger
from .config import Settings
from .symbols import SP500_TICKERS


class YahooAPIClient:
    def __init__(self, config: Settings):
        self.config = config
        self.session = requests.Session()
        self.session.headers.update(config.api.headers)
        # Semaphore limits concurrent Yahoo requests — stay well under rate limits
        self._sem = asyncio.Semaphore(getattr(config.api, "max_concurrent_fetches", 20))

    # ── Single symbol ────────────────────────────────────────────────────────

    async def _fetch_one(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Fetch 1-minute intraday data for a single symbol."""
        url = f"{self.config.api.base_url}/v8/finance/chart/{symbol}"
        params = {"interval": "1m", "range": "1d", "includePrePost": False}

        async with self._sem:
            for attempt in range(self.config.api.max_retries):
                try:
                    loop = asyncio.get_event_loop()
                    resp = await loop.run_in_executor(
                        None,
                        partial(self.session.get, url, params=params,
                                timeout=self.config.api.timeout_sec)
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    chart = data.get("chart", {})
                    if chart.get("error"):
                        logger.debug(f"Yahoo error for {symbol}: {chart['error']}")
                        return None

                    result = chart.get("result") or []
                    if not result:
                        return None

                    res = result[0]
                    timestamps = res.get("timestamp") or []
                    if not timestamps:
                        return None

                    quote = res.get("indicators", {}).get("quote", [{}])[0]
                    n = len(timestamps)

                    def safe(arr, default=None):
                        if not isinstance(arr, list) or len(arr) != n:
                            return [default] * n
                        return arr

                    return {
                        "symbol":    symbol,
                        "timestamp": timestamps,
                        "open":      safe(quote.get("open")),
                        "high":      safe(quote.get("high")),
                        "low":       safe(quote.get("low")),
                        "close":     safe(quote.get("close")),
                        "volume":    safe(quote.get("volume"), 0),
                    }

                except Exception as e:
                    logger.warning(f"[{symbol}] fetch attempt {attempt+1} failed: {e}")
                    if attempt < self.config.api.max_retries - 1:
                        await asyncio.sleep(2 ** attempt)

        return None

    # ── Batch — all S&P 500 ──────────────────────────────────────────────────

    async def fetch_all_sp500(self) -> List[Dict[str, Any]]:
        """
        Concurrently fetch every S&P 500 constituent.
        Returns a list of parsed payloads (None results are dropped).
        """
        logger.info(f"🌐 Fetching {len(SP500_TICKERS)} S&P 500 symbols …")
        t0 = time.monotonic()

        tasks = [self._fetch_one(sym) for sym in SP500_TICKERS]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        payloads = []
        errors = 0
        for sym, res in zip(SP500_TICKERS, results):
            if isinstance(res, Exception):
                logger.debug(f"[{sym}] exception: {res}")
                errors += 1
            elif res is not None:
                payloads.append(res)
            else:
                errors += 1

        elapsed = time.monotonic() - t0
        logger.info(
            f"✅ Fetched {len(payloads)}/{len(SP500_TICKERS)} symbols "
            f"in {elapsed:.1f}s ({errors} skipped)"
        )
        return payloads

    # ── Legacy single-symbol shim (keeps main.py backward-compatible) ────────

    async def fetch_intraday(self) -> Optional[Dict[str, Any]]:
        """Single-symbol fetch kept for compatibility. Prefer fetch_all_sp500()."""
        return await self._fetch_one(self.config.api.symbol)