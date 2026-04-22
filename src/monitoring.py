import time
import json
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone


class PipelineMonitor:
    """Tracks pipeline health metrics and writes them to health.json."""

    def __init__(self, config):
        self.config = config
        self._project_root = Path(__file__).resolve().parents[1]
        self._health_path = self._project_root / "logs" / "health.json"
        self._health_path.parent.mkdir(parents=True, exist_ok=True)
        self._start_time = time.monotonic()
        self._batches = 0
        self._max_latency_ms = 0.0
        self._alerts_fired = 0
        self._last_alert: dict | None = None
        self._status = "healthy"

    def evaluate(self, df: pd.DataFrame, latency_ms: float) -> None:
        """Called after each gold batch. Updates health metrics and persists to disk."""
        self._batches += 1
        if latency_ms > self._max_latency_ms:
            self._max_latency_ms = latency_ms

        alerts = []

        # Null-ratio check on numeric columns
        numeric_cols = [c for c in df.columns if df[c].dtype.kind in ("f", "i")]
        for col in numeric_cols:
            null_ratio = df[col].isnull().mean()
            if null_ratio > 0.02:
                alerts.append(f"Null ratio exceeds 2%: {null_ratio:.2%} in '{col}'")

        # Anomaly spike check
        if "is_anomaly" in df.columns:
            anomaly_rate = df["is_anomaly"].mean()
            if anomaly_rate > 0.5:
                alerts.append(f"High anomaly rate: {anomaly_rate:.1%}")

        if alerts:
            self._alerts_fired += 1
            self._last_alert = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "level": "WARNING",
                "msg": f"Schema/Constraint violation: {alerts}",
            }
            self._status = "degraded"
        else:
            self._status = "healthy"

        self._persist()

    def _persist(self) -> None:
        uptime_hours = (time.monotonic() - self._start_time) / 3600
        payload = {
            "uptime_hours": round(uptime_hours, 4),
            "batches_processed": self._batches,
            "max_latency_ms": round(self._max_latency_ms, 3),
            "alerts_fired": self._alerts_fired,
            "last_alert": self._last_alert,
            "status": self._status,
        }
        try:
            with open(self._health_path, "w") as f:
                json.dump(payload, f, indent=2)
        except OSError:
            pass  # Non-fatal — dashboard will show stale data
