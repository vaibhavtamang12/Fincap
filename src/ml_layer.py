import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from loguru import logger
from sklearn.utils.validation import check_is_fitted
from .config import Settings

class MLManager:
    def __init__(self, config: Settings):
        self.config = config
        self.model_dir = Path(config.ml.model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.anomaly_path = self.model_dir / "anomaly_model.pkl"
        self.pred_path = self.model_dir / "pred_model.pkl"
        self.batches_since_train = 0
        self.scaler = StandardScaler()
        self._init_or_load()

    def _fresh_anomaly_model(self):
        return IsolationForest(contamination=0.05, max_samples="auto", random_state=42)

    def _fresh_pred_model(self):
        return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])

    def _init_or_load(self):
        self.anomaly_model = self._fresh_anomaly_model()
        self.pred_model    = self._fresh_pred_model()

        if not (self.anomaly_path.exists() and self.pred_path.exists()):
            logger.info("⚠️ No models found on disk. Starting with untrained pipelines.")
            return

        try:
            candidate_anomaly = joblib.load(self.anomaly_path)
            candidate_pred    = joblib.load(self.pred_path)

            # Dry-run: verify the loaded model is compatible with current sklearn.
            # A stale pickle may have check_is_fitted pass but crash on decision_function
            # due to missing internal attributes (_decision_path_lengths, offset_, etc.).
            _probe = np.zeros((1, len(self.config.ml.feature_cols)))
            candidate_anomaly.decision_function(_probe)

            self.anomaly_model = candidate_anomaly
            self.pred_model    = candidate_pred
            logger.info("✅ Loaded and validated ML models from disk.")

        except Exception as e:
            logger.warning(
                f"⚠️ Stale or incompatible model files (sklearn version mismatch?). "
                f"Discarding and starting fresh. Reason: {e}"
            )
            # Delete the bad files so next startup doesn't hit the same problem
            for path in (self.anomaly_path, self.pred_path):
                try:
                    path.unlink(missing_ok=True)
                except Exception:
                    pass

    def train(self, df: pd.DataFrame) -> bool:
        cols = self.config.ml.feature_cols
        missing = [c for c in cols if c not in df.columns]
        if missing or len(df) < self.config.ml.train_window:
            return False

        X = df[cols].dropna().values
        if len(X) < 50:
            return False

        # Always retrain on a fresh model instance to avoid state leakage
        anomaly = self._fresh_anomaly_model()
        anomaly.fit(X)
        joblib.dump(anomaly, self.anomaly_path)
        self.anomaly_model = anomaly

        pred_df = df.copy()
        pred_df["target"] = pred_df["close"].shift(-self.config.features.prediction_horizon)
        train_set = pred_df.dropna()

        if len(train_set) > 30:
            X_pred = train_set[cols].values
            y_pred = train_set["target"].values
            pred = self._fresh_pred_model()
            pred.fit(X_pred, y_pred)
            joblib.dump(pred, self.pred_path)
            self.pred_model = pred
            logger.info(f"🧠 ML models retrained on {len(X)} rows.")
            self.batches_since_train = 0
            return True
        return False

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self.config.ml.feature_cols
        X = df[cols].values

        # Bootstrap-fit anomaly model if not yet fitted
        try:
            check_is_fitted(self.anomaly_model)
        except Exception:
            logger.warning("🟡 Anomaly model not fitted. Bootstrapping training...")
            self.anomaly_model.fit(X)

        # Anomaly scoring (always runs after potential bootstrap above)
        df["anomaly_score"] = self.anomaly_model.decision_function(X)
        df["is_anomaly"] = (df["anomaly_score"] < 0).astype(int)

        # Price prediction
        try:
            check_is_fitted(self.pred_model)
            df["predicted_close"] = self.pred_model.predict(X)
            df["pred_horizon"] = self.config.features.prediction_horizon
        except Exception as e:
            logger.warning(f"Prediction fallback: {e}")
            df["predicted_close"] = df["close"]
            df["pred_horizon"] = 0

        self.batches_since_train += 1
        return df