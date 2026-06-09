"""
CHIKO AI — Model Trainer
Auto-retrain pipeline for ML models using historical trade data.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional

from ai.feature_engineer import FeatureEngineer
from ai.ml_models import EnsembleModel, LABEL_BUY, LABEL_HOLD, LABEL_SELL
from core.logger_system import get_logger
from config import Config

logger = get_logger("model_trainer")

LOOKAHEAD_CANDLES: int = 10
PROFIT_THRESHOLD_PCT: float = 0.001
LOSS_THRESHOLD_PCT: float = -0.001
MIN_TRAINING_SAMPLES: int = 200


def generate_labels(df: pd.DataFrame, lookahead: int = LOOKAHEAD_CANDLES) -> np.ndarray:
    """
    Generate BUY/HOLD/SELL labels based on future price movement.

    Args:
        df: OHLCV DataFrame with 'close' column.
        lookahead: Number of candles to look ahead for labeling.

    Returns:
        Array of integer labels (0=BUY, 1=HOLD, 2=SELL).
    """
    close: pd.Series = df["close"]
    labels: list[int] = []

    for i in range(len(close)):
        if i + lookahead >= len(close):
            labels.append(LABEL_HOLD)
            continue

        future_return: float = (close.iloc[i + lookahead] - close.iloc[i]) / close.iloc[i]

        if future_return > PROFIT_THRESHOLD_PCT:
            labels.append(LABEL_BUY)
        elif future_return < LOSS_THRESHOLD_PCT:
            labels.append(LABEL_SELL)
        else:
            labels.append(LABEL_HOLD)

    return np.array(labels, dtype=np.int32)


class ModelTrainer:
    """Manages the training and retraining pipeline for ML models."""

    def __init__(self) -> None:
        self._feature_engineer: FeatureEngineer = FeatureEngineer()
        self._ensemble: EnsembleModel = EnsembleModel()
        self._last_train_time: Optional[datetime] = None
        self._train_count: int = 0

    def initial_train(self, ohlcv_data: pd.DataFrame) -> dict[str, float]:
        """
        Perform initial model training on historical data.

        Args:
            ohlcv_data: Historical OHLCV DataFrame.

        Returns:
            Dictionary with accuracy scores for each model.
        """
        if len(ohlcv_data) < MIN_TRAINING_SAMPLES:
            logger.warning("insufficient_training_data", rows=len(ohlcv_data), required=MIN_TRAINING_SAMPLES)
            return {"lstm_accuracy": 0.0, "xgb_accuracy": 0.0}

        logger.info("initial_training_started", samples=len(ohlcv_data))

        feature_df: pd.DataFrame = self._feature_engineer.extract_features(ohlcv_data)
        feature_cols: list[str] = self._feature_engineer.feature_names
        features: np.ndarray = feature_df[feature_cols].values.astype(np.float32)

        labels: np.ndarray = generate_labels(ohlcv_data)

        nan_mask: np.ndarray = ~np.isnan(features).any(axis=1)
        features = features[nan_mask]
        labels = labels[nan_mask]

        results: dict[str, float] = self._ensemble.train_all(features, labels)

        self._last_train_time = datetime.now(timezone.utc)
        self._train_count += 1

        logger.info(
            "initial_training_complete",
            lstm_accuracy=results["lstm_accuracy"],
            xgb_accuracy=results["xgb_accuracy"],
            samples_used=len(features),
        )

        return results

    def retrain_if_needed(self, ohlcv_data: pd.DataFrame, force: bool = False) -> Optional[dict[str, float]]:
        """
        Retrain models if enough new data has accumulated.

        Args:
            ohlcv_data: Latest OHLCV data.
            force: Force retrain regardless of conditions.

        Returns:
            Accuracy scores if retrained, None otherwise.
        """
        if not force and len(ohlcv_data) < MIN_TRAINING_SAMPLES:
            return None

        if not force and self._last_train_time:
            elapsed: float = (datetime.now(timezone.utc) - self._last_train_time).total_seconds()
            if elapsed < 3600:
                return None

        logger.info("retraining_triggered", force=force, samples=len(ohlcv_data))
        return self.initial_train(ohlcv_data)

    def load_models(self) -> bool:
        """Load pre-trained models from disk."""
        return self._ensemble.load_models()

    @property
    def ensemble(self) -> EnsembleModel:
        """Access the ensemble model."""
        return self._ensemble

    @property
    def feature_engineer(self) -> FeatureEngineer:
        """Access the feature engineer."""
        return self._feature_engineer


def initial_train() -> None:
    """Standalone function to run initial training from command line."""
    import asyncio
    from brokers.broker_factory import create_broker

    async def _train() -> None:
        broker = create_broker()
        await broker.connect()

        symbol: str = Config.DEFAULT_SYMBOL
        ohlcv: pd.DataFrame = await broker.get_ohlcv(symbol, "M15", 2000)

        if ohlcv.empty:
            print("No OHLCV data available. Using demo data for training.")
            from brokers.broker_factory import DemoBroker
            demo = DemoBroker()
            await demo.connect()
            ohlcv = await demo.get_ohlcv(symbol, "M15", 2000)

        trainer = ModelTrainer()
        results = trainer.initial_train(ohlcv)
        print(f"Training complete: LSTM={results['lstm_accuracy']:.4f}, XGB={results['xgb_accuracy']:.4f}")

        await broker.disconnect()

    asyncio.run(_train())
