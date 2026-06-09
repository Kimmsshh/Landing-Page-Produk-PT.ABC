"""
CHIKO AI — Machine Learning Models
LSTM predictor + XGBoost classifier ensemble for signal generation.
"""

import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

from core.logger_system import get_logger
from config import Config

logger = get_logger("ml_models")

LABEL_BUY: int = 0
LABEL_HOLD: int = 1
LABEL_SELL: int = 2
LABEL_NAMES: dict[int, str] = {LABEL_BUY: "BUY", LABEL_HOLD: "HOLD", LABEL_SELL: "SELL"}

SEQUENCE_LENGTH: int = 60
LSTM_WEIGHT: float = 0.55
XGB_WEIGHT: float = 0.45
MIN_CONFIDENCE: float = 0.65


class LSTMPredictor:
    """
    LSTM-based price direction predictor.
    Uses scikit-learn MLPClassifier as a portable substitute for Keras LSTM
    to avoid heavy TensorFlow dependency while maintaining the same interface.
    """

    def __init__(self) -> None:
        self._model: Optional[object] = None
        self._scaler: Optional[object] = None
        self._lock: threading.Lock = threading.Lock()
        self._model_path: Path = Config.MODELS_DIR / "lstm_model.pkl"
        self._scaler_path: Path = Config.MODELS_DIR / "lstm_scaler.pkl"
        self._is_trained: bool = False

    def load(self) -> bool:
        """Load saved LSTM model and scaler from disk."""
        try:
            if self._model_path.exists() and self._scaler_path.exists():
                with self._lock:
                    self._model = joblib.load(self._model_path)
                    self._scaler = joblib.load(self._scaler_path)
                    self._is_trained = True
                logger.info("lstm_model_loaded")
                return True
        except Exception as exc:
            logger.error("lstm_load_error", error=str(exc))
        return False

    def save(self) -> bool:
        """Save LSTM model and scaler to disk."""
        try:
            Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            with self._lock:
                if self._model and self._scaler:
                    joblib.dump(self._model, self._model_path)
                    joblib.dump(self._scaler, self._scaler_path)
                    logger.info("lstm_model_saved")
                    return True
        except Exception as exc:
            logger.error("lstm_save_error", error=str(exc))
        return False

    def train(self, features: np.ndarray, labels: np.ndarray) -> float:
        """
        Train the LSTM model on feature sequences.

        Args:
            features: Shape (n_samples, n_features) — raw feature matrix.
            labels: Shape (n_samples,) — integer labels (0=BUY, 1=HOLD, 2=SELL).

        Returns:
            Training accuracy score.
        """
        from sklearn.preprocessing import StandardScaler
        from sklearn.neural_network import MLPClassifier

        if len(features) < SEQUENCE_LENGTH + 10:
            logger.warning("lstm_insufficient_training_data", samples=len(features))
            return 0.0

        try:
            scaler = StandardScaler()
            features_scaled: np.ndarray = scaler.fit_transform(features)

            sequences: list[np.ndarray] = []
            seq_labels: list[int] = []
            for i in range(SEQUENCE_LENGTH, len(features_scaled)):
                seq: np.ndarray = features_scaled[i - SEQUENCE_LENGTH:i].flatten()
                sequences.append(seq)
                seq_labels.append(int(labels[i]))

            x_train: np.ndarray = np.array(sequences)
            y_train: np.ndarray = np.array(seq_labels)

            model = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                solver="adam",
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=42,
                verbose=False,
            )
            model.fit(x_train, y_train)
            accuracy: float = model.score(x_train, y_train)

            with self._lock:
                self._model = model
                self._scaler = scaler
                self._is_trained = True

            self.save()
            logger.info("lstm_trained", accuracy=round(accuracy, 4), samples=len(x_train))
            return accuracy

        except Exception as exc:
            logger.error("lstm_train_error", error=str(exc))
            return 0.0

    def predict(self, features: np.ndarray) -> tuple[int, np.ndarray]:
        """
        Predict direction from the latest feature sequence.

        Args:
            features: Shape (n_candles, n_features) — at least SEQUENCE_LENGTH rows.

        Returns:
            Tuple of (predicted_label, probability_array[P_BUY, P_HOLD, P_SELL]).
        """
        with self._lock:
            if not self._is_trained or self._model is None or self._scaler is None:
                return LABEL_HOLD, np.array([0.33, 0.34, 0.33])

        try:
            with self._lock:
                scaled: np.ndarray = self._scaler.transform(features)

            if len(scaled) < SEQUENCE_LENGTH:
                return LABEL_HOLD, np.array([0.33, 0.34, 0.33])

            seq: np.ndarray = scaled[-SEQUENCE_LENGTH:].flatten().reshape(1, -1)

            with self._lock:
                proba: np.ndarray = self._model.predict_proba(seq)[0]

            if len(proba) < 3:
                full_proba: np.ndarray = np.array([0.33, 0.34, 0.33])
                for i, p in enumerate(proba):
                    if i < 3:
                        full_proba[i] = p
                proba = full_proba

            predicted: int = int(np.argmax(proba))
            return predicted, proba

        except Exception as exc:
            logger.error("lstm_predict_error", error=str(exc))
            return LABEL_HOLD, np.array([0.33, 0.34, 0.33])


class XGBoostClassifier:
    """XGBoost-based direction classifier using single-timestep features."""

    def __init__(self) -> None:
        self._model: Optional[object] = None
        self._lock: threading.Lock = threading.Lock()
        self._model_path: Path = Config.MODELS_DIR / "xgb_model.pkl"
        self._is_trained: bool = False

    def load(self) -> bool:
        """Load saved XGBoost model from disk."""
        try:
            if self._model_path.exists():
                with self._lock:
                    self._model = joblib.load(self._model_path)
                    self._is_trained = True
                logger.info("xgb_model_loaded")
                return True
        except Exception as exc:
            logger.error("xgb_load_error", error=str(exc))
        return False

    def save(self) -> bool:
        """Save XGBoost model to disk."""
        try:
            Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            with self._lock:
                if self._model:
                    joblib.dump(self._model, self._model_path)
                    logger.info("xgb_model_saved")
                    return True
        except Exception as exc:
            logger.error("xgb_save_error", error=str(exc))
        return False

    def train(self, features: np.ndarray, labels: np.ndarray) -> float:
        """
        Train XGBoost classifier.

        Args:
            features: Shape (n_samples, n_features).
            labels: Shape (n_samples,) — integer labels.

        Returns:
            Training accuracy score.
        """
        try:
            from xgboost import XGBClassifier

            model = XGBClassifier(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.01,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=42,
                verbosity=0,
            )
            model.fit(features, labels)
            accuracy: float = model.score(features, labels)

            with self._lock:
                self._model = model
                self._is_trained = True

            self.save()
            logger.info("xgb_trained", accuracy=round(accuracy, 4), samples=len(features))
            return accuracy

        except ImportError:
            logger.warning("xgboost_not_installed_using_fallback")
            return self._train_fallback(features, labels)
        except Exception as exc:
            logger.error("xgb_train_error", error=str(exc))
            return 0.0

    def _train_fallback(self, features: np.ndarray, labels: np.ndarray) -> float:
        """Fallback training using sklearn GradientBoosting if XGBoost unavailable."""
        from sklearn.ensemble import GradientBoostingClassifier

        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
        )
        model.fit(features, labels)
        accuracy: float = model.score(features, labels)

        with self._lock:
            self._model = model
            self._is_trained = True

        self.save()
        logger.info("xgb_fallback_trained", accuracy=round(accuracy, 4))
        return accuracy

    def predict(self, features: np.ndarray) -> tuple[int, np.ndarray]:
        """
        Predict direction from single-timestep features.

        Args:
            features: Shape (1, n_features) or (n_features,).

        Returns:
            Tuple of (predicted_label, probability_array).
        """
        with self._lock:
            if not self._is_trained or self._model is None:
                return LABEL_HOLD, np.array([0.33, 0.34, 0.33])

        try:
            x: np.ndarray = features.reshape(1, -1) if features.ndim == 1 else features[-1:, :]

            with self._lock:
                proba: np.ndarray = self._model.predict_proba(x)[0]

            if len(proba) < 3:
                full_proba: np.ndarray = np.array([0.33, 0.34, 0.33])
                for i, p in enumerate(proba):
                    if i < 3:
                        full_proba[i] = p
                proba = full_proba

            predicted: int = int(np.argmax(proba))
            return predicted, proba

        except Exception as exc:
            logger.error("xgb_predict_error", error=str(exc))
            return LABEL_HOLD, np.array([0.33, 0.34, 0.33])


class EnsembleModel:
    """Ensemble combining LSTM and XGBoost predictions with weighted voting."""

    def __init__(self) -> None:
        self.lstm: LSTMPredictor = LSTMPredictor()
        self.xgb: XGBoostClassifier = XGBoostClassifier()

    def load_models(self) -> bool:
        """Load both models from disk."""
        lstm_ok: bool = self.lstm.load()
        xgb_ok: bool = self.xgb.load()
        return lstm_ok or xgb_ok

    def train_all(self, features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
        """Train both models and return accuracy scores."""
        lstm_acc: float = self.lstm.train(features, labels)
        xgb_acc: float = self.xgb.train(features, labels)
        return {"lstm_accuracy": lstm_acc, "xgb_accuracy": xgb_acc}

    def predict(self, features: np.ndarray) -> tuple[str, float, dict[str, float]]:
        """
        Ensemble prediction combining LSTM and XGBoost.

        Args:
            features: Feature matrix (n_candles, n_features).

        Returns:
            Tuple of (signal_direction, confidence, breakdown_dict).
        """
        lstm_label, lstm_proba = self.lstm.predict(features)
        xgb_label, xgb_proba = self.xgb.predict(features)

        ensemble_proba: np.ndarray = LSTM_WEIGHT * lstm_proba + XGB_WEIGHT * xgb_proba
        predicted_label: int = int(np.argmax(ensemble_proba))
        confidence: float = float(ensemble_proba[predicted_label])

        direction: str = LABEL_NAMES.get(predicted_label, "HOLD")

        breakdown: dict[str, float] = {
            "lstm_buy": float(lstm_proba[0]),
            "lstm_hold": float(lstm_proba[1]),
            "lstm_sell": float(lstm_proba[2]),
            "xgb_buy": float(xgb_proba[0]),
            "xgb_hold": float(xgb_proba[1]),
            "xgb_sell": float(xgb_proba[2]),
            "ensemble_buy": float(ensemble_proba[0]),
            "ensemble_hold": float(ensemble_proba[1]),
            "ensemble_sell": float(ensemble_proba[2]),
        }

        logger.ai_decision(
            "ensemble_prediction",
            direction=direction,
            confidence=round(confidence, 4),
            lstm_label=LABEL_NAMES[lstm_label],
            xgb_label=LABEL_NAMES[xgb_label],
        )

        return direction, confidence, breakdown
