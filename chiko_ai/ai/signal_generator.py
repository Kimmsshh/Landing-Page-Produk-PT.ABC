"""
CHIKO AI — Signal Generator
Generates BUY/SELL/HOLD signals with confidence scoring using ML + strategies.
"""

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Any

import numpy as np
import pandas as pd

from ai.feature_engineer import FeatureEngineer
from ai.ml_models import EnsembleModel
from core.logger_system import get_logger
from config import Config

logger = get_logger("signal_generator")

ML_SIGNAL_WEIGHT: float = 0.30
STRATEGY_AGREEMENT_WEIGHT: float = 0.25
TECHNICAL_WEIGHT: float = 0.20
SESSION_WEIGHT: float = 0.15
NEWS_WEIGHT: float = 0.10
MIN_TRADE_CONFIDENCE: float = 72.0


@dataclass
class TradingSignal:
    """Complete trading signal with all metadata."""
    direction: str = "HOLD"  # BUY / SELL / HOLD
    confidence: float = 0.0
    sl_price: float = 0.0
    tp_price: float = 0.0
    lot_size: float = 0.0
    strategy_name: str = ""
    reason: str = ""
    ml_confidence: float = 0.0
    strategy_agreement: float = 0.0
    technical_score: float = 0.0
    session_score: float = 0.0
    news_score: float = 0.0
    timestamp: str = ""
    market_conditions: dict = field(default_factory=dict)
    valid: bool = False


@dataclass
class MarketContext:
    """Current market conditions snapshot."""
    symbol: str = ""
    timeframe: str = ""
    current_price: float = 0.0
    spread: float = 0.0
    atr: float = 0.0
    volatility_regime: str = "NORMAL"
    session_name: str = ""
    session_risk_multiplier: float = 1.0
    news_in_window: bool = False
    news_impact: str = ""
    trend_direction: str = "NEUTRAL"
    rsi_14: float = 50.0
    adx: float = 0.0
    ema_alignment: str = "MIXED"


class SignalGenerator:
    """
    Orchestrates the full signal generation pipeline:
    Raw Data → Features → ML Inference → Strategy Eval → Confidence → Signal
    """

    def __init__(self, ensemble: Optional[EnsembleModel] = None,
                 feature_engineer: Optional[FeatureEngineer] = None) -> None:
        self._ensemble: EnsembleModel = ensemble or EnsembleModel()
        self._feature_engineer: FeatureEngineer = feature_engineer or FeatureEngineer()
        self._lock: threading.Lock = threading.Lock()
        self._last_signal: Optional[TradingSignal] = None

    def generate_signal(
        self,
        ohlcv: pd.DataFrame,
        market_ctx: MarketContext,
        strategy_signals: Optional[list[dict]] = None,
    ) -> TradingSignal:
        """
        Full signal generation pipeline.

        Args:
            ohlcv: OHLCV DataFrame with at least 60 rows.
            market_ctx: Current market conditions.
            strategy_signals: List of strategy evaluation results.

        Returns:
            TradingSignal with direction, confidence, and metadata.
        """
        signal = TradingSignal(
            timestamp=datetime.now(timezone.utc).isoformat(),
            market_conditions={
                "symbol": market_ctx.symbol,
                "price": market_ctx.current_price,
                "spread": market_ctx.spread,
                "atr": market_ctx.atr,
                "volatility": market_ctx.volatility_regime,
                "session": market_ctx.session_name,
                "trend": market_ctx.trend_direction,
            },
        )

        if ohlcv.empty or len(ohlcv) < 30:
            signal.reason = "Insufficient data for analysis"
            return signal

        # Step 1: Feature extraction
        feature_df: pd.DataFrame = self._feature_engineer.extract_features(ohlcv)
        feature_cols: list[str] = self._feature_engineer.feature_names
        features: np.ndarray = feature_df[feature_cols].values.astype(np.float32)

        # Step 2: ML model inference
        ml_direction, ml_confidence, ml_breakdown = self._ensemble.predict(features)
        signal.ml_confidence = ml_confidence

        # Step 3: Technical analysis score
        tech_score: float = self._compute_technical_score(feature_df, market_ctx)
        signal.technical_score = tech_score

        # Step 4: Strategy agreement score
        agreement_score: float = 0.0
        best_strategy: str = ""
        if strategy_signals:
            agreement_score, best_strategy = self._compute_strategy_agreement(strategy_signals, ml_direction)
        signal.strategy_agreement = agreement_score
        signal.strategy_name = best_strategy

        # Step 5: Session score
        session_score: float = self._compute_session_score(market_ctx)
        signal.session_score = session_score

        # Step 6: News score
        news_score: float = self._compute_news_score(market_ctx)
        signal.news_score = news_score

        # Step 7: Weighted confidence
        confidence: float = (
            ML_SIGNAL_WEIGHT * ml_confidence +
            STRATEGY_AGREEMENT_WEIGHT * agreement_score +
            TECHNICAL_WEIGHT * tech_score +
            SESSION_WEIGHT * session_score +
            NEWS_WEIGHT * news_score
        ) * 100

        # Step 8: Determine direction
        if ml_direction == "HOLD" or confidence < MIN_TRADE_CONFIDENCE:
            signal.direction = "HOLD"
            signal.confidence = confidence
            signal.reason = f"Confidence {confidence:.1f}% below threshold {MIN_TRADE_CONFIDENCE}%"
            signal.valid = False
        else:
            signal.direction = ml_direction
            signal.confidence = confidence
            signal.valid = True

            # Step 9: Calculate SL/TP
            atr: float = market_ctx.atr if market_ctx.atr > 0 else self._estimate_atr(ohlcv)
            sl_distance: float = atr * 1.5
            tp_distance: float = atr * 3.0

            if signal.direction == "BUY":
                signal.sl_price = round(market_ctx.current_price - sl_distance, 5)
                signal.tp_price = round(market_ctx.current_price + tp_distance, 5)
            else:
                signal.sl_price = round(market_ctx.current_price + sl_distance, 5)
                signal.tp_price = round(market_ctx.current_price - tp_distance, 5)

            signal.reason = self._build_reason(signal, ml_direction, ml_breakdown, market_ctx)

        with self._lock:
            self._last_signal = signal

        logger.ai_decision(
            "signal_generated",
            direction=signal.direction,
            confidence=round(signal.confidence, 2),
            strategy=signal.strategy_name,
            valid=signal.valid,
        )

        return signal

    def _compute_technical_score(self, feature_df: pd.DataFrame, ctx: MarketContext) -> float:
        """Compute technical analysis score from indicators."""
        if feature_df.empty:
            return 0.5

        last: pd.Series = feature_df.iloc[-1]

        bullish_signals: int = 0
        bearish_signals: int = 0
        total_signals: int = 0

        # RSI
        rsi: float = last.get("rsi_14", 50)
        if rsi < 30:
            bullish_signals += 2
        elif rsi < 40:
            bullish_signals += 1
        elif rsi > 70:
            bearish_signals += 2
        elif rsi > 60:
            bearish_signals += 1
        total_signals += 2

        # MACD
        macd_hist: float = last.get("macd_histogram", 0)
        if macd_hist > 0:
            bullish_signals += 1
        elif macd_hist < 0:
            bearish_signals += 1
        total_signals += 1

        # EMA alignment
        ema_cross: float = last.get("ema_8_21_cross", 0)
        if ema_cross > 0:
            bullish_signals += 1
        else:
            bearish_signals += 1
        total_signals += 1

        # Bollinger %B
        bb_pct: float = last.get("bb_pct_b", 0.5)
        if bb_pct < 0.2:
            bullish_signals += 1
        elif bb_pct > 0.8:
            bearish_signals += 1
        total_signals += 1

        # ADX trend strength
        adx: float = last.get("adx", 0)
        if adx > 25:
            total_signals += 1
            plus_di: float = last.get("plus_di", 0)
            minus_di: float = last.get("minus_di", 0)
            if plus_di > minus_di:
                bullish_signals += 1
            else:
                bearish_signals += 1

        # Stochastic
        stoch_k: float = last.get("stoch_k", 50)
        if stoch_k < 20:
            bullish_signals += 1
        elif stoch_k > 80:
            bearish_signals += 1
        total_signals += 1

        if total_signals == 0:
            return 0.5

        max_signals: int = max(bullish_signals, bearish_signals)
        return max_signals / total_signals

    def _compute_strategy_agreement(self, strategy_signals: list[dict], ml_direction: str) -> tuple[float, str]:
        """Compute how many strategies agree with the ML direction."""
        if not strategy_signals:
            return 0.0, ""

        agreeing: int = 0
        best_confidence: float = 0.0
        best_strategy: str = ""

        for sig in strategy_signals:
            if sig.get("signal") == ml_direction and sig.get("confidence", 0) >= 0.5:
                agreeing += 1
                if sig.get("confidence", 0) > best_confidence:
                    best_confidence = sig["confidence"]
                    best_strategy = sig.get("strategy_name", "")

        agreement: float = agreeing / len(strategy_signals) if strategy_signals else 0.0
        return agreement, best_strategy

    def _compute_session_score(self, ctx: MarketContext) -> float:
        """Score based on current trading session quality."""
        session_scores: dict[str, float] = {
            "OVERLAP": 0.95,
            "LONDON": 0.85,
            "NEW_YORK": 0.80,
            "ASIAN": 0.50,
            "SYDNEY": 0.30,
        }
        return session_scores.get(ctx.session_name, 0.5)

    def _compute_news_score(self, ctx: MarketContext) -> float:
        """Score based on news impact window."""
        if ctx.news_in_window and ctx.news_impact == "HIGH":
            return 0.3
        if ctx.news_in_window and ctx.news_impact == "MEDIUM":
            return 0.6
        return 0.8

    def _estimate_atr(self, ohlcv: pd.DataFrame) -> float:
        """Estimate ATR from OHLCV data."""
        if len(ohlcv) < 14:
            return abs(ohlcv["high"].iloc[-1] - ohlcv["low"].iloc[-1])

        tr: pd.Series = pd.concat([
            ohlcv["high"] - ohlcv["low"],
            (ohlcv["high"] - ohlcv["close"].shift(1)).abs(),
            (ohlcv["low"] - ohlcv["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)

        return float(tr.rolling(14).mean().iloc[-1])

    def _build_reason(self, signal: TradingSignal, ml_dir: str,
                      ml_breakdown: dict, ctx: MarketContext) -> str:
        """Build human-readable reason for the signal."""
        parts: list[str] = []
        parts.append(f"ML ensemble: {ml_dir} ({signal.ml_confidence:.0%})")
        parts.append(f"Technical: {signal.technical_score:.0%}")
        parts.append(f"Strategy agreement: {signal.strategy_agreement:.0%}")
        parts.append(f"Session: {ctx.session_name} ({signal.session_score:.0%})")
        parts.append(f"Volatility: {ctx.volatility_regime}")
        if ctx.news_in_window:
            parts.append(f"News: {ctx.news_impact} impact nearby")
        return " | ".join(parts)

    @property
    def last_signal(self) -> Optional[TradingSignal]:
        """Get the most recent signal."""
        with self._lock:
            return self._last_signal
