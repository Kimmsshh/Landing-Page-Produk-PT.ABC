"""
CHIKO AI — AI Engine Orchestrator
Coordinates all AI components: signal generation, ML models, chat, and strategies.
"""

import asyncio
import threading
import time
from datetime import datetime, timezone
from typing import Optional, Any

import pandas as pd

from ai.signal_generator import SignalGenerator, TradingSignal, MarketContext
from ai.ml_models import EnsembleModel
from ai.feature_engineer import FeatureEngineer
from ai.model_trainer import ModelTrainer
from ai.chat_engine import ChatEngine
from brokers.base_broker import BaseBroker, Tick, SymbolInfo
from core.logger_system import get_logger
from config import Config

logger = get_logger("ai_engine")

EVALUATION_INTERVAL_SECONDS: float = 15.0


class AIEngine:
    """
    Central AI orchestrator that coordinates:
    - Signal generation pipeline
    - ML model management
    - Strategy evaluation
    - Chat assistant
    - Market context updates
    """

    def __init__(self, broker: BaseBroker) -> None:
        self._broker: BaseBroker = broker
        self._trainer: ModelTrainer = ModelTrainer()
        self._signal_gen: SignalGenerator = SignalGenerator(
            ensemble=self._trainer.ensemble,
            feature_engineer=self._trainer.feature_engineer,
        )
        self._chat: ChatEngine = ChatEngine()
        self._running: bool = False
        self._lock: threading.Lock = threading.Lock()
        self._last_evaluation: float = 0.0
        self._current_signal: Optional[TradingSignal] = None
        self._market_ctx: MarketContext = MarketContext()
        self._strategies: list[Any] = []

    def initialize(self) -> None:
        """Initialize AI engine: load models and strategies."""
        self._trainer.load_models()
        self._load_strategies()
        logger.info("ai_engine_initialized")

    def _load_strategies(self) -> None:
        """Load all trading strategy instances."""
        try:
            from strategies.scalping import ScalpingStrategy
            from strategies.momentum import MomentumStrategy
            from strategies.trend_following import TrendFollowingStrategy
            from strategies.reversal import ReversalStrategy
            from strategies.breakout import BreakoutStrategy
            from strategies.liquidity_sweep import LiquiditySweepStrategy
            from strategies.smart_money import SmartMoneyStrategy
            from strategies.news_trading import NewsTradingStrategy
            from strategies.orderflow import OrderFlowStrategy
            from strategies.swing import SwingStrategy
            from strategies.range_trading import RangeTradingStrategy
            from strategies.institutional import InstitutionalStrategy

            self._strategies = [
                ScalpingStrategy(),
                MomentumStrategy(),
                TrendFollowingStrategy(),
                ReversalStrategy(),
                BreakoutStrategy(),
                LiquiditySweepStrategy(),
                SmartMoneyStrategy(),
                NewsTradingStrategy(),
                OrderFlowStrategy(),
                SwingStrategy(),
                RangeTradingStrategy(),
                InstitutionalStrategy(),
            ]
            logger.info("strategies_loaded", count=len(self._strategies))
        except Exception as exc:
            logger.error("strategies_load_error", error=str(exc))
            self._strategies = []

    async def evaluate(self, symbol: Optional[str] = None, timeframe: Optional[str] = None) -> TradingSignal:
        """
        Run a full AI evaluation cycle.

        Args:
            symbol: Trading symbol (default from config).
            timeframe: Chart timeframe (default from config).

        Returns:
            Generated TradingSignal.
        """
        sym: str = symbol or Config.DEFAULT_SYMBOL
        tf: str = timeframe or Config.DEFAULT_TIMEFRAME

        now: float = time.monotonic()
        if now - self._last_evaluation < EVALUATION_INTERVAL_SECONDS:
            with self._lock:
                if self._current_signal:
                    return self._current_signal
                return TradingSignal(direction="HOLD", reason="Evaluation cooldown")

        self._last_evaluation = now

        try:
            # Fetch market data
            ohlcv: pd.DataFrame = await self._broker.get_ohlcv(sym, tf, 200)
            tick: Tick = await self._broker.get_current_price(sym)
            sym_info: SymbolInfo = await self._broker.get_symbol_info(sym)

            # Build market context
            market_ctx: MarketContext = await self._build_market_context(sym, tf, ohlcv, tick, sym_info)
            self._market_ctx = market_ctx

            # Evaluate strategies
            strategy_signals: list[dict] = self._evaluate_strategies(ohlcv, market_ctx)

            # Generate signal
            signal: TradingSignal = self._signal_gen.generate_signal(ohlcv, market_ctx, strategy_signals)

            with self._lock:
                self._current_signal = signal

            # Update chat context
            self._update_chat_context(market_ctx, signal)

            logger.ai_decision(
                "evaluation_complete",
                symbol=sym,
                direction=signal.direction,
                confidence=round(signal.confidence, 2),
                valid=signal.valid,
                strategy=signal.strategy_name,
            )

            return signal

        except Exception as exc:
            logger.error("evaluation_error", symbol=sym, error=str(exc))
            return TradingSignal(direction="HOLD", reason=f"Evaluation error: {str(exc)}")

    async def _build_market_context(
        self, symbol: str, timeframe: str,
        ohlcv: pd.DataFrame, tick: Tick, sym_info: SymbolInfo,
    ) -> MarketContext:
        """Build comprehensive market context from current data."""
        ctx = MarketContext(
            symbol=symbol,
            timeframe=timeframe,
            current_price=tick.bid if tick.bid > 0 else (ohlcv["close"].iloc[-1] if not ohlcv.empty else 0),
            spread=tick.spread / sym_info.pip_size if sym_info.pip_size > 0 else 0,
        )

        if not ohlcv.empty and len(ohlcv) >= 14:
            # ATR
            tr: pd.Series = pd.concat([
                ohlcv["high"] - ohlcv["low"],
                (ohlcv["high"] - ohlcv["close"].shift(1)).abs(),
                (ohlcv["low"] - ohlcv["close"].shift(1)).abs(),
            ], axis=1).max(axis=1)
            ctx.atr = float(tr.rolling(14).mean().iloc[-1])

            # Volatility regime
            atr_avg: float = float(tr.rolling(20).mean().iloc[-1]) if len(ohlcv) >= 20 else ctx.atr
            if atr_avg > 0:
                vol_ratio: float = ctx.atr / atr_avg
                if vol_ratio < 0.5:
                    ctx.volatility_regime = "VERY_LOW"
                elif vol_ratio < 0.8:
                    ctx.volatility_regime = "LOW"
                elif vol_ratio < 1.2:
                    ctx.volatility_regime = "NORMAL"
                elif vol_ratio < 1.8:
                    ctx.volatility_regime = "HIGH"
                else:
                    ctx.volatility_regime = "EXTREME"

            # Trend direction
            close: pd.Series = ohlcv["close"]
            ema_50: float = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
            ema_200: float = float(close.ewm(span=200, adjust=False).mean().iloc[-1]) if len(ohlcv) >= 200 else ema_50
            if ctx.current_price > ema_50 > ema_200:
                ctx.trend_direction = "BULLISH"
            elif ctx.current_price < ema_50 < ema_200:
                ctx.trend_direction = "BEARISH"
            else:
                ctx.trend_direction = "NEUTRAL"

            # RSI
            delta: pd.Series = close.diff()
            gain: pd.Series = delta.where(delta > 0, 0.0).rolling(14).mean()
            loss: pd.Series = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
            rs: pd.Series = gain / loss.replace(0, 1e-10)
            rsi: pd.Series = 100 - (100 / (1 + rs))
            ctx.rsi_14 = float(rsi.iloc[-1])

            # EMA alignment
            ema_8: float = float(close.ewm(span=8, adjust=False).mean().iloc[-1])
            ema_21: float = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
            if ema_8 > ema_21 > ema_50:
                ctx.ema_alignment = "BULLISH"
            elif ema_8 < ema_21 < ema_50:
                ctx.ema_alignment = "BEARISH"
            else:
                ctx.ema_alignment = "MIXED"

        # Session detection
        from engines.session_engine import SessionEngine
        session_engine = SessionEngine()
        session_info: dict = session_engine.get_current_session()
        ctx.session_name = session_info.get("name", "UNKNOWN")
        ctx.session_risk_multiplier = session_info.get("risk_multiplier", 1.0)

        return ctx

    def _evaluate_strategies(self, ohlcv: pd.DataFrame, market_ctx: MarketContext) -> list[dict]:
        """Evaluate all loaded strategies and collect their signals."""
        results: list[dict] = []

        for strategy in self._strategies:
            try:
                sig = strategy.evaluate(ohlcv, market_ctx)
                results.append({
                    "strategy_name": strategy.name,
                    "signal": sig.get("signal", "HOLD"),
                    "confidence": sig.get("confidence", 0.0),
                    "sl_pips": sig.get("sl_pips", 0),
                    "tp_pips": sig.get("tp_pips", 0),
                    "reason": sig.get("reason", ""),
                    "valid": sig.get("valid", False),
                })
            except Exception as exc:
                logger.warning("strategy_eval_error", strategy=getattr(strategy, "name", "unknown"), error=str(exc))

        return results

    def _update_chat_context(self, ctx: MarketContext, signal: TradingSignal) -> None:
        """Update the chat engine with latest market context."""
        market_str: str = (
            f"{ctx.symbol} @ {ctx.current_price:.2f} | "
            f"Spread: {ctx.spread:.1f} pips | ATR: {ctx.atr:.2f} | "
            f"Trend: {ctx.trend_direction} | Vol: {ctx.volatility_regime} | "
            f"RSI: {ctx.rsi_14:.1f}"
        )

        decision_str: str = (
            f"Last signal: {signal.direction} ({signal.confidence:.1f}%) | "
            f"Strategy: {signal.strategy_name} | "
            f"Valid: {signal.valid}"
        )

        self._chat.update_context(
            market_context=market_str,
            recent_decisions=decision_str,
            session=ctx.session_name,
        )

    async def chat(self, message: str) -> str:
        """Forward chat message to the chat engine."""
        return await self._chat.chat(message)

    async def train_models(self, symbol: Optional[str] = None) -> dict[str, float]:
        """Trigger model training with latest data."""
        sym: str = symbol or Config.DEFAULT_SYMBOL
        ohlcv: pd.DataFrame = await self._broker.get_ohlcv(sym, "M15", 2000)
        return self._trainer.initial_train(ohlcv)

    @property
    def current_signal(self) -> Optional[TradingSignal]:
        """Get the current signal."""
        with self._lock:
            return self._current_signal

    @property
    def market_context(self) -> MarketContext:
        """Get current market context."""
        return self._market_ctx

    @property
    def chat_engine(self) -> ChatEngine:
        """Access the chat engine."""
        return self._chat
