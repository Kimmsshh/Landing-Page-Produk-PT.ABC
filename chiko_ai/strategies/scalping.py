"""
CHIKO AI — Scalping Strategy
M1/M5 fast micro entries using EMA 8/21 cross + RSI 50 filter.
SL: 8 pips, TP: 15 pips. Requires spread < 0.3 pips.
"""

import pandas as pd
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_ema, compute_rsi


class ScalpingStrategy(BaseStrategy):
    """Fast scalping strategy for low-spread conditions."""

    MAX_SPREAD: float = 3.0
    SL_PIPS: float = 8.0
    TP_PIPS: float = 15.0

    def __init__(self) -> None:
        super().__init__("scalping")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        """Evaluate scalping conditions on M1/M5 data."""
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": self.SL_PIPS,
                        "tp_pips": self.TP_PIPS, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 30:
            result["reason"] = "Insufficient data"
            return result

        if market_ctx.spread > self.MAX_SPREAD:
            result["reason"] = f"Spread too high: {market_ctx.spread:.1f}"
            return result

        close: pd.Series = data["close"]
        ema_8: pd.Series = compute_ema(close, 8)
        ema_21: pd.Series = compute_ema(close, 21)
        rsi: pd.Series = compute_rsi(close, 14)

        ema_8_now: float = float(ema_8.iloc[-1])
        ema_8_prev: float = float(ema_8.iloc[-2])
        ema_21_now: float = float(ema_21.iloc[-1])
        ema_21_prev: float = float(ema_21.iloc[-2])
        rsi_now: float = float(rsi.iloc[-1])

        bullish_cross: bool = ema_8_prev <= ema_21_prev and ema_8_now > ema_21_now
        bearish_cross: bool = ema_8_prev >= ema_21_prev and ema_8_now < ema_21_now

        if bullish_cross and rsi_now > 50:
            confidence: float = 0.65
            if rsi_now > 55:
                confidence += 0.05
            if market_ctx.volatility_regime in ("NORMAL", "LOW"):
                confidence += 0.05
            if market_ctx.spread < 1.0:
                confidence += 0.05

            result["signal"] = "BUY"
            result["confidence"] = min(confidence, 0.95)
            result["reason"] = f"EMA 8/21 bullish cross, RSI={rsi_now:.1f}, spread={market_ctx.spread:.1f}"
            result["valid"] = confidence >= 0.72

        elif bearish_cross and rsi_now < 50:
            confidence = 0.65
            if rsi_now < 45:
                confidence += 0.05
            if market_ctx.volatility_regime in ("NORMAL", "LOW"):
                confidence += 0.05
            if market_ctx.spread < 1.0:
                confidence += 0.05

            result["signal"] = "SELL"
            result["confidence"] = min(confidence, 0.95)
            result["reason"] = f"EMA 8/21 bearish cross, RSI={rsi_now:.1f}, spread={market_ctx.spread:.1f}"
            result["valid"] = confidence >= 0.72

        return result
