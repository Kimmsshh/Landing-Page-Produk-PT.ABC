"""
CHIKO AI — Trend Following Strategy
H1/H4 EMA 50/200 alignment + ADX > 20 + pullback to EMA entry.
"""

import pandas as pd
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_ema, compute_adx, compute_atr, compute_rsi


class TrendFollowingStrategy(BaseStrategy):
    """Trend following with EMA alignment and pullback entries."""

    def __init__(self) -> None:
        super().__init__("trend_following")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 200:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]

        ema_50: pd.Series = compute_ema(close, 50)
        ema_200: pd.Series = compute_ema(close, 200)
        adx, plus_di, minus_di = compute_adx(high, low, close)
        atr: pd.Series = compute_atr(high, low, close)
        rsi: pd.Series = compute_rsi(close, 14)

        price: float = float(close.iloc[-1])
        ema50: float = float(ema_50.iloc[-1])
        ema200: float = float(ema_200.iloc[-1])
        adx_now: float = float(adx.iloc[-1])
        atr_now: float = float(atr.iloc[-1])
        rsi_now: float = float(rsi.iloc[-1])

        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Bullish trend: price > EMA50 > EMA200, ADX > 20
        if ema50 > ema200 and adx_now > 20:
            # Pullback to EMA50 zone
            pullback_zone: bool = abs(price - ema50) < atr_now * 0.5
            if pullback_zone and rsi_now > 40 and rsi_now < 65:
                confidence: float = 0.65
                if adx_now > 30:
                    confidence += 0.05
                if market_ctx.trend_direction == "BULLISH":
                    confidence += 0.05
                if rsi_now > 50:
                    confidence += 0.03

                swing_low: float = float(low.iloc[-10:].min())
                sl_pips: float = round(abs(price - swing_low) / pip_size, 1)
                tp_pips: float = round(atr_now * 3 / pip_size, 1)

                result.update({
                    "signal": "BUY", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 10), "tp_pips": tp_pips,
                    "reason": f"Uptrend pullback to EMA50, ADX={adx_now:.1f}, RSI={rsi_now:.1f}",
                    "valid": confidence >= 0.72,
                })

        # Bearish trend
        elif ema50 < ema200 and adx_now > 20:
            pullback_zone = abs(price - ema50) < atr_now * 0.5
            if pullback_zone and rsi_now < 60 and rsi_now > 35:
                confidence = 0.65
                if adx_now > 30:
                    confidence += 0.05
                if market_ctx.trend_direction == "BEARISH":
                    confidence += 0.05
                if rsi_now < 50:
                    confidence += 0.03

                swing_high: float = float(high.iloc[-10:].max())
                sl_pips = round(abs(swing_high - price) / pip_size, 1)
                tp_pips = round(atr_now * 3 / pip_size, 1)

                result.update({
                    "signal": "SELL", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 10), "tp_pips": tp_pips,
                    "reason": f"Downtrend pullback to EMA50, ADX={adx_now:.1f}, RSI={rsi_now:.1f}",
                    "valid": confidence >= 0.72,
                })

        return result
