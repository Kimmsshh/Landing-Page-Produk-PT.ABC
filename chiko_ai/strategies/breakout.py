"""
CHIKO AI — Breakout Strategy
H1 Bollinger squeeze → expansion with volume spike and retest entry.
"""

import pandas as pd
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_bollinger_bands, compute_atr


class BreakoutStrategy(BaseStrategy):
    """Range breakout with Bollinger squeeze detection and volume confirmation."""

    def __init__(self) -> None:
        super().__init__("breakout")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 30:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        volume: pd.Series = data["volume"]

        bb_upper, bb_lower, bb_width = compute_bollinger_bands(close)
        atr: pd.Series = compute_atr(high, low, close)

        width_now: float = float(bb_width.iloc[-1])
        width_prev: float = float(bb_width.iloc[-2])
        width_avg: float = float(bb_width.iloc[-20:].mean())
        price: float = float(close.iloc[-1])
        upper: float = float(bb_upper.iloc[-1])
        lower: float = float(bb_lower.iloc[-1])
        atr_now: float = float(atr.iloc[-1])

        vol_avg: float = float(volume.rolling(20).mean().iloc[-1])
        vol_now: float = float(volume.iloc[-1])
        vol_spike: bool = vol_now > vol_avg * 1.5

        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Squeeze detection: width was below average, now expanding
        was_squeezed: bool = width_prev < width_avg * 0.8
        is_expanding: bool = width_now > width_prev * 1.1

        if was_squeezed and is_expanding:
            if price > upper and vol_spike:
                confidence: float = 0.65
                if market_ctx.trend_direction == "BULLISH":
                    confidence += 0.05
                if vol_now > vol_avg * 2:
                    confidence += 0.05

                sl_pips: float = round(abs(price - float(low.iloc[-3:].min())) / pip_size, 1)
                tp_pips: float = round(atr_now * 3 / pip_size, 1)

                result.update({
                    "signal": "BUY", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 10), "tp_pips": tp_pips,
                    "reason": f"BB squeeze breakout UP, vol spike={'✓' if vol_spike else '✗'}, width expanding",
                    "valid": confidence >= 0.72,
                })

            elif price < lower and vol_spike:
                confidence = 0.65
                if market_ctx.trend_direction == "BEARISH":
                    confidence += 0.05
                if vol_now > vol_avg * 2:
                    confidence += 0.05

                sl_pips = round(abs(float(high.iloc[-3:].max()) - price) / pip_size, 1)
                tp_pips = round(atr_now * 3 / pip_size, 1)

                result.update({
                    "signal": "SELL", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 10), "tp_pips": tp_pips,
                    "reason": f"BB squeeze breakout DOWN, vol spike={'✓' if vol_spike else '✗'}, width expanding",
                    "valid": confidence >= 0.72,
                })

        return result
