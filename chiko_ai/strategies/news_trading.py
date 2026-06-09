"""
CHIKO AI — News Trading Strategy
Pre/post news entry logic with first spike filter (wait 3 min after news).
"""

import pandas as pd
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_atr


class NewsTradingStrategy(BaseStrategy):
    """News-based trading with spike filter and bracket orders."""

    def __init__(self) -> None:
        super().__init__("news_trading")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 20:
            return result

        if not market_ctx.news_in_window:
            result["reason"] = "No high-impact news in window"
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        volume: pd.Series = data["volume"]

        atr: pd.Series = compute_atr(high, low, close)
        atr_now: float = float(atr.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Post-news confirmation (after 3-minute spike filter)
        last_3_range: float = float(high.iloc[-3:].max()) - float(low.iloc[-3:].min())
        avg_range: float = float((high - low).iloc[-20:].mean())
        spike_detected: bool = last_3_range > avg_range * 2.5

        if not spike_detected:
            result["reason"] = "Waiting for post-news spike confirmation"
            return result

        # Determine spike direction
        spike_direction: str = "UP" if float(close.iloc[-1]) > float(close.iloc[-4]) else "DOWN"

        vol_avg: float = float(volume.rolling(20).mean().iloc[-1])
        vol_now: float = float(volume.iloc[-1])
        vol_confirmed: bool = vol_now > vol_avg * 2

        if spike_direction == "UP":
            # Confirm bullish continuation after spike
            last_close: float = float(close.iloc[-1])
            spike_high: float = float(high.iloc[-3:].max())

            if last_close > float(close.iloc[-2]) and vol_confirmed:
                confidence: float = 0.60
                if market_ctx.news_impact == "HIGH":
                    confidence += 0.10
                if market_ctx.trend_direction == "BULLISH":
                    confidence += 0.05

                spike_low: float = float(low.iloc[-3:].min())
                sl_pips: float = round(abs(last_close - spike_low + atr_now * 0.5) / pip_size, 1)
                tp_pips: float = round(atr_now * 3 / pip_size, 1)

                result.update({
                    "signal": "BUY", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 15), "tp_pips": tp_pips,
                    "reason": f"Post-news bullish continuation, spike UP confirmed, vol={'✓' if vol_confirmed else '✗'}",
                    "valid": confidence >= 0.72,
                })

        elif spike_direction == "DOWN":
            last_close = float(close.iloc[-1])

            if last_close < float(close.iloc[-2]) and vol_confirmed:
                confidence = 0.60
                if market_ctx.news_impact == "HIGH":
                    confidence += 0.10
                if market_ctx.trend_direction == "BEARISH":
                    confidence += 0.05

                spike_high = float(high.iloc[-3:].max())
                sl_pips = round(abs(spike_high - last_close + atr_now * 0.5) / pip_size, 1)
                tp_pips = round(atr_now * 3 / pip_size, 1)

                result.update({
                    "signal": "SELL", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 15), "tp_pips": tp_pips,
                    "reason": f"Post-news bearish continuation, spike DOWN confirmed, vol={'✓' if vol_confirmed else '✗'}",
                    "valid": confidence >= 0.72,
                })

        return result
