"""
CHIKO AI — Reversal Strategy
RSI divergence (hidden + regular) + exhaustion candle pattern detection.
"""

import pandas as pd
import numpy as np
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_rsi, compute_atr


class ReversalStrategy(BaseStrategy):
    """Reversal strategy using RSI divergence and exhaustion candles."""

    def __init__(self) -> None:
        super().__init__("reversal")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 50:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        open_: pd.Series = data["open"]

        rsi: pd.Series = compute_rsi(close, 14)
        atr: pd.Series = compute_atr(high, low, close)

        rsi_now: float = float(rsi.iloc[-1])
        atr_now: float = float(atr.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Detect RSI divergence
        bullish_div: bool = self._detect_bullish_divergence(close, rsi)
        bearish_div: bool = self._detect_bearish_divergence(close, rsi)

        # Detect exhaustion candle
        bullish_exhaust: bool = self._detect_bullish_exhaustion(open_, high, low, close)
        bearish_exhaust: bool = self._detect_bearish_exhaustion(open_, high, low, close)

        if bullish_div or bullish_exhaust:
            confidence: float = 0.55
            reasons: list[str] = []

            if bullish_div:
                confidence += 0.15
                reasons.append("Bullish RSI divergence")
            if bullish_exhaust:
                confidence += 0.10
                reasons.append("Bullish exhaustion candle")
            if rsi_now < 35:
                confidence += 0.05
                reasons.append(f"RSI oversold ({rsi_now:.1f})")

            swing_low: float = float(low.iloc[-5:].min())
            sl_pips: float = round(abs(float(close.iloc[-1]) - swing_low + atr_now * 0.5) / pip_size, 1)
            tp_pips: float = round(atr_now * 2.5 / pip_size, 1)

            result.update({
                "signal": "BUY", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": tp_pips,
                "reason": " + ".join(reasons),
                "valid": confidence >= 0.72,
            })

        elif bearish_div or bearish_exhaust:
            confidence = 0.55
            reasons = []

            if bearish_div:
                confidence += 0.15
                reasons.append("Bearish RSI divergence")
            if bearish_exhaust:
                confidence += 0.10
                reasons.append("Bearish exhaustion candle")
            if rsi_now > 65:
                confidence += 0.05
                reasons.append(f"RSI overbought ({rsi_now:.1f})")

            swing_high: float = float(high.iloc[-5:].max())
            sl_pips = round(abs(swing_high - float(close.iloc[-1]) + atr_now * 0.5) / pip_size, 1)
            tp_pips = round(atr_now * 2.5 / pip_size, 1)

            result.update({
                "signal": "SELL", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": tp_pips,
                "reason": " + ".join(reasons),
                "valid": confidence >= 0.72,
            })

        return result

    def _detect_bullish_divergence(self, close: pd.Series, rsi: pd.Series, lookback: int = 20) -> bool:
        """Detect bullish RSI divergence: price makes lower low, RSI makes higher low."""
        if len(close) < lookback:
            return False
        recent: pd.Series = close.iloc[-lookback:]
        recent_rsi: pd.Series = rsi.iloc[-lookback:]

        mid: int = lookback // 2
        price_ll: bool = float(recent.iloc[-1]) < float(recent.iloc[mid])
        rsi_hl: bool = float(recent_rsi.iloc[-1]) > float(recent_rsi.iloc[mid])

        return price_ll and rsi_hl and float(rsi.iloc[-1]) < 40

    def _detect_bearish_divergence(self, close: pd.Series, rsi: pd.Series, lookback: int = 20) -> bool:
        """Detect bearish RSI divergence: price makes higher high, RSI makes lower high."""
        if len(close) < lookback:
            return False
        recent: pd.Series = close.iloc[-lookback:]
        recent_rsi: pd.Series = rsi.iloc[-lookback:]

        mid: int = lookback // 2
        price_hh: bool = float(recent.iloc[-1]) > float(recent.iloc[mid])
        rsi_lh: bool = float(recent_rsi.iloc[-1]) < float(recent_rsi.iloc[mid])

        return price_hh and rsi_lh and float(rsi.iloc[-1]) > 60

    def _detect_bullish_exhaustion(self, open_: pd.Series, high: pd.Series,
                                    low: pd.Series, close: pd.Series) -> bool:
        """Detect bullish exhaustion candle (hammer/pin bar at bottom)."""
        if len(close) < 3:
            return False
        body: float = abs(float(close.iloc[-1]) - float(open_.iloc[-1]))
        full_range: float = float(high.iloc[-1]) - float(low.iloc[-1])
        if full_range == 0:
            return False

        lower_wick: float = min(float(close.iloc[-1]), float(open_.iloc[-1])) - float(low.iloc[-1])
        upper_wick: float = float(high.iloc[-1]) - max(float(close.iloc[-1]), float(open_.iloc[-1]))

        return lower_wick > body * 2 and upper_wick < body * 0.5 and float(close.iloc[-1]) > float(open_.iloc[-1])

    def _detect_bearish_exhaustion(self, open_: pd.Series, high: pd.Series,
                                    low: pd.Series, close: pd.Series) -> bool:
        """Detect bearish exhaustion candle (shooting star at top)."""
        if len(close) < 3:
            return False
        body: float = abs(float(close.iloc[-1]) - float(open_.iloc[-1]))
        full_range: float = float(high.iloc[-1]) - float(low.iloc[-1])
        if full_range == 0:
            return False

        upper_wick: float = float(high.iloc[-1]) - max(float(close.iloc[-1]), float(open_.iloc[-1]))
        lower_wick: float = min(float(close.iloc[-1]), float(open_.iloc[-1])) - float(low.iloc[-1])

        return upper_wick > body * 2 and lower_wick < body * 0.5 and float(close.iloc[-1]) < float(open_.iloc[-1])
