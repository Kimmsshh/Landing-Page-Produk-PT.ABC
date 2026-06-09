"""
CHIKO AI — Swing Trading Strategy
H4/D1 multi-session swing setup with weekly levels and macro momentum.
"""

import pandas as pd
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_ema, compute_rsi, compute_atr, compute_adx


class SwingStrategy(BaseStrategy):
    """Multi-session swing trading with weekly level alignment."""

    def __init__(self) -> None:
        super().__init__("swing")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 100:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]

        ema_50: pd.Series = compute_ema(close, 50)
        ema_200: pd.Series = compute_ema(close, 200)
        rsi: pd.Series = compute_rsi(close, 14)
        adx, plus_di, minus_di = compute_adx(high, low, close)
        atr: pd.Series = compute_atr(high, low, close)

        price: float = float(close.iloc[-1])
        ema50: float = float(ema_50.iloc[-1])
        ema200: float = float(ema_200.iloc[-1])
        rsi_now: float = float(rsi.iloc[-1])
        adx_now: float = float(adx.iloc[-1])
        atr_now: float = float(atr.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Weekly high/low approximation (last 5 daily candles or 120 H1 candles)
        weekly_high: float = float(high.iloc[-min(120, len(high)):].max())
        weekly_low: float = float(low.iloc[-min(120, len(low)):].min())
        weekly_mid: float = (weekly_high + weekly_low) / 2

        # Bullish swing: uptrend + pullback to support + RSI not overbought
        if ema50 > ema200 and price > ema200:
            near_support: bool = price < ema50 + atr_now * 0.3 and price > ema200
            rsi_ok: bool = 35 < rsi_now < 60

            if near_support and rsi_ok and adx_now > 15:
                confidence: float = 0.60
                if price > weekly_mid:
                    confidence += 0.05
                if adx_now > 25:
                    confidence += 0.05
                if market_ctx.trend_direction == "BULLISH":
                    confidence += 0.05

                swing_low: float = float(low.iloc[-20:].min())
                sl_pips: float = round(abs(price - swing_low + atr_now * 0.5) / pip_size, 1)
                tp_pips: float = round(atr_now * 4 / pip_size, 1)

                result.update({
                    "signal": "BUY", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 15), "tp_pips": tp_pips,
                    "reason": f"Swing BUY: uptrend pullback, RSI={rsi_now:.1f}, ADX={adx_now:.1f}",
                    "valid": confidence >= 0.72,
                })

        # Bearish swing
        elif ema50 < ema200 and price < ema200:
            near_resistance: bool = price > ema50 - atr_now * 0.3 and price < ema200
            rsi_ok = 40 < rsi_now < 65

            if near_resistance and rsi_ok and adx_now > 15:
                confidence = 0.60
                if price < weekly_mid:
                    confidence += 0.05
                if adx_now > 25:
                    confidence += 0.05
                if market_ctx.trend_direction == "BEARISH":
                    confidence += 0.05

                swing_high: float = float(high.iloc[-20:].max())
                sl_pips = round(abs(swing_high - price + atr_now * 0.5) / pip_size, 1)
                tp_pips = round(atr_now * 4 / pip_size, 1)

                result.update({
                    "signal": "SELL", "confidence": min(confidence, 0.95),
                    "sl_pips": max(sl_pips, 15), "tp_pips": tp_pips,
                    "reason": f"Swing SELL: downtrend pullback, RSI={rsi_now:.1f}, ADX={adx_now:.1f}",
                    "valid": confidence >= 0.72,
                })

        return result
