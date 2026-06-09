"""
CHIKO AI — Momentum Strategy
M5/M15 momentum + breakout using ADX > 25, MACD cross, volume confirmation.
SL: ATR×1.5, TP: ATR×3.
"""

import pandas as pd
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_ema, compute_macd, compute_atr, compute_adx


class MomentumStrategy(BaseStrategy):
    """Momentum strategy with ADX filter and volume confirmation."""

    ADX_THRESHOLD: float = 25.0
    SL_ATR_MULT: float = 1.5
    TP_ATR_MULT: float = 3.0

    def __init__(self) -> None:
        super().__init__("momentum")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        """Evaluate momentum conditions."""
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 50:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        volume: pd.Series = data["volume"]

        macd_line, macd_signal, macd_hist = compute_macd(close)
        adx, plus_di, minus_di = compute_adx(high, low, close)
        atr: pd.Series = compute_atr(high, low, close)

        adx_now: float = float(adx.iloc[-1])
        macd_hist_now: float = float(macd_hist.iloc[-1])
        macd_hist_prev: float = float(macd_hist.iloc[-2])
        plus_di_now: float = float(plus_di.iloc[-1])
        minus_di_now: float = float(minus_di.iloc[-1])
        atr_now: float = float(atr.iloc[-1])

        vol_avg: float = float(volume.rolling(20).mean().iloc[-1])
        vol_now: float = float(volume.iloc[-1])
        vol_confirmed: bool = vol_now > vol_avg * 1.2

        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001
        sl_pips: float = round(atr_now * self.SL_ATR_MULT / pip_size, 1)
        tp_pips: float = round(atr_now * self.TP_ATR_MULT / pip_size, 1)

        if adx_now < self.ADX_THRESHOLD:
            result["reason"] = f"ADX too low: {adx_now:.1f}"
            return result

        bullish_macd: bool = macd_hist_prev <= 0 and macd_hist_now > 0
        bearish_macd: bool = macd_hist_prev >= 0 and macd_hist_now < 0

        if bullish_macd and plus_di_now > minus_di_now:
            confidence: float = 0.60
            if vol_confirmed:
                confidence += 0.10
            if adx_now > 30:
                confidence += 0.05
            if market_ctx.trend_direction == "BULLISH":
                confidence += 0.05

            result.update({
                "signal": "BUY", "confidence": min(confidence, 0.95),
                "sl_pips": sl_pips, "tp_pips": tp_pips,
                "reason": f"MACD bullish cross, ADX={adx_now:.1f}, +DI>{'-'}DI, vol={'✓' if vol_confirmed else '✗'}",
                "valid": confidence >= 0.72,
            })

        elif bearish_macd and minus_di_now > plus_di_now:
            confidence = 0.60
            if vol_confirmed:
                confidence += 0.10
            if adx_now > 30:
                confidence += 0.05
            if market_ctx.trend_direction == "BEARISH":
                confidence += 0.05

            result.update({
                "signal": "SELL", "confidence": min(confidence, 0.95),
                "sl_pips": sl_pips, "tp_pips": tp_pips,
                "reason": f"MACD bearish cross, ADX={adx_now:.1f}, -DI>+DI, vol={'✓' if vol_confirmed else '✗'}",
                "valid": confidence >= 0.72,
            })

        return result
