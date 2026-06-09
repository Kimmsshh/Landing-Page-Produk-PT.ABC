"""
CHIKO AI — Liquidity Sweep Strategy
Detects stop hunts beyond swing highs/lows and enters on sweep rejection.
"""

import pandas as pd
import numpy as np
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_atr


class LiquiditySweepStrategy(BaseStrategy):
    """Liquidity sweep detection with rejection entry."""

    LOOKBACK: int = 20

    def __init__(self) -> None:
        super().__init__("liquidity_sweep")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < self.LOOKBACK + 5:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        open_: pd.Series = data["open"]

        atr: pd.Series = compute_atr(high, low, close)
        atr_now: float = float(atr.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Find swing highs and lows in lookback period (excluding last 2 candles)
        lookback_high: pd.Series = high.iloc[-(self.LOOKBACK + 2):-2]
        lookback_low: pd.Series = low.iloc[-(self.LOOKBACK + 2):-2]

        swing_high: float = float(lookback_high.max())
        swing_low: float = float(lookback_low.min())

        last_high: float = float(high.iloc[-1])
        last_low: float = float(low.iloc[-1])
        last_close: float = float(close.iloc[-1])
        last_open: float = float(open_.iloc[-1])

        # Bullish sweep: price swept below swing low then closed back above
        swept_low: bool = last_low < swing_low
        rejected_low: bool = last_close > swing_low and last_close > last_open

        if swept_low and rejected_low:
            sweep_depth: float = swing_low - last_low
            confidence: float = 0.60

            if sweep_depth > atr_now * 0.3:
                confidence += 0.05
            if last_close > (last_open + last_close) / 2:
                confidence += 0.05
            lower_wick: float = min(last_close, last_open) - last_low
            body: float = abs(last_close - last_open)
            if body > 0 and lower_wick > body * 1.5:
                confidence += 0.08

            sl_pips: float = round(abs(last_close - last_low - atr_now * 0.3) / pip_size, 1)
            tp_pips: float = round(atr_now * 2.5 / pip_size, 1)

            result.update({
                "signal": "BUY", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": tp_pips,
                "reason": f"Liquidity sweep below swing low ({swing_low:.2f}), rejection candle",
                "valid": confidence >= 0.72,
            })

        # Bearish sweep: price swept above swing high then closed back below
        swept_high: bool = last_high > swing_high
        rejected_high: bool = last_close < swing_high and last_close < last_open

        if swept_high and rejected_high:
            sweep_depth = last_high - swing_high
            confidence = 0.60

            if sweep_depth > atr_now * 0.3:
                confidence += 0.05
            upper_wick: float = last_high - max(last_close, last_open)
            body = abs(last_close - last_open)
            if body > 0 and upper_wick > body * 1.5:
                confidence += 0.08
            if last_close < (last_open + last_close) / 2:
                confidence += 0.05

            sl_pips = round(abs(last_high - last_close + atr_now * 0.3) / pip_size, 1)
            tp_pips = round(atr_now * 2.5 / pip_size, 1)

            result.update({
                "signal": "SELL", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": tp_pips,
                "reason": f"Liquidity sweep above swing high ({swing_high:.2f}), rejection candle",
                "valid": confidence >= 0.72,
            })

        return result
