"""
CHIKO AI — Smart Money Concepts (SMC) Strategy
Order block identification, Fair Value Gap fill, inducement detection.
"""

import pandas as pd
import numpy as np
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_atr


class SmartMoneyStrategy(BaseStrategy):
    """Smart Money Concepts: order blocks, FVG, and inducement."""

    def __init__(self) -> None:
        super().__init__("smart_money")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 50:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        open_: pd.Series = data["open"]

        atr: pd.Series = compute_atr(high, low, close)
        atr_now: float = float(atr.iloc[-1])
        price: float = float(close.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Detect bullish order blocks
        bullish_ob: dict = self._find_bullish_order_block(data)
        bearish_ob: dict = self._find_bearish_order_block(data)

        # Detect Fair Value Gaps
        bullish_fvg: dict = self._find_bullish_fvg(data)
        bearish_fvg: dict = self._find_bearish_fvg(data)

        confidence: float = 0.0
        reasons: list[str] = []

        # Bullish setup: price at bullish OB or filling bullish FVG
        if bullish_ob.get("valid") and price <= bullish_ob["high"] and price >= bullish_ob["low"]:
            confidence += 0.35
            reasons.append(f"At bullish OB ({bullish_ob['low']:.2f}-{bullish_ob['high']:.2f})")

        if bullish_fvg.get("valid") and price <= bullish_fvg["high"] and price >= bullish_fvg["low"]:
            confidence += 0.25
            reasons.append(f"Filling bullish FVG ({bullish_fvg['low']:.2f}-{bullish_fvg['high']:.2f})")

        if market_ctx.trend_direction == "BULLISH":
            confidence += 0.10

        if confidence >= 0.55:
            sl_pips: float = round(atr_now * 1.5 / pip_size, 1)
            tp_pips: float = round(atr_now * 3 / pip_size, 1)

            result.update({
                "signal": "BUY", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 10), "tp_pips": tp_pips,
                "reason": " + ".join(reasons) if reasons else "SMC bullish setup",
                "valid": confidence >= 0.72,
            })
            return result

        # Bearish setup
        confidence = 0.0
        reasons = []

        if bearish_ob.get("valid") and price >= bearish_ob["low"] and price <= bearish_ob["high"]:
            confidence += 0.35
            reasons.append(f"At bearish OB ({bearish_ob['low']:.2f}-{bearish_ob['high']:.2f})")

        if bearish_fvg.get("valid") and price >= bearish_fvg["low"] and price <= bearish_fvg["high"]:
            confidence += 0.25
            reasons.append(f"Filling bearish FVG ({bearish_fvg['low']:.2f}-{bearish_fvg['high']:.2f})")

        if market_ctx.trend_direction == "BEARISH":
            confidence += 0.10

        if confidence >= 0.55:
            sl_pips = round(atr_now * 1.5 / pip_size, 1)
            tp_pips = round(atr_now * 3 / pip_size, 1)

            result.update({
                "signal": "SELL", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 10), "tp_pips": tp_pips,
                "reason": " + ".join(reasons) if reasons else "SMC bearish setup",
                "valid": confidence >= 0.72,
            })

        return result

    def _find_bullish_order_block(self, data: pd.DataFrame, lookback: int = 30) -> dict:
        """Find the most recent bullish order block (last bearish candle before impulse up)."""
        if len(data) < lookback:
            return {"valid": False}

        for i in range(len(data) - 3, max(len(data) - lookback, 2), -1):
            is_bearish: bool = float(data["close"].iloc[i]) < float(data["open"].iloc[i])
            next_bullish: bool = float(data["close"].iloc[i + 1]) > float(data["open"].iloc[i + 1])
            impulse: bool = (float(data["close"].iloc[i + 1]) - float(data["open"].iloc[i + 1])) > \
                           abs(float(data["close"].iloc[i]) - float(data["open"].iloc[i])) * 1.5

            if is_bearish and next_bullish and impulse:
                return {
                    "valid": True,
                    "low": float(data["low"].iloc[i]),
                    "high": float(data["high"].iloc[i]),
                    "index": i,
                }

        return {"valid": False}

    def _find_bearish_order_block(self, data: pd.DataFrame, lookback: int = 30) -> dict:
        """Find the most recent bearish order block."""
        if len(data) < lookback:
            return {"valid": False}

        for i in range(len(data) - 3, max(len(data) - lookback, 2), -1):
            is_bullish: bool = float(data["close"].iloc[i]) > float(data["open"].iloc[i])
            next_bearish: bool = float(data["close"].iloc[i + 1]) < float(data["open"].iloc[i + 1])
            impulse: bool = abs(float(data["open"].iloc[i + 1]) - float(data["close"].iloc[i + 1])) > \
                           abs(float(data["close"].iloc[i]) - float(data["open"].iloc[i])) * 1.5

            if is_bullish and next_bearish and impulse:
                return {
                    "valid": True,
                    "low": float(data["low"].iloc[i]),
                    "high": float(data["high"].iloc[i]),
                    "index": i,
                }

        return {"valid": False}

    def _find_bullish_fvg(self, data: pd.DataFrame, lookback: int = 20) -> dict:
        """Find bullish Fair Value Gap (gap between candle 1 high and candle 3 low)."""
        for i in range(len(data) - 1, max(len(data) - lookback, 2), -1):
            if i < 2:
                break
            candle1_high: float = float(data["high"].iloc[i - 2])
            candle3_low: float = float(data["low"].iloc[i])

            if candle3_low > candle1_high:
                return {"valid": True, "low": candle1_high, "high": candle3_low}

        return {"valid": False}

    def _find_bearish_fvg(self, data: pd.DataFrame, lookback: int = 20) -> dict:
        """Find bearish Fair Value Gap."""
        for i in range(len(data) - 1, max(len(data) - lookback, 2), -1):
            if i < 2:
                break
            candle1_low: float = float(data["low"].iloc[i - 2])
            candle3_high: float = float(data["high"].iloc[i])

            if candle3_high < candle1_low:
                return {"valid": True, "low": candle3_high, "high": candle1_low}

        return {"valid": False}
