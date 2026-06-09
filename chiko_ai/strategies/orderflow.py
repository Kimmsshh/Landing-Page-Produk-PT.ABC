"""
CHIKO AI — Order Flow Strategy
Volume delta imbalance, absorption detection, momentum exhaustion.
"""

import pandas as pd
import numpy as np
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_atr, compute_obv


class OrderFlowStrategy(BaseStrategy):
    """Order flow analysis using volume imbalance and delta."""

    def __init__(self) -> None:
        super().__init__("orderflow")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 30:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        open_: pd.Series = data["open"]
        volume: pd.Series = data["volume"]

        atr: pd.Series = compute_atr(high, low, close)
        atr_now: float = float(atr.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Volume delta: positive = buying pressure, negative = selling pressure
        delta: pd.Series = volume * ((close - open_) / (high - low).replace(0, 1e-10))
        cumulative_delta: pd.Series = delta.cumsum()

        delta_now: float = float(delta.iloc[-1])
        delta_prev: float = float(delta.iloc[-2])
        cum_delta_now: float = float(cumulative_delta.iloc[-1])
        cum_delta_prev: float = float(cumulative_delta.iloc[-5])

        vol_avg: float = float(volume.rolling(20).mean().iloc[-1])
        vol_now: float = float(volume.iloc[-1])

        # Detect volume imbalance
        buy_vol: pd.Series = volume.where(close > open_, 0)
        sell_vol: pd.Series = volume.where(close < open_, 0)

        buy_vol_5: float = float(buy_vol.iloc[-5:].sum())
        sell_vol_5: float = float(sell_vol.iloc[-5:].sum())
        total_vol_5: float = buy_vol_5 + sell_vol_5

        if total_vol_5 == 0:
            return result

        buy_ratio: float = buy_vol_5 / total_vol_5
        sell_ratio: float = sell_vol_5 / total_vol_5

        # Bullish order flow: strong buying delta + volume imbalance
        if buy_ratio > 0.65 and cum_delta_now > cum_delta_prev and delta_now > 0:
            confidence: float = 0.55
            if buy_ratio > 0.75:
                confidence += 0.10
            if vol_now > vol_avg * 1.5:
                confidence += 0.08
            if market_ctx.trend_direction == "BULLISH":
                confidence += 0.05

            # Absorption detection: high volume but small range = absorption
            last_range: float = float(high.iloc[-1]) - float(low.iloc[-1])
            avg_range: float = float((high - low).iloc[-20:].mean())
            if vol_now > vol_avg * 2 and last_range < avg_range * 0.5:
                confidence += 0.05

            sl_pips: float = round(atr_now * 1.5 / pip_size, 1)
            tp_pips: float = round(atr_now * 2.5 / pip_size, 1)

            result.update({
                "signal": "BUY", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": tp_pips,
                "reason": f"Bullish order flow, buy ratio={buy_ratio:.0%}, delta positive",
                "valid": confidence >= 0.72,
            })

        # Bearish order flow
        elif sell_ratio > 0.65 and cum_delta_now < cum_delta_prev and delta_now < 0:
            confidence = 0.55
            if sell_ratio > 0.75:
                confidence += 0.10
            if vol_now > vol_avg * 1.5:
                confidence += 0.08
            if market_ctx.trend_direction == "BEARISH":
                confidence += 0.05

            sl_pips = round(atr_now * 1.5 / pip_size, 1)
            tp_pips = round(atr_now * 2.5 / pip_size, 1)

            result.update({
                "signal": "SELL", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": tp_pips,
                "reason": f"Bearish order flow, sell ratio={sell_ratio:.0%}, delta negative",
                "valid": confidence >= 0.72,
            })

        return result
