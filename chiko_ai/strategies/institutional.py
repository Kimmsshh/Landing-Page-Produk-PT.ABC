"""
CHIKO AI — Institutional Strategy
VWAP deviation + return, large lot cluster via volume profile, market profile POC.
"""

import pandas as pd
import numpy as np
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_atr


class InstitutionalStrategy(BaseStrategy):
    """Institutional-grade strategy using VWAP and volume profile."""

    def __init__(self) -> None:
        super().__init__("institutional")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 50:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]
        volume: pd.Series = data["volume"]

        atr: pd.Series = compute_atr(high, low, close)
        atr_now: float = float(atr.iloc[-1])
        price: float = float(close.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Calculate VWAP
        typical_price: pd.Series = (high + low + close) / 3
        cum_tp_vol: pd.Series = (typical_price * volume).cumsum()
        cum_vol: pd.Series = volume.cumsum()
        vwap: pd.Series = cum_tp_vol / cum_vol.replace(0, 1e-10)
        vwap_now: float = float(vwap.iloc[-1])

        # VWAP standard deviation bands
        vwap_diff: pd.Series = typical_price - vwap
        vwap_std: float = float(vwap_diff.rolling(20).std().iloc[-1])
        upper_band: float = vwap_now + vwap_std * 2
        lower_band: float = vwap_now - vwap_std * 2

        # Volume Profile: find Point of Control (POC) — price level with highest volume
        poc: float = self._calculate_poc(data)

        # Detect large lot clusters (volume spikes at specific price levels)
        vol_avg: float = float(volume.rolling(20).mean().iloc[-1])
        large_lot_detected: bool = float(volume.iloc[-1]) > vol_avg * 2.5

        # VWAP mean reversion: price far from VWAP, expect return
        vwap_deviation: float = (price - vwap_now) / vwap_std if vwap_std > 0 else 0

        reasons: list[str] = []

        # Bullish: price below VWAP lower band, expect mean reversion up
        if vwap_deviation < -1.5 and price < lower_band:
            confidence: float = 0.55
            reasons.append(f"Below VWAP -2σ (dev={vwap_deviation:.1f})")

            if abs(price - poc) < atr_now:
                confidence += 0.10
                reasons.append(f"Near POC ({poc:.2f})")

            if large_lot_detected:
                confidence += 0.08
                reasons.append("Large lot cluster detected")

            if market_ctx.trend_direction != "BEARISH":
                confidence += 0.05

            sl_pips: float = round(atr_now * 1.5 / pip_size, 1)
            tp_pips: float = round(abs(vwap_now - price) / pip_size, 1)

            result.update({
                "signal": "BUY", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 10), "tp_pips": max(tp_pips, 15),
                "reason": " + ".join(reasons),
                "valid": confidence >= 0.72,
            })

        # Bearish: price above VWAP upper band
        elif vwap_deviation > 1.5 and price > upper_band:
            confidence = 0.55
            reasons.append(f"Above VWAP +2σ (dev={vwap_deviation:.1f})")

            if abs(price - poc) < atr_now:
                confidence += 0.10
                reasons.append(f"Near POC ({poc:.2f})")

            if large_lot_detected:
                confidence += 0.08
                reasons.append("Large lot cluster detected")

            if market_ctx.trend_direction != "BULLISH":
                confidence += 0.05

            sl_pips = round(atr_now * 1.5 / pip_size, 1)
            tp_pips = round(abs(price - vwap_now) / pip_size, 1)

            result.update({
                "signal": "SELL", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 10), "tp_pips": max(tp_pips, 15),
                "reason": " + ".join(reasons),
                "valid": confidence >= 0.72,
            })

        return result

    def _calculate_poc(self, data: pd.DataFrame, bins: int = 50) -> float:
        """Calculate Point of Control from volume profile."""
        close: pd.Series = data["close"]
        volume: pd.Series = data["volume"]

        price_min: float = float(close.min())
        price_max: float = float(close.max())

        if price_max == price_min:
            return price_min

        bin_edges: np.ndarray = np.linspace(price_min, price_max, bins + 1)
        vol_profile: np.ndarray = np.zeros(bins)

        for i in range(len(close)):
            price: float = float(close.iloc[i])
            vol: float = float(volume.iloc[i])
            bin_idx: int = min(int((price - price_min) / (price_max - price_min) * bins), bins - 1)
            vol_profile[bin_idx] += vol

        poc_bin: int = int(np.argmax(vol_profile))
        poc_price: float = (bin_edges[poc_bin] + bin_edges[poc_bin + 1]) / 2

        return poc_price
