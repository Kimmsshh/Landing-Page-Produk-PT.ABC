"""
CHIKO AI — Range Trading Strategy
Asian session range identification with boundary buy/sell entries.
"""

import pandas as pd
from ai.signal_generator import MarketContext
from strategies.strategy_manager import BaseStrategy
from ai.feature_engineer import compute_rsi, compute_atr


class RangeTradingStrategy(BaseStrategy):
    """Asian session range boundary trading."""

    def __init__(self) -> None:
        super().__init__("range_trading")

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        result: dict = {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0,
                        "tp_pips": 0, "reason": "", "valid": False, "strategy_name": self.name}

        if data.empty or len(data) < 30:
            return result

        close: pd.Series = data["close"]
        high: pd.Series = data["high"]
        low: pd.Series = data["low"]

        rsi: pd.Series = compute_rsi(close, 14)
        atr: pd.Series = compute_atr(high, low, close)

        price: float = float(close.iloc[-1])
        rsi_now: float = float(rsi.iloc[-1])
        atr_now: float = float(atr.iloc[-1])
        pip_size: float = 0.01 if "XAU" in market_ctx.symbol or "JPY" in market_ctx.symbol else 0.0001

        # Define range from recent consolidation (last 20 candles)
        range_high: float = float(high.iloc[-20:].max())
        range_low: float = float(low.iloc[-20:].min())
        range_size: float = range_high - range_low
        range_mid: float = (range_high + range_low) / 2

        # Check if market is ranging (ATR below average = low volatility)
        atr_avg: float = float(atr.iloc[-50:].mean()) if len(atr) >= 50 else atr_now
        is_ranging: bool = atr_now < atr_avg * 0.9

        if not is_ranging:
            result["reason"] = "Market not in range condition"
            return result

        boundary_buffer: float = range_size * 0.1

        # Buy at range bottom
        if price <= range_low + boundary_buffer and rsi_now < 35:
            confidence: float = 0.60
            if rsi_now < 25:
                confidence += 0.08
            if market_ctx.session_name == "ASIAN":
                confidence += 0.05
            if market_ctx.volatility_regime in ("LOW", "VERY_LOW"):
                confidence += 0.05

            sl_pips: float = round((boundary_buffer + atr_now * 0.5) / pip_size, 1)
            tp_pips: float = round((range_mid - price) / pip_size, 1)

            result.update({
                "signal": "BUY", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": max(tp_pips, 10),
                "reason": f"Range bottom buy, RSI={rsi_now:.1f}, range={range_low:.2f}-{range_high:.2f}",
                "valid": confidence >= 0.72,
            })

        # Sell at range top
        elif price >= range_high - boundary_buffer and rsi_now > 65:
            confidence = 0.60
            if rsi_now > 75:
                confidence += 0.08
            if market_ctx.session_name == "ASIAN":
                confidence += 0.05
            if market_ctx.volatility_regime in ("LOW", "VERY_LOW"):
                confidence += 0.05

            sl_pips = round((boundary_buffer + atr_now * 0.5) / pip_size, 1)
            tp_pips = round((price - range_mid) / pip_size, 1)

            result.update({
                "signal": "SELL", "confidence": min(confidence, 0.95),
                "sl_pips": max(sl_pips, 8), "tp_pips": max(tp_pips, 10),
                "reason": f"Range top sell, RSI={rsi_now:.1f}, range={range_low:.2f}-{range_high:.2f}",
                "valid": confidence >= 0.72,
            })

        return result
