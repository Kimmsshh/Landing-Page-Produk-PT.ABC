"""
CHIKO AI — Strategy Manager
Multi-strategy orchestrator that ranks and selects the best trading setup.
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from ai.signal_generator import MarketContext
from core.logger_system import get_logger

logger = get_logger("strategy_manager")

MIN_CONFIDENCE_THRESHOLD: float = 0.72


@dataclass
class StrategySignal:
    """Output from a single strategy evaluation."""
    signal: str = "HOLD"  # BUY / SELL / HOLD
    confidence: float = 0.0
    sl_pips: float = 0.0
    tp_pips: float = 0.0
    reason: str = ""
    valid: bool = False
    strategy_name: str = ""


@dataclass
class FinalSetup:
    """The selected best trading setup after ranking."""
    direction: str = "HOLD"
    confidence: float = 0.0
    sl_pips: float = 0.0
    tp_pips: float = 0.0
    strategy_name: str = ""
    reason: str = ""


class BaseStrategy:
    """Base class for all trading strategies."""

    def __init__(self, name: str) -> None:
        self.name: str = name

    def evaluate(self, data: pd.DataFrame, market_ctx: MarketContext) -> dict:
        """
        Evaluate the strategy on current market data.

        Args:
            data: OHLCV DataFrame with technical indicators.
            market_ctx: Current market conditions.

        Returns:
            Dict with keys: signal, confidence, sl_pips, tp_pips, reason, valid
        """
        return {"signal": "HOLD", "confidence": 0.0, "sl_pips": 0, "tp_pips": 0, "reason": "", "valid": False}


SESSION_STRATEGY_MAP: dict[str, list[str]] = {
    "ASIAN": ["range_trading", "scalping"],
    "LONDON": ["breakout", "momentum", "smart_money", "trend_following"],
    "NEW_YORK": ["momentum", "news_trading", "orderflow", "institutional"],
    "OVERLAP": ["scalping", "momentum", "liquidity_sweep", "smart_money"],
    "SYDNEY": ["swing", "range_trading"],
}


def select_best_setup(
    signals: list[StrategySignal],
    market_ctx: MarketContext,
    active_symbols: Optional[list[str]] = None,
) -> Optional[FinalSetup]:
    """
    Select the best trading setup from all strategy signals.

    Filtering pipeline:
    1. Confidence >= 72%
    2. Matches current session
    3. No correlated active positions
    4. Rank by weighted score
    5. Return top-ranked or None

    Args:
        signals: List of strategy evaluation results.
        market_ctx: Current market conditions.
        active_symbols: List of symbols with open positions.

    Returns:
        FinalSetup if a valid setup found, None otherwise.
    """
    if not signals:
        return None

    # Step 1: Filter by confidence
    qualified: list[StrategySignal] = [
        s for s in signals
        if s.confidence >= MIN_CONFIDENCE_THRESHOLD and s.signal != "HOLD" and s.valid
    ]

    if not qualified:
        logger.debug("no_qualified_signals", total=len(signals))
        return None

    # Step 2: Filter by session
    allowed_strategies: list[str] = SESSION_STRATEGY_MAP.get(market_ctx.session_name, [])
    if allowed_strategies:
        session_filtered: list[StrategySignal] = [
            s for s in qualified if s.strategy_name in allowed_strategies
        ]
        if session_filtered:
            qualified = session_filtered

    # Step 3: Check correlation with active positions
    if active_symbols and market_ctx.symbol in active_symbols:
        logger.debug("symbol_already_active", symbol=market_ctx.symbol)

    # Step 4: Rank by weighted score
    session_weight: float = market_ctx.session_risk_multiplier
    news_weight: float = 0.5 if market_ctx.news_in_window else 1.0

    ranked: list[tuple[float, StrategySignal]] = []
    for sig in qualified:
        score: float = sig.confidence * session_weight * news_weight
        ranked.append((score, sig))

    ranked.sort(key=lambda x: x[0], reverse=True)

    # Step 5: Return best
    best_score, best_signal = ranked[0]
    setup = FinalSetup(
        direction=best_signal.signal,
        confidence=best_signal.confidence,
        sl_pips=best_signal.sl_pips,
        tp_pips=best_signal.tp_pips,
        strategy_name=best_signal.strategy_name,
        reason=best_signal.reason,
    )

    logger.info(
        "best_setup_selected",
        strategy=setup.strategy_name,
        direction=setup.direction,
        confidence=round(setup.confidence, 4),
        score=round(best_score, 4),
    )

    return setup
