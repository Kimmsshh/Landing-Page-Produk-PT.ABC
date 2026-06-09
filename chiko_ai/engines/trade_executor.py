"""
CHIKO AI — Trade Executor
Order lifecycle manager with idempotency, validation, and execution.
"""

import uuid
import json
import threading
import time
from datetime import datetime, timezone
from typing import Optional

from brokers.base_broker import BaseBroker, OrderRequest, OrderResult, Position
from engines.risk_manager import RiskManager
from ai.signal_generator import TradingSignal
from core.database import Trade, AIDecision, db
from core.logger_system import get_logger
from config import Config

logger = get_logger("trade_executor")


class TradeExecutor:
    """Manages the full order lifecycle from signal to execution to tracking."""

    def __init__(self, broker: BaseBroker, risk_manager: RiskManager) -> None:
        self._broker: BaseBroker = broker
        self._risk: RiskManager = risk_manager
        self._lock: threading.Lock = threading.Lock()
        self._executed_keys: set[str] = set()
        self._pending_orders: dict[str, dict] = {}

    async def execute_signal(self, signal: TradingSignal, app=None) -> Optional[dict]:
        """
        Execute a trading signal through the full validation and order pipeline.

        Args:
            signal: The AI-generated trading signal.
            app: Flask app for database context.

        Returns:
            Trade result dict or None if rejected.
        """
        if not signal.valid or signal.direction == "HOLD":
            logger.debug("signal_rejected_invalid", direction=signal.direction, confidence=signal.confidence)
            return None

        # Generate idempotency key
        idem_key: str = self._generate_idempotency_key(signal)

        # Anti-duplicate check
        with self._lock:
            if idem_key in self._executed_keys:
                logger.warning("duplicate_order_blocked", key=idem_key)
                return None
            self._executed_keys.add(idem_key)

        # Get account info and positions
        account = await self._broker.get_account_info()
        positions = await self._broker.get_positions()
        sym_info = await self._broker.get_symbol_info(Config.DEFAULT_SYMBOL)
        tick = await self._broker.get_current_price(Config.DEFAULT_SYMBOL)

        spread_pips: float = tick.spread / sym_info.pip_size if sym_info.pip_size > 0 else 0

        # Circuit breaker check
        can_trade, reason = self._risk.check_circuit_breakers(account, positions, spread_pips)
        if not can_trade:
            logger.warning("circuit_breaker_blocked", reason=reason)
            with self._lock:
                self._executed_keys.discard(idem_key)
            return None

        # Anti-pattern check
        can_trade, reason = self._risk.check_anti_patterns()
        if not can_trade:
            logger.warning("anti_pattern_blocked", reason=reason)
            with self._lock:
                self._executed_keys.discard(idem_key)
            return None

        # Calculate lot size
        pip_size: float = sym_info.pip_size if sym_info.pip_size > 0 else 0.01
        sl_pips: float = abs(signal.sl_price - (tick.ask if signal.direction == "BUY" else tick.bid)) / pip_size
        lot_size: float = self._risk.calculate_lot_size(account.balance, sl_pips, sym_info)

        # Build order request
        order = OrderRequest(
            symbol=Config.DEFAULT_SYMBOL,
            direction=signal.direction,
            lot_size=lot_size,
            sl=signal.sl_price,
            tp=signal.tp_price,
            comment=f"CHIKO_{signal.strategy_name}",
            idempotency_key=idem_key,
        )

        # Execute order
        logger.trade(
            "executing_order",
            symbol=order.symbol,
            direction=order.direction,
            lot=order.lot_size,
            sl=order.sl,
            tp=order.tp,
        )

        result: OrderResult = await self._broker.open_order(order)

        if result.success:
            # Record in database
            if app:
                self._record_trade(app, order, result, signal)

            self._risk.record_trade_result(0)  # PnL unknown at open

            logger.trade(
                "order_executed_successfully",
                ticket=result.ticket,
                price=result.open_price,
                lot=result.lot_size,
                slippage=result.slippage,
                exec_time_ms=result.execution_time_ms,
            )

            return {
                "success": True,
                "ticket": result.ticket,
                "symbol": order.symbol,
                "direction": order.direction,
                "lot_size": result.lot_size,
                "open_price": result.open_price,
                "sl": order.sl,
                "tp": order.tp,
                "strategy": signal.strategy_name,
                "confidence": signal.confidence,
                "slippage": result.slippage,
            }
        else:
            logger.error(
                "order_execution_failed",
                error_code=result.error_code,
                error_message=result.error_message,
            )
            with self._lock:
                self._executed_keys.discard(idem_key)
            return None

    async def close_position(self, ticket: str, reason: str = "MANUAL", app=None) -> bool:
        """
        Close an open position.

        Args:
            ticket: Position ticket to close.
            reason: Close reason (MANUAL/AI/SL/TP/EMERGENCY).
            app: Flask app for database context.

        Returns:
            True if closed successfully.
        """
        success: bool = await self._broker.close_order(ticket)

        if success and app:
            try:
                with app.app_context():
                    trade: Optional[Trade] = Trade.query.filter_by(broker_id=ticket, status="OPEN").first()
                    if trade:
                        trade.status = "CLOSED"
                        trade.close_reason = reason
                        trade.close_time = datetime.now(timezone.utc)
                        db.session.commit()
            except Exception as exc:
                logger.error("close_db_update_error", ticket=ticket, error=str(exc))

        return success

    def _generate_idempotency_key(self, signal: TradingSignal) -> str:
        """Generate a unique idempotency key for the order."""
        timestamp: str = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
        unique: str = uuid.uuid4().hex[:8]
        return f"{signal.direction}_{signal.strategy_name}_{timestamp}_{unique}"

    def _record_trade(self, app, order: OrderRequest, result: OrderResult, signal: TradingSignal) -> None:
        """Record the executed trade in the database."""
        try:
            with app.app_context():
                from engines.session_engine import SessionEngine
                session_engine = SessionEngine()
                session_info = session_engine.get_current_session()

                trade = Trade(
                    broker_id=result.ticket,
                    symbol=order.symbol,
                    direction=order.direction,
                    lot_size=result.lot_size,
                    open_price=result.open_price,
                    sl=order.sl,
                    tp=order.tp,
                    strategy_name=signal.strategy_name,
                    confidence_score=signal.confidence,
                    session_name=session_info.get("name", ""),
                    status="OPEN",
                    idempotency_key=order.idempotency_key,
                    metadata_json=json.dumps({
                        "slippage": result.slippage,
                        "exec_time_ms": result.execution_time_ms,
                        "ml_confidence": signal.ml_confidence,
                        "technical_score": signal.technical_score,
                    }),
                )
                db.session.add(trade)

                ai_decision = AIDecision(
                    signal=signal.direction,
                    confidence=signal.confidence,
                    strategy_selected=signal.strategy_name,
                    strategies_evaluated="[]",
                    reason_text=signal.reason,
                    market_conditions_json=json.dumps(signal.market_conditions),
                    was_executed=True,
                    trade_id=None,
                )
                db.session.add(ai_decision)
                db.session.commit()

        except Exception as exc:
            logger.error("record_trade_error", error=str(exc))
