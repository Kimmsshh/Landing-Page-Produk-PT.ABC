"""
CHIKO AI — Emergency System
Circuit breaker + emergency shutdown with multi-channel alerting.
"""

import threading
import time
import os
from datetime import datetime, timezone
from typing import Optional, Any

from core.logger_system import get_logger
from config import Config

logger = get_logger("emergency")

EMERGENCY_CONDITIONS: list[str] = [
    "drawdown_exceeds_threshold",
    "spread_abnormal",
    "broker_connection_lost",
    "price_feed_frozen",
    "execution_error_rate_high",
    "websocket_cascading_failure",
    "database_write_failure",
    "memory_threshold_exceeded",
    "cpu_overload",
]


class EmergencySystem:
    """Emergency shutdown system with multi-condition monitoring."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._is_emergency: bool = False
        self._emergency_reason: str = ""
        self._emergency_time: Optional[datetime] = None
        self._last_tick_time: float = time.monotonic()
        self._execution_errors: list[float] = []
        self._ws_errors: list[float] = []

    @property
    def is_emergency(self) -> bool:
        """Check if system is in emergency state."""
        return self._is_emergency

    def check_conditions(
        self,
        equity: float = 0,
        peak_equity: float = 0,
        spread_pips: float = 0,
        normal_spread: float = 1.0,
        broker_connected: bool = True,
        last_tick_age_seconds: float = 0,
    ) -> Optional[str]:
        """
        Check all emergency conditions.

        Returns:
            Emergency reason string if triggered, None otherwise.
        """
        # Drawdown check
        if peak_equity > 0 and equity > 0:
            drawdown_pct: float = (peak_equity - equity) / peak_equity * 100
            if drawdown_pct >= Config.MAX_DRAWDOWN_PCT:
                return f"drawdown_exceeds_threshold: {drawdown_pct:.1f}% >= {Config.MAX_DRAWDOWN_PCT}%"

        # Spread abnormal (5× normal)
        if normal_spread > 0 and spread_pips > normal_spread * 5:
            return f"spread_abnormal: {spread_pips:.1f} pips (normal: {normal_spread:.1f})"

        # Broker connection lost
        if not broker_connected:
            return "broker_connection_lost: unable to reconnect"

        # Price feed frozen (no tick for 30 seconds)
        if last_tick_age_seconds > 30:
            return f"price_feed_frozen: no tick for {last_tick_age_seconds:.0f}s"

        # Execution error rate
        now: float = time.monotonic()
        with self._lock:
            recent_errors: list[float] = [t for t in self._execution_errors if now - t < 600]
            self._execution_errors = recent_errors
        if len(recent_errors) > 5:
            return f"execution_error_rate_high: {len(recent_errors)} errors in 10 minutes"

        # Memory check
        try:
            import psutil
            mem = psutil.virtual_memory()
            if mem.percent > 85:
                return f"memory_threshold_exceeded: {mem.percent}%"
        except ImportError:
            pass

        return None

    def record_execution_error(self) -> None:
        """Record an execution error for rate tracking."""
        with self._lock:
            self._execution_errors.append(time.monotonic())

    def record_ws_error(self) -> None:
        """Record a WebSocket error."""
        with self._lock:
            self._ws_errors.append(time.monotonic())

    def trigger_emergency_shutdown(
        self,
        reason: str,
        close_all_positions: bool = False,
        broker: Any = None,
        ws_manager: Any = None,
        app: Any = None,
    ) -> None:
        """
        Trigger emergency shutdown sequence.

        Steps:
        1. Set trading_enabled = False
        2. Broadcast EMERGENCY via WebSocket
        3. Optionally close all positions
        4. Send Telegram + log alerts
        5. Save state for manual resume
        """
        with self._lock:
            if self._is_emergency:
                return
            self._is_emergency = True
            self._emergency_reason = reason
            self._emergency_time = datetime.now(timezone.utc)

        logger.critical("emergency_shutdown_triggered", reason=reason)

        # Step 1: Disable trading in database
        if app:
            try:
                with app.app_context():
                    from core.database import Setting, db as database
                    setting = database.session.get(Setting, "trading_enabled")
                    if setting:
                        setting.value = "false"
                        setting.updated_at = datetime.now(timezone.utc)
                        database.session.commit()
            except Exception as exc:
                logger.error("emergency_db_update_failed", error=str(exc))

        # Step 2: Broadcast emergency via WebSocket
        if ws_manager:
            try:
                ws_manager.broadcast_emergency({
                    "reason": reason,
                    "timestamp": self._emergency_time.isoformat(),
                    "action": "SHUTDOWN",
                    "close_positions": close_all_positions,
                })
            except Exception as exc:
                logger.error("emergency_broadcast_failed", error=str(exc))

        # Step 3: Close all positions if configured
        if close_all_positions and broker:
            import asyncio
            try:
                positions = asyncio.get_event_loop().run_until_complete(broker.get_positions())
                for pos in positions:
                    asyncio.get_event_loop().run_until_complete(broker.close_order(pos.ticket))
                    logger.trade("emergency_position_closed", ticket=pos.ticket)
            except Exception as exc:
                logger.error("emergency_close_positions_failed", error=str(exc))

        # Step 4: Send Telegram alert
        self._send_telegram_alert(reason)

        # Step 5: Log state
        logger.critical(
            "emergency_state_saved",
            reason=reason,
            time=self._emergency_time.isoformat(),
        )

    def _send_telegram_alert(self, reason: str) -> None:
        """Send emergency alert via Telegram."""
        if not Config.TELEGRAM_ENABLED or not Config.TELEGRAM_BOT_TOKEN:
            return

        try:
            import requests as req
            message: str = f"🚨 CHIKO AI EMERGENCY SHUTDOWN\n\nReason: {reason}\nTime: {datetime.now(timezone.utc).isoformat()}\n\nTrading has been paused. Manual intervention required."

            req.post(
                f"https://api.telegram.org/bot{Config.TELEGRAM_BOT_TOKEN}/sendMessage",
                json={"chat_id": Config.TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"},
                timeout=10,
            )
        except Exception as exc:
            logger.error("telegram_alert_failed", error=str(exc))

    def reset_emergency(self) -> None:
        """Reset emergency state (manual action required)."""
        with self._lock:
            self._is_emergency = False
            self._emergency_reason = ""
            self._emergency_time = None
        logger.info("emergency_state_reset")

    def get_status(self) -> dict:
        """Get current emergency system status."""
        return {
            "is_emergency": self._is_emergency,
            "reason": self._emergency_reason,
            "time": self._emergency_time.isoformat() if self._emergency_time else None,
            "execution_errors_10m": len(self._execution_errors),
        }
