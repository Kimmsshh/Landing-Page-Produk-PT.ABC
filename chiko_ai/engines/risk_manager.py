"""
CHIKO AI — Risk Manager
Kelly criterion position sizing, circuit breakers, and anti-pattern protection.
"""

import threading
import time
from datetime import datetime, timezone, timedelta
from typing import Optional

from brokers.base_broker import SymbolInfo, AccountInfo, Position
from core.logger_system import get_logger
from config import Config

logger = get_logger("risk_manager")

ANTI_REVENGE_COOLDOWN_SECONDS: int = 1800  # 30 minutes
ANTI_OVERTRADING_WINDOW_SECONDS: int = 3600  # 1 hour
ANTI_OVERTRADING_MAX_TRADES: int = 5
MIN_ORDER_INTERVAL_SECONDS: int = 60


class RiskManager:
    """Comprehensive risk management with circuit breakers and position sizing."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._consecutive_losses: int = 0
        self._last_loss_time: Optional[float] = None
        self._trade_timestamps: list[float] = []
        self._last_order_time: float = 0.0
        self._daily_pnl: float = 0.0
        self._weekly_pnl: float = 0.0
        self._monthly_pnl: float = 0.0
        self._peak_equity: float = 0.0
        self._trades_today: int = 0
        self._circuit_breakers: dict = dict(Config.CIRCUIT_BREAKERS)

    def calculate_lot_size(
        self,
        account_balance: float,
        sl_pips: float,
        symbol_info: SymbolInfo,
        risk_percent: Optional[float] = None,
        winrate: float = 0.5,
    ) -> float:
        """
        Calculate position size using Kelly Criterion + Fixed Fraction.

        Args:
            account_balance: Current account balance.
            sl_pips: Stop loss distance in pips.
            symbol_info: Symbol specifications.
            risk_percent: Override risk percentage (default from config).
            winrate: Recent rolling winrate for Kelly adjustment.

        Returns:
            Calculated lot size rounded to broker's lot step.
        """
        risk_pct: float = risk_percent or Config.RISK_PERCENT
        if sl_pips <= 0 or account_balance <= 0:
            return symbol_info.min_lot

        risk_amount: float = account_balance * (risk_pct / 100.0)
        pip_value: float = symbol_info.pip_value if symbol_info.pip_value > 0 else 1.0

        raw_lots: float = risk_amount / (sl_pips * pip_value)

        # Kelly criterion adjustment
        kelly_factor: float = max(0.25, min(1.0, (winrate - 0.5) * 2))
        adjusted_lots: float = raw_lots * kelly_factor

        # Round to lot step
        lot_step: float = symbol_info.lot_step if symbol_info.lot_step > 0 else 0.01
        rounded_lots: float = round(adjusted_lots / lot_step) * lot_step
        rounded_lots = max(symbol_info.min_lot, min(rounded_lots, symbol_info.max_lot))

        logger.debug(
            "lot_size_calculated",
            balance=account_balance,
            risk_pct=risk_pct,
            sl_pips=sl_pips,
            raw_lots=round(raw_lots, 4),
            kelly_factor=round(kelly_factor, 4),
            final_lots=round(rounded_lots, 4),
        )

        return round(rounded_lots, 2)

    def check_circuit_breakers(
        self,
        account: AccountInfo,
        positions: list[Position],
        spread_pips: float = 0.0,
    ) -> tuple[bool, str]:
        """
        Check all circuit breakers before allowing a trade.

        Returns:
            Tuple of (can_trade: bool, reason: str).
        """
        cb = self._circuit_breakers

        # Max daily loss
        if abs(self._daily_pnl) > 0 and self._daily_pnl < 0:
            daily_loss_pct: float = abs(self._daily_pnl) / max(account.balance, 1) * 100
            if daily_loss_pct >= cb["max_daily_loss_pct"]:
                return False, f"Daily loss limit reached: {daily_loss_pct:.1f}% >= {cb['max_daily_loss_pct']}%"

        # Max weekly loss
        if self._weekly_pnl < 0:
            weekly_loss_pct: float = abs(self._weekly_pnl) / max(account.balance, 1) * 100
            if weekly_loss_pct >= cb["max_weekly_loss_pct"]:
                return False, f"Weekly loss limit reached: {weekly_loss_pct:.1f}%"

        # Max drawdown
        if self._peak_equity > 0:
            current_dd: float = (self._peak_equity - account.equity) / self._peak_equity * 100
            if current_dd >= cb["max_drawdown_pct"]:
                return False, f"Max drawdown reached: {current_dd:.1f}% >= {cb['max_drawdown_pct']}%"

        # Max open positions
        if len(positions) >= cb["max_open_positions"]:
            return False, f"Max open positions reached: {len(positions)} >= {cb['max_open_positions']}"

        # Max trades per day
        if self._trades_today >= cb["max_trades_per_day"]:
            return False, f"Max daily trades reached: {self._trades_today} >= {cb['max_trades_per_day']}"

        # Max trades per hour
        now: float = time.monotonic()
        with self._lock:
            recent_trades: list[float] = [t for t in self._trade_timestamps if now - t < 3600]
            self._trade_timestamps = recent_trades
        if len(recent_trades) >= cb["max_trades_per_hour"]:
            return False, f"Max hourly trades reached: {len(recent_trades)} >= {cb['max_trades_per_hour']}"

        # Spread check
        if spread_pips > cb["max_spread_pips"]:
            return False, f"Spread too high: {spread_pips:.1f} > {cb['max_spread_pips']}"
        if spread_pips < cb["min_spread_pips"]:
            return False, f"Spread abnormally low: {spread_pips:.1f}"

        # Free margin check
        if account.balance > 0:
            free_margin_pct: float = account.free_margin / account.balance * 100
            if free_margin_pct < cb["min_free_margin_pct"]:
                return False, f"Free margin too low: {free_margin_pct:.1f}% < {cb['min_free_margin_pct']}%"

        return True, "All circuit breakers passed"

    def check_anti_patterns(self) -> tuple[bool, str]:
        """
        Check anti-pattern protections (revenge trading, overtrading, spam).

        Returns:
            Tuple of (can_trade: bool, reason: str).
        """
        now: float = time.monotonic()

        # Anti-revenge trading: cooldown after 2 consecutive losses
        if self._consecutive_losses >= 2 and self._last_loss_time:
            elapsed: float = now - self._last_loss_time
            if elapsed < ANTI_REVENGE_COOLDOWN_SECONDS:
                remaining: int = int(ANTI_REVENGE_COOLDOWN_SECONDS - elapsed)
                return False, f"Anti-revenge cooldown: {remaining}s remaining after {self._consecutive_losses} consecutive losses"

        # Anti-overtrading: max 5 trades per hour
        with self._lock:
            recent: list[float] = [t for t in self._trade_timestamps if now - t < ANTI_OVERTRADING_WINDOW_SECONDS]
        if len(recent) >= ANTI_OVERTRADING_MAX_TRADES:
            return False, f"Anti-overtrading: {len(recent)} trades in last hour"

        # Anti-spam: minimum interval between orders
        if now - self._last_order_time < MIN_ORDER_INTERVAL_SECONDS:
            remaining = int(MIN_ORDER_INTERVAL_SECONDS - (now - self._last_order_time))
            return False, f"Anti-spam: {remaining}s until next order allowed"

        return True, "Anti-pattern checks passed"

    def record_trade_result(self, pnl: float) -> None:
        """Record a trade result for risk tracking."""
        now: float = time.monotonic()

        with self._lock:
            self._trade_timestamps.append(now)
            self._trades_today += 1
            self._daily_pnl += pnl
            self._weekly_pnl += pnl
            self._monthly_pnl += pnl
            self._last_order_time = now

            if pnl < 0:
                self._consecutive_losses += 1
                self._last_loss_time = now
            else:
                self._consecutive_losses = 0

        logger.info(
            "trade_result_recorded",
            pnl=round(pnl, 2),
            daily_pnl=round(self._daily_pnl, 2),
            consecutive_losses=self._consecutive_losses,
            trades_today=self._trades_today,
        )

    def update_equity_peak(self, equity: float) -> None:
        """Update peak equity for drawdown calculation."""
        if equity > self._peak_equity:
            self._peak_equity = equity

    def reset_daily(self) -> None:
        """Reset daily counters (call at start of new trading day)."""
        with self._lock:
            self._daily_pnl = 0.0
            self._trades_today = 0
        logger.info("daily_risk_counters_reset")

    def reset_weekly(self) -> None:
        """Reset weekly counters."""
        with self._lock:
            self._weekly_pnl = 0.0
        logger.info("weekly_risk_counters_reset")

    def get_risk_status(self) -> dict:
        """Get current risk status for dashboard display."""
        return {
            "daily_pnl": round(self._daily_pnl, 2),
            "weekly_pnl": round(self._weekly_pnl, 2),
            "monthly_pnl": round(self._monthly_pnl, 2),
            "consecutive_losses": self._consecutive_losses,
            "trades_today": self._trades_today,
            "peak_equity": round(self._peak_equity, 2),
            "circuit_breakers": self._circuit_breakers,
        }
