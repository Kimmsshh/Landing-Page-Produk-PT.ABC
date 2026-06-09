"""
CHIKO AI — Session Engine
Detects current trading session and maps strategies + risk multipliers.
"""

from datetime import datetime, timezone
from typing import Optional

from core.logger_system import get_logger

logger = get_logger("session_engine")

SESSIONS: dict[str, dict] = {
    "SYDNEY": {"open": 21, "close": 6, "crosses_midnight": True},
    "ASIAN": {"open": 0, "close": 9, "crosses_midnight": False},
    "LONDON": {"open": 7, "close": 16, "crosses_midnight": False},
    "NEW_YORK": {"open": 12, "close": 21, "crosses_midnight": False},
    "OVERLAP": {"open": 12, "close": 16, "crosses_midnight": False},
}

SESSION_STRATEGY_MAP: dict[str, list[str]] = {
    "ASIAN": ["range_trading", "scalping"],
    "LONDON": ["breakout", "momentum", "smart_money", "trend_following"],
    "NEW_YORK": ["momentum", "news_trading", "orderflow", "institutional"],
    "OVERLAP": ["scalping", "momentum", "liquidity_sweep", "smart_money"],
    "SYDNEY": ["swing", "range_trading"],
}

SESSION_RISK_MULTIPLIER: dict[str, float] = {
    "ASIAN": 0.7,
    "LONDON": 1.0,
    "NEW_YORK": 1.1,
    "OVERLAP": 1.2,
    "SYDNEY": 0.5,
}


class SessionEngine:
    """Detects current trading session and provides session-aware configuration."""

    def __init__(self) -> None:
        self._last_session: str = ""

    def get_current_session(self, now: Optional[datetime] = None) -> dict:
        """
        Determine the current active trading session.

        Args:
            now: Override current time (for testing). Defaults to UTC now.

        Returns:
            Dict with session name, strategies, risk multiplier, and timing info.
        """
        if now is None:
            now = datetime.now(timezone.utc)

        hour: int = now.hour
        active_sessions: list[str] = []

        for name, times in SESSIONS.items():
            if times.get("crosses_midnight"):
                if hour >= times["open"] or hour < times["close"]:
                    active_sessions.append(name)
            else:
                if times["open"] <= hour < times["close"]:
                    active_sessions.append(name)

        # Priority: OVERLAP > LONDON > NEW_YORK > ASIAN > SYDNEY
        priority_order: list[str] = ["OVERLAP", "LONDON", "NEW_YORK", "ASIAN", "SYDNEY"]
        current_session: str = "SYDNEY"

        for session in priority_order:
            if session in active_sessions:
                current_session = session
                break

        if current_session != self._last_session:
            if self._last_session:
                logger.info("session_changed", from_session=self._last_session, to_session=current_session)
            self._last_session = current_session

        strategies: list[str] = SESSION_STRATEGY_MAP.get(current_session, [])
        risk_mult: float = SESSION_RISK_MULTIPLIER.get(current_session, 1.0)

        session_times = SESSIONS[current_session]
        hours_until_close: int = session_times["close"] - hour
        if hours_until_close < 0:
            hours_until_close += 24

        return {
            "name": current_session,
            "strategies": strategies,
            "risk_multiplier": risk_mult,
            "active_sessions": active_sessions,
            "hours_until_close": hours_until_close,
            "hour_utc": hour,
            "is_overlap": "OVERLAP" in active_sessions,
        }

    def get_session_heatmap(self) -> list[dict]:
        """Generate 24-hour session heatmap data for UI."""
        heatmap: list[dict] = []
        for hour in range(24):
            active: list[str] = []
            for name, times in SESSIONS.items():
                if times.get("crosses_midnight"):
                    if hour >= times["open"] or hour < times["close"]:
                        active.append(name)
                else:
                    if times["open"] <= hour < times["close"]:
                        active.append(name)

            primary: str = "OFF"
            color: str = "#1a1a2e"
            if "OVERLAP" in active:
                primary = "OVERLAP"
                color = "#F5A623"
            elif "LONDON" in active:
                primary = "LONDON"
                color = "#22C55E"
            elif "NEW_YORK" in active:
                primary = "NEW_YORK"
                color = "#EF4444"
            elif "ASIAN" in active:
                primary = "ASIAN"
                color = "#3B82F6"
            elif "SYDNEY" in active:
                primary = "SYDNEY"
                color = "#6B7280"

            heatmap.append({
                "hour": hour,
                "session": primary,
                "color": color,
                "sessions": active,
            })

        return heatmap
