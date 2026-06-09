"""
CHIKO AI — Database Models
SQLAlchemy ORM models for all persistent data.
"""

import json
from datetime import datetime, timezone
from typing import Optional, Any

from core.extensions import db


class Trade(db.Model):
    """Records every trade opened and closed by the system."""

    __tablename__ = "trades"

    id: int = db.Column(db.Integer, primary_key=True, autoincrement=True)
    broker_id: str = db.Column(db.String(64), nullable=False, default="")
    symbol: str = db.Column(db.String(20), nullable=False)
    direction: str = db.Column(db.String(4), nullable=False)  # BUY / SELL
    lot_size: float = db.Column(db.Float, nullable=False)
    open_price: float = db.Column(db.Float, nullable=False)
    close_price: Optional[float] = db.Column(db.Float, nullable=True)
    sl: Optional[float] = db.Column(db.Float, nullable=True)
    tp: Optional[float] = db.Column(db.Float, nullable=True)
    open_time: datetime = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    close_time: Optional[datetime] = db.Column(db.DateTime, nullable=True)
    pnl: Optional[float] = db.Column(db.Float, nullable=True, default=0.0)
    pnl_pips: Optional[float] = db.Column(db.Float, nullable=True, default=0.0)
    strategy_name: str = db.Column(db.String(64), nullable=False, default="manual")
    confidence_score: float = db.Column(db.Float, nullable=False, default=0.0)
    session_name: str = db.Column(db.String(20), nullable=False, default="")
    news_context: Optional[str] = db.Column(db.Text, nullable=True)
    close_reason: Optional[str] = db.Column(db.String(20), nullable=True)  # SL/TP/MANUAL/AI/EMERGENCY
    status: str = db.Column(db.String(10), nullable=False, default="OPEN")  # OPEN/CLOSED/PENDING
    idempotency_key: str = db.Column(db.String(64), unique=True, nullable=False)
    metadata_json: Optional[str] = db.Column(db.Text, nullable=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trade to dictionary."""
        return {
            "id": self.id,
            "broker_id": self.broker_id,
            "symbol": self.symbol,
            "direction": self.direction,
            "lot_size": self.lot_size,
            "open_price": self.open_price,
            "close_price": self.close_price,
            "sl": self.sl,
            "tp": self.tp,
            "open_time": self.open_time.isoformat() if self.open_time else None,
            "close_time": self.close_time.isoformat() if self.close_time else None,
            "pnl": self.pnl,
            "pnl_pips": self.pnl_pips,
            "strategy_name": self.strategy_name,
            "confidence_score": self.confidence_score,
            "session_name": self.session_name,
            "news_context": self.news_context,
            "close_reason": self.close_reason,
            "status": self.status,
            "idempotency_key": self.idempotency_key,
            "metadata": json.loads(self.metadata_json) if self.metadata_json else None,
        }


class AIDecision(db.Model):
    """Audit trail for every AI signal evaluation."""

    __tablename__ = "ai_decisions"

    id: int = db.Column(db.Integer, primary_key=True, autoincrement=True)
    timestamp: datetime = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    signal: str = db.Column(db.String(4), nullable=False)  # BUY / SELL / HOLD
    confidence: float = db.Column(db.Float, nullable=False, default=0.0)
    strategy_selected: str = db.Column(db.String(64), nullable=False, default="")
    strategies_evaluated: str = db.Column(db.Text, nullable=False, default="[]")
    reason_text: str = db.Column(db.Text, nullable=False, default="")
    market_conditions_json: str = db.Column(db.Text, nullable=False, default="{}")
    was_executed: bool = db.Column(db.Boolean, nullable=False, default=False)
    trade_id: Optional[int] = db.Column(db.Integer, db.ForeignKey("trades.id"), nullable=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize AI decision to dictionary."""
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "signal": self.signal,
            "confidence": self.confidence,
            "strategy_selected": self.strategy_selected,
            "strategies_evaluated": json.loads(self.strategies_evaluated),
            "reason_text": self.reason_text,
            "market_conditions": json.loads(self.market_conditions_json),
            "was_executed": self.was_executed,
            "trade_id": self.trade_id,
        }


class PerformanceStats(db.Model):
    """Daily aggregated performance statistics."""

    __tablename__ = "performance_stats"

    id: int = db.Column(db.Integer, primary_key=True, autoincrement=True)
    date: str = db.Column(db.String(10), nullable=False)
    session: str = db.Column(db.String(20), nullable=False, default="ALL")
    total_trades: int = db.Column(db.Integer, nullable=False, default=0)
    wins: int = db.Column(db.Integer, nullable=False, default=0)
    losses: int = db.Column(db.Integer, nullable=False, default=0)
    pnl_total: float = db.Column(db.Float, nullable=False, default=0.0)
    drawdown_max: float = db.Column(db.Float, nullable=False, default=0.0)
    winrate: float = db.Column(db.Float, nullable=False, default=0.0)
    avg_rr: float = db.Column(db.Float, nullable=False, default=0.0)
    strategy_breakdown_json: str = db.Column(db.Text, nullable=False, default="{}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize performance stats to dictionary."""
        return {
            "id": self.id,
            "date": self.date,
            "session": self.session,
            "total_trades": self.total_trades,
            "wins": self.wins,
            "losses": self.losses,
            "pnl_total": self.pnl_total,
            "drawdown_max": self.drawdown_max,
            "winrate": self.winrate,
            "avg_rr": self.avg_rr,
            "strategy_breakdown": json.loads(self.strategy_breakdown_json),
        }


class BrokerConnection(db.Model):
    """Broker connection state and configuration."""

    __tablename__ = "broker_connections"

    id: int = db.Column(db.Integer, primary_key=True, autoincrement=True)
    broker_name: str = db.Column(db.String(32), nullable=False)
    host: str = db.Column(db.String(256), nullable=False, default="")
    port: int = db.Column(db.Integer, nullable=False, default=0)
    login: str = db.Column(db.String(128), nullable=False, default="")
    status: str = db.Column(db.String(20), nullable=False, default="DISCONNECTED")
    last_heartbeat: Optional[datetime] = db.Column(db.DateTime, nullable=True)
    latency_ms: float = db.Column(db.Float, nullable=False, default=0.0)
    config_json: str = db.Column(db.Text, nullable=False, default="{}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize broker connection to dictionary."""
        return {
            "id": self.id,
            "broker_name": self.broker_name,
            "host": self.host,
            "port": self.port,
            "login": self.login,
            "status": self.status,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "latency_ms": self.latency_ms,
        }


class Setting(db.Model):
    """Key-value settings store."""

    __tablename__ = "settings"

    key: str = db.Column(db.String(128), primary_key=True)
    value: str = db.Column(db.Text, nullable=False, default="")
    updated_at: datetime = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    description: str = db.Column(db.Text, nullable=False, default="")

    def to_dict(self) -> dict[str, Any]:
        """Serialize setting to dictionary."""
        return {
            "key": self.key,
            "value": self.value,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "description": self.description,
        }


class NewsEvent(db.Model):
    """Economic calendar events from ForexFactory."""

    __tablename__ = "news_events"

    id: int = db.Column(db.Integer, primary_key=True, autoincrement=True)
    title: str = db.Column(db.String(256), nullable=False)
    currency: str = db.Column(db.String(10), nullable=False)
    impact: str = db.Column(db.String(10), nullable=False)  # HIGH / MEDIUM / LOW
    scheduled_time: datetime = db.Column(db.DateTime, nullable=False)
    actual_value: Optional[str] = db.Column(db.String(64), nullable=True)
    forecast_value: Optional[str] = db.Column(db.String(64), nullable=True)
    previous_value: Optional[str] = db.Column(db.String(64), nullable=True)
    was_traded: bool = db.Column(db.Boolean, nullable=False, default=False)
    trade_id: Optional[int] = db.Column(db.Integer, db.ForeignKey("trades.id"), nullable=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize news event to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "currency": self.currency,
            "impact": self.impact,
            "scheduled_time": self.scheduled_time.isoformat() if self.scheduled_time else None,
            "actual_value": self.actual_value,
            "forecast_value": self.forecast_value,
            "previous_value": self.previous_value,
            "was_traded": self.was_traded,
            "trade_id": self.trade_id,
        }


def init_db(app=None) -> None:
    """Create all database tables and seed default settings."""
    if app:
        with app.app_context():
            _create_tables()
    else:
        _create_tables()


def _create_tables() -> None:
    """Internal helper to create tables and seed defaults."""
    db.create_all()

    default_settings: list[tuple[str, str, str]] = [
        ("trading_enabled", "true", "Master switch for AI trading"),
        ("risk_percent", "1.0", "Risk percentage per trade"),
        ("max_daily_loss_pct", "3.0", "Maximum daily loss percentage"),
        ("max_weekly_loss_pct", "8.0", "Maximum weekly loss percentage"),
        ("max_drawdown_pct", "15.0", "Maximum drawdown percentage"),
        ("max_open_positions", "5", "Maximum concurrent open positions"),
        ("max_trades_per_day", "20", "Maximum trades per day"),
        ("min_confidence", "72.0", "Minimum AI confidence to trade"),
        ("default_symbol", "XAUUSD", "Default trading symbol"),
        ("default_timeframe", "M15", "Default chart timeframe"),
        ("broker_type", "demo", "Active broker type"),
        ("emergency_close_all", "false", "Close all positions on emergency"),
        ("telegram_enabled", "false", "Enable Telegram notifications"),
    ]

    for key, value, description in default_settings:
        existing: Optional[Setting] = db.session.get(Setting, key)
        if not existing:
            setting = Setting(key=key, value=value, description=description)
            db.session.add(setting)

    db.session.commit()
