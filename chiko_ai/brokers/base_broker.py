"""
CHIKO AI — Abstract Base Broker
Defines the standard interface all broker implementations must follow.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd


@dataclass
class AccountInfo:
    """Broker account information."""
    balance: float = 0.0
    equity: float = 0.0
    margin: float = 0.0
    free_margin: float = 0.0
    margin_level: float = 0.0
    currency: str = "USD"
    leverage: int = 100
    name: str = ""
    server: str = ""
    broker_name: str = ""


@dataclass
class Position:
    """An open trading position."""
    ticket: str = ""
    symbol: str = ""
    direction: str = ""  # BUY / SELL
    lot_size: float = 0.0
    open_price: float = 0.0
    current_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    pnl: float = 0.0
    pnl_pips: float = 0.0
    open_time: Optional[datetime] = None
    swap: float = 0.0
    commission: float = 0.0
    magic_number: int = 0
    comment: str = ""


@dataclass
class SymbolInfo:
    """Trading symbol specifications."""
    name: str = ""
    description: str = ""
    pip_size: float = 0.01
    pip_value: float = 1.0
    lot_step: float = 0.01
    min_lot: float = 0.01
    max_lot: float = 100.0
    spread: float = 0.0
    digits: int = 2
    trade_contract_size: float = 100.0
    currency_base: str = ""
    currency_profit: str = ""


@dataclass
class Tick:
    """A single price tick."""
    bid: float = 0.0
    ask: float = 0.0
    spread: float = 0.0
    timestamp: Optional[datetime] = None
    volume: float = 0.0


@dataclass
class OrderRequest:
    """Request to open a new order."""
    symbol: str = ""
    direction: str = ""  # BUY / SELL
    lot_size: float = 0.01
    sl: float = 0.0
    tp: float = 0.0
    comment: str = ""
    magic_number: int = 888888
    idempotency_key: str = ""
    deviation: int = 20
    order_type: str = "MARKET"  # MARKET / LIMIT / STOP


@dataclass
class OrderResult:
    """Result of an order execution."""
    success: bool = False
    ticket: str = ""
    open_price: float = 0.0
    lot_size: float = 0.0
    error_code: int = 0
    error_message: str = ""
    slippage: float = 0.0
    execution_time_ms: float = 0.0


@dataclass
class HistoricalTrade:
    """A completed historical trade."""
    ticket: str = ""
    symbol: str = ""
    direction: str = ""
    lot_size: float = 0.0
    open_price: float = 0.0
    close_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    pnl: float = 0.0
    open_time: Optional[datetime] = None
    close_time: Optional[datetime] = None
    commission: float = 0.0
    swap: float = 0.0
    comment: str = ""


class BaseBroker(ABC):
    """
    Abstract base class for all broker implementations.
    Every broker plugin must implement all abstract methods.
    """

    RETRY_MAX: int = 3
    RETRY_BACKOFF_BASE: float = 1.0
    RETRY_BACKOFF_MAX: float = 60.0

    def __init__(self, name: str) -> None:
        self.name: str = name
        self._connected: bool = False
        self._reconnect_attempts: int = 0

    @property
    def is_connected(self) -> bool:
        """Check if broker is currently connected."""
        return self._connected

    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection to the broker. Returns True on success."""
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Gracefully disconnect from the broker."""
        ...

    @abstractmethod
    async def get_account_info(self) -> AccountInfo:
        """Retrieve current account information."""
        ...

    @abstractmethod
    async def get_positions(self) -> list[Position]:
        """Get all currently open positions."""
        ...

    @abstractmethod
    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Get specifications for a trading symbol."""
        ...

    @abstractmethod
    async def get_current_price(self, symbol: str) -> Tick:
        """Get the latest price tick for a symbol."""
        ...

    @abstractmethod
    async def get_ohlcv(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """
        Get OHLCV candle data.
        Returns DataFrame with columns: time, open, high, low, close, volume
        """
        ...

    @abstractmethod
    async def open_order(self, order: OrderRequest) -> OrderResult:
        """Submit a new order to the broker."""
        ...

    @abstractmethod
    async def close_order(self, ticket: str, lot: Optional[float] = None) -> bool:
        """Close an open position by ticket. Partial close if lot specified."""
        ...

    @abstractmethod
    async def modify_order(self, ticket: str, sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        """Modify SL/TP of an existing position."""
        ...

    @abstractmethod
    async def get_history(self, from_dt: datetime, to_dt: datetime) -> list[HistoricalTrade]:
        """Get historical closed trades within a date range."""
        ...

    @abstractmethod
    async def heartbeat(self) -> bool:
        """Check if the broker connection is alive."""
        ...

    def get_retry_delay(self, attempt: int) -> float:
        """Calculate exponential backoff delay for reconnection."""
        delay: float = self.RETRY_BACKOFF_BASE * (2 ** attempt)
        return min(delay, self.RETRY_BACKOFF_MAX)
