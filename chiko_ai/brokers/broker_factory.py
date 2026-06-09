"""
CHIKO AI — Broker Factory
Factory pattern to instantiate the correct broker based on configuration.
Supports hot-swap without server restart.
"""

import asyncio
import time
import threading
import random
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from brokers.base_broker import (
    BaseBroker, AccountInfo, Position, SymbolInfo, Tick,
    OrderRequest, OrderResult, HistoricalTrade,
)
from core.logger_system import get_logger
from config import Config

logger = get_logger("broker_factory")


class DemoBroker(BaseBroker):
    """Demo/paper trading broker for testing without real money."""

    def __init__(self) -> None:
        super().__init__("demo")
        self._balance: float = 10000.0
        self._equity: float = 10000.0
        self._positions: list[Position] = []
        self._trade_counter: int = 0
        self._lock: threading.Lock = threading.Lock()
        self._base_prices: dict[str, float] = {
            "XAUUSD": 2350.00,
            "EURUSD": 1.0850,
            "GBPUSD": 1.2650,
            "USDJPY": 157.50,
            "AUDUSD": 0.6650,
        }
        self._price_offsets: dict[str, float] = {}

    async def connect(self) -> bool:
        """Demo broker always connects successfully."""
        self._connected = True
        logger.info("demo_broker_connected", balance=self._balance)
        return True

    async def disconnect(self) -> None:
        """Disconnect demo broker."""
        self._connected = False
        logger.info("demo_broker_disconnected")

    async def get_account_info(self) -> AccountInfo:
        """Get demo account info with simulated floating PnL."""
        floating_pnl: float = sum(p.pnl for p in self._positions)
        self._equity = self._balance + floating_pnl
        margin_used: float = sum(p.lot_size * 1000 for p in self._positions)

        return AccountInfo(
            balance=round(self._balance, 2),
            equity=round(self._equity, 2),
            margin=round(margin_used, 2),
            free_margin=round(self._equity - margin_used, 2),
            margin_level=round((self._equity / margin_used * 100) if margin_used > 0 else 0, 2),
            currency="USD",
            leverage=100,
            name="CHIKO Demo Account",
            server="localhost",
            broker_name="Demo",
        )

    async def get_positions(self) -> list[Position]:
        """Get demo open positions with simulated price movement."""
        with self._lock:
            for pos in self._positions:
                tick: Tick = await self.get_current_price(pos.symbol)
                pos.current_price = tick.bid if pos.direction == "BUY" else tick.ask
                if pos.direction == "BUY":
                    pos.pnl = round((pos.current_price - pos.open_price) * pos.lot_size * 100, 2)
                    pos.pnl_pips = round((pos.current_price - pos.open_price) / self._get_pip_size(pos.symbol), 1)
                else:
                    pos.pnl = round((pos.open_price - pos.current_price) * pos.lot_size * 100, 2)
                    pos.pnl_pips = round((pos.open_price - pos.current_price) / self._get_pip_size(pos.symbol), 1)
            return list(self._positions)

    def _get_pip_size(self, symbol: str) -> float:
        """Get pip size for a symbol."""
        if "JPY" in symbol:
            return 0.01
        if "XAU" in symbol:
            return 0.01
        return 0.0001

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Get demo symbol info."""
        pip_size: float = self._get_pip_size(symbol)
        digits: int = 2 if "XAU" in symbol or "JPY" in symbol else 5

        return SymbolInfo(
            name=symbol,
            description=f"{symbol} (Demo)",
            pip_size=pip_size,
            pip_value=1.0 if "XAU" in symbol else 10.0,
            lot_step=0.01,
            min_lot=0.01,
            max_lot=100.0,
            spread=round(random.uniform(0.5, 2.0), 1),
            digits=digits,
            trade_contract_size=100.0 if "XAU" in symbol else 100000.0,
        )

    async def get_current_price(self, symbol: str) -> Tick:
        """Get simulated current price with random walk."""
        base: float = self._base_prices.get(symbol, 1.0)
        offset_key: str = symbol
        if offset_key not in self._price_offsets:
            self._price_offsets[offset_key] = 0.0

        volatility: float = base * 0.0001
        self._price_offsets[offset_key] += random.gauss(0, volatility)
        self._price_offsets[offset_key] = max(-base * 0.02, min(base * 0.02, self._price_offsets[offset_key]))

        mid: float = base + self._price_offsets[offset_key]
        pip_size: float = self._get_pip_size(symbol)
        half_spread: float = pip_size * random.uniform(0.5, 1.5)

        return Tick(
            bid=round(mid - half_spread, 5),
            ask=round(mid + half_spread, 5),
            spread=round(half_spread * 2, 5),
            timestamp=datetime.now(timezone.utc),
            volume=random.uniform(100, 5000),
        )

    async def get_ohlcv(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Generate simulated OHLCV data."""
        base: float = self._base_prices.get(symbol, 1.0)
        pip_size: float = self._get_pip_size(symbol)

        tf_minutes: dict[str, int] = {
            "M1": 1, "M5": 5, "M15": 15, "M30": 30,
            "H1": 60, "H4": 240, "D1": 1440,
        }
        minutes: int = tf_minutes.get(timeframe, 15)

        now: datetime = datetime.now(timezone.utc)
        times: list[datetime] = []
        opens: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        closes: list[float] = []
        volumes: list[float] = []

        price: float = base * 0.99
        for i in range(count):
            t: datetime = now - timedelta(minutes=minutes * (count - i))
            change: float = random.gauss(0, base * 0.001)
            o: float = price
            c: float = price + change
            h: float = max(o, c) + abs(random.gauss(0, base * 0.0005))
            l: float = min(o, c) - abs(random.gauss(0, base * 0.0005))
            v: float = random.uniform(500, 10000)

            times.append(t)
            opens.append(round(o, 5))
            highs.append(round(h, 5))
            lows.append(round(l, 5))
            closes.append(round(c, 5))
            volumes.append(round(v, 0))
            price = c

        return pd.DataFrame({
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        })

    async def open_order(self, order: OrderRequest) -> OrderResult:
        """Execute a demo order instantly."""
        with self._lock:
            self._trade_counter += 1
            tick: Tick = await self.get_current_price(order.symbol)
            price: float = tick.ask if order.direction == "BUY" else tick.bid

            position = Position(
                ticket=str(self._trade_counter),
                symbol=order.symbol,
                direction=order.direction,
                lot_size=order.lot_size,
                open_price=price,
                current_price=price,
                sl=order.sl,
                tp=order.tp,
                pnl=0.0,
                pnl_pips=0.0,
                open_time=datetime.now(timezone.utc),
                comment=order.comment,
            )
            self._positions.append(position)

            logger.trade(
                "demo_order_executed",
                ticket=position.ticket,
                symbol=order.symbol,
                direction=order.direction,
                lot=order.lot_size,
                price=price,
            )

            return OrderResult(
                success=True,
                ticket=position.ticket,
                open_price=price,
                lot_size=order.lot_size,
                execution_time_ms=random.uniform(5, 50),
            )

    async def close_order(self, ticket: str, lot: Optional[float] = None) -> bool:
        """Close a demo position."""
        with self._lock:
            for i, pos in enumerate(self._positions):
                if pos.ticket == ticket:
                    self._balance += pos.pnl
                    self._positions.pop(i)
                    logger.trade("demo_position_closed", ticket=ticket, pnl=pos.pnl)
                    return True
        return False

    async def modify_order(self, ticket: str, sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        """Modify SL/TP on a demo position."""
        with self._lock:
            for pos in self._positions:
                if pos.ticket == ticket:
                    if sl is not None:
                        pos.sl = sl
                    if tp is not None:
                        pos.tp = tp
                    return True
        return False

    async def get_history(self, from_dt: datetime, to_dt: datetime) -> list[HistoricalTrade]:
        """Demo has no persistent history."""
        return []

    async def heartbeat(self) -> bool:
        """Demo broker is always alive."""
        return True


def create_broker(broker_type: Optional[str] = None) -> BaseBroker:
    """
    Factory function to create the appropriate broker instance.

    Args:
        broker_type: Override broker type. If None, reads from Config.

    Returns:
        An instance of BaseBroker subclass.
    """
    bt: str = (broker_type or Config.BROKER_TYPE).lower()

    broker_map: dict[str, type] = {
        "demo": DemoBroker,
    }

    try:
        if bt == "mt5":
            from brokers.mt5_broker import MT5Broker
            broker_map["mt5"] = MT5Broker
        elif bt == "oanda":
            from brokers.oanda_broker import OANDABroker
            broker_map["oanda"] = OANDABroker
        elif bt == "ctrader":
            from brokers.ctrader_broker import CTraderBroker
            broker_map["ctrader"] = CTraderBroker
        elif bt == "ibkr":
            from brokers.ibkr_broker import IBKRBroker
            broker_map["ibkr"] = IBKRBroker
        elif bt == "fix":
            from brokers.fix_broker import FIXBroker
            broker_map["fix"] = FIXBroker
    except ImportError as exc:
        logger.warning("broker_import_fallback", broker=bt, error=str(exc))

    broker_class = broker_map.get(bt, DemoBroker)
    broker: BaseBroker = broker_class()
    logger.info("broker_created", type=bt, class_name=broker_class.__name__)
    return broker
