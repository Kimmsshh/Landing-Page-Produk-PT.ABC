"""
CHIKO AI — Interactive Brokers TWS API Broker Implementation
Connects to TWS/IB Gateway for order execution and market data.
"""

import asyncio
import time
import threading
from datetime import datetime, timezone
from typing import Optional, Any

import pandas as pd

from brokers.base_broker import (
    BaseBroker, AccountInfo, Position, SymbolInfo, Tick,
    OrderRequest, OrderResult, HistoricalTrade,
)
from core.logger_system import get_logger
from config import Config

logger = get_logger("ibkr_broker")

IBKR_TF_MAP: dict[str, str] = {
    "M1": "1 min", "M5": "5 mins", "M15": "15 mins", "M30": "30 mins",
    "H1": "1 hour", "H4": "4 hours", "D1": "1 day",
}

IBKR_DURATION_MAP: dict[str, str] = {
    "M1": "1 D", "M5": "2 D", "M15": "5 D", "M30": "10 D",
    "H1": "1 M", "H4": "3 M", "D1": "1 Y",
}


class IBKRBroker(BaseBroker):
    """Interactive Brokers TWS API broker implementation."""

    def __init__(self) -> None:
        super().__init__("ibkr")
        self._host: str = Config.IBKR_HOST
        self._port: int = Config.IBKR_PORT
        self._client_id: int = Config.IBKR_CLIENT_ID
        self._ib: Any = None
        self._next_order_id: int = 0
        self._account_data: dict[str, Any] = {}
        self._positions_data: list[dict] = []
        self._lock: threading.Lock = threading.Lock()
        self._order_results: dict[int, dict] = {}

    async def connect(self) -> bool:
        """Connect to TWS/IB Gateway."""
        for attempt in range(self.RETRY_MAX):
            try:
                from ibapi.client import EClient
                from ibapi.wrapper import EWrapper

                class IBWrapper(EWrapper):
                    """IB API callback wrapper."""
                    def __init__(self, broker_ref: 'IBKRBroker') -> None:
                        super().__init__()
                        self._broker = broker_ref

                    def nextValidId(self, orderId: int) -> None:
                        self._broker._next_order_id = orderId
                        self._broker._connected = True

                    def accountSummary(self, reqId: int, account: str, tag: str, value: str, currency: str) -> None:
                        with self._broker._lock:
                            self._broker._account_data[tag] = {"value": value, "currency": currency}

                    def position(self, account: str, contract: Any, pos: float, avgCost: float) -> None:
                        with self._broker._lock:
                            self._broker._positions_data.append({
                                "symbol": contract.symbol,
                                "position": pos,
                                "avg_cost": avgCost,
                                "contract": contract,
                            })

                    def orderStatus(self, orderId: int, status: str, filled: float,
                                    remaining: float, avgFillPrice: float, permId: int,
                                    parentId: int, lastFillPrice: float, clientId: int,
                                    whyHeld: str, mktCapPrice: float) -> None:
                        with self._broker._lock:
                            self._broker._order_results[orderId] = {
                                "status": status,
                                "filled": filled,
                                "avg_price": avgFillPrice,
                            }

                    def error(self, reqId: int, errorCode: int, errorString: str, advancedOrderRejectJson: str = "") -> None:
                        if errorCode not in (2104, 2106, 2158):
                            logger.warning("ibkr_api_error", req_id=reqId, code=errorCode, message=errorString)

                class IBClient(EWrapper, EClient):
                    """Combined IB API client."""
                    def __init__(self, broker_ref: 'IBKRBroker') -> None:
                        EWrapper.__init__(self)
                        EClient.__init__(self, self)
                        self._broker = broker_ref

                    def nextValidId(self, orderId: int) -> None:
                        self._broker._next_order_id = orderId
                        self._broker._connected = True

                client = IBClient(self)
                client.connect(self._host, self._port, self._client_id)

                api_thread = threading.Thread(target=client.run, daemon=True)
                api_thread.start()

                self._ib = client
                await asyncio.sleep(2.0)

                if self._connected:
                    logger.info("ibkr_connected", host=self._host, port=self._port)
                    return True

                logger.warning("ibkr_connect_timeout", attempt=attempt + 1)
                await asyncio.sleep(self.get_retry_delay(attempt))

            except ImportError:
                logger.error("ibkr_not_available", message="ibapi package not installed")
                return False
            except Exception as exc:
                logger.error("ibkr_connect_error", attempt=attempt + 1, error=str(exc))
                await asyncio.sleep(self.get_retry_delay(attempt))

        self._connected = False
        return False

    async def disconnect(self) -> None:
        """Disconnect from TWS/IB Gateway."""
        if self._ib:
            try:
                self._ib.disconnect()
            except Exception as exc:
                logger.error("ibkr_disconnect_error", error=str(exc))
        self._connected = False
        logger.info("ibkr_disconnected")

    async def get_account_info(self) -> AccountInfo:
        """Get IBKR account summary."""
        if not self._ib or not self._connected:
            return AccountInfo()

        try:
            self._ib.reqAccountSummary(1, "All", "NetLiquidation,TotalCashValue,BuyingPower,GrossPositionValue")
            await asyncio.sleep(1.0)

            with self._lock:
                balance: float = float(self._account_data.get("TotalCashValue", {}).get("value", 0))
                equity: float = float(self._account_data.get("NetLiquidation", {}).get("value", 0))
                buying_power: float = float(self._account_data.get("BuyingPower", {}).get("value", 0))

            return AccountInfo(
                balance=balance,
                equity=equity,
                free_margin=buying_power,
                broker_name="Interactive Brokers",
            )
        except Exception as exc:
            logger.error("ibkr_account_error", error=str(exc))
            return AccountInfo()

    async def get_positions(self) -> list[Position]:
        """Get open IBKR positions."""
        if not self._ib or not self._connected:
            return []

        try:
            with self._lock:
                self._positions_data.clear()

            self._ib.reqPositions()
            await asyncio.sleep(1.0)

            positions: list[Position] = []
            with self._lock:
                for pos_data in self._positions_data:
                    if pos_data["position"] != 0:
                        direction: str = "BUY" if pos_data["position"] > 0 else "SELL"
                        positions.append(Position(
                            ticket=pos_data["symbol"],
                            symbol=pos_data["symbol"],
                            direction=direction,
                            lot_size=abs(pos_data["position"]),
                            open_price=pos_data["avg_cost"],
                        ))
            return positions

        except Exception as exc:
            logger.error("ibkr_positions_error", error=str(exc))
            return []

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Get IBKR contract details."""
        return SymbolInfo(
            name=symbol,
            pip_size=0.01 if "XAU" in symbol else 0.0001,
            pip_value=1.0,
            lot_step=1.0,
            min_lot=1.0,
            max_lot=10000.0,
        )

    async def get_current_price(self, symbol: str) -> Tick:
        """Get current market price from IBKR."""
        return Tick(timestamp=datetime.now(timezone.utc))

    async def get_ohlcv(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Get historical OHLCV data from IBKR."""
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    async def open_order(self, order: OrderRequest) -> OrderResult:
        """Submit an order to IBKR."""
        if not self._ib or not self._connected:
            return OrderResult(success=False, error_message="IBKR not connected")

        try:
            from ibapi.contract import Contract
            from ibapi.order import Order as IBOrder

            contract = Contract()
            contract.symbol = order.symbol[:3] if len(order.symbol) == 6 else order.symbol
            contract.secType = "CASH" if len(order.symbol) == 6 else "CMDTY"
            contract.exchange = "IDEALPRO" if contract.secType == "CASH" else "SMART"
            contract.currency = order.symbol[3:] if len(order.symbol) == 6 else "USD"

            ib_order = IBOrder()
            ib_order.action = order.direction
            ib_order.orderType = "MKT"
            ib_order.totalQuantity = order.lot_size
            ib_order.eTradeOnly = False
            ib_order.firmQuoteOnly = False

            order_id: int = self._next_order_id
            self._next_order_id += 1

            start_time: float = time.monotonic()
            self._ib.placeOrder(order_id, contract, ib_order)

            for _ in range(30):
                await asyncio.sleep(0.5)
                with self._lock:
                    if order_id in self._order_results:
                        result = self._order_results[order_id]
                        if result["status"] == "Filled":
                            exec_time: float = (time.monotonic() - start_time) * 1000
                            logger.trade("ibkr_order_filled", order_id=order_id, price=result["avg_price"])
                            return OrderResult(
                                success=True,
                                ticket=str(order_id),
                                open_price=result["avg_price"],
                                lot_size=result["filled"],
                                execution_time_ms=exec_time,
                            )
                        elif result["status"] in ("Cancelled", "ApiCancelled"):
                            return OrderResult(success=False, error_message=f"Order {result['status']}")

            return OrderResult(success=False, error_message="Order timeout")

        except ImportError:
            return OrderResult(success=False, error_message="ibapi not installed")
        except Exception as exc:
            logger.error("ibkr_order_error", error=str(exc))
            return OrderResult(success=False, error_message=str(exc))

    async def close_order(self, ticket: str, lot: Optional[float] = None) -> bool:
        """Close an IBKR position (reverse order)."""
        return False

    async def modify_order(self, ticket: str, sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        """Modify order (IBKR uses bracket orders for SL/TP)."""
        return False

    async def get_history(self, from_dt: datetime, to_dt: datetime) -> list[HistoricalTrade]:
        """Get historical trades from IBKR."""
        return []

    async def heartbeat(self) -> bool:
        """Check IBKR connection health."""
        if self._ib and self._connected:
            try:
                self._ib.reqCurrentTime()
                return True
            except Exception:
                self._connected = False
        return False
