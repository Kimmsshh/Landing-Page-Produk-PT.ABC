"""
CHIKO AI — Generic FIX 4.4 Protocol Broker Implementation
Configurable FIX adapter for any FIX-compatible broker.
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

logger = get_logger("fix_broker")

FIX_SIDE_BUY: str = "1"
FIX_SIDE_SELL: str = "2"
FIX_ORD_TYPE_MARKET: str = "1"
FIX_ORD_TYPE_LIMIT: str = "2"
FIX_ORD_TYPE_STOP: str = "3"
FIX_EXEC_TYPE_NEW: str = "0"
FIX_EXEC_TYPE_FILL: str = "F"
FIX_EXEC_TYPE_REJECTED: str = "8"


class FIXMessage:
    """Simple FIX 4.4 message builder."""

    def __init__(self, msg_type: str) -> None:
        self._fields: list[tuple[int, str]] = []
        self._msg_type: str = msg_type
        self.set_field(35, msg_type)

    def set_field(self, tag: int, value: Any) -> 'FIXMessage':
        """Set a FIX field tag-value pair."""
        self._fields.append((tag, str(value)))
        return self

    def to_string(self, sender: str, target: str, seq_num: int) -> str:
        """Serialize the FIX message to a string with SOH delimiters."""
        body_fields: list[str] = []
        body_fields.append(f"35={self._msg_type}")
        body_fields.append(f"49={sender}")
        body_fields.append(f"56={target}")
        body_fields.append(f"34={seq_num}")
        body_fields.append(f"52={datetime.now(timezone.utc).strftime('%Y%m%d-%H:%M:%S.%f')[:-3]}")

        for tag, value in self._fields:
            if tag != 35:
                body_fields.append(f"{tag}={value}")

        body: str = "\x01".join(body_fields) + "\x01"
        header: str = f"8=FIX.4.4\x019={len(body)}\x01"
        full_msg: str = header + body

        checksum: int = sum(ord(c) for c in full_msg) % 256
        return full_msg + f"10={checksum:03d}\x01"


class FIXBroker(BaseBroker):
    """Generic FIX 4.4 protocol broker adapter."""

    def __init__(self) -> None:
        super().__init__("fix")
        self._host: str = Config.FIX_HOST
        self._port: int = Config.FIX_PORT
        self._sender_comp_id: str = Config.FIX_SENDER_COMP_ID
        self._target_comp_id: str = Config.FIX_TARGET_COMP_ID
        self._username: str = Config.FIX_USERNAME
        self._password: str = Config.FIX_PASSWORD
        self._reader: Any = None
        self._writer: Any = None
        self._seq_num: int = 1
        self._lock: threading.Lock = threading.Lock()
        self._order_responses: dict[str, dict] = {}
        self._positions_cache: list[Position] = []
        self._account_cache: AccountInfo = AccountInfo(broker_name="FIX")
        self._price_cache: dict[str, Tick] = {}

    def _next_seq(self) -> int:
        """Get next sequence number (thread-safe)."""
        with self._lock:
            seq: int = self._seq_num
            self._seq_num += 1
            return seq

    async def connect(self) -> bool:
        """Establish FIX session with logon."""
        if not self._host or not self._port:
            logger.error("fix_missing_config")
            return False

        for attempt in range(self.RETRY_MAX):
            try:
                self._reader, self._writer = await asyncio.open_connection(self._host, self._port)

                logon = FIXMessage("A")
                logon.set_field(98, 0)  # EncryptMethod: None
                logon.set_field(108, 30)  # HeartBtInt: 30 seconds
                if self._username:
                    logon.set_field(553, self._username)
                if self._password:
                    logon.set_field(554, self._password)

                msg_str: str = logon.to_string(self._sender_comp_id, self._target_comp_id, self._next_seq())
                self._writer.write(msg_str.encode())
                await self._writer.drain()

                response: bytes = await asyncio.wait_for(self._reader.read(4096), timeout=10.0)
                response_str: str = response.decode("utf-8", errors="ignore")

                if "35=A" in response_str:
                    self._connected = True
                    asyncio.create_task(self._heartbeat_loop())
                    asyncio.create_task(self._receive_loop())
                    logger.info("fix_connected", host=self._host, port=self._port)
                    return True

                logger.warning("fix_logon_rejected", attempt=attempt + 1)
                await asyncio.sleep(self.get_retry_delay(attempt))

            except Exception as exc:
                logger.error("fix_connect_error", attempt=attempt + 1, error=str(exc))
                await asyncio.sleep(self.get_retry_delay(attempt))

        self._connected = False
        return False

    async def _heartbeat_loop(self) -> None:
        """Send periodic heartbeat messages."""
        while self._connected:
            try:
                heartbeat = FIXMessage("0")
                msg_str: str = heartbeat.to_string(self._sender_comp_id, self._target_comp_id, self._next_seq())
                if self._writer:
                    self._writer.write(msg_str.encode())
                    await self._writer.drain()
                await asyncio.sleep(25)
            except Exception:
                self._connected = False
                break

    async def _receive_loop(self) -> None:
        """Receive and process incoming FIX messages."""
        while self._connected:
            try:
                if not self._reader:
                    break
                data: bytes = await asyncio.wait_for(self._reader.read(8192), timeout=60.0)
                if not data:
                    self._connected = False
                    break

                msg_str: str = data.decode("utf-8", errors="ignore")
                self._parse_message(msg_str)

            except asyncio.TimeoutError:
                continue
            except Exception as exc:
                logger.error("fix_receive_error", error=str(exc))
                self._connected = False
                break

    def _parse_message(self, raw: str) -> None:
        """Parse a raw FIX message into fields."""
        fields: dict[int, str] = {}
        for part in raw.split("\x01"):
            if "=" in part:
                tag_str, value = part.split("=", 1)
                try:
                    fields[int(tag_str)] = value
                except ValueError:
                    pass

        msg_type: str = fields.get(35, "")

        if msg_type == "8":  # Execution Report
            cl_ord_id: str = fields.get(11, "")
            exec_type: str = fields.get(150, "")
            with self._lock:
                self._order_responses[cl_ord_id] = {
                    "exec_type": exec_type,
                    "order_id": fields.get(37, ""),
                    "price": float(fields.get(31, 0)),
                    "qty": float(fields.get(32, 0)),
                    "text": fields.get(58, ""),
                }

        elif msg_type == "W":  # Market Data Snapshot
            symbol: str = fields.get(55, "")
            bid: float = 0.0
            ask: float = 0.0
            for part in raw.split("\x01"):
                if "=" in part:
                    t, v = part.split("=", 1)
                    if t == "270":
                        price = float(v)
                    elif t == "269":
                        if v == "0":
                            bid = price if 'price' in dir() else 0
                        elif v == "1":
                            ask = price if 'price' in dir() else 0

            with self._lock:
                self._price_cache[symbol] = Tick(
                    bid=bid, ask=ask,
                    spread=round(ask - bid, 5),
                    timestamp=datetime.now(timezone.utc),
                )

    async def disconnect(self) -> None:
        """Send FIX logout and close connection."""
        if self._writer:
            try:
                logout = FIXMessage("5")
                msg_str: str = logout.to_string(self._sender_comp_id, self._target_comp_id, self._next_seq())
                self._writer.write(msg_str.encode())
                await self._writer.drain()
                self._writer.close()
            except Exception as exc:
                logger.error("fix_disconnect_error", error=str(exc))

        self._connected = False
        logger.info("fix_disconnected")

    async def get_account_info(self) -> AccountInfo:
        """Get account info (cached from FIX messages)."""
        return self._account_cache

    async def get_positions(self) -> list[Position]:
        """Get open positions (cached from FIX messages)."""
        with self._lock:
            return list(self._positions_cache)

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Get symbol specifications."""
        return SymbolInfo(
            name=symbol,
            pip_size=0.01 if "XAU" in symbol or "JPY" in symbol else 0.0001,
            pip_value=1.0,
            lot_step=0.01,
            min_lot=0.01,
            max_lot=100.0,
        )

    async def get_current_price(self, symbol: str) -> Tick:
        """Get current price from cache."""
        with self._lock:
            return self._price_cache.get(symbol, Tick())

    async def get_ohlcv(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """FIX protocol doesn't natively support OHLCV — return empty."""
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    async def open_order(self, order: OrderRequest) -> OrderResult:
        """Submit a FIX new order single (tag 35=D)."""
        if not self._writer or not self._connected:
            return OrderResult(success=False, error_message="FIX not connected")

        cl_ord_id: str = order.idempotency_key[:20] or f"CHIKO_{int(time.time())}"
        side: str = FIX_SIDE_BUY if order.direction == "BUY" else FIX_SIDE_SELL
        ord_type: str = FIX_ORD_TYPE_MARKET

        new_order = FIXMessage("D")
        new_order.set_field(11, cl_ord_id)  # ClOrdID
        new_order.set_field(55, order.symbol)  # Symbol
        new_order.set_field(54, side)  # Side
        new_order.set_field(40, ord_type)  # OrdType
        new_order.set_field(38, order.lot_size)  # OrderQty
        new_order.set_field(60, datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S"))  # TransactTime

        try:
            start_time: float = time.monotonic()
            msg_str: str = new_order.to_string(self._sender_comp_id, self._target_comp_id, self._next_seq())
            self._writer.write(msg_str.encode())
            await self._writer.drain()

            for _ in range(60):
                await asyncio.sleep(0.5)
                with self._lock:
                    if cl_ord_id in self._order_responses:
                        resp = self._order_responses.pop(cl_ord_id)
                        exec_time: float = (time.monotonic() - start_time) * 1000

                        if resp["exec_type"] == FIX_EXEC_TYPE_FILL:
                            logger.trade("fix_order_filled", cl_ord_id=cl_ord_id, price=resp["price"])
                            return OrderResult(
                                success=True,
                                ticket=resp["order_id"],
                                open_price=resp["price"],
                                lot_size=resp["qty"],
                                execution_time_ms=exec_time,
                            )
                        else:
                            return OrderResult(
                                success=False,
                                error_message=resp.get("text", "Order rejected"),
                            )

            return OrderResult(success=False, error_message="FIX order timeout")

        except Exception as exc:
            logger.error("fix_order_error", error=str(exc))
            return OrderResult(success=False, error_message=str(exc))

    async def close_order(self, ticket: str, lot: Optional[float] = None) -> bool:
        """Cancel/close a FIX order."""
        if not self._writer or not self._connected:
            return False

        try:
            cancel = FIXMessage("F")
            cancel.set_field(41, ticket)  # OrigClOrdID
            cancel.set_field(11, f"CANCEL_{int(time.time())}")
            cancel.set_field(60, datetime.now(timezone.utc).strftime("%Y%m%d-%H:%M:%S"))

            msg_str: str = cancel.to_string(self._sender_comp_id, self._target_comp_id, self._next_seq())
            self._writer.write(msg_str.encode())
            await self._writer.drain()
            return True

        except Exception as exc:
            logger.error("fix_close_error", error=str(exc))
            return False

    async def modify_order(self, ticket: str, sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        """FIX order modification (replace)."""
        return False

    async def get_history(self, from_dt: datetime, to_dt: datetime) -> list[HistoricalTrade]:
        """FIX doesn't natively support trade history queries."""
        return []

    async def heartbeat(self) -> bool:
        """Check FIX session health."""
        if self._writer and self._connected:
            try:
                test_req = FIXMessage("1")
                test_req.set_field(112, f"TEST_{int(time.time())}")
                msg_str: str = test_req.to_string(self._sender_comp_id, self._target_comp_id, self._next_seq())
                self._writer.write(msg_str.encode())
                await self._writer.drain()
                return True
            except Exception:
                self._connected = False
        return False
