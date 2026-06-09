"""
CHIKO AI — MetaTrader 5 Broker Implementation
Full MT5 integration with auto-reconnect, retry logic, and slippage detection.
"""

import asyncio
import time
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

logger = get_logger("mt5_broker")

TIMEFRAME_MAP: dict[str, int] = {}

try:
    import MetaTrader5 as mt5
    TIMEFRAME_MAP = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
        "W1": mt5.TIMEFRAME_W1,
        "MN1": mt5.TIMEFRAME_MN1,
    }
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


class MT5Broker(BaseBroker):
    """MetaTrader 5 broker implementation with full order lifecycle management."""

    def __init__(self) -> None:
        super().__init__("mt5")
        self._path: str = Config.MT5_PATH
        self._login: int = Config.MT5_LOGIN
        self._password: str = Config.MT5_PASSWORD
        self._server: str = Config.MT5_SERVER
        self._deviation: int = 20

    async def connect(self) -> bool:
        """Initialize MT5 terminal and login to the trading account."""
        if not MT5_AVAILABLE:
            logger.error("mt5_not_available", message="MetaTrader5 package not installed")
            return False

        for attempt in range(self.RETRY_MAX):
            try:
                init_kwargs: dict = {}
                if self._path:
                    init_kwargs["path"] = self._path
                if self._login:
                    init_kwargs["login"] = self._login
                    init_kwargs["password"] = self._password
                    init_kwargs["server"] = self._server

                if not mt5.initialize(**init_kwargs):
                    error_code: int = mt5.last_error()
                    logger.warning("mt5_init_failed", attempt=attempt + 1, error=error_code)
                    await asyncio.sleep(self.get_retry_delay(attempt))
                    continue

                self._connected = True
                account = mt5.account_info()
                logger.info(
                    "mt5_connected",
                    login=account.login if account else 0,
                    server=account.server if account else "",
                    balance=account.balance if account else 0,
                )
                return True

            except Exception as exc:
                logger.error("mt5_connect_error", attempt=attempt + 1, error=str(exc))
                await asyncio.sleep(self.get_retry_delay(attempt))

        self._connected = False
        return False

    async def disconnect(self) -> None:
        """Shutdown MT5 terminal connection."""
        if MT5_AVAILABLE and self._connected:
            try:
                mt5.shutdown()
            except Exception as exc:
                logger.error("mt5_disconnect_error", error=str(exc))
            finally:
                self._connected = False
                logger.info("mt5_disconnected")

    async def get_account_info(self) -> AccountInfo:
        """Retrieve current MT5 account information."""
        if not self._connected or not MT5_AVAILABLE:
            return AccountInfo()

        try:
            info = mt5.account_info()
            if info is None:
                return AccountInfo()

            return AccountInfo(
                balance=info.balance,
                equity=info.equity,
                margin=info.margin,
                free_margin=info.margin_free,
                margin_level=info.margin_level if info.margin_level else 0.0,
                currency=info.currency,
                leverage=info.leverage,
                name=info.name,
                server=info.server,
                broker_name="MetaTrader5",
            )
        except Exception as exc:
            logger.error("mt5_account_info_error", error=str(exc))
            return AccountInfo()

    async def get_positions(self) -> list[Position]:
        """Get all currently open MT5 positions."""
        if not self._connected or not MT5_AVAILABLE:
            return []

        try:
            positions = mt5.positions_get()
            if positions is None:
                return []

            result: list[Position] = []
            for pos in positions:
                direction: str = "BUY" if pos.type == 0 else "SELL"
                tick = mt5.symbol_info_tick(pos.symbol)
                current_price: float = 0.0
                if tick:
                    current_price = tick.bid if direction == "BUY" else tick.ask

                pnl_pips: float = 0.0
                sym_info = mt5.symbol_info(pos.symbol)
                if sym_info and sym_info.point > 0:
                    if direction == "BUY":
                        pnl_pips = (current_price - pos.price_open) / (sym_info.point * 10)
                    else:
                        pnl_pips = (pos.price_open - current_price) / (sym_info.point * 10)

                result.append(Position(
                    ticket=str(pos.ticket),
                    symbol=pos.symbol,
                    direction=direction,
                    lot_size=pos.volume,
                    open_price=pos.price_open,
                    current_price=current_price,
                    sl=pos.sl,
                    tp=pos.tp,
                    pnl=pos.profit,
                    pnl_pips=round(pnl_pips, 1),
                    open_time=datetime.fromtimestamp(pos.time, tz=timezone.utc),
                    swap=pos.swap,
                    commission=pos.commission if hasattr(pos, "commission") else 0.0,
                    magic_number=pos.magic,
                    comment=pos.comment,
                ))
            return result

        except Exception as exc:
            logger.error("mt5_positions_error", error=str(exc))
            return []

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Get MT5 symbol specifications."""
        if not self._connected or not MT5_AVAILABLE:
            return SymbolInfo(name=symbol)

        try:
            info = mt5.symbol_info(symbol)
            if info is None:
                mt5.symbol_select(symbol, True)
                info = mt5.symbol_info(symbol)
                if info is None:
                    return SymbolInfo(name=symbol)

            pip_size: float = info.point * 10 if info.digits in (3, 5) else info.point
            tick = mt5.symbol_info_tick(symbol)
            spread: float = 0.0
            if tick:
                spread = round((tick.ask - tick.bid) / pip_size, 1)

            return SymbolInfo(
                name=info.name,
                description=info.description,
                pip_size=pip_size,
                pip_value=info.trade_tick_value * 10 if info.digits in (3, 5) else info.trade_tick_value,
                lot_step=info.volume_step,
                min_lot=info.volume_min,
                max_lot=info.volume_max,
                spread=spread,
                digits=info.digits,
                trade_contract_size=info.trade_contract_size,
                currency_base=info.currency_base,
                currency_profit=info.currency_profit,
            )
        except Exception as exc:
            logger.error("mt5_symbol_info_error", symbol=symbol, error=str(exc))
            return SymbolInfo(name=symbol)

    async def get_current_price(self, symbol: str) -> Tick:
        """Get the latest price tick for a symbol."""
        if not self._connected or not MT5_AVAILABLE:
            return Tick()

        try:
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                return Tick()

            return Tick(
                bid=tick.bid,
                ask=tick.ask,
                spread=round(tick.ask - tick.bid, 5),
                timestamp=datetime.fromtimestamp(tick.time, tz=timezone.utc),
                volume=tick.volume_real if hasattr(tick, "volume_real") else float(tick.volume),
            )
        except Exception as exc:
            logger.error("mt5_tick_error", symbol=symbol, error=str(exc))
            return Tick()

    async def get_ohlcv(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Get OHLCV candle data from MT5."""
        if not self._connected or not MT5_AVAILABLE:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

        try:
            tf: int = TIMEFRAME_MAP.get(timeframe, TIMEFRAME_MAP.get("M15", 15))
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
            if rates is None or len(rates) == 0:
                return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            df = df[["time", "open", "high", "low", "close", "tick_volume"]].copy()
            df.rename(columns={"tick_volume": "volume"}, inplace=True)
            return df

        except Exception as exc:
            logger.error("mt5_ohlcv_error", symbol=symbol, timeframe=timeframe, error=str(exc))
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    async def open_order(self, order: OrderRequest) -> OrderResult:
        """Submit a new order to MT5 with retry logic and slippage detection."""
        if not self._connected or not MT5_AVAILABLE:
            return OrderResult(success=False, error_message="MT5 not connected")

        for attempt in range(self.RETRY_MAX):
            try:
                tick = mt5.symbol_info_tick(order.symbol)
                if tick is None:
                    return OrderResult(success=False, error_message="Cannot get price")

                price: float = tick.ask if order.direction == "BUY" else tick.bid
                order_type = mt5.ORDER_TYPE_BUY if order.direction == "BUY" else mt5.ORDER_TYPE_SELL

                request: dict = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": order.symbol,
                    "volume": order.lot_size,
                    "type": order_type,
                    "price": price,
                    "sl": order.sl if order.sl > 0 else 0.0,
                    "tp": order.tp if order.tp > 0 else 0.0,
                    "deviation": order.deviation,
                    "magic": order.magic_number,
                    "comment": order.comment or f"CHIKO_{order.idempotency_key[:8]}",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }

                start_time: float = time.monotonic()
                result = mt5.order_send(request)
                exec_time: float = (time.monotonic() - start_time) * 1000

                if result is None:
                    logger.warning("mt5_order_null_result", attempt=attempt + 1)
                    await asyncio.sleep(self.get_retry_delay(attempt))
                    continue

                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    slippage: float = abs(result.price - price)
                    logger.trade(
                        "mt5_order_executed",
                        ticket=result.order,
                        symbol=order.symbol,
                        direction=order.direction,
                        lot=order.lot_size,
                        price=result.price,
                        slippage=round(slippage, 5),
                        exec_time_ms=round(exec_time, 1),
                    )
                    return OrderResult(
                        success=True,
                        ticket=str(result.order),
                        open_price=result.price,
                        lot_size=result.volume,
                        slippage=slippage,
                        execution_time_ms=exec_time,
                    )
                else:
                    logger.warning(
                        "mt5_order_rejected",
                        retcode=result.retcode,
                        comment=result.comment,
                        attempt=attempt + 1,
                    )
                    if result.retcode in (mt5.TRADE_RETCODE_REQUOTE, mt5.TRADE_RETCODE_PRICE_OFF):
                        await asyncio.sleep(self.get_retry_delay(attempt))
                        continue
                    return OrderResult(
                        success=False,
                        error_code=result.retcode,
                        error_message=result.comment,
                    )

            except Exception as exc:
                logger.error("mt5_order_error", attempt=attempt + 1, error=str(exc))
                await asyncio.sleep(self.get_retry_delay(attempt))

        return OrderResult(success=False, error_message="Max retries exceeded")

    async def close_order(self, ticket: str, lot: Optional[float] = None) -> bool:
        """Close an open MT5 position by ticket."""
        if not self._connected or not MT5_AVAILABLE:
            return False

        try:
            ticket_int: int = int(ticket)
            positions = mt5.positions_get(ticket=ticket_int)
            if not positions:
                logger.warning("mt5_close_position_not_found", ticket=ticket)
                return False

            pos = positions[0]
            close_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
            tick = mt5.symbol_info_tick(pos.symbol)
            if tick is None:
                return False

            price: float = tick.bid if pos.type == 0 else tick.ask
            close_lot: float = lot if lot and lot <= pos.volume else pos.volume

            request: dict = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": pos.symbol,
                "volume": close_lot,
                "type": close_type,
                "position": ticket_int,
                "price": price,
                "deviation": self._deviation,
                "magic": pos.magic,
                "comment": "CHIKO_CLOSE",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }

            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.trade("mt5_position_closed", ticket=ticket, pnl=pos.profit)
                return True

            logger.error("mt5_close_failed", ticket=ticket, retcode=result.retcode if result else -1)
            return False

        except Exception as exc:
            logger.error("mt5_close_error", ticket=ticket, error=str(exc))
            return False

    async def modify_order(self, ticket: str, sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        """Modify SL/TP of an existing MT5 position."""
        if not self._connected or not MT5_AVAILABLE:
            return False

        try:
            ticket_int: int = int(ticket)
            positions = mt5.positions_get(ticket=ticket_int)
            if not positions:
                return False

            pos = positions[0]
            request: dict = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": pos.symbol,
                "position": ticket_int,
                "sl": sl if sl is not None else pos.sl,
                "tp": tp if tp is not None else pos.tp,
            }

            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.trade("mt5_order_modified", ticket=ticket, sl=sl, tp=tp)
                return True

            return False

        except Exception as exc:
            logger.error("mt5_modify_error", ticket=ticket, error=str(exc))
            return False

    async def get_history(self, from_dt: datetime, to_dt: datetime) -> list[HistoricalTrade]:
        """Get historical closed trades from MT5."""
        if not self._connected or not MT5_AVAILABLE:
            return []

        try:
            deals = mt5.history_deals_get(from_dt, to_dt)
            if deals is None:
                return []

            trades: list[HistoricalTrade] = []
            for deal in deals:
                if deal.entry == 1:  # Exit deals only
                    trades.append(HistoricalTrade(
                        ticket=str(deal.ticket),
                        symbol=deal.symbol,
                        direction="BUY" if deal.type == 1 else "SELL",
                        lot_size=deal.volume,
                        open_price=deal.price,
                        close_price=deal.price,
                        pnl=deal.profit,
                        open_time=datetime.fromtimestamp(deal.time, tz=timezone.utc),
                        close_time=datetime.fromtimestamp(deal.time, tz=timezone.utc),
                        commission=deal.commission,
                        swap=deal.swap,
                        comment=deal.comment,
                    ))
            return trades

        except Exception as exc:
            logger.error("mt5_history_error", error=str(exc))
            return []

    async def heartbeat(self) -> bool:
        """Check if MT5 connection is alive."""
        if not MT5_AVAILABLE:
            return False

        try:
            info = mt5.terminal_info()
            alive: bool = info is not None and info.connected
            self._connected = alive
            return alive
        except Exception:
            self._connected = False
            return False
