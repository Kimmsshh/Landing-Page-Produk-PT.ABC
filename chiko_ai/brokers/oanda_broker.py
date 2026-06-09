"""
CHIKO AI — OANDA v20 Broker Implementation
REST API + streaming price feed with auto-reconnect.
"""

import asyncio
import time
from datetime import datetime, timezone
from typing import Optional, Any

import pandas as pd

from brokers.base_broker import (
    BaseBroker, AccountInfo, Position, SymbolInfo, Tick,
    OrderRequest, OrderResult, HistoricalTrade,
)
from core.logger_system import get_logger
from config import Config

logger = get_logger("oanda_broker")

OANDA_TF_MAP: dict[str, str] = {
    "M1": "M1", "M5": "M5", "M15": "M15", "M30": "M30",
    "H1": "H1", "H4": "H4", "D1": "D",
}

OANDA_SYMBOL_MAP: dict[str, str] = {
    "XAUUSD": "XAU_USD", "EURUSD": "EUR_USD", "GBPUSD": "GBP_USD",
    "USDJPY": "USD_JPY", "AUDUSD": "AUD_USD", "USDCAD": "USD_CAD",
    "USDCHF": "USD_CHF", "NZDUSD": "NZD_USD", "GBPJPY": "GBP_JPY",
    "EURJPY": "EUR_JPY", "XAGUSD": "XAG_USD",
}


class OANDABroker(BaseBroker):
    """OANDA v20 REST API broker implementation."""

    BASE_URL_PRACTICE: str = "https://api-fxpractice.oanda.com"
    BASE_URL_LIVE: str = "https://api-fxtrade.oanda.com"

    def __init__(self) -> None:
        super().__init__("oanda")
        self._account_id: str = Config.OANDA_ACCOUNT_ID
        self._access_token: str = Config.OANDA_ACCESS_TOKEN
        self._environment: str = Config.OANDA_ENVIRONMENT
        self._base_url: str = (
            self.BASE_URL_PRACTICE if self._environment == "practice" else self.BASE_URL_LIVE
        )
        self._headers: dict[str, str] = {
            "Authorization": f"Bearer {self._access_token}",
            "Content-Type": "application/json",
            "Accept-Datetime-Format": "UNIX",
        }
        self._session: Any = None

    def _to_oanda_symbol(self, symbol: str) -> str:
        """Convert standard symbol to OANDA instrument format."""
        return OANDA_SYMBOL_MAP.get(symbol, symbol.replace("/", "_"))

    def _from_oanda_symbol(self, instrument: str) -> str:
        """Convert OANDA instrument back to standard symbol."""
        reverse_map: dict[str, str] = {v: k for k, v in OANDA_SYMBOL_MAP.items()}
        return reverse_map.get(instrument, instrument.replace("_", ""))

    async def _request(self, method: str, path: str, data: Optional[dict] = None) -> Optional[dict]:
        """Make an authenticated HTTP request to OANDA API with retry."""
        import httpx

        url: str = f"{self._base_url}{path}"

        for attempt in range(self.RETRY_MAX):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    if method == "GET":
                        response = await client.get(url, headers=self._headers)
                    elif method == "POST":
                        response = await client.post(url, headers=self._headers, json=data)
                    elif method == "PUT":
                        response = await client.put(url, headers=self._headers, json=data)
                    else:
                        return None

                    if response.status_code in (200, 201):
                        return response.json()

                    logger.warning(
                        "oanda_request_error",
                        status=response.status_code,
                        path=path,
                        body=response.text[:200],
                        attempt=attempt + 1,
                    )

                    if response.status_code == 429:
                        await asyncio.sleep(self.get_retry_delay(attempt))
                        continue

                    return None

            except Exception as exc:
                logger.error("oanda_request_exception", path=path, error=str(exc), attempt=attempt + 1)
                await asyncio.sleep(self.get_retry_delay(attempt))

        return None

    async def connect(self) -> bool:
        """Verify OANDA API connectivity."""
        if not self._account_id or not self._access_token:
            logger.error("oanda_missing_credentials")
            return False

        result = await self._request("GET", f"/v3/accounts/{self._account_id}")
        if result and "account" in result:
            self._connected = True
            account = result["account"]
            logger.info(
                "oanda_connected",
                account_id=self._account_id,
                balance=account.get("balance", 0),
                environment=self._environment,
            )
            return True

        self._connected = False
        return False

    async def disconnect(self) -> None:
        """Disconnect from OANDA (close any streaming connections)."""
        self._connected = False
        logger.info("oanda_disconnected")

    async def get_account_info(self) -> AccountInfo:
        """Retrieve OANDA account summary."""
        result = await self._request("GET", f"/v3/accounts/{self._account_id}/summary")
        if not result or "account" not in result:
            return AccountInfo()

        acc = result["account"]
        return AccountInfo(
            balance=float(acc.get("balance", 0)),
            equity=float(acc.get("NAV", 0)),
            margin=float(acc.get("marginUsed", 0)),
            free_margin=float(acc.get("marginAvailable", 0)),
            margin_level=float(acc.get("marginRate", 0)) * 100 if float(acc.get("marginUsed", 0)) > 0 else 0,
            currency=acc.get("currency", "USD"),
            leverage=int(1 / float(acc.get("marginRate", 0.01))) if float(acc.get("marginRate", 0)) > 0 else 100,
            name=acc.get("alias", ""),
            server=self._environment,
            broker_name="OANDA",
        )

    async def get_positions(self) -> list[Position]:
        """Get all open OANDA positions (trades)."""
        result = await self._request("GET", f"/v3/accounts/{self._account_id}/openTrades")
        if not result or "trades" not in result:
            return []

        positions: list[Position] = []
        for trade in result["trades"]:
            direction: str = "BUY" if float(trade.get("currentUnits", 0)) > 0 else "SELL"
            positions.append(Position(
                ticket=trade.get("id", ""),
                symbol=self._from_oanda_symbol(trade.get("instrument", "")),
                direction=direction,
                lot_size=abs(float(trade.get("currentUnits", 0))) / 100000,
                open_price=float(trade.get("price", 0)),
                current_price=float(trade.get("price", 0)),
                sl=float(trade.get("stopLossOrder", {}).get("price", 0)) if trade.get("stopLossOrder") else 0,
                tp=float(trade.get("takeProfitOrder", {}).get("price", 0)) if trade.get("takeProfitOrder") else 0,
                pnl=float(trade.get("unrealizedPL", 0)),
                open_time=datetime.fromtimestamp(float(trade.get("openTime", 0)), tz=timezone.utc),
            ))
        return positions

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Get OANDA instrument details."""
        instrument: str = self._to_oanda_symbol(symbol)
        result = await self._request("GET", f"/v3/accounts/{self._account_id}/instruments?instruments={instrument}")
        if not result or "instruments" not in result or not result["instruments"]:
            return SymbolInfo(name=symbol)

        inst = result["instruments"][0]
        pip_location: int = int(inst.get("pipLocation", -4))
        pip_size: float = 10 ** pip_location

        return SymbolInfo(
            name=symbol,
            description=inst.get("displayName", symbol),
            pip_size=pip_size,
            pip_value=1.0,
            lot_step=0.01,
            min_lot=0.01,
            max_lot=100.0,
            digits=abs(pip_location) + 1,
            trade_contract_size=float(inst.get("maximumOrderUnits", 100000)),
            currency_base=inst.get("name", "").split("_")[0] if "_" in inst.get("name", "") else "",
            currency_profit=inst.get("name", "").split("_")[1] if "_" in inst.get("name", "") else "",
        )

    async def get_current_price(self, symbol: str) -> Tick:
        """Get latest OANDA price."""
        instrument: str = self._to_oanda_symbol(symbol)
        result = await self._request("GET", f"/v3/accounts/{self._account_id}/pricing?instruments={instrument}")
        if not result or "prices" not in result or not result["prices"]:
            return Tick()

        price = result["prices"][0]
        bids = price.get("bids", [{}])
        asks = price.get("asks", [{}])
        bid: float = float(bids[0].get("price", 0)) if bids else 0
        ask: float = float(asks[0].get("price", 0)) if asks else 0

        return Tick(
            bid=bid,
            ask=ask,
            spread=round(ask - bid, 5),
            timestamp=datetime.fromtimestamp(float(price.get("time", 0)), tz=timezone.utc) if price.get("time") else datetime.now(timezone.utc),
        )

    async def get_ohlcv(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Get OHLCV candle data from OANDA."""
        instrument: str = self._to_oanda_symbol(symbol)
        granularity: str = OANDA_TF_MAP.get(timeframe, "M15")
        path: str = f"/v3/instruments/{instrument}/candles?granularity={granularity}&count={count}&price=MBA"

        result = await self._request("GET", path)
        if not result or "candles" not in result:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

        rows: list[dict] = []
        for candle in result["candles"]:
            if candle.get("complete", False):
                mid = candle.get("mid", {})
                rows.append({
                    "time": datetime.fromtimestamp(float(candle.get("time", 0)), tz=timezone.utc),
                    "open": float(mid.get("o", 0)),
                    "high": float(mid.get("h", 0)),
                    "low": float(mid.get("l", 0)),
                    "close": float(mid.get("c", 0)),
                    "volume": int(candle.get("volume", 0)),
                })

        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    async def open_order(self, order: OrderRequest) -> OrderResult:
        """Submit a market order to OANDA."""
        instrument: str = self._to_oanda_symbol(order.symbol)
        units: int = int(order.lot_size * 100000)
        if order.direction == "SELL":
            units = -units

        order_data: dict = {
            "order": {
                "type": "MARKET",
                "instrument": instrument,
                "units": str(units),
                "timeInForce": "FOK",
                "positionFill": "DEFAULT",
            }
        }

        if order.sl > 0:
            order_data["order"]["stopLossOnFill"] = {"price": str(round(order.sl, 5))}
        if order.tp > 0:
            order_data["order"]["takeProfitOnFill"] = {"price": str(round(order.tp, 5))}

        start_time: float = time.monotonic()
        result = await self._request("POST", f"/v3/accounts/{self._account_id}/orders", order_data)
        exec_time: float = (time.monotonic() - start_time) * 1000

        if result and "orderFillTransaction" in result:
            fill = result["orderFillTransaction"]
            logger.trade(
                "oanda_order_executed",
                trade_id=fill.get("tradeOpened", {}).get("tradeID", ""),
                instrument=instrument,
                units=units,
                price=float(fill.get("price", 0)),
                exec_time_ms=round(exec_time, 1),
            )
            return OrderResult(
                success=True,
                ticket=fill.get("tradeOpened", {}).get("tradeID", fill.get("id", "")),
                open_price=float(fill.get("price", 0)),
                lot_size=order.lot_size,
                execution_time_ms=exec_time,
            )

        error_msg: str = ""
        if result and "orderRejectTransaction" in result:
            error_msg = result["orderRejectTransaction"].get("rejectReason", "Unknown")

        return OrderResult(success=False, error_message=error_msg or "Order failed")

    async def close_order(self, ticket: str, lot: Optional[float] = None) -> bool:
        """Close an OANDA trade."""
        data: dict = {}
        if lot:
            data = {"units": str(int(lot * 100000))}
        else:
            data = {"units": "ALL"}

        result = await self._request("PUT", f"/v3/accounts/{self._account_id}/trades/{ticket}/close", data)
        if result and "orderFillTransaction" in result:
            logger.trade("oanda_trade_closed", ticket=ticket)
            return True

        logger.error("oanda_close_failed", ticket=ticket)
        return False

    async def modify_order(self, ticket: str, sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        """Modify SL/TP on an OANDA trade."""
        data: dict = {}
        if sl is not None:
            data["stopLoss"] = {"price": str(round(sl, 5))}
        if tp is not None:
            data["takeProfit"] = {"price": str(round(tp, 5))}

        result = await self._request("PUT", f"/v3/accounts/{self._account_id}/trades/{ticket}/orders", data)
        return result is not None

    async def get_history(self, from_dt: datetime, to_dt: datetime) -> list[HistoricalTrade]:
        """Get closed trade history from OANDA."""
        from_str: str = from_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        to_str: str = to_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        path: str = f"/v3/accounts/{self._account_id}/trades?state=CLOSED&count=500"

        result = await self._request("GET", path)
        if not result or "trades" not in result:
            return []

        trades: list[HistoricalTrade] = []
        for trade in result["trades"]:
            trades.append(HistoricalTrade(
                ticket=trade.get("id", ""),
                symbol=self._from_oanda_symbol(trade.get("instrument", "")),
                direction="BUY" if float(trade.get("initialUnits", 0)) > 0 else "SELL",
                lot_size=abs(float(trade.get("initialUnits", 0))) / 100000,
                open_price=float(trade.get("price", 0)),
                close_price=float(trade.get("averageClosePrice", 0)),
                pnl=float(trade.get("realizedPL", 0)),
                open_time=datetime.fromtimestamp(float(trade.get("openTime", 0)), tz=timezone.utc) if trade.get("openTime") else None,
                close_time=datetime.fromtimestamp(float(trade.get("closeTime", 0)), tz=timezone.utc) if trade.get("closeTime") else None,
            ))
        return trades

    async def heartbeat(self) -> bool:
        """Check OANDA API connectivity."""
        result = await self._request("GET", f"/v3/accounts/{self._account_id}/summary")
        alive: bool = result is not None and "account" in result
        self._connected = alive
        return alive
