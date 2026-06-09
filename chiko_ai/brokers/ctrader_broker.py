"""
CHIKO AI — cTrader Open API Broker Implementation
WebSocket-based communication with Spotware Open API.
"""

import asyncio
import json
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

logger = get_logger("ctrader_broker")

CTRADER_TF_MAP: dict[str, int] = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440,
}


class CTraderBroker(BaseBroker):
    """cTrader Open API broker implementation via WebSocket."""

    API_HOST: str = "demo.ctraderapi.com"
    API_PORT: int = 5035

    def __init__(self) -> None:
        super().__init__("ctrader")
        self._client_id: str = Config.CTRADER_CLIENT_ID
        self._client_secret: str = Config.CTRADER_CLIENT_SECRET
        self._access_token: str = Config.CTRADER_ACCESS_TOKEN
        self._account_id: str = Config.CTRADER_ACCOUNT_ID
        self._ws: Any = None
        self._symbols_cache: dict[str, dict] = {}
        self._account_cache: dict[str, Any] = {}
        self._positions_cache: list[dict] = []
        self._message_id: int = 0

    def _next_msg_id(self) -> str:
        """Generate a unique message ID for API requests."""
        self._message_id += 1
        return str(self._message_id)

    async def connect(self) -> bool:
        """Connect to cTrader Open API via WebSocket."""
        if not self._client_id or not self._access_token:
            logger.error("ctrader_missing_credentials")
            return False

        for attempt in range(self.RETRY_MAX):
            try:
                import aiohttp
                session = aiohttp.ClientSession()
                ws_url: str = f"wss://{self.API_HOST}:{self.API_PORT}"

                self._ws = await session.ws_connect(ws_url, ssl=True)

                auth_msg: dict = {
                    "clientId": self._client_id,
                    "clientSecret": self._client_secret,
                    "accessToken": self._access_token,
                }
                await self._ws.send_json({"payloadType": "ProtoOAApplicationAuthReq", "payload": auth_msg})

                response = await asyncio.wait_for(self._ws.receive_json(), timeout=10.0)
                if response.get("payloadType") == "ProtoOAApplicationAuthRes":
                    account_auth: dict = {
                        "accessToken": self._access_token,
                        "ctidTraderAccountId": int(self._account_id),
                    }
                    await self._ws.send_json({"payloadType": "ProtoOAAccountAuthReq", "payload": account_auth})

                    acc_response = await asyncio.wait_for(self._ws.receive_json(), timeout=10.0)
                    if acc_response.get("payloadType") == "ProtoOAAccountAuthRes":
                        self._connected = True
                        logger.info("ctrader_connected", account_id=self._account_id)
                        return True

                logger.warning("ctrader_auth_failed", attempt=attempt + 1)
                await asyncio.sleep(self.get_retry_delay(attempt))

            except Exception as exc:
                logger.error("ctrader_connect_error", attempt=attempt + 1, error=str(exc))
                await asyncio.sleep(self.get_retry_delay(attempt))

        self._connected = False
        return False

    async def _send_request(self, payload_type: str, payload: dict) -> Optional[dict]:
        """Send a request via WebSocket and wait for response."""
        if not self._ws:
            return None

        try:
            msg_id: str = self._next_msg_id()
            message: dict = {
                "payloadType": payload_type,
                "payload": {**payload, "ctidTraderAccountId": int(self._account_id)},
                "clientMsgId": msg_id,
            }
            await self._ws.send_json(message)
            response = await asyncio.wait_for(self._ws.receive_json(), timeout=15.0)
            return response
        except asyncio.TimeoutError:
            logger.error("ctrader_request_timeout", payload_type=payload_type)
            return None
        except Exception as exc:
            logger.error("ctrader_request_error", payload_type=payload_type, error=str(exc))
            return None

    async def disconnect(self) -> None:
        """Disconnect from cTrader API."""
        if self._ws:
            try:
                await self._ws.close()
            except Exception as exc:
                logger.error("ctrader_disconnect_error", error=str(exc))
        self._connected = False
        logger.info("ctrader_disconnected")

    async def get_account_info(self) -> AccountInfo:
        """Get cTrader account information."""
        response = await self._send_request("ProtoOATraderReq", {})
        if not response or "payload" not in response:
            return AccountInfo()

        trader = response["payload"].get("trader", {})
        return AccountInfo(
            balance=float(trader.get("balance", 0)) / 100,
            equity=float(trader.get("balance", 0)) / 100,
            currency=trader.get("depositAssetId", "USD"),
            leverage=int(trader.get("leverageInCents", 10000) / 100),
            broker_name="cTrader",
        )

    async def get_positions(self) -> list[Position]:
        """Get open cTrader positions."""
        response = await self._send_request("ProtoOAReconcileReq", {})
        if not response or "payload" not in response:
            return []

        positions: list[Position] = []
        for pos in response["payload"].get("position", []):
            direction: str = "BUY" if pos.get("tradeSide") == "BUY" else "SELL"
            positions.append(Position(
                ticket=str(pos.get("positionId", "")),
                symbol=str(pos.get("tradeData", {}).get("symbolId", "")),
                direction=direction,
                lot_size=float(pos.get("tradeData", {}).get("volume", 0)) / 100000,
                open_price=float(pos.get("price", 0)),
                sl=float(pos.get("stopLoss", 0)),
                tp=float(pos.get("takeProfit", 0)),
                pnl=float(pos.get("swap", 0)),
            ))
        return positions

    async def get_symbol_info(self, symbol: str) -> SymbolInfo:
        """Get cTrader symbol information."""
        return SymbolInfo(
            name=symbol,
            pip_size=0.01 if "XAU" in symbol or "JPY" in symbol else 0.0001,
            pip_value=1.0,
            lot_step=0.01,
            min_lot=0.01,
            max_lot=100.0,
        )

    async def get_current_price(self, symbol: str) -> Tick:
        """Get current price from cTrader."""
        response = await self._send_request("ProtoOASubscribeSpotsReq", {"symbolId": [self._resolve_symbol_id(symbol)]})
        if not response:
            return Tick()

        return Tick(
            bid=0.0,
            ask=0.0,
            timestamp=datetime.now(timezone.utc),
        )

    def _resolve_symbol_id(self, symbol: str) -> int:
        """Resolve symbol name to cTrader symbol ID."""
        symbol_ids: dict[str, int] = {
            "XAUUSD": 1, "EURUSD": 2, "GBPUSD": 3, "USDJPY": 4,
            "AUDUSD": 5, "USDCAD": 6, "USDCHF": 7, "NZDUSD": 8,
        }
        return symbol_ids.get(symbol, 1)

    async def get_ohlcv(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Get OHLCV data from cTrader."""
        period: int = CTRADER_TF_MAP.get(timeframe, 15)
        now_ms: int = int(datetime.now(timezone.utc).timestamp() * 1000)
        from_ms: int = now_ms - (count * period * 60 * 1000)

        response = await self._send_request("ProtoOAGetTrendbarsReq", {
            "symbolId": self._resolve_symbol_id(symbol),
            "period": period,
            "fromTimestamp": from_ms,
            "toTimestamp": now_ms,
        })

        if not response or "payload" not in response:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

        bars = response["payload"].get("trendbar", [])
        rows: list[dict] = []
        for bar in bars:
            rows.append({
                "time": datetime.fromtimestamp(bar.get("timestamp", 0) / 1000, tz=timezone.utc),
                "open": float(bar.get("open", 0)) / 100000,
                "high": float(bar.get("high", 0)) / 100000,
                "low": float(bar.get("low", 0)) / 100000,
                "close": float(bar.get("close", 0)) / 100000,
                "volume": int(bar.get("volume", 0)),
            })

        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    async def open_order(self, order: OrderRequest) -> OrderResult:
        """Submit a market order to cTrader."""
        volume: int = int(order.lot_size * 100000)
        trade_side: str = "BUY" if order.direction == "BUY" else "SELL"

        payload: dict = {
            "symbolId": self._resolve_symbol_id(order.symbol),
            "orderType": "MARKET",
            "tradeSide": trade_side,
            "volume": volume,
            "comment": order.comment or f"CHIKO_{order.idempotency_key[:8]}",
        }

        if order.sl > 0:
            payload["stopLoss"] = order.sl
        if order.tp > 0:
            payload["takeProfit"] = order.tp

        start_time: float = time.monotonic()
        response = await self._send_request("ProtoOANewOrderReq", payload)
        exec_time: float = (time.monotonic() - start_time) * 1000

        if response and response.get("payloadType") == "ProtoOAExecutionEvent":
            exec_data = response.get("payload", {})
            position = exec_data.get("position", {})
            logger.trade(
                "ctrader_order_executed",
                position_id=position.get("positionId", ""),
                symbol=order.symbol,
                direction=order.direction,
                volume=volume,
            )
            return OrderResult(
                success=True,
                ticket=str(position.get("positionId", "")),
                open_price=float(position.get("price", 0)),
                lot_size=order.lot_size,
                execution_time_ms=exec_time,
            )

        return OrderResult(success=False, error_message="cTrader order failed")

    async def close_order(self, ticket: str, lot: Optional[float] = None) -> bool:
        """Close a cTrader position."""
        volume: Optional[int] = int(lot * 100000) if lot else None
        payload: dict = {"positionId": int(ticket)}
        if volume:
            payload["volume"] = volume

        response = await self._send_request("ProtoOAClosePositionReq", payload)
        if response and response.get("payloadType") == "ProtoOAExecutionEvent":
            logger.trade("ctrader_position_closed", ticket=ticket)
            return True
        return False

    async def modify_order(self, ticket: str, sl: Optional[float] = None, tp: Optional[float] = None) -> bool:
        """Modify SL/TP on a cTrader position."""
        payload: dict = {"positionId": int(ticket)}
        if sl is not None:
            payload["stopLoss"] = sl
        if tp is not None:
            payload["takeProfit"] = tp

        response = await self._send_request("ProtoOAAmendPositionSLTPReq", payload)
        return response is not None

    async def get_history(self, from_dt: datetime, to_dt: datetime) -> list[HistoricalTrade]:
        """Get historical trades from cTrader."""
        from_ms: int = int(from_dt.timestamp() * 1000)
        to_ms: int = int(to_dt.timestamp() * 1000)

        response = await self._send_request("ProtoOADealListReq", {
            "fromTimestamp": from_ms,
            "toTimestamp": to_ms,
        })

        if not response or "payload" not in response:
            return []

        trades: list[HistoricalTrade] = []
        for deal in response["payload"].get("deal", []):
            trades.append(HistoricalTrade(
                ticket=str(deal.get("dealId", "")),
                symbol=str(deal.get("symbolId", "")),
                direction="BUY" if deal.get("tradeSide") == "BUY" else "SELL",
                lot_size=float(deal.get("volume", 0)) / 100000,
                open_price=float(deal.get("executionPrice", 0)),
                close_price=float(deal.get("closePrice", 0)),
                pnl=float(deal.get("closePositionDetail", {}).get("grossProfit", 0)) / 100,
            ))
        return trades

    async def heartbeat(self) -> bool:
        """Check cTrader connection health."""
        if not self._ws:
            self._connected = False
            return False

        try:
            await self._ws.ping()
            self._connected = True
            return True
        except Exception:
            self._connected = False
            return False
