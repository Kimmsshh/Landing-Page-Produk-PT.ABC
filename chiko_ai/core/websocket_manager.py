"""
CHIKO AI — WebSocket Manager
Manages WebSocket rooms, broadcasting, and client tracking.
"""

import threading
from datetime import datetime, timezone
from typing import Any, Optional

from core.extensions import socketio
from core.logger_system import get_logger

logger = get_logger("websocket")


class WebSocketManager:
    """Manages WebSocket connections, rooms, and message broadcasting."""

    def __init__(self) -> None:
        self._clients: dict[str, dict[str, Any]] = {}
        self._lock: threading.Lock = threading.Lock()
        self._register_handlers()

    def _register_handlers(self) -> None:
        """Register SocketIO event handlers."""

        @socketio.on("connect")
        def handle_connect() -> None:
            from flask_socketio import request as ws_request
            sid: str = ws_request.sid
            with self._lock:
                self._clients[sid] = {
                    "connected_at": datetime.now(timezone.utc).isoformat(),
                    "rooms": ["dashboard"],
                }
            socketio.emit("connection_ack", {
                "status": "connected",
                "sid": sid,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, to=sid)
            logger.info("client_connected", sid=sid)

        @socketio.on("disconnect")
        def handle_disconnect() -> None:
            from flask_socketio import request as ws_request
            sid: str = ws_request.sid
            with self._lock:
                self._clients.pop(sid, None)
            logger.info("client_disconnected", sid=sid)

        @socketio.on("join_room")
        def handle_join_room(data: dict) -> None:
            from flask_socketio import join_room, request as ws_request
            room: str = data.get("room", "dashboard")
            sid: str = ws_request.sid
            join_room(room)
            with self._lock:
                if sid in self._clients:
                    self._clients[sid].setdefault("rooms", []).append(room)
            logger.debug("client_joined_room", sid=sid, room=room)

        @socketio.on("leave_room")
        def handle_leave_room(data: dict) -> None:
            from flask_socketio import leave_room, request as ws_request
            room: str = data.get("room", "dashboard")
            sid: str = ws_request.sid
            leave_room(room)
            logger.debug("client_left_room", sid=sid, room=room)

        @socketio.on("ping_client")
        def handle_ping() -> dict:
            return {"pong": True, "timestamp": datetime.now(timezone.utc).isoformat()}

    def broadcast(self, event: str, data: dict[str, Any], room: Optional[str] = None) -> None:
        """Broadcast an event to all clients or a specific room."""
        payload: dict[str, Any] = {
            **data,
            "_event": event,
            "_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            if room:
                socketio.emit(event, payload, to=room)
            else:
                socketio.emit(event, payload)
        except Exception as exc:
            logger.error("broadcast_failed", event=event, error=str(exc))

    def emit_to_client(self, sid: str, event: str, data: dict[str, Any]) -> None:
        """Send an event to a specific client."""
        try:
            socketio.emit(event, data, to=sid)
        except Exception as exc:
            logger.error("emit_to_client_failed", sid=sid, event=event, error=str(exc))

    def get_connected_count(self) -> int:
        """Return the number of connected clients."""
        with self._lock:
            return len(self._clients)

    def broadcast_price_tick(self, tick_data: dict[str, Any]) -> None:
        """Broadcast a price tick update."""
        self.broadcast("price_tick", tick_data)

    def broadcast_position_update(self, positions: list[dict[str, Any]]) -> None:
        """Broadcast current open positions."""
        self.broadcast("position_update", {"positions": positions})

    def broadcast_account_update(self, account_data: dict[str, Any]) -> None:
        """Broadcast account metrics."""
        self.broadcast("account_update", account_data)

    def broadcast_ai_signal(self, signal_data: dict[str, Any]) -> None:
        """Broadcast a new AI signal."""
        self.broadcast("ai_signal", signal_data)

    def broadcast_trade_opened(self, trade_data: dict[str, Any]) -> None:
        """Broadcast trade opened event."""
        self.broadcast("trade_opened", trade_data)

    def broadcast_trade_closed(self, trade_data: dict[str, Any]) -> None:
        """Broadcast trade closed event."""
        self.broadcast("trade_closed", trade_data)

    def broadcast_news_alert(self, news_data: dict[str, Any]) -> None:
        """Broadcast news alert."""
        self.broadcast("news_alert", news_data)

    def broadcast_session_change(self, session_data: dict[str, Any]) -> None:
        """Broadcast session change."""
        self.broadcast("session_change", session_data)

    def broadcast_emergency(self, emergency_data: dict[str, Any]) -> None:
        """Broadcast emergency alert."""
        self.broadcast("emergency_alert", emergency_data)

    def broadcast_performance(self, perf_data: dict[str, Any]) -> None:
        """Broadcast performance update."""
        self.broadcast("performance_update", perf_data)

    def broadcast_volatility(self, vol_data: dict[str, Any]) -> None:
        """Broadcast volatility update."""
        self.broadcast("volatility_update", vol_data)

    def broadcast_ai_thinking(self, thinking_data: dict[str, Any]) -> None:
        """Broadcast AI thinking status."""
        self.broadcast("ai_thinking", thinking_data)


ws_manager: WebSocketManager = WebSocketManager()
