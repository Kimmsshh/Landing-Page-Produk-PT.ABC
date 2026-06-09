"""
CHIKO AI — Extensions
Centralized initialization of Flask extensions to avoid circular imports.
"""

from flask_sqlalchemy import SQLAlchemy
from flask_socketio import SocketIO
from flask_cors import CORS

db: SQLAlchemy = SQLAlchemy()
socketio: SocketIO = SocketIO(
    cors_allowed_origins="*",
    async_mode="eventlet",
    ping_timeout=60,
    ping_interval=25,
    logger=False,
    engineio_logger=False,
)
cors: CORS = CORS()
