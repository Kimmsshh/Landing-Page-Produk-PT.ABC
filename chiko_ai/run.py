"""
CHIKO AI — Entry Point
Starts the Flask application with SocketIO support.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config
from core.app import create_app
from core.extensions import socketio
from core.logger_system import get_logger

logger = get_logger("main")


def main() -> None:
    """Initialize and start the CHIKO AI trading platform."""
    Config.ensure_directories()
    app = create_app()

    logger.info(
        "chiko_ai_starting",
        host=Config.HOST,
        port=Config.PORT,
        broker=Config.BROKER_TYPE,
        debug=Config.DEBUG,
    )

    print(r"""
     ██████╗██╗  ██╗██╗██╗  ██╗ ██████╗      █████╗ ██╗
    ██╔════╝██║  ██║██║██║ ██╔╝██╔═══██╗    ██╔══██╗██║
    ██║     ███████║██║█████╔╝ ██║   ██║    ███████║██║
    ██║     ██╔══██║██║██╔═██╗ ██║   ██║    ██╔══██║██║
    ╚██████╗██║  ██║██║██║  ██╗╚██████╔╝    ██║  ██║██║
     ╚═════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝ ╚═════╝     ╚═╝  ╚═╝╚═╝
    ═══════════════════════════════════════════════════════
       Autonomous AI Trading Platform v1.0.0
       Broker: {broker} | Symbol: {symbol}
       Dashboard: http://localhost:{port}
    ═══════════════════════════════════════════════════════
    """.format(
        broker=Config.BROKER_TYPE.upper(),
        symbol=Config.DEFAULT_SYMBOL,
        port=Config.PORT,
    ))

    socketio.run(
        app,
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        use_reloader=False,
        log_output=Config.DEBUG,
    )


if __name__ == "__main__":
    main()
