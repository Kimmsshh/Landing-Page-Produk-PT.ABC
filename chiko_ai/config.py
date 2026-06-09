"""
CHIKO AI — Configuration Module
Reads all settings from environment variables with sensible defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR: Path = Path(__file__).resolve().parent


class Config:
    """Application configuration loaded from environment variables."""

    # --- Flask ---
    SECRET_KEY: str = os.getenv("FLASK_SECRET_KEY", "chiko-dev-secret-key-change-me")
    DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    HOST: str = os.getenv("FLASK_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("FLASK_PORT", "5000"))

    # --- Database ---
    SQLALCHEMY_DATABASE_URI: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{BASE_DIR / 'database' / 'chiko.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

    # --- Redis ---
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    REDIS_ENABLED: bool = os.getenv("REDIS_ENABLED", "false").lower() == "true"

    # --- Broker ---
    BROKER_TYPE: str = os.getenv("BROKER_TYPE", "demo")

    # MT5
    MT5_PATH: str = os.getenv("MT5_PATH", "")
    MT5_LOGIN: int = int(os.getenv("MT5_LOGIN", "0"))
    MT5_PASSWORD: str = os.getenv("MT5_PASSWORD", "")
    MT5_SERVER: str = os.getenv("MT5_SERVER", "")

    # OANDA
    OANDA_ACCOUNT_ID: str = os.getenv("OANDA_ACCOUNT_ID", "")
    OANDA_ACCESS_TOKEN: str = os.getenv("OANDA_ACCESS_TOKEN", "")
    OANDA_ENVIRONMENT: str = os.getenv("OANDA_ENVIRONMENT", "practice")

    # cTrader
    CTRADER_CLIENT_ID: str = os.getenv("CTRADER_CLIENT_ID", "")
    CTRADER_CLIENT_SECRET: str = os.getenv("CTRADER_CLIENT_SECRET", "")
    CTRADER_ACCESS_TOKEN: str = os.getenv("CTRADER_ACCESS_TOKEN", "")
    CTRADER_ACCOUNT_ID: str = os.getenv("CTRADER_ACCOUNT_ID", "")

    # IBKR
    IBKR_HOST: str = os.getenv("IBKR_HOST", "127.0.0.1")
    IBKR_PORT: int = int(os.getenv("IBKR_PORT", "7497"))
    IBKR_CLIENT_ID: int = int(os.getenv("IBKR_CLIENT_ID", "1"))

    # FIX
    FIX_SENDER_COMP_ID: str = os.getenv("FIX_SENDER_COMP_ID", "")
    FIX_TARGET_COMP_ID: str = os.getenv("FIX_TARGET_COMP_ID", "")
    FIX_HOST: str = os.getenv("FIX_HOST", "")
    FIX_PORT: int = int(os.getenv("FIX_PORT", "0"))
    FIX_USERNAME: str = os.getenv("FIX_USERNAME", "")
    FIX_PASSWORD: str = os.getenv("FIX_PASSWORD", "")

    # --- AI / LLM ---
    AI_CHAT_PROVIDER: str = os.getenv("AI_CHAT_PROVIDER", "none")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    AI_MODEL_NAME: str = os.getenv("AI_MODEL_NAME", "gpt-4o-mini")

    # --- Telegram ---
    TELEGRAM_ENABLED: bool = os.getenv("TELEGRAM_ENABLED", "false").lower() == "true"
    TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "")

    # --- Trading Defaults ---
    DEFAULT_SYMBOL: str = os.getenv("DEFAULT_SYMBOL", "XAUUSD")
    DEFAULT_TIMEFRAME: str = os.getenv("DEFAULT_TIMEFRAME", "M15")
    RISK_PERCENT: float = float(os.getenv("RISK_PERCENT_PER_TRADE", "1.0"))
    MAX_DAILY_LOSS_PCT: float = float(os.getenv("MAX_DAILY_LOSS_PCT", "3.0"))
    MAX_WEEKLY_LOSS_PCT: float = float(os.getenv("MAX_WEEKLY_LOSS_PCT", "8.0"))
    MAX_DRAWDOWN_PCT: float = float(os.getenv("MAX_DRAWDOWN_PCT", "15.0"))
    MAX_OPEN_POSITIONS: int = int(os.getenv("MAX_OPEN_POSITIONS", "5"))
    MAX_TRADES_PER_DAY: int = int(os.getenv("MAX_TRADES_PER_DAY", "20"))
    MIN_CONFIDENCE: float = float(os.getenv("MIN_CONFIDENCE_THRESHOLD", "72.0"))

    # --- Logging ---
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = os.getenv("LOG_FORMAT", "json")
    LOG_DIR: Path = BASE_DIR / "logs"

    # --- Paths ---
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "data" / "models"
    CACHE_DIR: Path = BASE_DIR / "data" / "cache"
    EXPORTS_DIR: Path = BASE_DIR / "data" / "exports"

    # --- Circuit Breakers ---
    CIRCUIT_BREAKERS: dict = {
        "max_daily_loss_pct": float(os.getenv("MAX_DAILY_LOSS_PCT", "3.0")),
        "max_weekly_loss_pct": float(os.getenv("MAX_WEEKLY_LOSS_PCT", "8.0")),
        "max_monthly_loss_pct": 20.0,
        "max_drawdown_pct": float(os.getenv("MAX_DRAWDOWN_PCT", "15.0")),
        "max_open_positions": int(os.getenv("MAX_OPEN_POSITIONS", "5")),
        "max_trades_per_day": int(os.getenv("MAX_TRADES_PER_DAY", "20")),
        "max_trades_per_hour": 5,
        "min_spread_pips": 0.1,
        "max_spread_pips": 3.0,
        "max_slippage_pips": 2.0,
        "min_free_margin_pct": 20.0,
        "max_correlation_exposure": 0.7,
    }

    @classmethod
    def ensure_directories(cls) -> None:
        """Create all required directories if they don't exist."""
        for directory in [cls.LOG_DIR, cls.DATA_DIR, cls.MODELS_DIR, cls.CACHE_DIR, cls.EXPORTS_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
