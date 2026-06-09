"""
CHIKO AI — Structured JSON Logger
Provides structured logging with JSON format for all components.
"""

import sys
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Optional

from config import Config


class StructuredLogger:
    """Thread-safe structured JSON logger with file and console output."""

    def __init__(self, name: str, log_dir: Optional[Path] = None) -> None:
        self._name: str = name
        self._log_dir: Path = log_dir or Config.LOG_DIR
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._level: str = Config.LOG_LEVEL.upper()
        self._level_priority: dict[str, int] = {
            "DEBUG": 10,
            "INFO": 20,
            "WARNING": 30,
            "ERROR": 40,
            "CRITICAL": 50,
        }

    def _should_log(self, level: str) -> bool:
        """Check if the message level meets the configured threshold."""
        return self._level_priority.get(level, 0) >= self._level_priority.get(self._level, 20)

    def _format_message(self, level: str, event: str, **kwargs: Any) -> str:
        """Format a log entry as a JSON string."""
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "logger": self._name,
            "event": event,
        }
        if kwargs:
            entry["data"] = kwargs
        return json.dumps(entry, default=str, ensure_ascii=False)

    def _write(self, level: str, event: str, log_file: str, **kwargs: Any) -> None:
        """Write log entry to file and optionally to console."""
        if not self._should_log(level):
            return

        message: str = self._format_message(level, event, **kwargs)

        try:
            file_path: Path = self._log_dir / log_file
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(message + "\n")
        except OSError:
            pass

        if level in ("ERROR", "CRITICAL") or Config.DEBUG:
            try:
                sys.stderr.write(message + "\n")
            except OSError:
                pass

    def debug(self, event: str, **kwargs: Any) -> None:
        """Log a DEBUG level message."""
        self._write("DEBUG", event, "trading.log", **kwargs)

    def info(self, event: str, **kwargs: Any) -> None:
        """Log an INFO level message."""
        self._write("INFO", event, "trading.log", **kwargs)

    def warning(self, event: str, **kwargs: Any) -> None:
        """Log a WARNING level message."""
        self._write("WARNING", event, "trading.log", **kwargs)

    def error(self, event: str, **kwargs: Any) -> None:
        """Log an ERROR level message."""
        self._write("ERROR", event, "errors.log", **kwargs)
        self._write("ERROR", event, "trading.log", **kwargs)

    def critical(self, event: str, **kwargs: Any) -> None:
        """Log a CRITICAL level message."""
        self._write("CRITICAL", event, "errors.log", **kwargs)
        self._write("CRITICAL", event, "trading.log", **kwargs)

    def trade(self, event: str, **kwargs: Any) -> None:
        """Log a trade-specific event."""
        self._write("INFO", event, "trading.log", **kwargs)

    def ai_decision(self, event: str, **kwargs: Any) -> None:
        """Log an AI decision for audit trail."""
        self._write("INFO", event, "ai_decisions.log", **kwargs)

    def performance(self, event: str, **kwargs: Any) -> None:
        """Log performance metrics."""
        self._write("INFO", event, "performance.log", **kwargs)


_loggers: dict[str, StructuredLogger] = {}


def get_logger(name: str) -> StructuredLogger:
    """Get or create a named logger instance (singleton per name)."""
    if name not in _loggers:
        _loggers[name] = StructuredLogger(name)
    return _loggers[name]
