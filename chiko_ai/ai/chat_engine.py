"""
CHIKO AI — Chat Engine
AI assistant with trading context awareness.
Supports OpenAI, Anthropic, or rule-based fallback.
"""

import json
import threading
from datetime import datetime, timezone
from typing import Optional, Any

from core.logger_system import get_logger
from config import Config

logger = get_logger("chat_engine")

MAX_HISTORY_LENGTH: int = 50
SYSTEM_PROMPT_TEMPLATE: str = """You are CHIKO AI, an autonomous trading assistant for forex and commodities.
You help traders understand market conditions, explain AI decisions, and provide trading insights.

Current Market Context:
{market_context}

Active Positions:
{positions}

Recent AI Decisions:
{recent_decisions}

Performance Summary:
{performance}

Current Session: {session}
Current Time (UTC): {current_time}

Rules:
- Always be concise and data-driven
- Reference specific numbers and indicators
- Explain AI reasoning when asked
- Never give financial advice — only explain what the system is doing
- Use trading terminology appropriately
"""


class ChatEngine:
    """AI chat assistant with real-time trading context."""

    def __init__(self) -> None:
        self._provider: str = Config.AI_CHAT_PROVIDER
        self._history: list[dict[str, str]] = []
        self._lock: threading.Lock = threading.Lock()
        self._context: dict[str, Any] = {
            "market_context": "No data available",
            "positions": "No open positions",
            "recent_decisions": "No recent decisions",
            "performance": "No performance data",
            "session": "UNKNOWN",
            "current_time": datetime.now(timezone.utc).isoformat(),
        }

    def update_context(
        self,
        market_context: Optional[str] = None,
        positions: Optional[str] = None,
        recent_decisions: Optional[str] = None,
        performance: Optional[str] = None,
        session: Optional[str] = None,
    ) -> None:
        """Update the trading context for the AI assistant."""
        with self._lock:
            if market_context is not None:
                self._context["market_context"] = market_context
            if positions is not None:
                self._context["positions"] = positions
            if recent_decisions is not None:
                self._context["recent_decisions"] = recent_decisions
            if performance is not None:
                self._context["performance"] = performance
            if session is not None:
                self._context["session"] = session
            self._context["current_time"] = datetime.now(timezone.utc).isoformat()

    def _build_system_prompt(self) -> str:
        """Build the system prompt with current context."""
        with self._lock:
            return SYSTEM_PROMPT_TEMPLATE.format(**self._context)

    async def chat(self, user_message: str) -> str:
        """
        Process a user message and return AI response.

        Args:
            user_message: The user's chat message.

        Returns:
            AI assistant response string.
        """
        with self._lock:
            self._history.append({"role": "user", "content": user_message})
            if len(self._history) > MAX_HISTORY_LENGTH:
                self._history = self._history[-MAX_HISTORY_LENGTH:]

        try:
            if self._provider == "openai":
                response: str = await self._chat_openai(user_message)
            elif self._provider == "anthropic":
                response = await self._chat_anthropic(user_message)
            else:
                response = self._chat_rule_based(user_message)
        except Exception as exc:
            logger.error("chat_error", provider=self._provider, error=str(exc))
            response = self._chat_rule_based(user_message)

        with self._lock:
            self._history.append({"role": "assistant", "content": response})

        logger.info("chat_response", provider=self._provider, message_length=len(response))
        return response

    async def _chat_openai(self, user_message: str) -> str:
        """Send chat to OpenAI API."""
        import httpx

        messages: list[dict] = [
            {"role": "system", "content": self._build_system_prompt()},
        ]
        with self._lock:
            messages.extend(self._history[-10:])

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {Config.OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": Config.AI_MODEL_NAME,
                    "messages": messages,
                    "max_tokens": 500,
                    "temperature": 0.7,
                },
            )

            if response.status_code == 200:
                data: dict = response.json()
                return data["choices"][0]["message"]["content"]
            else:
                logger.error("openai_api_error", status=response.status_code, body=response.text[:200])
                return self._chat_rule_based(user_message)

    async def _chat_anthropic(self, user_message: str) -> str:
        """Send chat to Anthropic Claude API."""
        import httpx

        messages: list[dict] = []
        with self._lock:
            messages.extend(self._history[-10:])

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": Config.ANTHROPIC_API_KEY,
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": "claude-3-haiku-20240307",
                    "max_tokens": 500,
                    "system": self._build_system_prompt(),
                    "messages": messages,
                },
            )

            if response.status_code == 200:
                data: dict = response.json()
                return data["content"][0]["text"]
            else:
                logger.error("anthropic_api_error", status=response.status_code, body=response.text[:200])
                return self._chat_rule_based(user_message)

    def _chat_rule_based(self, user_message: str) -> str:
        """Rule-based fallback responses when no LLM API is available."""
        msg: str = user_message.lower().strip()

        with self._lock:
            ctx = dict(self._context)

        if any(w in msg for w in ["kenapa", "why", "alasan", "reason"]):
            if any(w in msg for w in ["buy", "beli", "long"]):
                return (
                    f"📊 Signal BUY terakhir didasarkan pada:\n"
                    f"• Kondisi market: {ctx['market_context']}\n"
                    f"• Session aktif: {ctx['session']}\n"
                    f"• AI mendeteksi momentum bullish dari kombinasi indikator teknikal "
                    f"(RSI, MACD, EMA alignment) dan konfirmasi dari ML ensemble model."
                )
            if any(w in msg for w in ["sell", "jual", "short"]):
                return (
                    f"📊 Signal SELL terakhir didasarkan pada:\n"
                    f"• Kondisi market: {ctx['market_context']}\n"
                    f"• Session aktif: {ctx['session']}\n"
                    f"• AI mendeteksi momentum bearish dari divergence RSI, "
                    f"MACD crossover negatif, dan tekanan jual pada volume."
                )

        if any(w in msg for w in ["kondisi", "condition", "market", "pasar"]):
            return (
                f"📈 Kondisi Market Saat Ini:\n"
                f"• {ctx['market_context']}\n"
                f"• Session: {ctx['session']}\n"
                f"• Posisi aktif: {ctx['positions']}\n"
                f"• Waktu UTC: {ctx['current_time']}"
            )

        if any(w in msg for w in ["winrate", "performa", "performance", "statistik", "stats"]):
            return f"📊 Performance Summary:\n{ctx['performance']}"

        if any(w in msg for w in ["session", "sesi"]):
            return (
                f"🕐 Session Trading:\n"
                f"• Session aktif: {ctx['session']}\n"
                f"• Sydney: 21:00-06:00 UTC\n"
                f"• Asian: 00:00-09:00 UTC\n"
                f"• London: 07:00-16:00 UTC\n"
                f"• New York: 12:00-21:00 UTC\n"
                f"• Overlap (LN+NY): 12:00-16:00 UTC"
            )

        if any(w in msg for w in ["news", "berita", "kalender"]):
            return (
                f"📰 News & Calendar:\n"
                f"• Cek panel News Feed di dashboard untuk event terbaru.\n"
                f"• AI secara otomatis memonitor news high impact dan akan pause trading "
                f"15 menit sebelum news besar."
            )

        if any(w in msg for w in ["sl", "stop loss", "stoploss"]):
            return (
                f"🛡️ Stop Loss dihitung berdasarkan:\n"
                f"• ATR (Average True Range) × 1.5 untuk SL\n"
                f"• ATR × 3.0 untuk TP (Risk:Reward = 1:2)\n"
                f"• Disesuaikan dengan volatility regime saat ini\n"
                f"• Session risk multiplier juga diperhitungkan"
            )

        if any(w in msg for w in ["posisi", "position", "open"]):
            return f"📋 Posisi Aktif:\n{ctx['positions']}"

        if any(w in msg for w in ["halo", "hello", "hi", "hai"]):
            return (
                f"👋 Halo! Saya CHIKO AI, asisten trading Anda.\n"
                f"Session saat ini: {ctx['session']}\n"
                f"Tanyakan apa saja tentang market, posisi, atau strategi trading."
            )

        return (
            f"🤖 CHIKO AI siap membantu. Anda bisa bertanya tentang:\n"
            f"• Kondisi market saat ini\n"
            f"• Alasan entry BUY/SELL\n"
            f"• Performance dan winrate\n"
            f"• Session trading aktif\n"
            f"• News dan kalender ekonomi\n"
            f"• Penjelasan Stop Loss/Take Profit\n\n"
            f"Session: {ctx['session']} | {ctx['current_time']}"
        )

    def clear_history(self) -> None:
        """Clear chat history."""
        with self._lock:
            self._history.clear()
        logger.info("chat_history_cleared")

    def get_history(self) -> list[dict[str, str]]:
        """Get chat history."""
        with self._lock:
            return list(self._history)
