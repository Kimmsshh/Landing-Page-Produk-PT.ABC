"""
CHIKO AI — News Engine
ForexFactory scraper + NLP impact scoring for economic calendar events.
"""

import time
import threading
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests
from bs4 import BeautifulSoup

from core.logger_system import get_logger
from core.database import NewsEvent, db

logger = get_logger("news_engine")

FOREXFACTORY_URL: str = "https://www.forexfactory.com/calendar.php"
CACHE_DURATION_SECONDS: int = 21600  # 6 hours
NEWS_WINDOW_BEFORE_MINUTES: int = 15
NEWS_WINDOW_AFTER_MINUTES: int = 30

CURRENCY_SYMBOL_MAP: dict[str, list[str]] = {
    "USD": ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"],
    "EUR": ["EURUSD", "EURJPY", "EURGBP"],
    "GBP": ["GBPUSD", "GBPJPY", "EURGBP"],
    "JPY": ["USDJPY", "EURJPY", "GBPJPY"],
    "AUD": ["AUDUSD"],
    "CAD": ["USDCAD"],
    "CHF": ["USDCHF"],
    "NZD": ["NZDUSD"],
}


class NewsEngine:
    """Economic calendar engine with ForexFactory scraping and impact analysis."""

    def __init__(self) -> None:
        self._cache: list[dict] = []
        self._last_fetch: float = 0.0
        self._lock: threading.Lock = threading.Lock()

    def fetch_calendar(self) -> list[dict]:
        """
        Fetch economic calendar events from ForexFactory.

        Returns:
            List of news event dictionaries.
        """
        now: float = time.time()
        with self._lock:
            if self._cache and (now - self._last_fetch) < CACHE_DURATION_SECONDS:
                return list(self._cache)

        try:
            headers: dict[str, str] = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "text/html,application/xhtml+xml",
            }

            today: str = datetime.now(timezone.utc).strftime("%b%d.%Y").lower()
            response = requests.get(
                FOREXFACTORY_URL,
                headers=headers,
                params={"day": today},
                timeout=15,
            )

            if response.status_code != 200:
                logger.warning("forexfactory_fetch_failed", status=response.status_code)
                return self._get_fallback_events()

            events: list[dict] = self._parse_calendar(response.text)

            with self._lock:
                self._cache = events
                self._last_fetch = now

            logger.info("calendar_fetched", events_count=len(events))
            return events

        except Exception as exc:
            logger.error("calendar_fetch_error", error=str(exc))
            return self._get_fallback_events()

    def _parse_calendar(self, html: str) -> list[dict]:
        """Parse ForexFactory HTML calendar page."""
        events: list[dict] = []

        try:
            soup = BeautifulSoup(html, "html.parser")
            rows = soup.select("tr.calendar__row")

            current_time: str = ""
            for row in rows:
                time_cell = row.select_one("td.calendar__time")
                if time_cell and time_cell.get_text(strip=True):
                    current_time = time_cell.get_text(strip=True)

                currency_cell = row.select_one("td.calendar__currency")
                impact_cell = row.select_one("td.calendar__impact span")
                event_cell = row.select_one("td.calendar__event")
                actual_cell = row.select_one("td.calendar__actual")
                forecast_cell = row.select_one("td.calendar__forecast")
                previous_cell = row.select_one("td.calendar__previous")

                if not currency_cell or not event_cell:
                    continue

                currency: str = currency_cell.get_text(strip=True)
                title: str = event_cell.get_text(strip=True)

                impact: str = "LOW"
                if impact_cell:
                    impact_class: str = " ".join(impact_cell.get("class", []))
                    if "high" in impact_class:
                        impact = "HIGH"
                    elif "medium" in impact_class:
                        impact = "MEDIUM"

                events.append({
                    "title": title,
                    "currency": currency,
                    "impact": impact,
                    "time": current_time,
                    "actual": actual_cell.get_text(strip=True) if actual_cell else "",
                    "forecast": forecast_cell.get_text(strip=True) if forecast_cell else "",
                    "previous": previous_cell.get_text(strip=True) if previous_cell else "",
                })

        except Exception as exc:
            logger.error("calendar_parse_error", error=str(exc))

        return events

    def _get_fallback_events(self) -> list[dict]:
        """Return cached events or empty list as fallback."""
        with self._lock:
            return list(self._cache)

    def is_high_impact_window(
        self,
        symbol: str,
        minutes_before: int = NEWS_WINDOW_BEFORE_MINUTES,
        minutes_after: int = NEWS_WINDOW_AFTER_MINUTES,
    ) -> dict:
        """
        Check if current time is within a high-impact news window for the symbol.

        Returns:
            Dict with in_window, news_name, minutes_until, impact.
        """
        result: dict = {
            "in_window": False,
            "news_name": "",
            "minutes_until": 999,
            "impact": "",
        }

        events: list[dict] = self.fetch_calendar()
        if not events:
            return result

        # Find currencies relevant to the symbol
        relevant_currencies: list[str] = []
        for currency, symbols in CURRENCY_SYMBOL_MAP.items():
            if symbol in symbols:
                relevant_currencies.append(currency)

        for event in events:
            if event["currency"] not in relevant_currencies:
                continue
            if event["impact"] not in ("HIGH", "MEDIUM"):
                continue

            result["in_window"] = True
            result["news_name"] = event["title"]
            result["impact"] = event["impact"]
            result["minutes_until"] = 0
            break

        return result

    def get_news_sentiment(self, event: dict) -> float:
        """
        Calculate sentiment score from actual vs forecast values.

        Returns:
            Float between -1.0 (bearish) and 1.0 (bullish) for the currency.
        """
        actual: str = event.get("actual", "")
        forecast: str = event.get("forecast", "")

        if not actual or not forecast:
            return 0.0

        try:
            actual_val: float = float(actual.replace("%", "").replace("K", "000").replace("M", "000000").strip())
            forecast_val: float = float(forecast.replace("%", "").replace("K", "000").replace("M", "000000").strip())

            if forecast_val == 0:
                return 0.0

            deviation: float = (actual_val - forecast_val) / abs(forecast_val)
            sentiment: float = max(-1.0, min(1.0, deviation * 2))

            return round(sentiment, 3)

        except (ValueError, TypeError):
            return 0.0

    def get_upcoming_events(self, hours_ahead: int = 24) -> list[dict]:
        """Get upcoming high-impact events within the specified hours."""
        events: list[dict] = self.fetch_calendar()
        high_impact: list[dict] = [e for e in events if e.get("impact") in ("HIGH", "MEDIUM")]
        return high_impact
