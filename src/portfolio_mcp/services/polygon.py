"""Polygon.io market data service for real-time prices."""

import os
import httpx
from datetime import date
from typing import Optional

from ..models import MarketData


class PolygonService:
    """Service for fetching real market data from Polygon.io API."""

    BASE_URL = "https://api.polygon.io"

    def __init__(self, api_key: Optional[str] = None):
        """Initialize with API key from parameter or environment."""
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY")
        if not self.api_key:
            raise ValueError("Polygon API key required. Set POLYGON_API_KEY env var or pass api_key.")

    def get_price(self, ticker: str) -> Optional[float]:
        """Get the previous day's closing price for a single ticker."""
        ticker = ticker.upper()
        url = f"{self.BASE_URL}/v2/aggs/ticker/{ticker}/prev"

        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(url, params={"apiKey": self.api_key, "adjusted": "true"})
                response.raise_for_status()
                data = response.json()

                if data.get("status") == "OK" and data.get("results"):
                    return float(data["results"][0]["c"])  # closing price
                return None
        except Exception:
            return None

    def get_prices(self, tickers: list[str]) -> dict[str, float]:
        """Get prices for multiple tickers using the snapshot endpoint."""
        if not tickers:
            return {}

        tickers = [t.upper() for t in tickers]
        ticker_str = ",".join(tickers)
        url = f"{self.BASE_URL}/v2/snapshot/locale/us/markets/stocks/tickers"

        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.get(
                    url,
                    params={"apiKey": self.api_key, "tickers": ticker_str}
                )
                response.raise_for_status()
                data = response.json()

                prices = {}
                if data.get("status") == "OK" and data.get("tickers"):
                    for item in data["tickers"]:
                        ticker = item.get("ticker")
                        # Use day close, or prevDay close, or last trade price
                        if item.get("day", {}).get("c"):
                            prices[ticker] = float(item["day"]["c"])
                        elif item.get("prevDay", {}).get("c"):
                            prices[ticker] = float(item["prevDay"]["c"])
                        elif item.get("lastTrade", {}).get("p"):
                            prices[ticker] = float(item["lastTrade"]["p"])

                # Fall back to individual requests for missing tickers
                missing = set(tickers) - set(prices.keys())
                for ticker in missing:
                    price = self.get_price(ticker)
                    if price is not None:
                        prices[ticker] = price

                return prices
        except Exception:
            # Fall back to individual requests
            prices = {}
            for ticker in tickers:
                price = self.get_price(ticker)
                if price is not None:
                    prices[ticker] = price
            return prices

    def get_market_data(self, tickers: list[str]) -> MarketData:
        """Get MarketData object with prices for tickers."""
        prices = self.get_prices(tickers)
        return MarketData(prices=prices, as_of_date=date.today())
