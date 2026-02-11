"""Portfolio and position models."""

from datetime import date
from pydantic import BaseModel, Field


class Position(BaseModel):
    """A single position in a portfolio."""

    ticker: str = Field(..., description="Stock ticker symbol")
    shares: float = Field(..., description="Number of shares held")
    cost_basis: float = Field(..., description="Cost basis per share")
    purchase_date: date = Field(..., description="Date of purchase")

    @property
    def total_cost(self) -> float:
        """Total cost basis for the position."""
        return self.shares * self.cost_basis


class Portfolio(BaseModel):
    """A collection of positions."""

    positions: list[Position] = Field(default_factory=list, description="List of positions")
    name: str = Field(default="My Portfolio", description="Portfolio name")

    @property
    def tickers(self) -> list[str]:
        """List of unique tickers in the portfolio."""
        return list(set(p.ticker for p in self.positions))

    def get_position(self, ticker: str) -> Position | None:
        """Get position by ticker."""
        for p in self.positions:
            if p.ticker == ticker:
                return p
        return None

    def total_shares(self, ticker: str) -> float:
        """Get total shares for a ticker (may have multiple lots)."""
        return sum(p.shares for p in self.positions if p.ticker == ticker)


class MarketData(BaseModel):
    """Current market prices for tickers."""

    prices: dict[str, float] = Field(..., description="Ticker to current price mapping")
    as_of_date: date = Field(default_factory=date.today, description="Price date")

    def get_price(self, ticker: str) -> float | None:
        """Get price for a ticker."""
        return self.prices.get(ticker)
