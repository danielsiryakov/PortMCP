"""Mock data generation for testing and demos."""

import numpy as np
from datetime import date

# Sector mappings for common tickers
SECTOR_MAP: dict[str, str] = {
    # Technology
    "AAPL": "technology",
    "MSFT": "technology",
    "GOOGL": "technology",
    "GOOG": "technology",
    "META": "technology",
    "NVDA": "technology",
    "AMD": "technology",
    "INTC": "technology",
    "CRM": "technology",
    "ORCL": "technology",
    "ADBE": "technology",
    "CSCO": "technology",
    # Finance
    "JPM": "finance",
    "BAC": "finance",
    "WFC": "finance",
    "GS": "finance",
    "MS": "finance",
    "C": "finance",
    "BLK": "finance",
    "SCHW": "finance",
    "V": "finance",
    "MA": "finance",
    # Healthcare
    "JNJ": "healthcare",
    "UNH": "healthcare",
    "PFE": "healthcare",
    "MRK": "healthcare",
    "ABBV": "healthcare",
    "LLY": "healthcare",
    "TMO": "healthcare",
    "ABT": "healthcare",
    # Consumer
    "AMZN": "consumer",
    "TSLA": "consumer",
    "HD": "consumer",
    "NKE": "consumer",
    "MCD": "consumer",
    "SBUX": "consumer",
    "TGT": "consumer",
    "COST": "consumer",
    "WMT": "consumer",
    # Energy
    "XOM": "energy",
    "CVX": "energy",
    "COP": "energy",
    "SLB": "energy",
    "EOG": "energy",
    # Industrials
    "CAT": "industrials",
    "BA": "industrials",
    "GE": "industrials",
    "HON": "industrials",
    "UPS": "industrials",
    "RTX": "industrials",
    # Utilities
    "NEE": "utilities",
    "DUK": "utilities",
    "SO": "utilities",
    "D": "utilities",
    # Real Estate
    "AMT": "real_estate",
    "PLD": "real_estate",
    "SPG": "real_estate",
    # Materials
    "LIN": "materials",
    "APD": "materials",
    "DD": "materials",
    # Communications
    "VZ": "communications",
    "T": "communications",
    "TMUS": "communications",
    "NFLX": "communications",
    "DIS": "communications",
}

# Sector expected returns (annual)
SECTOR_RETURNS: dict[str, float] = {
    "technology": 0.12,
    "finance": 0.08,
    "healthcare": 0.09,
    "consumer": 0.10,
    "energy": 0.07,
    "industrials": 0.08,
    "utilities": 0.05,
    "real_estate": 0.06,
    "materials": 0.07,
    "communications": 0.08,
    "unknown": 0.08,
}

# Sector volatilities (annual)
SECTOR_VOLATILITIES: dict[str, float] = {
    "technology": 0.28,
    "finance": 0.22,
    "healthcare": 0.20,
    "consumer": 0.24,
    "energy": 0.30,
    "industrials": 0.22,
    "utilities": 0.15,
    "real_estate": 0.20,
    "materials": 0.25,
    "communications": 0.25,
    "unknown": 0.25,
}

# Base prices for common tickers
BASE_PRICES: dict[str, float] = {
    "AAPL": 175.0,
    "MSFT": 380.0,
    "GOOGL": 140.0,
    "GOOG": 142.0,
    "META": 350.0,
    "NVDA": 480.0,
    "AMD": 120.0,
    "INTC": 42.0,
    "CRM": 260.0,
    "ORCL": 115.0,
    "ADBE": 520.0,
    "CSCO": 52.0,
    "JPM": 170.0,
    "BAC": 32.0,
    "WFC": 45.0,
    "GS": 380.0,
    "MS": 88.0,
    "C": 52.0,
    "BLK": 780.0,
    "SCHW": 65.0,
    "V": 275.0,
    "MA": 430.0,
    "JNJ": 155.0,
    "UNH": 520.0,
    "PFE": 28.0,
    "MRK": 115.0,
    "ABBV": 165.0,
    "LLY": 580.0,
    "TMO": 530.0,
    "ABT": 105.0,
    "AMZN": 155.0,
    "TSLA": 240.0,
    "HD": 340.0,
    "NKE": 98.0,
    "MCD": 280.0,
    "SBUX": 95.0,
    "TGT": 140.0,
    "COST": 580.0,
    "WMT": 165.0,
    "XOM": 105.0,
    "CVX": 150.0,
    "COP": 115.0,
    "SLB": 48.0,
    "EOG": 120.0,
    "CAT": 280.0,
    "BA": 210.0,
    "GE": 125.0,
    "HON": 200.0,
    "UPS": 145.0,
    "RTX": 95.0,
    "NEE": 72.0,
    "DUK": 98.0,
    "SO": 70.0,
    "D": 48.0,
    "AMT": 195.0,
    "PLD": 125.0,
    "SPG": 145.0,
    "LIN": 420.0,
    "APD": 280.0,
    "DD": 75.0,
    "VZ": 38.0,
    "T": 17.0,
    "TMUS": 165.0,
    "NFLX": 480.0,
    "DIS": 95.0,
}


class MockDataGenerator:
    """Generates mock market data with seeded randomness for reproducibility."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def get_sector(self, ticker: str) -> str:
        """Get sector for a ticker."""
        return SECTOR_MAP.get(ticker.upper(), "unknown")

    def generate_price(self, ticker: str) -> float:
        """Generate a current price for a ticker with some random variation."""
        ticker = ticker.upper()
        base_price = BASE_PRICES.get(ticker)

        if base_price is None:
            # Generate a deterministic base price for unknown tickers
            ticker_hash = sum(ord(c) for c in ticker)
            self.rng = np.random.default_rng(self.seed + ticker_hash)
            base_price = self.rng.uniform(20, 500)

        # Add some random variation (-10% to +10%)
        ticker_hash = sum(ord(c) for c in ticker)
        self.rng = np.random.default_rng(self.seed + ticker_hash)
        variation = self.rng.uniform(-0.10, 0.10)

        return round(base_price * (1 + variation), 2)

    def generate_prices(self, tickers: list[str]) -> dict[str, float]:
        """Generate current prices for multiple tickers."""
        return {ticker: self.generate_price(ticker) for ticker in tickers}

    def generate_expected_return(self, ticker: str) -> float:
        """Generate expected annual return for a ticker."""
        sector = self.get_sector(ticker)
        base_return = SECTOR_RETURNS.get(sector, 0.08)

        # Add stock-specific variation
        ticker_hash = sum(ord(c) for c in ticker)
        self.rng = np.random.default_rng(self.seed + ticker_hash + 1000)
        variation = self.rng.uniform(-0.03, 0.03)

        return base_return + variation

    def generate_volatility(self, ticker: str) -> float:
        """Generate annual volatility for a ticker."""
        sector = self.get_sector(ticker)
        base_vol = SECTOR_VOLATILITIES.get(sector, 0.25)

        # Add stock-specific variation
        ticker_hash = sum(ord(c) for c in ticker)
        self.rng = np.random.default_rng(self.seed + ticker_hash + 2000)
        variation = self.rng.uniform(-0.05, 0.05)

        return max(0.10, base_vol + variation)  # Floor at 10%
