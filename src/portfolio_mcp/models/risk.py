"""Risk model data structures."""

from pydantic import BaseModel, Field
import numpy as np


class RiskModel(BaseModel):
    """Risk model containing expected returns and covariance matrix."""

    tickers: list[str] = Field(..., description="Ordered list of tickers")
    expected_returns: list[float] = Field(..., description="Expected annual returns per ticker")
    covariance_matrix: list[list[float]] = Field(..., description="Covariance matrix (annual)")

    model_config = {"arbitrary_types_allowed": True}

    def get_expected_return(self, ticker: str) -> float | None:
        """Get expected return for a ticker."""
        if ticker in self.tickers:
            idx = self.tickers.index(ticker)
            return self.expected_returns[idx]
        return None

    def get_returns_array(self) -> np.ndarray:
        """Get expected returns as numpy array."""
        return np.array(self.expected_returns)

    def get_covariance_array(self) -> np.ndarray:
        """Get covariance matrix as numpy array."""
        return np.array(self.covariance_matrix)

    def portfolio_return(self, weights: np.ndarray) -> float:
        """Calculate portfolio expected return."""
        return float(np.dot(weights, self.expected_returns))

    def portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility (standard deviation)."""
        cov = self.get_covariance_array()
        variance = np.dot(weights.T, np.dot(cov, weights))
        return float(np.sqrt(variance))
