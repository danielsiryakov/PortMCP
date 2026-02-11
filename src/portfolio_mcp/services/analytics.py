"""Portfolio analytics service."""

import numpy as np
from datetime import date
from scipy import stats
from pydantic import BaseModel, Field

from ..models import Portfolio, MarketData, RiskModel


class PositionAnalytics(BaseModel):
    """Analytics for a single position."""

    ticker: str
    shares: float
    cost_basis: float
    current_price: float
    market_value: float
    weight: float
    gain_loss: float
    gain_loss_percent: float
    risk_contribution: float = Field(default=0.0, description="Contribution to portfolio risk")


class PortfolioMetrics(BaseModel):
    """Comprehensive portfolio analytics."""

    # Value metrics
    total_value: float
    total_cost: float
    total_gain_loss: float
    total_gain_loss_percent: float

    # Risk metrics
    expected_return: float
    volatility: float
    sharpe_ratio: float
    var_95: float = Field(description="Value at Risk at 95% confidence")

    # Diversification metrics
    hhi: float = Field(description="Herfindahl-Hirschman Index (concentration)")
    effective_n: float = Field(description="Effective number of positions (1/HHI)")
    largest_position_weight: float
    number_of_positions: int

    # Position breakdown
    positions: list[PositionAnalytics]


class PortfolioAnalytics:
    """Service for calculating portfolio analytics."""

    def __init__(self, risk_free_rate: float = 0.04):
        self.risk_free_rate = risk_free_rate

    def calculate(
        self,
        portfolio: Portfolio,
        market_data: MarketData,
        risk_model: RiskModel | None = None,
    ) -> PortfolioMetrics:
        """Calculate comprehensive portfolio analytics.

        Args:
            portfolio: The portfolio to analyze
            market_data: Current market prices
            risk_model: Optional risk model for risk metrics

        Returns:
            PortfolioMetrics with all analytics
        """
        # Calculate position-level metrics
        position_analytics = []
        total_value = 0.0
        total_cost = 0.0

        for position in portfolio.positions:
            price = market_data.get_price(position.ticker)
            if price is None:
                price = position.cost_basis  # Fallback

            market_value = position.shares * price
            cost = position.total_cost
            gain_loss = market_value - cost
            gain_loss_pct = gain_loss / cost if cost > 0 else 0.0

            position_analytics.append(PositionAnalytics(
                ticker=position.ticker,
                shares=position.shares,
                cost_basis=position.cost_basis,
                current_price=price,
                market_value=round(market_value, 2),
                weight=0.0,  # Will update after total
                gain_loss=round(gain_loss, 2),
                gain_loss_percent=round(gain_loss_pct, 4),
            ))

            total_value += market_value
            total_cost += cost

        # Update weights
        if total_value > 0:
            for pa in position_analytics:
                pa.weight = round(pa.market_value / total_value, 4)

        # Calculate diversification metrics
        weights = np.array([pa.weight for pa in position_analytics])
        hhi = float(np.sum(weights ** 2)) if len(weights) > 0 else 1.0
        effective_n = 1.0 / hhi if hhi > 0 else 0.0
        largest_weight = float(np.max(weights)) if len(weights) > 0 else 0.0

        # Calculate risk metrics if risk model provided
        expected_return = 0.0
        volatility = 0.0
        sharpe_ratio = 0.0
        var_95 = 0.0

        if risk_model is not None and len(risk_model.tickers) > 0:
            # Build weight vector aligned with risk model
            weight_vec = np.zeros(len(risk_model.tickers))
            for pa in position_analytics:
                if pa.ticker in risk_model.tickers:
                    idx = risk_model.tickers.index(pa.ticker)
                    weight_vec[idx] = pa.weight

            # Renormalize if we have coverage
            if np.sum(weight_vec) > 0:
                weight_vec = weight_vec / np.sum(weight_vec)

                expected_return = risk_model.portfolio_return(weight_vec)
                volatility = risk_model.portfolio_volatility(weight_vec)

                if volatility > 0:
                    sharpe_ratio = (expected_return - self.risk_free_rate) / volatility

                # VaR 95% (assuming normal distribution)
                # VaR = -μ + σ * z_0.95
                z_95 = stats.norm.ppf(0.95)
                var_95 = -expected_return + volatility * z_95
                var_95 = var_95 * total_value  # Convert to dollar amount

                # Calculate risk contributions
                cov = risk_model.get_covariance_array()
                if volatility > 0:
                    marginal_contrib = cov @ weight_vec / volatility
                    risk_contributions = weight_vec * marginal_contrib
                    risk_contributions = risk_contributions / np.sum(risk_contributions)

                    for pa in position_analytics:
                        if pa.ticker in risk_model.tickers:
                            idx = risk_model.tickers.index(pa.ticker)
                            pa.risk_contribution = round(float(risk_contributions[idx]), 4)

        total_gain_loss = total_value - total_cost
        total_gain_loss_pct = total_gain_loss / total_cost if total_cost > 0 else 0.0

        return PortfolioMetrics(
            total_value=round(total_value, 2),
            total_cost=round(total_cost, 2),
            total_gain_loss=round(total_gain_loss, 2),
            total_gain_loss_percent=round(total_gain_loss_pct, 4),
            expected_return=round(expected_return, 4),
            volatility=round(volatility, 4),
            sharpe_ratio=round(sharpe_ratio, 4),
            var_95=round(var_95, 2),
            hhi=round(hhi, 4),
            effective_n=round(effective_n, 2),
            largest_position_weight=round(largest_weight, 4),
            number_of_positions=len(position_analytics),
            positions=position_analytics,
        )
