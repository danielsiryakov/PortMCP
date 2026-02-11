"""Optimization result models."""

from pydantic import BaseModel, Field


class OptimizationResult(BaseModel):
    """Result of portfolio optimization."""

    objective: str = Field(..., description="Optimization objective used")
    weights: dict[str, float] = Field(..., description="Optimal weights per ticker")
    expected_return: float = Field(..., description="Expected annual return")
    volatility: float = Field(..., description="Expected annual volatility")
    sharpe_ratio: float = Field(..., description="Sharpe ratio (assuming risk-free rate)")
    success: bool = Field(..., description="Whether optimization succeeded")
    message: str = Field(default="", description="Optimization message or error")


class Trade(BaseModel):
    """A single trade to execute."""

    ticker: str = Field(..., description="Stock ticker")
    action: str = Field(..., description="BUY or SELL")
    shares: float = Field(..., description="Number of shares")
    current_weight: float = Field(..., description="Current portfolio weight")
    target_weight: float = Field(..., description="Target portfolio weight")
    weight_change: float = Field(..., description="Change in weight")


class RebalancingPlan(BaseModel):
    """Plan for rebalancing a portfolio."""

    trades: list[Trade] = Field(..., description="List of trades to execute")
    total_buy_value: float = Field(..., description="Total value of buys")
    total_sell_value: float = Field(..., description="Total value of sells")
    turnover: float = Field(..., description="Portfolio turnover (sum of absolute weight changes / 2)")


class TaxLot(BaseModel):
    """A tax lot identified for harvesting."""

    ticker: str = Field(..., description="Stock ticker")
    shares: float = Field(..., description="Number of shares in lot")
    cost_basis: float = Field(..., description="Cost basis per share")
    current_price: float = Field(..., description="Current market price")
    loss_amount: float = Field(..., description="Total loss amount")
    loss_percent: float = Field(..., description="Loss percentage")
    holding_period_days: int = Field(..., description="Days held")
    is_short_term: bool = Field(..., description="True if short-term (< 365 days)")
    wash_sale_risk: bool = Field(..., description="True if wash sale risk exists")


class TaxLossHarvestingResult(BaseModel):
    """Result of tax loss harvesting analysis."""

    harvest_candidates: list[TaxLot] = Field(..., description="Lots available for harvesting")
    total_harvestable_loss: float = Field(..., description="Total loss available")
    short_term_loss: float = Field(..., description="Short-term loss (taxed as income)")
    long_term_loss: float = Field(..., description="Long-term loss (taxed at capital gains rate)")
    estimated_tax_savings: float = Field(..., description="Estimated tax savings")
    wash_sale_warnings: list[str] = Field(default_factory=list, description="Wash sale warnings")
