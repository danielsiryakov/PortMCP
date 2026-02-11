"""Portfolio Management MCP Server with HTTP/SSE transport."""

import os
from datetime import date
from fastmcp import FastMCP
from pydantic import BaseModel, Field

from .models import Portfolio, Position, MarketData, RiskModel
from .models.optimization import OptimizationResult, RebalancingPlan, TaxLossHarvestingResult
from .services import RiskModelService, PortfolioOptimizer, TaxLossHarvester, PortfolioAnalytics, PolygonService
from .services.analytics import PortfolioMetrics
from .utils.mock_data import MockDataGenerator


# Initialize FastMCP server
mcp = FastMCP("Portfolio Management")

# Initialize services
mock_data = MockDataGenerator(seed=42)
risk_service = RiskModelService(seed=42)
optimizer = PortfolioOptimizer(risk_free_rate=0.04)
tax_harvester = TaxLossHarvester()
analytics_service = PortfolioAnalytics(risk_free_rate=0.04)

# Initialize Polygon service if API key is available
POLYGON_API_KEY = os.environ.get("POLYGON_API_KEY")
polygon_service: PolygonService | None = None
if POLYGON_API_KEY:
    try:
        polygon_service = PolygonService(api_key=POLYGON_API_KEY)
    except Exception:
        polygon_service = None


def _get_prices(tickers: list[str]) -> dict[str, float]:
    """Get prices from Polygon (real) or fall back to mock data."""
    tickers = [t.upper() for t in tickers]

    if polygon_service:
        try:
            prices = polygon_service.get_prices(tickers)
            # Fill in any missing tickers with mock data
            missing = set(tickers) - set(prices.keys())
            if missing:
                mock_prices = mock_data.generate_prices(list(missing))
                prices.update(mock_prices)
            return prices
        except Exception:
            pass

    # Fall back to mock data
    return mock_data.generate_prices(tickers)


# ============================================================================
# Input Models
# ============================================================================

class PositionInput(BaseModel):
    """Input for creating a position."""
    ticker: str = Field(..., description="Stock ticker symbol (e.g., 'AAPL')")
    shares: float = Field(..., description="Number of shares")
    cost_basis: float = Field(..., description="Cost basis per share")
    purchase_date: str = Field(..., description="Purchase date (YYYY-MM-DD)")


class PortfolioInput(BaseModel):
    """Input for creating a portfolio."""
    positions: list[PositionInput] = Field(..., description="List of positions")
    name: str = Field(default="My Portfolio", description="Portfolio name")


# ============================================================================
# Helper Functions
# ============================================================================

def _cov_to_corr(cov: list[list[float]]) -> list[list[float]]:
    """Convert covariance matrix to correlation matrix."""
    import numpy as np
    cov_arr = np.array(cov)
    vol = np.sqrt(np.diag(cov_arr))
    corr = cov_arr / np.outer(vol, vol)
    return [[round(c, 4) for c in row] for row in corr.tolist()]


def _parse_positions(positions: list[PositionInput]) -> list[Position]:
    """Parse position inputs into Position objects."""
    parsed = []
    for p in positions:
        parsed.append(Position(
            ticker=p.ticker.upper(),
            shares=p.shares,
            cost_basis=p.cost_basis,
            purchase_date=date.fromisoformat(p.purchase_date)
        ))
    return parsed


# ============================================================================
# Core Business Logic Functions
# ============================================================================

def _create_portfolio(positions: list[PositionInput], name: str = "My Portfolio") -> dict:
    """Create a portfolio from a list of positions."""
    parsed_positions = _parse_positions(positions)
    portfolio = Portfolio(positions=parsed_positions, name=name)

    return {
        "name": portfolio.name,
        "positions": [
            {
                "ticker": p.ticker,
                "shares": p.shares,
                "cost_basis": p.cost_basis,
                "purchase_date": p.purchase_date.isoformat(),
                "total_cost": p.total_cost
            }
            for p in portfolio.positions
        ],
        "tickers": portfolio.tickers,
        "position_count": len(portfolio.positions)
    }


def _get_market_data(tickers: list[str]) -> dict:
    """Get current market prices for a list of tickers."""
    tickers = [t.upper() for t in tickers]
    prices = _get_prices(tickers)

    return {
        "prices": prices,
        "as_of_date": date.today().isoformat(),
        "ticker_count": len(prices),
        "source": "polygon" if polygon_service else "mock"
    }


def _generate_risk_model(tickers: list[str]) -> dict:
    """Generate a risk model with expected returns and covariance matrix."""
    tickers = [t.upper() for t in tickers]
    risk_model = risk_service.generate_risk_model(tickers)

    return {
        "tickers": risk_model.tickers,
        "expected_returns": {
            t: round(r, 4) for t, r in zip(risk_model.tickers, risk_model.expected_returns)
        },
        "volatilities": {
            t: round(risk_model.get_covariance_array()[i, i] ** 0.5, 4)
            for i, t in enumerate(risk_model.tickers)
        },
        "covariance_matrix": [
            [round(c, 6) for c in row] for row in risk_model.covariance_matrix
        ],
        "correlation_matrix": _cov_to_corr(risk_model.covariance_matrix)
    }


def _optimize_portfolio(
    tickers: list[str],
    objective: str = "max_sharpe",
    target_value: float | None = None,
    long_only: bool = True,
    risk_free_rate: float = 0.04,
) -> dict:
    """Optimize portfolio weights using mean-variance optimization."""
    tickers = [t.upper() for t in tickers]
    risk_model = risk_service.generate_risk_model(tickers)

    opt = PortfolioOptimizer(risk_free_rate=risk_free_rate)
    result = opt.optimize(
        risk_model=risk_model,
        objective=objective,  # type: ignore
        target_value=target_value,
        long_only=long_only,
    )

    return {
        "objective": result.objective,
        "success": result.success,
        "message": result.message,
        "weights": {k: round(v, 4) for k, v in result.weights.items()},
        "expected_return": round(result.expected_return, 4),
        "volatility": round(result.volatility, 4),
        "sharpe_ratio": round(result.sharpe_ratio, 4),
        "metrics": {
            "expected_return_pct": f"{result.expected_return * 100:.2f}%",
            "volatility_pct": f"{result.volatility * 100:.2f}%",
        }
    }


def _compare_optimizations(
    tickers: list[str],
    long_only: bool = True,
    risk_free_rate: float = 0.04,
) -> dict:
    """Compare different optimization objectives for the same set of tickers."""
    tickers = [t.upper() for t in tickers]
    risk_model = risk_service.generate_risk_model(tickers)

    opt = PortfolioOptimizer(risk_free_rate=risk_free_rate)
    results = opt.compare_all_objectives(risk_model, long_only=long_only)

    frontier = opt.generate_efficient_frontier(risk_model, n_points=10, long_only=long_only)

    comparison = {}
    for obj, result in results.items():
        comparison[obj] = {
            "weights": {k: round(v, 4) for k, v in result.weights.items()},
            "expected_return": round(result.expected_return, 4),
            "volatility": round(result.volatility, 4),
            "sharpe_ratio": round(result.sharpe_ratio, 4),
        }

    frontier_points = [
        {
            "expected_return": round(r.expected_return, 4),
            "volatility": round(r.volatility, 4),
            "sharpe_ratio": round(r.sharpe_ratio, 4),
        }
        for r in frontier
    ]

    return {
        "comparison": comparison,
        "efficient_frontier": frontier_points,
        "recommendation": "max_sharpe" if results["max_sharpe"].success else "min_risk"
    }


def _get_rebalancing_trades(
    current_weights: dict[str, float],
    target_weights: dict[str, float],
    portfolio_value: float,
    tickers: list[str] | None = None,
) -> dict:
    """Calculate trades needed to rebalance from current to target weights."""
    current_weights = {k.upper(): v for k, v in current_weights.items()}
    target_weights = {k.upper(): v for k, v in target_weights.items()}

    all_tickers = list(set(current_weights.keys()) | set(target_weights.keys()))
    if tickers:
        all_tickers = list(set(all_tickers) | set(t.upper() for t in tickers))

    prices = _get_prices(all_tickers)

    plan = optimizer.calculate_rebalancing_trades(
        current_weights=current_weights,
        target_weights=target_weights,
        portfolio_value=portfolio_value,
        prices=prices,
    )

    return {
        "trades": [
            {
                "ticker": t.ticker,
                "action": t.action,
                "shares": round(t.shares, 2),
                "current_weight": t.current_weight,
                "target_weight": t.target_weight,
                "weight_change": t.weight_change,
                "estimated_value": round(t.shares * prices.get(t.ticker, 100), 2)
            }
            for t in plan.trades
        ],
        "summary": {
            "total_buy_value": plan.total_buy_value,
            "total_sell_value": plan.total_sell_value,
            "turnover": plan.turnover,
            "trade_count": len(plan.trades)
        }
    }


def _get_portfolio_analytics(
    positions: list[PositionInput],
    include_risk_metrics: bool = True,
) -> dict:
    """Get comprehensive analytics for a portfolio."""
    parsed_positions = _parse_positions(positions)
    portfolio = Portfolio(positions=parsed_positions)

    tickers = portfolio.tickers
    prices = _get_prices(tickers)
    market_data = MarketData(prices=prices)

    risk_model = None
    if include_risk_metrics:
        risk_model = risk_service.generate_risk_model(tickers)

    metrics = analytics_service.calculate(portfolio, market_data, risk_model)

    return {
        "value_metrics": {
            "total_value": metrics.total_value,
            "total_cost": metrics.total_cost,
            "total_gain_loss": metrics.total_gain_loss,
            "total_gain_loss_percent": f"{metrics.total_gain_loss_percent * 100:.2f}%",
        },
        "risk_metrics": {
            "expected_annual_return": f"{metrics.expected_return * 100:.2f}%",
            "annual_volatility": f"{metrics.volatility * 100:.2f}%",
            "sharpe_ratio": metrics.sharpe_ratio,
            "var_95_dollars": metrics.var_95,
        },
        "diversification": {
            "hhi": metrics.hhi,
            "effective_positions": metrics.effective_n,
            "largest_position_weight": f"{metrics.largest_position_weight * 100:.2f}%",
            "position_count": metrics.number_of_positions,
        },
        "positions": [
            {
                "ticker": p.ticker,
                "shares": p.shares,
                "current_price": p.current_price,
                "market_value": p.market_value,
                "weight": f"{p.weight * 100:.2f}%",
                "gain_loss": p.gain_loss,
                "gain_loss_percent": f"{p.gain_loss_percent * 100:.2f}%",
                "risk_contribution": f"{p.risk_contribution * 100:.2f}%",
            }
            for p in metrics.positions
        ]
    }


def _analyze_tax_loss_harvesting(
    positions: list[PositionInput],
    loss_threshold: float = -0.10,
    short_term_tax_rate: float = 0.37,
    long_term_tax_rate: float = 0.20,
    recent_purchases: list[dict] | None = None,
) -> dict:
    """Analyze portfolio for tax loss harvesting opportunities."""
    parsed_positions = _parse_positions(positions)
    portfolio = Portfolio(positions=parsed_positions)

    tickers = portfolio.tickers
    prices = _get_prices(tickers)
    market_data = MarketData(prices=prices)

    parsed_recent = []
    if recent_purchases:
        for rp in recent_purchases:
            parsed_recent.append((
                rp["ticker"].upper(),
                date.fromisoformat(rp["date"])
            ))

    harvester = TaxLossHarvester(
        short_term_rate=short_term_tax_rate,
        long_term_rate=long_term_tax_rate,
        loss_threshold=loss_threshold,
    )

    result = harvester.analyze(
        portfolio=portfolio,
        market_data=market_data,
        recent_purchases=parsed_recent,
    )

    return {
        "summary": {
            "total_harvestable_loss": result.total_harvestable_loss,
            "short_term_loss": result.short_term_loss,
            "long_term_loss": result.long_term_loss,
            "estimated_tax_savings": result.estimated_tax_savings,
            "candidate_count": len(result.harvest_candidates),
        },
        "harvest_candidates": [
            {
                "ticker": c.ticker,
                "shares": c.shares,
                "cost_basis": c.cost_basis,
                "current_price": c.current_price,
                "loss_amount": c.loss_amount,
                "loss_percent": f"{c.loss_percent * 100:.2f}%",
                "holding_period_days": c.holding_period_days,
                "term": "short-term" if c.is_short_term else "long-term",
                "wash_sale_risk": c.wash_sale_risk,
            }
            for c in result.harvest_candidates
        ],
        "wash_sale_warnings": result.wash_sale_warnings,
        "parameters": {
            "loss_threshold": f"{loss_threshold * 100:.0f}%",
            "short_term_rate": f"{short_term_tax_rate * 100:.0f}%",
            "long_term_rate": f"{long_term_tax_rate * 100:.0f}%",
        }
    }


# ============================================================================
# MCP Tool Registrations
# ============================================================================

@mcp.tool()
def create_portfolio(positions: list[PositionInput], name: str = "My Portfolio") -> dict:
    """Create a portfolio from a list of positions.

    Each position requires ticker, shares, cost_basis, and purchase_date (YYYY-MM-DD).
    Returns the portfolio structure that can be used with other tools.

    Example:
        create_portfolio([
            {"ticker": "AAPL", "shares": 100, "cost_basis": 150.0, "purchase_date": "2023-01-15"},
            {"ticker": "MSFT", "shares": 50, "cost_basis": 280.0, "purchase_date": "2023-03-20"}
        ])
    """
    return _create_portfolio(positions, name)


@mcp.tool()
def get_market_data(tickers: list[str]) -> dict:
    """Get current market prices for a list of tickers.

    Returns mock prices that are deterministic (seeded) for reproducibility.
    Prices are based on realistic values for known tickers with small random variation.

    Example:
        get_market_data(["AAPL", "MSFT", "GOOGL"])
    """
    return _get_market_data(tickers)


@mcp.tool()
def generate_risk_model(tickers: list[str]) -> dict:
    """Generate a risk model with expected returns and covariance matrix.

    Uses sector-based returns and correlations:
    - Technology: ~12% expected return, ~28% volatility
    - Finance: ~8% expected return, ~22% volatility
    - Healthcare: ~9% expected return, ~20% volatility
    - Consumer: ~10% expected return, ~24% volatility
    - And more sectors...

    Intra-sector correlation: 0.6
    Cross-sector correlation: 0.3

    Returns a valid positive semi-definite covariance matrix.

    Example:
        generate_risk_model(["AAPL", "MSFT", "JPM", "JNJ"])
    """
    return _generate_risk_model(tickers)


@mcp.tool()
def optimize_portfolio(
    tickers: list[str],
    objective: str = "max_sharpe",
    target_value: float | None = None,
    long_only: bool = True,
    risk_free_rate: float = 0.04,
) -> dict:
    """Optimize portfolio weights using mean-variance optimization.

    Objectives:
    - "max_sharpe": Maximize Sharpe ratio (return per unit risk)
    - "min_risk": Minimize portfolio volatility
    - "target_return": Minimize risk for a specific target return (requires target_value)
    - "target_risk": Maximize return for a specific target volatility (requires target_value)

    Args:
        tickers: List of ticker symbols to include
        objective: Optimization objective
        target_value: Target return or risk (for target_return/target_risk objectives)
        long_only: If True, no short selling allowed
        risk_free_rate: Risk-free rate for Sharpe calculation (default 4%)

    Example:
        optimize_portfolio(["AAPL", "MSFT", "JPM", "JNJ"], objective="max_sharpe")
    """
    return _optimize_portfolio(tickers, objective, target_value, long_only, risk_free_rate)


@mcp.tool()
def compare_optimizations(
    tickers: list[str],
    long_only: bool = True,
    risk_free_rate: float = 0.04,
) -> dict:
    """Compare different optimization objectives for the same set of tickers.

    Runs max_sharpe and min_risk optimizations and returns results for comparison.
    Also generates efficient frontier points.

    Example:
        compare_optimizations(["AAPL", "MSFT", "JPM", "JNJ", "XOM"])
    """
    return _compare_optimizations(tickers, long_only, risk_free_rate)


@mcp.tool()
def get_rebalancing_trades(
    current_weights: dict[str, float],
    target_weights: dict[str, float],
    portfolio_value: float,
    tickers: list[str] | None = None,
) -> dict:
    """Calculate trades needed to rebalance from current to target weights.

    Args:
        current_weights: Current portfolio weights by ticker
        target_weights: Target portfolio weights by ticker
        portfolio_value: Total portfolio value in dollars
        tickers: Optional list of tickers to get prices for

    Returns:
        List of trades with action (BUY/SELL), shares, and values.

    Example:
        get_rebalancing_trades(
            current_weights={"AAPL": 0.6, "MSFT": 0.4},
            target_weights={"AAPL": 0.4, "MSFT": 0.4, "JPM": 0.2},
            portfolio_value=100000
        )
    """
    return _get_rebalancing_trades(current_weights, target_weights, portfolio_value, tickers)


@mcp.tool()
def get_portfolio_analytics(
    positions: list[PositionInput],
    include_risk_metrics: bool = True,
) -> dict:
    """Get comprehensive analytics for a portfolio.

    Includes:
    - Value metrics: total value, gain/loss, returns
    - Risk metrics: expected return, volatility, Sharpe ratio, VaR (95%)
    - Diversification: HHI concentration index, effective number of positions
    - Per-position breakdown with weights and risk contribution

    Example:
        get_portfolio_analytics([
            {"ticker": "AAPL", "shares": 100, "cost_basis": 150.0, "purchase_date": "2023-01-15"},
            {"ticker": "MSFT", "shares": 50, "cost_basis": 280.0, "purchase_date": "2023-03-20"},
            {"ticker": "JPM", "shares": 75, "cost_basis": 130.0, "purchase_date": "2023-06-01"}
        ])
    """
    return _get_portfolio_analytics(positions, include_risk_metrics)


@mcp.tool()
def analyze_tax_loss_harvesting(
    positions: list[PositionInput],
    loss_threshold: float = -0.10,
    short_term_tax_rate: float = 0.37,
    long_term_tax_rate: float = 0.20,
    recent_purchases: list[dict] | None = None,
) -> dict:
    """Analyze portfolio for tax loss harvesting opportunities.

    Identifies positions with losses that could be harvested to offset gains.

    Args:
        positions: Portfolio positions
        loss_threshold: Minimum loss percentage to consider (default -10%)
        short_term_tax_rate: Tax rate for short-term gains (default 37%)
        long_term_tax_rate: Tax rate for long-term gains (default 20%)
        recent_purchases: List of {"ticker": "XXX", "date": "YYYY-MM-DD"} for wash sale detection

    Returns:
        Harvest candidates with loss amounts, holding periods, and estimated tax savings.
        Includes wash sale warnings.

    Example:
        analyze_tax_loss_harvesting([
            {"ticker": "AAPL", "shares": 100, "cost_basis": 200.0, "purchase_date": "2023-01-15"},
            {"ticker": "INTC", "shares": 200, "cost_basis": 55.0, "purchase_date": "2023-03-20"}
        ])
    """
    return _analyze_tax_loss_harvesting(positions, loss_threshold, short_term_tax_rate, long_term_tax_rate, recent_purchases)


# ============================================================================
# Entry Point
# ============================================================================

def main():
    """Run the MCP server with stdio transport (for Claude Desktop)."""
    mcp.run()


if __name__ == "__main__":
    main()
