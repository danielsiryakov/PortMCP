"""Portfolio optimization service."""

import numpy as np
from scipy.optimize import minimize
from typing import Literal

from ..models import RiskModel, OptimizationResult
from ..models.optimization import RebalancingPlan, Trade


OptimizationObjective = Literal["max_sharpe", "min_risk", "target_return", "target_risk"]


class PortfolioOptimizer:
    """Mean-variance portfolio optimizer using scipy."""

    def __init__(self, risk_free_rate: float = 0.04):
        self.risk_free_rate = risk_free_rate

    def optimize(
        self,
        risk_model: RiskModel,
        objective: OptimizationObjective = "max_sharpe",
        target_value: float | None = None,
        long_only: bool = True,
    ) -> OptimizationResult:
        """Optimize portfolio weights.

        Args:
            risk_model: The risk model with expected returns and covariance
            objective: One of 'max_sharpe', 'min_risk', 'target_return', 'target_risk'
            target_value: Required for 'target_return' or 'target_risk' objectives
            long_only: If True, weights must be >= 0

        Returns:
            OptimizationResult with optimal weights and metrics
        """
        n = len(risk_model.tickers)

        if n == 0:
            return OptimizationResult(
                objective=objective,
                weights={},
                expected_return=0.0,
                volatility=0.0,
                sharpe_ratio=0.0,
                success=False,
                message="No tickers in risk model"
            )

        returns = risk_model.get_returns_array()
        cov = risk_model.get_covariance_array()

        # Initial guess: equal weights
        x0 = np.ones(n) / n

        # Bounds
        if long_only:
            bounds = [(0.0, 1.0) for _ in range(n)]
        else:
            bounds = [(-1.0, 1.0) for _ in range(n)]

        # Weights must sum to 1
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        # Add target constraints if needed
        if objective == "target_return" and target_value is not None:
            constraints.append({
                "type": "eq",
                "fun": lambda w, r=returns, t=target_value: np.dot(w, r) - t
            })
        elif objective == "target_risk" and target_value is not None:
            constraints.append({
                "type": "eq",
                "fun": lambda w, c=cov, t=target_value: np.sqrt(w.T @ c @ w) - t
            })

        # Define objective function
        if objective == "max_sharpe":
            def obj_func(w: np.ndarray) -> float:
                port_return = np.dot(w, returns)
                port_vol = np.sqrt(w.T @ cov @ w)
                if port_vol < 1e-8:
                    return 1e10
                sharpe = (port_return - self.risk_free_rate) / port_vol
                return -sharpe  # Minimize negative Sharpe
        elif objective == "min_risk":
            def obj_func(w: np.ndarray) -> float:
                return w.T @ cov @ w  # Minimize variance
        elif objective == "target_return":
            def obj_func(w: np.ndarray) -> float:
                return w.T @ cov @ w  # Minimize variance for target return
        elif objective == "target_risk":
            def obj_func(w: np.ndarray) -> float:
                return -np.dot(w, returns)  # Maximize return for target risk
        else:
            return OptimizationResult(
                objective=objective,
                weights={},
                expected_return=0.0,
                volatility=0.0,
                sharpe_ratio=0.0,
                success=False,
                message=f"Unknown objective: {objective}"
            )

        # Run optimization
        result = minimize(
            obj_func,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-9}
        )

        if not result.success:
            return OptimizationResult(
                objective=objective,
                weights=dict(zip(risk_model.tickers, x0.tolist())),
                expected_return=float(np.dot(x0, returns)),
                volatility=float(np.sqrt(x0.T @ cov @ x0)),
                sharpe_ratio=0.0,
                success=False,
                message=f"Optimization failed: {result.message}"
            )

        # Extract results
        optimal_weights = result.x

        # Clean up very small weights
        optimal_weights = np.where(np.abs(optimal_weights) < 1e-6, 0, optimal_weights)
        # Renormalize
        optimal_weights = optimal_weights / np.sum(optimal_weights)

        port_return = float(np.dot(optimal_weights, returns))
        port_vol = float(np.sqrt(optimal_weights.T @ cov @ optimal_weights))
        sharpe = (port_return - self.risk_free_rate) / port_vol if port_vol > 0 else 0.0

        return OptimizationResult(
            objective=objective,
            weights=dict(zip(risk_model.tickers, optimal_weights.tolist())),
            expected_return=port_return,
            volatility=port_vol,
            sharpe_ratio=sharpe,
            success=True,
            message="Optimization successful"
        )

    def generate_efficient_frontier(
        self,
        risk_model: RiskModel,
        n_points: int = 20,
        long_only: bool = True,
    ) -> list[OptimizationResult]:
        """Generate points along the efficient frontier."""
        # First get min risk and max return portfolios
        min_risk = self.optimize(risk_model, "min_risk", long_only=long_only)

        if not min_risk.success:
            return [min_risk]

        returns = risk_model.get_returns_array()

        # Max return is 100% in highest return asset (for long-only)
        if long_only:
            max_return = float(np.max(returns))
        else:
            max_return = float(np.max(returns)) * 1.5

        min_return = min_risk.expected_return

        # Generate target returns
        target_returns = np.linspace(min_return, max_return, n_points)

        results = []
        for target in target_returns:
            result = self.optimize(
                risk_model,
                "target_return",
                target_value=target,
                long_only=long_only
            )
            if result.success:
                results.append(result)

        return results

    def compare_all_objectives(
        self,
        risk_model: RiskModel,
        long_only: bool = True,
    ) -> dict[str, OptimizationResult]:
        """Compare all optimization objectives."""
        objectives: list[OptimizationObjective] = ["max_sharpe", "min_risk"]

        results = {}
        for obj in objectives:
            results[obj] = self.optimize(risk_model, obj, long_only=long_only)

        return results

    def calculate_rebalancing_trades(
        self,
        current_weights: dict[str, float],
        target_weights: dict[str, float],
        portfolio_value: float,
        prices: dict[str, float],
    ) -> RebalancingPlan:
        """Calculate trades needed to rebalance from current to target weights."""
        all_tickers = set(current_weights.keys()) | set(target_weights.keys())

        trades = []
        total_buy = 0.0
        total_sell = 0.0
        total_turnover = 0.0

        for ticker in sorted(all_tickers):
            current_w = current_weights.get(ticker, 0.0)
            target_w = target_weights.get(ticker, 0.0)
            weight_change = target_w - current_w

            if abs(weight_change) < 0.001:  # Skip very small changes
                continue

            value_change = weight_change * portfolio_value
            price = prices.get(ticker, 100.0)  # Default price if not found
            shares = abs(value_change) / price

            action = "BUY" if weight_change > 0 else "SELL"

            trades.append(Trade(
                ticker=ticker,
                action=action,
                shares=round(shares, 4),
                current_weight=round(current_w, 4),
                target_weight=round(target_w, 4),
                weight_change=round(weight_change, 4)
            ))

            if weight_change > 0:
                total_buy += value_change
            else:
                total_sell += abs(value_change)

            total_turnover += abs(weight_change)

        return RebalancingPlan(
            trades=trades,
            total_buy_value=round(total_buy, 2),
            total_sell_value=round(total_sell, 2),
            turnover=round(total_turnover / 2, 4)
        )
