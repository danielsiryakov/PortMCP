# Portfolio Management MCP Server

An MCP server for portfolio management with optimization, tax loss harvesting, and analytics.

## Installation

```bash
uv sync
```

## Usage

Start the server:

```bash
uv run portfolio-mcp
```

The server runs at `http://localhost:8000` with HTTP/SSE transport.

## Tools

- `create_portfolio` - Create portfolio from positions
- `get_market_data` - Get mock current prices
- `generate_risk_model` - Generate expected returns and covariance matrix
- `optimize_portfolio` - Run mean-variance optimization
- `compare_optimizations` - Compare objectives and efficient frontier
- `get_rebalancing_trades` - Calculate trades to rebalance
- `get_portfolio_analytics` - Comprehensive portfolio stats
- `analyze_tax_loss_harvesting` - Identify harvest candidates
