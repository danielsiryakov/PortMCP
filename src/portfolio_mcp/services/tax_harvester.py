"""Tax loss harvesting analysis service."""

from datetime import date, timedelta

from ..models import Portfolio, MarketData
from ..models.optimization import TaxLot, TaxLossHarvestingResult


class TaxLossHarvester:
    """Analyzes portfolio for tax loss harvesting opportunities."""

    # Default tax rates
    SHORT_TERM_RATE = 0.37  # Taxed as ordinary income
    LONG_TERM_RATE = 0.20   # Long-term capital gains rate

    # Thresholds
    DEFAULT_LOSS_THRESHOLD = -0.10  # 10% loss threshold
    WASH_SALE_WINDOW = 30  # Days before/after sale
    LONG_TERM_DAYS = 365

    def __init__(
        self,
        short_term_rate: float = SHORT_TERM_RATE,
        long_term_rate: float = LONG_TERM_RATE,
        loss_threshold: float = DEFAULT_LOSS_THRESHOLD,
    ):
        self.short_term_rate = short_term_rate
        self.long_term_rate = long_term_rate
        self.loss_threshold = loss_threshold

    def analyze(
        self,
        portfolio: Portfolio,
        market_data: MarketData,
        as_of_date: date | None = None,
        recent_purchases: list[tuple[str, date]] | None = None,
    ) -> TaxLossHarvestingResult:
        """Analyze portfolio for tax loss harvesting opportunities.

        Args:
            portfolio: The portfolio to analyze
            market_data: Current market prices
            as_of_date: Date to calculate holding periods from (default: today)
            recent_purchases: List of (ticker, date) for recent purchases to check wash sales

        Returns:
            TaxLossHarvestingResult with candidates and tax savings estimate
        """
        if as_of_date is None:
            as_of_date = date.today()

        if recent_purchases is None:
            recent_purchases = []

        candidates = []
        wash_sale_warnings = []
        total_short_term_loss = 0.0
        total_long_term_loss = 0.0

        # Build set of tickers with recent purchases (wash sale risk)
        wash_sale_tickers = set()
        for ticker, purchase_date in recent_purchases:
            days_since = (as_of_date - purchase_date).days
            if days_since <= self.WASH_SALE_WINDOW:
                wash_sale_tickers.add(ticker.upper())

        for position in portfolio.positions:
            current_price = market_data.get_price(position.ticker)

            if current_price is None:
                continue

            # Calculate loss
            loss_amount = (current_price - position.cost_basis) * position.shares
            loss_percent = (current_price - position.cost_basis) / position.cost_basis

            # Only consider positions with losses below threshold
            if loss_percent > self.loss_threshold:
                continue

            # Calculate holding period
            holding_days = (as_of_date - position.purchase_date).days
            is_short_term = holding_days < self.LONG_TERM_DAYS

            # Check wash sale risk
            wash_sale_risk = position.ticker.upper() in wash_sale_tickers

            if wash_sale_risk:
                wash_sale_warnings.append(
                    f"{position.ticker}: Recent purchase within {self.WASH_SALE_WINDOW} days - "
                    "wash sale rule may apply"
                )

            # Also warn if selling would trigger wash sale for other lots
            other_lots = [
                p for p in portfolio.positions
                if p.ticker == position.ticker and p != position
            ]
            if other_lots:
                wash_sale_warnings.append(
                    f"{position.ticker}: Multiple lots held - selling may trigger wash sale "
                    "if other lots were purchased within 30 days"
                )

            tax_lot = TaxLot(
                ticker=position.ticker,
                shares=position.shares,
                cost_basis=position.cost_basis,
                current_price=current_price,
                loss_amount=round(loss_amount, 2),
                loss_percent=round(loss_percent, 4),
                holding_period_days=holding_days,
                is_short_term=is_short_term,
                wash_sale_risk=wash_sale_risk
            )
            candidates.append(tax_lot)

            if is_short_term:
                total_short_term_loss += abs(loss_amount)
            else:
                total_long_term_loss += abs(loss_amount)

        # Calculate estimated tax savings
        short_term_savings = total_short_term_loss * self.short_term_rate
        long_term_savings = total_long_term_loss * self.long_term_rate
        total_savings = short_term_savings + long_term_savings

        # Sort candidates by loss amount (largest first)
        candidates.sort(key=lambda x: x.loss_amount)

        return TaxLossHarvestingResult(
            harvest_candidates=candidates,
            total_harvestable_loss=round(total_short_term_loss + total_long_term_loss, 2),
            short_term_loss=round(total_short_term_loss, 2),
            long_term_loss=round(total_long_term_loss, 2),
            estimated_tax_savings=round(total_savings, 2),
            wash_sale_warnings=list(set(wash_sale_warnings))  # Dedupe
        )
