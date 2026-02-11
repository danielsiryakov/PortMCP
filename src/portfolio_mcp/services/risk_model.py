"""Risk model generation service."""

import numpy as np
from ..models import RiskModel
from ..utils.mock_data import MockDataGenerator, SECTOR_MAP


class RiskModelService:
    """Service for generating mock risk models."""

    INTRA_SECTOR_CORR = 0.6
    CROSS_SECTOR_CORR = 0.3

    def __init__(self, seed: int = 42):
        self.mock_data = MockDataGenerator(seed)
        self.seed = seed

    def generate_risk_model(self, tickers: list[str]) -> RiskModel:
        """Generate a risk model for the given tickers.

        Creates expected returns based on sector and generates a valid
        positive semi-definite covariance matrix with sector-based correlations.
        """
        tickers = [t.upper() for t in tickers]
        n = len(tickers)

        if n == 0:
            return RiskModel(
                tickers=[],
                expected_returns=[],
                covariance_matrix=[]
            )

        # Generate expected returns
        expected_returns = [self.mock_data.generate_expected_return(t) for t in tickers]

        # Generate volatilities
        volatilities = [self.mock_data.generate_volatility(t) for t in tickers]

        # Build correlation matrix based on sectors
        correlation_matrix = self._build_correlation_matrix(tickers)

        # Convert to covariance matrix
        vol_array = np.array(volatilities)
        cov_matrix = correlation_matrix * np.outer(vol_array, vol_array)

        # Ensure positive semi-definite
        cov_matrix = self._ensure_psd(cov_matrix)

        return RiskModel(
            tickers=tickers,
            expected_returns=expected_returns,
            covariance_matrix=cov_matrix.tolist()
        )

    def _build_correlation_matrix(self, tickers: list[str]) -> np.ndarray:
        """Build a correlation matrix with sector-based correlations."""
        n = len(tickers)
        sectors = [SECTOR_MAP.get(t, "unknown") for t in tickers]

        corr = np.eye(n)

        for i in range(n):
            for j in range(i + 1, n):
                if sectors[i] == sectors[j]:
                    corr[i, j] = self.INTRA_SECTOR_CORR
                else:
                    corr[i, j] = self.CROSS_SECTOR_CORR
                corr[j, i] = corr[i, j]

        # Add some random noise to correlations
        rng = np.random.default_rng(self.seed)
        noise = rng.uniform(-0.1, 0.1, (n, n))
        noise = (noise + noise.T) / 2  # Symmetric
        np.fill_diagonal(noise, 0)

        corr = corr + noise

        # Clip to valid correlation range
        corr = np.clip(corr, -0.95, 0.95)
        np.fill_diagonal(corr, 1.0)

        return corr

    def _ensure_psd(self, matrix: np.ndarray) -> np.ndarray:
        """Ensure matrix is positive semi-definite using eigenvalue decomposition."""
        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)

        # Set negative eigenvalues to small positive value
        eigenvalues = np.maximum(eigenvalues, 1e-8)

        # Reconstruct matrix
        psd_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        # Ensure symmetry
        psd_matrix = (psd_matrix + psd_matrix.T) / 2

        return psd_matrix
