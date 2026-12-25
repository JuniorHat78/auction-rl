from typing import Sequence, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from .base import ValuationDistribution


class ProductDistribution(ValuationDistribution):
    """Independent (possibly asymmetric) per-bidder valuation distributions."""

    def __init__(self, distributions: Sequence[ValuationDistribution]) -> None:
        if len(distributions) == 0:
            raise ValueError("distributions must be non-empty")
        self.distributions = list(distributions)

    @property
    def n_bidders(self) -> int:
        return len(self.distributions)

    def sample(self, n: int) -> list[float]:
        if n != len(self.distributions):
            raise ValueError(
                f"expected n={len(self.distributions)} bidders, got {n}"
            )
        return [d.sample(1)[0] for d in self.distributions]

    def supports(self) -> list[Tuple[float, float]]:
        return [d.support() for d in self.distributions]

    def max_valuations(self) -> list[float]:
        return [d.support()[1] for d in self.distributions]

    def min_valuations(self) -> list[float]:
        return [d.support()[0] for d in self.distributions]

    def is_symmetric(self) -> bool:
        first = self.distributions[0]
        return all(
            type(d) is type(first) and d.__dict__ == first.__dict__
            for d in self.distributions[1:]
        )

    def quantile_grid(self, grid_size: int) -> "torch.Tensor":
        """Exact equal-probability quadrature valuation points of shape (n, grid_size)."""
        if torch is None:
            raise RuntimeError("torch is required for quantile_grid")
        probs = [(k + 0.5) / grid_size for k in range(grid_size)]
        rows = [[d.quantile(q) for q in probs] for d in self.distributions]
        return torch.tensor(rows, dtype=torch.float32)

    def bid_grid(self, grid_size: int) -> "torch.Tensor":
        """Uniformly spaced candidate bid points per bidder on [low, high], shape (n, grid_size)."""
        if torch is None:
            raise RuntimeError("torch is required for bid_grid")
        rows = []
        for d in self.distributions:
            lo, hi = d.support()
            rows.append(torch.linspace(lo, hi, grid_size, dtype=torch.float32))
        return torch.stack(rows, dim=0)

    def sample_batch(self, batch_size: int) -> "torch.Tensor":
        """Sample a batch of valuation profiles of shape (batch_size, n_bidders)."""
        if torch is None:
            raise RuntimeError("torch is required for sample_batch")
        cols = [
            torch.tensor(d.sample(batch_size), dtype=torch.float32)
            for d in self.distributions
        ]
        return torch.stack(cols, dim=-1)
