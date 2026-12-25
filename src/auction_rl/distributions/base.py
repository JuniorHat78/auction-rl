from abc import ABC, abstractmethod
from typing import Tuple


class ValuationDistribution(ABC):
    @abstractmethod
    def sample(self, n: int) -> list[float]:
        raise NotImplementedError

    def support(self) -> Tuple[float, float]:
        return (0.0, 1.0)

    def cdf(self, v: float) -> float:
        raise NotImplementedError

    def pdf(self, v: float) -> float:
        raise NotImplementedError

    def quantile(self, q: float) -> float:
        """Inverse CDF F^{-1}(q) via bisection for general continuous distributions."""
        low, high = self.support()
        if q <= 0.0:
            return low
        if q >= 1.0:
            return high
        lo, hi = low, high
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.cdf(mid) < q:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def virtual_value(self, v: float) -> float:
        """Myerson virtual valuation psi(v) = v - (1 - F(v)) / f(v)."""
        low, high = self.support()
        if v >= high - 1e-12:
            return high
        if v <= low + 1e-12:
            p = self.pdf(low + 1e-12)
            return low - (1.0 / p) if p > 1e-15 else -1e9
        f_v = self.pdf(v)
        if f_v <= 1e-15:
            return -1e9
        return v - (1.0 - self.cdf(v)) / f_v

    def inverse_virtual_value(self, y: float) -> float:
        """Solve psi(v) = y on support assuming a regular (monotone psi) distribution."""
        low, high = self.support()
        if y >= self.virtual_value(high):
            return high
        lo, hi = low + 1e-9, high - 1e-9
        if y <= self.virtual_value(lo):
            return low
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.virtual_value(mid) < y:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def reserve_price(self) -> float:
        """Optimal Myerson monopoly reserve price r* where psi(r*) = 0."""
        return self.inverse_virtual_value(0.0)
