import random
from typing import Tuple

from .base import ValuationDistribution


class UniformDistribution(ValuationDistribution):
    def __init__(self, low: float = 0.0, high: float = 1.0) -> None:
        if high <= low:
            raise ValueError("high must be greater than low")
        self.low = float(low)
        self.high = float(high)

    def sample(self, n: int) -> list[float]:
        return [random.uniform(self.low, self.high) for _ in range(n)]

    def support(self) -> Tuple[float, float]:
        return (self.low, self.high)

    def cdf(self, v: float) -> float:
        if v <= self.low:
            return 0.0
        if v >= self.high:
            return 1.0
        return (v - self.low) / (self.high - self.low)

    def pdf(self, v: float) -> float:
        if self.low <= v <= self.high:
            return 1.0 / (self.high - self.low)
        return 0.0

    def quantile(self, q: float) -> float:
        q_clamped = max(0.0, min(1.0, q))
        return self.low + q_clamped * (self.high - self.low)

    def virtual_value(self, v: float) -> float:
        return 2.0 * v - self.high

    def inverse_virtual_value(self, y: float) -> float:
        val = 0.5 * (y + self.high)
        return max(self.low, min(self.high, val))
