import math
import random
from typing import Tuple

from .base import ValuationDistribution


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


class BetaDistribution(ValuationDistribution):
    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 2.0,
        low: float = 0.0,
        high: float = 1.0,
    ) -> None:
        if alpha <= 0.0 or beta <= 0.0:
            raise ValueError("alpha and beta must be positive")
        if high <= low:
            raise ValueError("high must be greater than low")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.low = float(low)
        self.high = float(high)
        self._log_norm = (
            math.lgamma(self.alpha + self.beta)
            - math.lgamma(self.alpha)
            - math.lgamma(self.beta)
        )

    def sample(self, n: int) -> list[float]:
        span = self.high - self.low
        return [self.low + span * random.betavariate(self.alpha, self.beta) for _ in range(n)]

    def support(self) -> Tuple[float, float]:
        return (self.low, self.high)

    def cdf(self, v: float) -> float:
        if v <= self.low:
            return 0.0
        if v >= self.high:
            return 1.0
        x = (v - self.low) / (self.high - self.low)
        return _regularized_incomplete_beta(x, self.alpha, self.beta)

    def pdf(self, v: float) -> float:
        if v <= self.low or v >= self.high:
            return 0.0
        span = self.high - self.low
        x = (v - self.low) / span
        log_p = (
            self._log_norm
            + (self.alpha - 1.0) * math.log(x)
            + (self.beta - 1.0) * math.log(1.0 - x)
        )
        return math.exp(log_p) / span
