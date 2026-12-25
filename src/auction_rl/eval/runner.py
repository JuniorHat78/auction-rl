from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Sequence

from ..metrics.revenue import revenue


@dataclass(frozen=True)
class EvaluationResult:
    revenues: Sequence[float]
    mean_revenue: float
    std_revenue: float


def evaluate(env, mechanism, episodes: int, deterministic: bool = True) -> EvaluationResult:
    revenues = []
    for _ in range(episodes):
        state = env.reset()
        action = mechanism.act(state, deterministic=deterministic)
        outcome = env.step(action)
        revenues.append(revenue(outcome))
    return EvaluationResult(
        revenues=revenues,
        mean_revenue=mean(revenues) if revenues else 0.0,
        std_revenue=pstdev(revenues) if len(revenues) > 1 else 0.0,
    )
