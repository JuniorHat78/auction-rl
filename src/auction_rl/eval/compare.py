from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence

from ..io.seeding import seed_all
from ..mechanism.base import Mechanism
from ..metrics.regret import ex_post_regret
from .runner import EvaluationResult, evaluate


@dataclass(frozen=True)
class MechanismReport:
    name: str
    mean_revenue: float
    std_revenue: float
    regret: float


def compare_mechanisms(
    env,
    mechanisms: Mapping[str, Mechanism],
    episodes: int,
    regret_samples: int,
    deviation_grid: Optional[Sequence[float]] = None,
    seed: Optional[int] = None,
) -> Dict[str, MechanismReport]:
    reports: Dict[str, MechanismReport] = {}
    for name, mechanism in mechanisms.items():
        if seed is not None:
            seed_all(seed)
        result: EvaluationResult = evaluate(
            env, mechanism, episodes=episodes, deterministic=True
        )
        regret = ex_post_regret(
            env, mechanism, samples=regret_samples, deviation_grid=deviation_grid
        )
        reports[name] = MechanismReport(
            name=name,
            mean_revenue=result.mean_revenue,
            std_revenue=result.std_revenue,
            regret=regret,
        )
    return reports
