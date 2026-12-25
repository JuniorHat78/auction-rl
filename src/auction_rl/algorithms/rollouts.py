from dataclasses import dataclass
from typing import Sequence

from ..core.types import AuctionState, MechanismAction


@dataclass
class RolloutBatch:
    states: Sequence[AuctionState]
    actions: Sequence[MechanismAction]
    rewards: Sequence[float]
    log_probs: Sequence[float]
    values: Sequence[float]
