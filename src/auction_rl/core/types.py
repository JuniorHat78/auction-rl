from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class AuctionState:
    bids: Sequence[float]


@dataclass(frozen=True)
class MechanismAction:
    allocation: int
    payment_index: int


@dataclass(frozen=True)
class AuctionOutcome:
    allocation: Optional[int]
    payment: float
    sold: bool
    winner_utility: Optional[float] = None
