import random

from ..core.types import AuctionState, MechanismAction
from ..mechanism.encoding import nearest_payment_index
from .base import BaselineMechanism


class RandomAllocationAuction(BaselineMechanism):
    def __init__(self, spec) -> None:
        self.spec = spec

    def act(self, state: AuctionState, deterministic: bool = True) -> MechanismAction:
        bids = list(state.bids)
        winner = random.randrange(0, len(bids))
        payment = bids[winner]
        payment_index = nearest_payment_index(payment, self.spec)
        return MechanismAction(allocation=winner, payment_index=payment_index)
