from ..core.types import AuctionState, MechanismAction
from ..mechanism.encoding import nearest_payment_index
from .base import BaselineMechanism


class SecondPriceAuction(BaselineMechanism):
    def __init__(self, spec) -> None:
        self.spec = spec

    def act(self, state: AuctionState, deterministic: bool = True) -> MechanismAction:
        bids = list(state.bids)
        sorted_idx = sorted(range(len(bids)), key=bids.__getitem__, reverse=True)
        winner = sorted_idx[0]
        second = bids[sorted_idx[1]] if len(bids) > 1 else 0.0
        payment_index = nearest_payment_index(second, self.spec)
        return MechanismAction(allocation=winner, payment_index=payment_index)
