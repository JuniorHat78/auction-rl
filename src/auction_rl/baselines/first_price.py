from ..core.types import AuctionState, MechanismAction
from ..mechanism.encoding import nearest_payment_index
from .base import BaselineMechanism


class FirstPriceAuction(BaselineMechanism):
    def __init__(self, spec) -> None:
        self.spec = spec

    def act(self, state: AuctionState, deterministic: bool = True) -> MechanismAction:
        bids = list(state.bids)
        winner = max(range(len(bids)), key=bids.__getitem__)
        payment = bids[winner]
        payment_index = nearest_payment_index(payment, self.spec)
        return MechanismAction(allocation=winner, payment_index=payment_index)
