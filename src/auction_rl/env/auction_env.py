import random
from typing import Optional, Sequence

from ..bidders.base import BidderModel
from ..core.spec import AuctionSpec
from ..core.types import AuctionOutcome, AuctionState, MechanismAction
from ..distributions.base import ValuationDistribution
from ..mechanism.encoding import payment_from_index


class AuctionEnv:
    def __init__(
        self,
        spec: AuctionSpec,
        distribution: ValuationDistribution,
        bidder_model: BidderModel,
    ) -> None:
        self.spec = spec
        self.distribution = distribution
        self.bidder_model = bidder_model
        self._valuations: Optional[list[float]] = None
        self._state: Optional[AuctionState] = None

    def reset(self) -> AuctionState:
        valuations = self.distribution.sample(self.spec.n_bidders)
        if self.spec.shuffle_bidders:
            order = list(range(self.spec.n_bidders))
            random.shuffle(order)
            valuations = [valuations[i] for i in order]
        bids = [self.bidder_model.bid(v, None) for v in valuations]
        self._valuations = valuations
        self._state = AuctionState(bids=bids)
        return self._state

    def get_state(self) -> AuctionState:
        if self._state is None:
            raise RuntimeError("reset must be called before accessing state")
        return self._state

    def get_valuations(self) -> list[float]:
        if self._valuations is None:
            raise RuntimeError("reset must be called before accessing valuations")
        return list(self._valuations)

    def get_bids(self) -> list[float]:
        return list(self.get_state().bids)

    def step(self, action: MechanismAction) -> AuctionOutcome:
        if self._state is None or self._valuations is None:
            raise RuntimeError("reset must be called before step")
        return self.evaluate_action(self._state, self._valuations, action)

    def evaluate_action(
        self,
        state: AuctionState,
        valuations: Sequence[float],
        action: MechanismAction,
    ) -> AuctionOutcome:
        bids = list(state.bids)
        n_bidders = self.spec.n_bidders
        if len(bids) != n_bidders or len(valuations) != n_bidders:
            raise ValueError("state or valuations do not match spec bidder count")

        if action.allocation < 0 or action.allocation > n_bidders:
            raise ValueError("allocation index out of range")
        if action.payment_index < 0 or action.payment_index >= self.spec.payment_bins:
            raise ValueError("payment index out of range")

        if action.allocation == n_bidders:
            if not self.spec.allow_no_sale:
                raise ValueError("no-sale action not allowed")
            return AuctionOutcome(allocation=None, payment=0.0, sold=False)

        payment = payment_from_index(action.payment_index, self.spec)
        winner = action.allocation
        payment = min(payment, bids[winner])
        utility = valuations[winner] - payment

        return AuctionOutcome(
            allocation=winner,
            payment=payment,
            sold=True,
            winner_utility=utility,
        )
