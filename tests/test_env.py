from auction_rl.bidders.truthful import TruthfulBidder
from auction_rl.core.spec import AuctionSpec
from auction_rl.core.types import MechanismAction
from auction_rl.distributions.uniform import UniformDistribution
from auction_rl.env.auction_env import AuctionEnv


def test_env_roundtrip() -> None:
    spec = AuctionSpec(n_bidders=2, payment_bins=11)
    env = AuctionEnv(spec, UniformDistribution(), TruthfulBidder())
    state = env.reset()
    valuations = env.get_valuations()
    assert len(state.bids) == len(valuations) == spec.n_bidders
    action = MechanismAction(allocation=0, payment_index=0)
    outcome = env.step(action)
    assert outcome.sold
