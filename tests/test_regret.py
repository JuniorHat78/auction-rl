from auction_rl.baselines.first_price import FirstPriceAuction
from auction_rl.baselines.second_price import SecondPriceAuction
from auction_rl.bidders.truthful import TruthfulBidder
from auction_rl.core.spec import AuctionSpec
from auction_rl.core.types import AuctionState
from auction_rl.distributions.uniform import UniformDistribution
from auction_rl.env.auction_env import AuctionEnv
from auction_rl.metrics.regret import episode_regret


def test_episode_regret_second_price_zero() -> None:
    spec = AuctionSpec(n_bidders=2, payment_bins=11)
    env = AuctionEnv(spec, UniformDistribution(), TruthfulBidder())
    state = AuctionState(bids=[0.6, 0.2])
    valuations = [0.6, 0.2]
    grid = [0.0, 0.2, 0.6, 1.0]
    regret = episode_regret(
        env, SecondPriceAuction(spec), state, valuations, deviation_grid=grid
    )
    assert abs(regret) < 1e-9


def test_episode_regret_first_price_positive() -> None:
    spec = AuctionSpec(n_bidders=2, payment_bins=11)
    env = AuctionEnv(spec, UniformDistribution(), TruthfulBidder())
    state = AuctionState(bids=[0.6, 0.2])
    valuations = [0.6, 0.2]
    grid = [0.0, 0.3, 0.6, 1.0]
    regret = episode_regret(
        env, FirstPriceAuction(spec), state, valuations, deviation_grid=grid
    )
    assert regret > 0.1
