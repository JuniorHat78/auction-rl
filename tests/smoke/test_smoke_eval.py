from auction_rl.baselines.second_price import SecondPriceAuction
from auction_rl.bidders.truthful import TruthfulBidder
from auction_rl.core.spec import AuctionSpec
from auction_rl.distributions.uniform import UniformDistribution
from auction_rl.env.auction_env import AuctionEnv
from auction_rl.eval.runner import evaluate
from auction_rl.metrics.regret import ex_post_regret


def test_smoke_second_price_eval() -> None:
    spec = AuctionSpec(n_bidders=2, payment_bins=11, shuffle_bidders=True)
    env = AuctionEnv(spec, UniformDistribution(), TruthfulBidder())
    mechanism = SecondPriceAuction(spec)
    result = evaluate(env, mechanism, episodes=50, deterministic=True)
    assert 0.0 <= result.mean_revenue <= 1.0

    regret = ex_post_regret(env, mechanism, samples=50, deviation_grid=[0.0, 0.5, 1.0])
    assert 0.0 <= regret <= 1.0
