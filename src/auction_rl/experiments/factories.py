from pathlib import Path
from typing import Dict, List

from ..baselines.first_price import FirstPriceAuction
from ..baselines.myerson_uniform import MyersonUniformAuction
from ..baselines.random_allocation import RandomAllocationAuction
from ..baselines.second_price import SecondPriceAuction
from ..bidders.truthful import TruthfulBidder
from ..core.spec import AuctionSpec
from ..distributions.beta import BetaDistribution
from ..distributions.uniform import UniformDistribution
from ..env.auction_env import AuctionEnv
from ..mechanism.base import Mechanism
from ..policies.mlp_policy import MLPPolicy


def build_spec(
    n_bidders: int,
    payment_bins: int,
    shuffle_bidders: bool,
    min_valuation: float = 0.0,
    max_valuation: float = 1.0,
) -> AuctionSpec:
    return AuctionSpec(
        n_bidders=n_bidders,
        min_valuation=min_valuation,
        max_valuation=max_valuation,
        payment_bins=payment_bins,
        shuffle_bidders=shuffle_bidders,
    )


def build_distribution(name: str, spec: AuctionSpec, beta_alpha: float, beta_beta: float):
    if name == "beta":
        return BetaDistribution(alpha=beta_alpha, beta=beta_beta)
    return UniformDistribution(low=spec.min_valuation, high=spec.max_valuation)


def build_env(
    spec: AuctionSpec,
    distribution_name: str,
    beta_alpha: float,
    beta_beta: float,
) -> AuctionEnv:
    distribution = build_distribution(distribution_name, spec, beta_alpha, beta_beta)
    bidder = TruthfulBidder()
    return AuctionEnv(spec, distribution, bidder)


def build_deviation_grid(spec: AuctionSpec, steps: int) -> List[float]:
    if steps <= 1:
        return [spec.min_valuation]
    step = (spec.max_valuation - spec.min_valuation) / (steps - 1)
    return [spec.min_valuation + i * step for i in range(steps)]


def myerson_supported(spec: AuctionSpec, distribution_name: str) -> bool:
    return (
        distribution_name == "uniform"
        and spec.min_valuation == 0.0
        and spec.max_valuation == 1.0
    )


def build_baselines(spec: AuctionSpec, distribution_name: str) -> Dict[str, Mechanism]:
    mechanisms: Dict[str, Mechanism] = {
        "random": RandomAllocationAuction(spec),
        "first": FirstPriceAuction(spec),
        "second": SecondPriceAuction(spec),
    }
    if myerson_supported(spec, distribution_name):
        mechanisms["myerson"] = MyersonUniformAuction(spec)
    return mechanisms


def load_policy(path: str, spec: AuctionSpec, hidden_dim: int) -> MLPPolicy:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("torch is required to load a policy") from exc

    policy = MLPPolicy(spec, hidden_dim=hidden_dim)
    state = torch.load(Path(path), map_location="cpu")
    policy.load_state_dict(state)
    policy.eval()
    return policy
