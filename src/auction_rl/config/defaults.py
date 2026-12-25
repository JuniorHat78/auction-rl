from ..core.spec import AuctionSpec
from .schema import ExperimentConfig


def default_config() -> ExperimentConfig:
    spec = AuctionSpec(n_bidders=2, payment_bins=21)
    return ExperimentConfig(spec=spec)
