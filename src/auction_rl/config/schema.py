from dataclasses import dataclass, field
from typing import Any

from ..core.spec import AuctionSpec


@dataclass
class TrainingConfig:
    episodes: int = 100000
    batch_size: int = 256
    eval_every: int = 1000


@dataclass
class AlgorithmConfig:
    name: str = "ppo"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    spec: AuctionSpec
    distribution: str = "uniform"
    bidder_model: str = "truthful"
    mechanism: str = "mlp"
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seed: int = 0
