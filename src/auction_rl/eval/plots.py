from pathlib import Path
from typing import Sequence, Union

try:
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:  # pragma: no cover
    plt = None
    np = None

from ..core.spec import AuctionSpec
from ..core.types import AuctionState
from ..mechanism.base import Mechanism
from ..mechanism.encoding import payment_from_index


def plot_training_curve(
    episodes: Sequence[int],
    rewards: Sequence[float],
    path: Union[str, Path],
    title: str = "Training Curve",
) -> None:
    _require_matplotlib()
    if len(episodes) != len(rewards):
        raise ValueError("episodes and rewards must have the same length")

    plt.figure(figsize=(8, 4))
    plt.plot(episodes, rewards)
    plt.xlabel("Episode")
    plt.ylabel("Average reward")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_allocation_heatmap(
    mechanism: Mechanism,
    spec: AuctionSpec,
    path: Union[str, Path],
    grid_size: int = 50,
    bidder_index: int = 0,
) -> None:
    _require_matplotlib()
    if spec.n_bidders != 2:
        raise ValueError("allocation heatmap requires exactly 2 bidders")

    b0_vals = np.linspace(spec.min_valuation, spec.max_valuation, grid_size)
    b1_vals = np.linspace(spec.min_valuation, spec.max_valuation, grid_size)
    wins = np.zeros((grid_size, grid_size))

    for i, b0 in enumerate(b0_vals):
        for j, b1 in enumerate(b1_vals):
            state = AuctionState(bids=[float(b0), float(b1)])
            action = mechanism.act(state, deterministic=True)
            wins[i, j] = 1.0 if action.allocation == bidder_index else 0.0

    plt.figure(figsize=(6, 5))
    plt.imshow(
        wins,
        origin="lower",
        extent=[spec.min_valuation, spec.max_valuation, spec.min_valuation, spec.max_valuation],
        cmap="RdBu",
        vmin=0,
        vmax=1,
    )
    plt.colorbar(label=f"P(bidder {bidder_index} wins)")
    plt.xlabel("Bidder 1 bid")
    plt.ylabel("Bidder 0 bid")
    plt.title("Allocation Heatmap")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_payment_heatmap(
    mechanism: Mechanism,
    spec: AuctionSpec,
    path: Union[str, Path],
    grid_size: int = 50,
    bidder_index: int = 0,
) -> None:
    _require_matplotlib()
    if spec.n_bidders != 2:
        raise ValueError("payment heatmap requires exactly 2 bidders")

    b0_vals = np.linspace(spec.min_valuation, spec.max_valuation, grid_size)
    b1_vals = np.linspace(spec.min_valuation, spec.max_valuation, grid_size)
    payments = np.full((grid_size, grid_size), np.nan)

    for i, b0 in enumerate(b0_vals):
        for j, b1 in enumerate(b1_vals):
            bids = [float(b0), float(b1)]
            state = AuctionState(bids=bids)
            action = mechanism.act(state, deterministic=True)
            if action.allocation == bidder_index:
                payment = payment_from_index(action.payment_index, spec)
                payments[i, j] = min(payment, bids[bidder_index])

    plt.figure(figsize=(6, 5))
    plt.imshow(
        payments,
        origin="lower",
        extent=[spec.min_valuation, spec.max_valuation, spec.min_valuation, spec.max_valuation],
        cmap="viridis",
    )
    plt.colorbar(label="Payment (if bidder wins)")
    plt.xlabel("Bidder 1 bid")
    plt.ylabel("Bidder 0 bid")
    plt.title("Payment Heatmap")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _require_matplotlib() -> None:
    if plt is None or np is None:
        raise RuntimeError("matplotlib and numpy are required for plotting")
