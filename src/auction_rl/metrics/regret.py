from typing import Optional, Sequence

from ..core.types import AuctionState
from ..env.auction_env import AuctionEnv
from ..mechanism.base import Mechanism


def episode_regret(
    env: AuctionEnv,
    mechanism: Mechanism,
    state: AuctionState,
    valuations: Sequence[float],
    deviation_grid: Optional[Sequence[float]] = None,
    deterministic: bool = True,
) -> float:
    if deviation_grid is None:
        deviation_grid = env.spec.payment_grid()

    n_bidders = env.spec.n_bidders
    truthful_action = mechanism.act(state, deterministic=deterministic)
    truthful_outcome = env.evaluate_action(state, valuations, truthful_action)

    truthful_utilities = [
        _utility(truthful_outcome, i, valuations) for i in range(n_bidders)
    ]

    total_regret = 0.0
    for i in range(n_bidders):
        best_utility = truthful_utilities[i]
        for fake_bid in deviation_grid:
            fake_bids = list(state.bids)
            fake_bids[i] = fake_bid
            fake_state = AuctionState(bids=fake_bids)

            fake_action = mechanism.act(fake_state, deterministic=deterministic)
            fake_outcome = env.evaluate_action(fake_state, valuations, fake_action)

            best_utility = max(best_utility, _utility(fake_outcome, i, valuations))

        total_regret += best_utility - truthful_utilities[i]

    return total_regret / n_bidders


def ex_post_regret(
    env: AuctionEnv,
    mechanism: Mechanism,
    samples: int = 1000,
    deviation_grid: Optional[Sequence[float]] = None,
    deterministic: bool = True,
) -> float:
    if deviation_grid is None:
        deviation_grid = env.spec.payment_grid()

    total_regret = 0.0

    for _ in range(samples):
        state = env.reset()
        valuations = env.get_valuations()

        total_regret += episode_regret(
            env,
            mechanism,
            state,
            valuations,
            deviation_grid=deviation_grid,
            deterministic=deterministic,
        )

    return total_regret / samples


def _utility(outcome, bidder_index: int, valuations: Sequence[float]) -> float:
    if outcome.sold and outcome.allocation == bidder_index:
        return float(valuations[bidder_index] - outcome.payment)
    return 0.0
