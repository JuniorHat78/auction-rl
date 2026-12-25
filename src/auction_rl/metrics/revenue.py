from ..core.types import AuctionOutcome


def revenue(outcome: AuctionOutcome) -> float:
    return float(outcome.payment)
