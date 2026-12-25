from ..core.spec import AuctionSpec


def payment_from_index(index: int, spec: AuctionSpec) -> float:
    grid = spec.payment_grid()
    return grid[index]


def nearest_payment_index(payment: float, spec: AuctionSpec) -> int:
    grid = spec.payment_grid()
    return min(range(len(grid)), key=lambda i: abs(grid[i] - payment))
