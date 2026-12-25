from ..core.spec import AuctionSpec


def clamp_allocation(allocation: int, spec: AuctionSpec) -> int:
    max_index = spec.n_bidders if spec.allow_no_sale else spec.n_bidders - 1
    return max(0, min(allocation, max_index))


def clamp_payment_index(payment_index: int, spec: AuctionSpec) -> int:
    return max(0, min(payment_index, spec.payment_bins - 1))
