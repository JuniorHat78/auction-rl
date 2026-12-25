from dataclasses import dataclass


@dataclass(frozen=True)
class AuctionSpec:
    n_bidders: int
    min_valuation: float = 0.0
    max_valuation: float = 1.0
    payment_bins: int = 21
    allow_no_sale: bool = True
    shuffle_bidders: bool = False

    def payment_grid(self) -> list[float]:
        if self.payment_bins <= 1:
            return [self.min_valuation]
        step = (self.max_valuation - self.min_valuation) / (self.payment_bins - 1)
        return [self.min_valuation + i * step for i in range(self.payment_bins)]
