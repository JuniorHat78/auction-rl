from typing import Sequence

from .base import BidderModel


class BestResponseBidder(BidderModel):
    """Bidder that plays a learned/computed equilibrium bid curve b(v) via linear interpolation."""

    def __init__(
        self,
        val_grid: Sequence[float],
        bid_curve: Sequence[float],
    ) -> None:
        if len(val_grid) != len(bid_curve) or len(val_grid) == 0:
            raise ValueError("val_grid and bid_curve must be non-empty and equal length")
        self.val_grid = [float(v) for v in val_grid]
        self.bid_curve = [float(b) for b in bid_curve]

    def bid(self, valuation: float, context=None) -> float:
        v = float(valuation)
        if v <= self.val_grid[0]:
            return self.bid_curve[0]
        if v >= self.val_grid[-1]:
            return self.bid_curve[-1]
        for i in range(len(self.val_grid) - 1):
            v_lo = self.val_grid[i]
            v_hi = self.val_grid[i + 1]
            if v_lo <= v <= v_hi:
                if v_hi == v_lo:
                    return self.bid_curve[i]
                t = (v - v_lo) / (v_hi - v_lo)
                return self.bid_curve[i] * (1.0 - t) + self.bid_curve[i + 1] * t
        return self.bid_curve[-1]
