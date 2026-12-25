from .base import BidderModel


class TruthfulBidder(BidderModel):
    def bid(self, valuation: float, context=None) -> float:
        return float(valuation)
