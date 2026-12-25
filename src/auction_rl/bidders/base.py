from abc import ABC, abstractmethod
from typing import Any


class BidderModel(ABC):
    @abstractmethod
    def bid(self, valuation: float, context: Any = None) -> float:
        raise NotImplementedError
