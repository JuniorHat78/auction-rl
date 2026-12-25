from abc import ABC, abstractmethod

from ..core.types import AuctionState, MechanismAction


class Mechanism(ABC):
    @abstractmethod
    def act(self, state: AuctionState, deterministic: bool = True) -> MechanismAction:
        raise NotImplementedError
