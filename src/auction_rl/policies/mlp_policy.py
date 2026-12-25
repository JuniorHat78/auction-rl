from typing import Tuple

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from ..core.spec import AuctionSpec
from ..core.types import AuctionState, MechanismAction
from ..mechanism.base import Mechanism


class MLPPolicy(nn.Module, Mechanism):
    def __init__(self, spec: AuctionSpec, hidden_dim: int = 64) -> None:
        super().__init__()
        self.spec = spec
        self.hidden_dim = hidden_dim
        if torch is None:
            raise RuntimeError("torch is required for MLPPolicy")
        self.model = nn.Sequential(
            nn.Linear(spec.n_bidders, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.allocation_head = nn.Linear(hidden_dim, spec.n_bidders + 1)
        self.payment_head = nn.Linear(hidden_dim, spec.payment_bins)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.model(x)
        allocation_logits = self.allocation_head(features)
        payment_logits = self.payment_head(features)
        value = self.value_head(features).squeeze(-1)
        return allocation_logits, payment_logits, value

    def act(self, state: AuctionState, deterministic: bool = True) -> MechanismAction:
        if torch is None:
            raise RuntimeError("torch is required for MLPPolicy")
        x = self._state_to_tensor(state)
        with torch.no_grad():
            allocation_logits, payment_logits, _ = self.forward(x)
            allocation = (
                allocation_logits.argmax(dim=-1)
                if deterministic
                else Categorical(logits=allocation_logits).sample()
            )
            payment = (
                payment_logits.argmax(dim=-1)
                if deterministic
                else Categorical(logits=payment_logits).sample()
            )
        return MechanismAction(
            allocation=int(allocation.item()),
            payment_index=int(payment.item()),
        )

    def sample_action(
        self, state: AuctionState
    ) -> Tuple[MechanismAction, float, float, float]:
        if torch is None:
            raise RuntimeError("torch is required for MLPPolicy")
        x = self._state_to_tensor(state)
        with torch.no_grad():
            allocation_logits, payment_logits, value = self.forward(x)
            allocation_dist = Categorical(logits=allocation_logits)
            payment_dist = Categorical(logits=payment_logits)

            allocation = allocation_dist.sample()
            payment = payment_dist.sample()

            log_prob = allocation_dist.log_prob(allocation) + payment_dist.log_prob(
                payment
            )
            entropy = allocation_dist.entropy() + payment_dist.entropy()

        action = MechanismAction(
            allocation=int(allocation.item()),
            payment_index=int(payment.item()),
        )
        return action, float(log_prob.item()), float(value.item()), float(entropy.item())

    def evaluate_actions(self, states, actions):
        if torch is None:
            raise RuntimeError("torch is required for MLPPolicy")
        if not torch.is_tensor(states):
            states = torch.tensor(
                states, dtype=torch.float32, device=self._device()
            )
        device = states.device
        allocations = torch.tensor(
            [action.allocation for action in actions], dtype=torch.long, device=device
        )
        payments = torch.tensor(
            [action.payment_index for action in actions], dtype=torch.long, device=device
        )

        allocation_logits, payment_logits, values = self.forward(states)
        allocation_dist = Categorical(logits=allocation_logits)
        payment_dist = Categorical(logits=payment_logits)

        log_probs = allocation_dist.log_prob(allocations) + payment_dist.log_prob(
            payments
        )
        entropy = allocation_dist.entropy() + payment_dist.entropy()

        return log_probs, entropy, values

    def _state_to_tensor(self, state: AuctionState):
        return torch.tensor(
            state.bids, dtype=torch.float32, device=self._device()
        ).unsqueeze(0)

    def _device(self):
        return next(self.parameters()).device
