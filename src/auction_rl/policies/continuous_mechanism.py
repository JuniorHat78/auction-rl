from typing import Sequence, Tuple

import torch
import torch.nn as nn


class ContinuousMechanismPolicy(nn.Module):
    """Smooth continuous-payment neural auction mechanism with batched multi-policy evaluation.

    Maps bid vector b in R^n (normalized internally by bidder support scales) to:
      - alloc_probs: (..., n + 1) probabilities over [bidder_0, ..., bidder_{n-1}, no_sale]
      - cond_payments: (..., n) conditional payment p_i(b) = sigmoid(raw_p_i) * b_i in [0, b_i]

    Ex-post Individual Rationality (0 <= p_i <= b_i) holds by construction without flat clamping.
    """

    def __init__(
        self,
        n_bidders: int = 2,
        hidden_dim: int = 24,
        scales: Sequence[float] | None = None,
        alloc_logit_scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.n_bidders = n_bidders
        self.hidden_dim = hidden_dim
        self.alloc_logit_scale = float(alloc_logit_scale)

        scale_vals = list(scales) if scales is not None else [1.0] * n_bidders
        self.register_buffer(
            "scales", torch.tensor(scale_vals, dtype=torch.float32).clamp(min=1e-6)
        )

        # Compact 2-layer Tanh MLP (smooth boundaries, small param count ideal for Stackelberg ES)
        self.fc1 = nn.Linear(n_bidders, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.alloc_head = nn.Linear(hidden_dim, n_bidders + 1)
        self.pay_head = nn.Linear(hidden_dim, n_bidders)

        # Separate parameter for PPO continuous exploration std (not included in policy eval)
        self.pay_log_std = nn.Parameter(torch.full((n_bidders,), -0.8))

        # Parameter layout metadata for zero-copy batched multi-policy evaluation
        self._policy_layers = (self.fc1, self.fc2, self.alloc_head, self.pay_head)
        self._param_shapes = [p.shape for layer in self._policy_layers for p in layer.parameters()]
        self._param_sizes = [p.numel() for layer in self._policy_layers for p in layer.parameters()]
        self.num_policy_params = sum(self._param_sizes)

        self._init_weights()

    def _init_weights(self) -> None:
        for layer in (self.fc1, self.fc2):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.alloc_head.weight, gain=0.5)
        nn.init.zeros_(self.alloc_head.bias)
        nn.init.orthogonal_(self.pay_head.weight, gain=0.5)
        # Start payment fraction near ~0.73 so initial revenues are informative
        nn.init.constant_(self.pay_head.bias, 1.0)

    def raw_heads(self, bids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = bids / self.scales
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        alloc_logits = self.alloc_head(h) * self.alloc_logit_scale
        pay_logits = self.pay_head(h)
        return alloc_logits, pay_logits

    def forward_batch(self, bids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alloc_logits, pay_logits = self.raw_heads(bids)
        alloc_probs = torch.softmax(alloc_logits, dim=-1)
        pay_frac = torch.sigmoid(pay_logits)
        cond_payments = pay_frac * bids.clamp(min=0.0)
        return alloc_probs, cond_payments

    def get_flat_params(self) -> torch.Tensor:
        return torch.cat(
            [p.detach().reshape(-1) for layer in self._policy_layers for p in layer.parameters()]
        )

    def set_flat_params(self, flat: torch.Tensor) -> None:
        offset = 0
        with torch.no_grad():
            for layer in self._policy_layers:
                for p in layer.parameters():
                    n = p.numel()
                    p.copy_(flat[offset : offset + n].view_as(p))
                    offset += n

    def forward_param_batch(
        self, flat_params: torch.Tensor, bids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate P parameter vectors simultaneously on a shared bid grid (..., n).

        Args:
            flat_params: (P, num_policy_params)
            bids: (..., n) shared bid tensor (e.g. (M, M, 2))

        Returns:
            alloc_probs: (P, ..., n + 1)
            cond_payments: (P, ..., n)
        """
        P = flat_params.shape[0]
        orig_shape = bids.shape[:-1]
        N = bids.reshape(-1, self.n_bidders).shape[0]
        flat_bids = bids.reshape(N, self.n_bidders).to(flat_params.device)
        x = flat_bids / self.scales.to(flat_params.device)  # (N, n)

        # Unpack parameter slices: [W1, b1, W2, b2, Wa, ba, Wp, bp]
        views = []
        offset = 0
        for shape, size in zip(self._param_shapes, self._param_sizes):
            views.append(flat_params[:, offset : offset + size].view(P, *shape))
            offset += size
        w1, b1, w2, b2, wa, ba, wp, bp = views

        # Layer 1: BLAS bmm (P, N, n) x (P, n, H) -> (P, N, H)
        x_b = x.unsqueeze(0).expand(P, N, self.n_bidders)
        h1 = torch.tanh(torch.bmm(x_b, w1.transpose(1, 2)) + b1.unsqueeze(1))
        # Layer 2: (P, N, H) x (P, H, H) -> (P, N, H)
        h2 = torch.tanh(torch.bmm(h1, w2.transpose(1, 2)) + b2.unsqueeze(1))
        # Heads
        alloc_logits = (
            torch.bmm(h2, wa.transpose(1, 2)) + ba.unsqueeze(1)
        ) * self.alloc_logit_scale
        pay_logits = torch.bmm(h2, wp.transpose(1, 2)) + bp.unsqueeze(1)

        alloc_probs = torch.softmax(alloc_logits, dim=-1)
        pay_frac = torch.sigmoid(pay_logits)
        cond_payments = pay_frac * flat_bids.clamp(min=0.0).unsqueeze(0)

        return (
            alloc_probs.reshape(P, *orig_shape, self.n_bidders + 1),
            cond_payments.reshape(P, *orig_shape, self.n_bidders),
        )
