from typing import Optional, Sequence, Tuple

import torch


class FirstPriceBatched:
    """Exact continuous-payment first-price auction (with optional per-bidder reserve prices)."""

    def __init__(self, n_bidders: int, reserves: Optional[Sequence[float]] = None) -> None:
        self.n_bidders = n_bidders
        self.reserves = (
            torch.tensor(reserves, dtype=torch.float32)
            if reserves is not None
            else torch.zeros(n_bidders, dtype=torch.float32)
        )

    def forward_batch(self, bids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = bids.shape[:-1]
        flat = bids.reshape(-1, self.n_bidders)
        reserves = self.reserves.to(bids.device)

        eligible = flat >= reserves.unsqueeze(0)
        masked_bids = torch.where(eligible, flat, torch.full_like(flat, -1e9))
        max_vals, _ = masked_bids.max(dim=-1, keepdim=True)
        has_winner = (max_vals.squeeze(-1) > -1e8)

        # Break ties uniformly among highest eligible bidders
        is_max = (masked_bids >= max_vals - 1e-12) & eligible
        tie_counts = is_max.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        win_probs = torch.where(
            has_winner.unsqueeze(-1), is_max.float() / tie_counts, torch.zeros_like(flat)
        )
        no_sale = (~has_winner).float().unsqueeze(-1)
        alloc = torch.cat([win_probs, no_sale], dim=-1)
        cond_pay = flat.clamp(min=0.0)
        return (
            alloc.reshape(*orig_shape, self.n_bidders + 1),
            cond_pay.reshape(*orig_shape, self.n_bidders),
        )


class SecondPriceBatched:
    """Exact continuous-payment second-price auction (with optional uniform/per-bidder reserve)."""

    def __init__(self, n_bidders: int, reserves: Optional[Sequence[float]] = None) -> None:
        self.n_bidders = n_bidders
        self.reserves = (
            torch.tensor(reserves, dtype=torch.float32)
            if reserves is not None
            else torch.zeros(n_bidders, dtype=torch.float32)
        )

    def forward_batch(self, bids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = bids.shape[:-1]
        flat = bids.reshape(-1, self.n_bidders)
        reserves = self.reserves.to(bids.device)

        eligible = flat >= reserves.unsqueeze(0)
        masked_bids = torch.where(eligible, flat, torch.full_like(flat, -1e9))
        max_vals, _ = masked_bids.max(dim=-1, keepdim=True)
        has_winner = (max_vals.squeeze(-1) > -1e8)

        is_max = (masked_bids >= max_vals - 1e-12) & eligible
        tie_counts = is_max.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        win_probs = torch.where(
            has_winner.unsqueeze(-1), is_max.float() / tie_counts, torch.zeros_like(flat)
        )
        no_sale = (~has_winner).float().unsqueeze(-1)
        alloc = torch.cat([win_probs, no_sale], dim=-1)

        # Conditional payment for bidder i if i wins = max(reserve_i, max_{j != i} b_j)
        cond_pay = torch.zeros_like(flat)
        for i in range(self.n_bidders):
            others = [j for j in range(self.n_bidders) if j != i]
            if others:
                max_other = flat[:, others].max(dim=-1).values
            else:
                max_other = torch.zeros(flat.shape[0], device=bids.device)
            p_i = torch.maximum(max_other, reserves[i].expand_as(max_other))
            cond_pay[:, i] = torch.minimum(p_i, flat[:, i].clamp(min=0.0))

        return (
            alloc.reshape(*orig_shape, self.n_bidders + 1),
            cond_pay.reshape(*orig_shape, self.n_bidders),
        )
