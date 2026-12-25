from dataclasses import dataclass
from typing import List

import torch


@dataclass
class HedgeEvalResult:
    """Result of running independent online-learning (Hedge / MWU) bidders against a mechanism."""

    final_revenue: float
    mean_tail_revenue: float
    revenue_history: List[float]
    final_mean_bids: torch.Tensor  # (2, G_v)
    final_exploitability: float


def evaluate_with_hedge_bidders(
    alloc_table: torch.Tensor,
    pay_table: torch.Tensor,
    val_grid: torch.Tensor,
    bid_grid: torch.Tensor,
    rounds: int = 300,
    lr: float = 15.0,
    tail_window: int = 60,
    no_overbidding: bool = True,
) -> HedgeEvalResult:
    """Simulate two independent multiplicative-weights (Hedge / no-regret) learning bidders.

    Each bidder starts from a uniform random strategy over its individually rational bid
    set (b_i <= v_i when no_overbidding=True) and independently updates via Hedge (MWU)
    from realized expected payoffs against the opponent's empirical play.
    """
    device = alloc_table.device
    M = bid_grid.shape[1]
    G_v = val_grid.shape[1]

    g0 = alloc_table[..., 0].to(device)  # (M, M)
    g1 = alloc_table[..., 1].to(device)  # (M, M)
    ep0 = g0 * pay_table[..., 0].to(device)
    ep1 = g1 * pay_table[..., 1].to(device)
    rev_table = ep0 + ep1

    v0 = val_grid[0].to(device).view(G_v, 1)
    v1 = val_grid[1].to(device).view(G_v, 1)

    if no_overbidding:
        mask0 = bid_grid[0].to(device).unsqueeze(0) <= (v0 + 1e-6)
        mask0[:, 0] = True
        mask1 = bid_grid[1].to(device).unsqueeze(0) <= (v1 + 1e-6)
        mask1[:, 0] = True
    else:
        mask0 = None
        mask1 = None

    neg_inf = -1e9
    logits0 = torch.zeros((G_v, M), device=device)
    logits1 = torch.zeros((G_v, M), device=device)
    if mask0 is not None:
        logits0 = logits0.masked_fill(~mask0, neg_inf)
        logits1 = logits1.masked_fill(~mask1, neg_inf)

    revenue_history: List[float] = []
    for _ in range(rounds):
        sigma0 = torch.softmax(logits0, dim=-1)
        sigma1 = torch.softmax(logits1, dim=-1)
        q0 = sigma0.mean(dim=0)
        q1 = sigma1.mean(dim=0)

        rev = float((q0 @ rev_table @ q1).item())
        revenue_history.append(rev)

        u0 = v0 * (g0 @ q1).unsqueeze(0) - (ep0 @ q1).unsqueeze(0)
        u1 = v1 * (q0 @ g1).unsqueeze(0) - (q0 @ ep1).unsqueeze(0)

        logits0 = logits0 + lr * u0
        logits1 = logits1 + lr * u1
        if mask0 is not None:
            logits0 = logits0.masked_fill(~mask0, neg_inf)
            logits1 = logits1.masked_fill(~mask1, neg_inf)
        logits0 = logits0 - logits0.max(dim=-1, keepdim=True).values
        logits1 = logits1 - logits1.max(dim=-1, keepdim=True).values
        if mask0 is not None:
            logits0 = logits0.masked_fill(~mask0, neg_inf)
            logits1 = logits1.masked_fill(~mask1, neg_inf)

    sigma0 = torch.softmax(logits0, dim=-1)
    sigma1 = torch.softmax(logits1, dim=-1)
    q0 = sigma0.mean(dim=0)
    q1 = sigma1.mean(dim=0)

    u0 = v0 * (g0 @ q1).unsqueeze(0) - (ep0 @ q1).unsqueeze(0)
    u1 = v1 * (q0 @ g1).unsqueeze(0) - (q0 @ ep1).unsqueeze(0)
    u0_max = (u0.masked_fill(~mask0, neg_inf) if mask0 is not None else u0).max(dim=-1).values
    u1_max = (u1.masked_fill(~mask1, neg_inf) if mask1 is not None else u1).max(dim=-1).values
    exp0 = (u0_max - (sigma0 * u0).sum(dim=-1)).clamp(min=0.0).mean()
    exp1 = (u1_max - (sigma1 * u1).sum(dim=-1)).clamp(min=0.0).mean()

    mean_bids = torch.stack(
        [
            (sigma0 * bid_grid[0].to(device).unsqueeze(0)).sum(dim=-1),
            (sigma1 * bid_grid[1].to(device).unsqueeze(0)).sum(dim=-1),
        ],
        dim=0,
    )
    tail = revenue_history[-min(tail_window, len(revenue_history)) :]
    return HedgeEvalResult(
        final_revenue=revenue_history[-1],
        mean_tail_revenue=sum(tail) / len(tail),
        revenue_history=revenue_history,
        final_mean_bids=mean_bids,
        final_exploitability=float((0.5 * (exp0 + exp1)).item()),
    )
