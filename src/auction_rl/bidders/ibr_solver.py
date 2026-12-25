from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class IBREquilibriumResult:
    """Bayes-Nash equilibrium solution computed via vectorized Iterated Best Response."""

    strategies: torch.Tensor  # (..., n, G_v, M)
    bid_marginals: torch.Tensor  # (..., n, M)
    mean_bids: torch.Tensor  # (..., n, G_v)
    revenue: torch.Tensor  # (...)
    truthful_revenue: torch.Tensor  # (...)
    exploitability: torch.Tensor  # (...) mean BNE exploitability
    max_exploitability: torch.Tensor  # (...) max BNE exploitability
    truthful_regret: torch.Tensor  # (...) mean interim regret of truthful bidding
    no_sale_rate: torch.Tensor  # (...) equilibrium no-sale probability
    ex_post_ir_violation: torch.Tensor  # (...) expected max(0, p_i - v_i) when winning


def _truthful_strategy(val_grid: torch.Tensor, bid_grid: torch.Tensor) -> torch.Tensor:
    """Nearest bid-grid index <= v (or nearest overall) to each valuation, shape (n, G_v, M)."""
    # val_grid: (n, G_v), bid_grid: (n, M)
    diffs = (val_grid.unsqueeze(-1) - bid_grid.unsqueeze(-2)).abs()
    nearest = diffs.argmin(dim=-1)  # (n, G_v)
    return torch.nn.functional.one_hot(nearest, num_classes=bid_grid.shape[-1]).float()


def _valid_bid_mask(val_grid: torch.Tensor, bid_grid: torch.Tensor) -> torch.Tensor:
    """Boolean mask (n, G_v, M) of individually rational bids b <= v (always allows bid index 0)."""
    mask = bid_grid.unsqueeze(-2) <= (val_grid.unsqueeze(-1) + 1e-6)
    mask[..., 0] = True
    return mask


def solve_bne_2bidder_batch(
    alloc_table: torch.Tensor,
    pay_table: torch.Tensor,
    val_grid: torch.Tensor,
    bid_grid: torch.Tensor,
    iters: int = 35,
    beta_start: float = 250.0,
    beta_end: float = 5000.0,
    tie_break: float = 1e-6,
    tremble: float = 0.003,
    no_overbidding: bool = True,
    init_strategies: Optional[torch.Tensor] = None,
) -> IBREquilibriumResult:
    """Solve approximate Bayes-Nash Equilibrium for a batch of P two-bidder mechanisms.

    Args:
        alloc_table: (P, M, M, 3) allocation probabilities [bidder0, bidder1, no_sale].
        pay_table: (P, M, M, 2) conditional payment if bidder i wins.
        val_grid: (2, G_v) equal-probability quantile valuations per bidder.
        bid_grid: (2, M) candidate bids per bidder.
        iters: Number of damped Gauss-Seidel best-response iterations.
        beta_start: Initial softmax inverse temperature for quantal best response.
        beta_end: Final softmax inverse temperature.
        tie_break: Tiny bid-cost tie-breaker so zero-surplus types opt out (bid 0).
        no_overbidding: If True, restrict candidate bids to b_i <= v_i (guarantees ex-post IR
            whenever p_i(b) <= b_i).
        init_strategies: Optional warm-start strategies (P, 2, G_v, M).
    """
    device = alloc_table.device
    P, M, _, _ = alloc_table.shape
    val_grid = val_grid.to(device)
    bid_grid = bid_grid.to(device)
    G_v = val_grid.shape[1]

    # Expected allocation and payment tables: (P, M, M)
    g0 = alloc_table[..., 0].contiguous()
    g1 = alloc_table[..., 1].contiguous()
    no_sale = alloc_table[..., 2].contiguous()
    p0 = pay_table[..., 0].contiguous()
    p1 = pay_table[..., 1].contiguous()
    ep0 = (g0 * p0).contiguous()
    ep1 = (g1 * p1).contiguous()
    rev_table = (ep0 + ep1).contiguous()

    # Normalized bid tie-breaker: (1, 1, M)
    scales = bid_grid[:, -1].clamp(min=1e-6)
    tie_pen0 = tie_break * (bid_grid[0] / scales[0]).view(1, 1, M)
    tie_pen1 = tie_break * (bid_grid[1] / scales[1]).view(1, 1, M)

    v0 = val_grid[0].view(1, G_v, 1)
    v1 = val_grid[1].view(1, G_v, 1)

    if no_overbidding:
        valid_mask = _valid_bid_mask(val_grid, bid_grid)  # (2, G_v, M)
        mask0 = valid_mask[0].unsqueeze(0)  # (1, G_v, M)
        mask1 = valid_mask[1].unsqueeze(0)  # (1, G_v, M)
    else:
        mask0 = None
        mask1 = None

    truthful = _truthful_strategy(val_grid, bid_grid)  # (2, G_v, M)
    if no_overbidding:
        # Ensure truthful strategy respects mask (highest valid bid <= v)
        valid_mask = _valid_bid_mask(val_grid, bid_grid)
        truthful = torch.zeros_like(truthful)
        for i in range(2):
            last_valid = valid_mask[i].long().sum(dim=-1) - 1
            truthful[i] = torch.nn.functional.one_hot(last_valid, num_classes=M).float()

    if init_strategies is None:
        # Start near truthful bidding so weakly-dominant IC mechanisms stay at the truthful BNE
        sigma0 = truthful[0].unsqueeze(0).expand(P, G_v, M).clone()
        sigma1 = truthful[1].unsqueeze(0).expand(P, G_v, M).clone()
    else:
        sigma0 = init_strategies[:, 0].to(device).clone()
        sigma1 = init_strategies[:, 1].to(device).clone()

    if no_overbidding:
        sigma0 = sigma0 * mask0.float()
        sigma0 = sigma0 / sigma0.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        sigma1 = sigma1 * mask1.float()
        sigma1 = sigma1 / sigma1.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    q0 = sigma0.mean(dim=1)  # (P, M)
    q1 = sigma1.mean(dim=1)  # (P, M)

    # Gauss-Seidel damped quantal best response with Selten trembling-hand refinement
    # (tiny uniform opponent tremble eliminates weakly dominated underbidding equilibria
    # in second-price / Myerson auctions while preserving exact opt-out below reserves)
    g1_T = g1.transpose(1, 2).contiguous()
    ep1_T = ep1.transpose(1, 2).contiguous()
    unif_q = torch.full((1, M), 1.0 / M, device=device)
    neg_inf = -1e9

    for t in range(iters):
        frac = t / max(1, iters - 1)
        beta = beta_start + (beta_end - beta_start) * frac
        eta = max(0.20, 1.8 / (t + 2.0))
        t_eff = tremble * (1.0 - 0.5 * frac)

        # --- Update Bidder 0 given trembled q1 ---
        q1_tremb = ((1.0 - t_eff) * q1 + t_eff * unif_q).unsqueeze(-1)
        bar_g0 = torch.bmm(g0, q1_tremb).squeeze(-1)
        bar_p0 = torch.bmm(ep0, q1_tremb).squeeze(-1)
        u0 = v0 * bar_g0.unsqueeze(1) - bar_p0.unsqueeze(1)
        logits0 = beta * (u0 - tie_pen0)
        if mask0 is not None:
            logits0 = logits0.masked_fill(~mask0, neg_inf)
        br0 = torch.softmax(logits0, dim=-1)
        sigma0 = (1.0 - eta) * sigma0 + eta * br0
        q0 = sigma0.mean(dim=1)

        # --- Update Bidder 1 given updated trembled q0 ---
        q0_tremb = ((1.0 - t_eff) * q0 + t_eff * unif_q).unsqueeze(-1)
        bar_g1 = torch.bmm(g1_T, q0_tremb).squeeze(-1)
        bar_p1 = torch.bmm(ep1_T, q0_tremb).squeeze(-1)
        u1 = v1 * bar_g1.unsqueeze(1) - bar_p1.unsqueeze(1)
        logits1 = beta * (u1 - tie_pen1)
        if mask1 is not None:
            logits1 = logits1.masked_fill(~mask1, neg_inf)
        br1 = torch.softmax(logits1, dim=-1)
        sigma1 = (1.0 - eta) * sigma1 + eta * br1
        q1 = sigma1.mean(dim=1)

    # Final exact utility and exploitability evaluation (unpenalized, over allowed bid set)
    bar_g0 = torch.bmm(g0, q1.unsqueeze(-1)).squeeze(-1)
    bar_p0 = torch.bmm(ep0, q1.unsqueeze(-1)).squeeze(-1)
    u0 = v0 * bar_g0.unsqueeze(1) - bar_p0.unsqueeze(1)
    played_u0 = (sigma0 * u0).sum(dim=-1)
    best_u0 = (u0.masked_fill(~mask0, neg_inf) if mask0 is not None else u0).max(dim=-1).values
    exp0 = (best_u0 - played_u0).clamp(min=0.0)

    bar_g1 = torch.bmm(g1_T, q0.unsqueeze(-1)).squeeze(-1)
    bar_p1 = torch.bmm(ep1_T, q0.unsqueeze(-1)).squeeze(-1)
    u1 = v1 * bar_g1.unsqueeze(1) - bar_p1.unsqueeze(1)
    played_u1 = (sigma1 * u1).sum(dim=-1)
    best_u1 = (u1.masked_fill(~mask1, neg_inf) if mask1 is not None else u1).max(dim=-1).values
    exp1 = (best_u1 - played_u1).clamp(min=0.0)

    mean_exp = 0.5 * (exp0.mean(dim=-1) + exp1.mean(dim=-1))
    max_exp = torch.maximum(exp0.max(dim=-1).values, exp1.max(dim=-1).values)

    # Equilibrium revenue and no-sale rate
    revenue = torch.bmm(q0.unsqueeze(1), torch.bmm(rev_table, q1.unsqueeze(-1))).squeeze(-1).squeeze(-1)
    no_sale_rate = torch.bmm(q0.unsqueeze(1), torch.bmm(no_sale, q1.unsqueeze(-1))).squeeze(-1).squeeze(-1)

    # Exact ex-post IR violation: E[g_i * max(0, p_i - v_i)]
    # When no_overbidding=True and p_i <= b_i <= v_i, this is identically 0.0
    if no_overbidding:
        ex_post_ir = torch.zeros(P, device=device)
    else:
        # Upper-bound check via max conditional payment vs valuation
        max_p0_m = p0.max(dim=-1).values  # (P, M)
        max_p1_m = p1.max(dim=-2).values  # (P, M)
        viol0 = (sigma0 * (max_p0_m.unsqueeze(1) - v0).clamp(min=0.0)).sum(dim=-1).mean(dim=-1)
        viol1 = (sigma1 * (max_p1_m.unsqueeze(1) - v1).clamp(min=0.0)).sum(dim=-1).mean(dim=-1)
        ex_post_ir = 0.5 * (viol0 + viol1)

    # Truthful revenue and interim regret of truthful bidding (for comparison)
    tq0 = truthful[0].mean(dim=0).unsqueeze(0).expand(P, M)
    tq1 = truthful[1].mean(dim=0).unsqueeze(0).expand(P, M)
    truthful_revenue = torch.bmm(tq0.unsqueeze(1), torch.bmm(rev_table, tq1.unsqueeze(-1))).squeeze(-1).squeeze(-1)

    t_bar_g0 = torch.bmm(g0, tq1.unsqueeze(-1)).squeeze(-1)
    t_bar_p0 = torch.bmm(ep0, tq1.unsqueeze(-1)).squeeze(-1)
    tu0 = v0 * t_bar_g0.unsqueeze(1) - t_bar_p0.unsqueeze(1)
    tu0_max = (tu0.masked_fill(~mask0, neg_inf) if mask0 is not None else tu0).max(dim=-1).values
    t_reg0 = (tu0_max - (truthful[0].unsqueeze(0) * tu0).sum(dim=-1)).clamp(min=0.0)

    t_bar_g1 = torch.bmm(g1_T, tq0.unsqueeze(-1)).squeeze(-1)
    t_bar_p1 = torch.bmm(ep1_T, tq0.unsqueeze(-1)).squeeze(-1)
    tu1 = v1 * t_bar_g1.unsqueeze(1) - t_bar_p1.unsqueeze(1)
    tu1_max = (tu1.masked_fill(~mask1, neg_inf) if mask1 is not None else tu1).max(dim=-1).values
    t_reg1 = (tu1_max - (truthful[1].unsqueeze(0) * tu1).sum(dim=-1)).clamp(min=0.0)
    truthful_regret = 0.5 * (t_reg0.mean(dim=-1) + t_reg1.mean(dim=-1))

    strategies = torch.stack([sigma0, sigma1], dim=1)  # (P, 2, G_v, M)
    bid_marginals = torch.stack([q0, q1], dim=1)  # (P, 2, M)
    mean_bids = torch.stack(
        [
            (sigma0 * bid_grid[0].view(1, 1, M)).sum(dim=-1),
            (sigma1 * bid_grid[1].view(1, 1, M)).sum(dim=-1),
        ],
        dim=1,
    )  # (P, 2, G_v)

    return IBREquilibriumResult(
        strategies=strategies,
        bid_marginals=bid_marginals,
        mean_bids=mean_bids,
        revenue=revenue,
        truthful_revenue=truthful_revenue,
        exploitability=mean_exp,
        max_exploitability=max_exp,
        truthful_regret=truthful_regret,
        no_sale_rate=no_sale_rate,
        ex_post_ir_violation=ex_post_ir,
    )


def solve_bne_2bidder(
    alloc_table: torch.Tensor,
    pay_table: torch.Tensor,
    val_grid: torch.Tensor,
    bid_grid: torch.Tensor,
    iters: int = 45,
    beta_start: float = 250.0,
    beta_end: float = 6000.0,
    tie_break: float = 1e-6,
    no_overbidding: bool = True,
) -> IBREquilibriumResult:
    """Single-mechanism wrapper around solve_bne_2bidder_batch."""
    res = solve_bne_2bidder_batch(
        alloc_table.unsqueeze(0),
        pay_table.unsqueeze(0),
        val_grid=val_grid,
        bid_grid=bid_grid,
        iters=iters,
        beta_start=beta_start,
        beta_end=beta_end,
        tie_break=tie_break,
        no_overbidding=no_overbidding,
    )
    return IBREquilibriumResult(
        strategies=res.strategies.squeeze(0),
        bid_marginals=res.bid_marginals.squeeze(0),
        mean_bids=res.mean_bids.squeeze(0),
        revenue=res.revenue.squeeze(0),
        truthful_revenue=res.truthful_revenue.squeeze(0),
        exploitability=res.exploitability.squeeze(0),
        max_exploitability=res.max_exploitability.squeeze(0),
        truthful_regret=res.truthful_regret.squeeze(0),
        no_sale_rate=res.no_sale_rate.squeeze(0),
        ex_post_ir_violation=res.ex_post_ir_violation.squeeze(0),
    )


def build_2bidder_mesh(bid_grid: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Construct full (M, M, 2) bid pair mesh from bid_grid (2, M)."""
    M = bid_grid.shape[1]
    b0 = bid_grid[0].view(M, 1).expand(M, M)
    b1 = bid_grid[1].view(1, M).expand(M, M)
    return torch.stack([b0, b1], dim=-1), M
