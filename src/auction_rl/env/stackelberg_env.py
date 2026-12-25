from dataclasses import dataclass
from typing import Dict, Optional

import torch

from ..baselines.batched import FirstPriceBatched, SecondPriceBatched
from ..baselines.myerson import MyersonAuction
from ..bidders.ibr_solver import (
    IBREquilibriumResult,
    build_2bidder_mesh,
    solve_bne_2bidder,
    solve_bne_2bidder_batch,
)
from ..bidders.learning_bidders import HedgeEvalResult, evaluate_with_hedge_bidders
from ..distributions.product import ProductDistribution


@dataclass
class BaselineBenchmark:
    name: str
    truthful_revenue: float
    bne_revenue: float
    bne_exploitability: float
    truthful_regret: float
    no_sale_rate: float
    hedge_revenue: float
    bne_result: IBREquilibriumResult


class StackelbergAuctionEnv:
    """Vectorized 2-bidder Stackelberg auction environment for RL mechanism design.

    Given a ProductDistribution over bidder valuations, precomputes exact equal-mass
    quantile valuation grids and bid meshes so any batched mechanism can be evaluated
    under both truthful bidding, Bayes-Nash Equilibrium (IBR), and online learning
    (Hedge/MWU) bidders in milliseconds on CPU.
    """

    def __init__(
        self,
        distribution: ProductDistribution,
        val_grid_size: int = 36,
        bid_grid_size: int = 37,
        ibr_iters: int = 20,
        eval_ibr_iters: int = 60,
        no_overbidding: bool = True,
        device: str = "cpu",
    ) -> None:
        if distribution.n_bidders != 2:
            raise ValueError("StackelbergAuctionEnv currently supports 2 bidders")
        self.distribution = distribution
        self.n_bidders = 2
        self.val_grid_size = val_grid_size
        self.bid_grid_size = bid_grid_size
        self.ibr_iters = ibr_iters
        self.eval_ibr_iters = eval_ibr_iters
        self.no_overbidding = no_overbidding
        self.device = device

        self.val_grid = distribution.quantile_grid(val_grid_size).to(device)  # (2, G_v)
        # Align bid_grid with [low_i] U val_grid when bid_grid_size == val_grid_size + 1
        # so every valuation type has an exact truthful bid b_i = v_i with zero half-step bias
        if bid_grid_size == val_grid_size + 1:
            lows = torch.tensor(
                distribution.min_valuations(), dtype=torch.float32, device=device
            ).unsqueeze(1)
            self.bid_grid = torch.cat([lows, self.val_grid], dim=1)  # (2, G_v + 1)
        else:
            self.bid_grid = distribution.bid_grid(bid_grid_size).to(device)  # (2, M)
        self.bid_mesh, self.M = build_2bidder_mesh(self.bid_grid)  # (M, M, 2)
        self.bid_mesh = self.bid_mesh.to(device)
        self.flat_mesh = self.bid_mesh.reshape(-1, 2)  # (M*M, 2)
        self.scales = torch.tensor(
            distribution.max_valuations(), dtype=torch.float32, device=device
        )

    def exact_myerson_revenue(self, grid_size: int = 128) -> float:
        """High-resolution continuous exact Myerson revenue (no bid-grid snapping)."""
        q = self.distribution.quantile_grid(grid_size).to(self.device)  # (2, G)
        v0 = q[0].view(grid_size, 1).expand(grid_size, grid_size)
        v1 = q[1].view(1, grid_size).expand(grid_size, grid_size)
        mesh = torch.stack([v0, v1], dim=-1)
        myerson = MyersonAuction(self.distribution)
        with torch.no_grad():
            alloc, pay = myerson.forward_batch(mesh)
            rev = (alloc[..., 0] * pay[..., 0] + alloc[..., 1] * pay[..., 1]).mean()
        return float(rev.item())

    def mechanism_tables(self, mechanism) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate a BatchedMechanism on the full (M, M, 2) bid mesh."""
        with torch.no_grad():
            alloc, pay = mechanism.forward_batch(self.bid_mesh)
        return alloc, pay

    def evaluate_mechanism(
        self,
        mechanism,
        ibr_iters: Optional[int] = None,
        run_hedge: bool = True,
        hedge_rounds: int = 300,
    ) -> tuple[IBREquilibriumResult, Optional[HedgeEvalResult]]:
        alloc, pay = self.mechanism_tables(mechanism)
        bne = solve_bne_2bidder(
            alloc,
            pay,
            val_grid=self.val_grid,
            bid_grid=self.bid_grid,
            iters=ibr_iters or self.eval_ibr_iters,
            no_overbidding=self.no_overbidding,
        )
        hedge = (
            evaluate_with_hedge_bidders(
                alloc,
                pay,
                val_grid=self.val_grid,
                bid_grid=self.bid_grid,
                rounds=hedge_rounds,
                no_overbidding=self.no_overbidding,
            )
            if run_hedge
            else None
        )
        return bne, hedge

    def evaluate_policy_tables_batch(
        self,
        alloc_batch: torch.Tensor,
        pay_batch: torch.Tensor,
        ibr_iters: Optional[int] = None,
        init_strategies: Optional[torch.Tensor] = None,
    ) -> IBREquilibriumResult:
        """Solve BNE simultaneously for a batch of P policies given their (P, M, M, *) tables."""
        return solve_bne_2bidder_batch(
            alloc_batch,
            pay_batch,
            val_grid=self.val_grid,
            bid_grid=self.bid_grid,
            iters=ibr_iters or self.ibr_iters,
            no_overbidding=self.no_overbidding,
            init_strategies=init_strategies,
        )

    def benchmark_baselines(self) -> Dict[str, BaselineBenchmark]:
        """Evaluate First-Price, Second-Price, Reserve First-Price, and exact General Myerson."""
        reserves = [d.reserve_price() for d in self.distribution.distributions]
        baselines = {
            "first_price": FirstPriceBatched(2),
            "second_price": SecondPriceBatched(2),
            "first_price_myerson_reserve": FirstPriceBatched(2, reserves=reserves),
            "myerson": MyersonAuction(self.distribution),
        }
        results: Dict[str, BaselineBenchmark] = {}
        for name, mech in baselines.items():
            bne, hedge = self.evaluate_mechanism(mech, run_hedge=True)
            results[name] = BaselineBenchmark(
                name=name,
                truthful_revenue=float(bne.truthful_revenue.item()),
                bne_revenue=float(bne.revenue.item()),
                bne_exploitability=float(bne.exploitability.item()),
                truthful_regret=float(bne.truthful_regret.item()),
                no_sale_rate=float(bne.no_sale_rate.item()),
                hedge_revenue=hedge.mean_tail_revenue if hedge else 0.0,
                bne_result=bne,
            )
        return results
