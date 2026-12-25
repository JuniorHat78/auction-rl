from dataclasses import dataclass
from typing import List, Optional

import torch

from ..env.stackelberg_env import StackelbergAuctionEnv
from ..policies.continuous_mechanism import ContinuousMechanismPolicy


@dataclass
class StackelbergESMetric:
    step: int
    bne_revenue: float
    truthful_revenue: float
    exploitability: float
    truthful_regret: float
    no_sale_rate: float
    best_bne_revenue: float
    sigma: float


def _centered_ranks(values: torch.Tensor) -> torch.Tensor:
    """Rank-based fitness shaping in [-0.5, 0.5] (Salimans et al. 2017)."""
    order = torch.argsort(values)
    ranks = torch.empty_like(values)
    ranks[order] = torch.arange(len(values), dtype=values.dtype, device=values.device)
    return ranks / (len(values) - 1) - 0.5


class StackelbergESTrainer:
    """Stackelberg RL seller using Antithetic OpenAI-ES over exact BNE/IBR bidder equilibria.

    Why ES instead of myopic PPO:
    In a Stackelberg game, the seller's revenue J(theta, B*(theta)) depends on how equilibrium
    bidders B*(theta) re-optimize their bid shading in response to mechanism changes:
        dJ/dtheta = dJ/dtheta|_B + (dJ/dB) * (dB*/dtheta).
    Perturbing theta -> theta +/- sigma * eps and solving the induced BNE B*(theta +/- sigma * eps)
    gives an unbiased estimator of the FULL Stackelberg total derivative, enabling the seller
    to organically discover reserve prices and asymmetric bidder handicapping.
    """

    def __init__(
        self,
        policy: ContinuousMechanismPolicy,
        lr: float = 0.05,
        sigma_start: float = 0.18,
        sigma_end: float = 0.03,
        num_pairs: int = 16,
        weight_decay: float = 3e-4,
        exploit_penalty: float = 2.5,
        exploit_threshold: float = 0.004,
        truthful_regret_weight: float = 0.0,
        ibr_iters: int = 20,
        warm_start_ibr: bool = True,
        seed: int = 0,
    ) -> None:
        self.policy = policy
        self.lr = lr
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.num_pairs = num_pairs
        self.weight_decay = weight_decay
        self.exploit_penalty = exploit_penalty
        self.exploit_threshold = exploit_threshold
        self.truthful_regret_weight = truthful_regret_weight
        self.ibr_iters = ibr_iters
        self.warm_start_ibr = warm_start_ibr
        self.generator = torch.Generator().manual_seed(seed)

        # Adam state over flat parameter vector
        self.theta = policy.get_flat_params().clone()
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)
        self.t = 0
        self.best_theta = self.theta.clone()
        self.best_score = -1e9
        self.best_bne_revenue = -1e9

    def _adam_ascent_step(self, grad: torch.Tensor) -> None:
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        effective_grad = grad - self.weight_decay * self.theta
        self.m = beta1 * self.m + (1.0 - beta1) * effective_grad
        self.v = beta2 * self.v + (1.0 - beta2) * (effective_grad * effective_grad)
        m_hat = self.m / (1.0 - beta1 ** self.t)
        v_hat = self.v / (1.0 - beta2 ** self.t)
        self.theta = self.theta + self.lr * m_hat / (v_hat.sqrt() + eps)

    def _fitness(self, bne_res) -> torch.Tensor:
        excess_exp = (bne_res.exploitability - self.exploit_threshold).clamp(min=0.0)
        fit = bne_res.revenue - self.exploit_penalty * excess_exp
        if self.truthful_regret_weight > 0.0:
            fit = fit - self.truthful_regret_weight * bne_res.truthful_regret
        return fit

    def _scalar_score(self, bne_res) -> float:
        score = float(bne_res.revenue.item())
        if self.truthful_regret_weight > 0.0:
            score -= self.truthful_regret_weight * float(bne_res.truthful_regret.item())
        return score

    def train(
        self,
        env: StackelbergAuctionEnv,
        steps: int = 160,
        eval_every: int = 20,
        verbose: bool = False,
    ) -> List[StackelbergESMetric]:
        metrics: List[StackelbergESMetric] = []
        D = self.theta.numel()
        P = 2 * self.num_pairs

        # Initial evaluation & warm-start strategy cache
        self.policy.set_flat_params(self.theta)
        init_bne, _ = env.evaluate_mechanism(self.policy, run_hedge=False)
        cached_strat: Optional[torch.Tensor] = init_bne.strategies.detach().clone()
        self.best_score = self._scalar_score(init_bne)
        self.best_bne_revenue = float(init_bne.revenue.item())
        self.best_theta = self.theta.clone()

        metrics.append(
            StackelbergESMetric(
                step=0,
                bne_revenue=float(init_bne.revenue.item()),
                truthful_revenue=float(init_bne.truthful_revenue.item()),
                exploitability=float(init_bne.exploitability.item()),
                truthful_regret=float(init_bne.truthful_regret.item()),
                no_sale_rate=float(init_bne.no_sale_rate.item()),
                best_bne_revenue=self.best_bne_revenue,
                sigma=self.sigma_start,
            )
        )

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            sigma = self.sigma_start * ((self.sigma_end / self.sigma_start) ** frac)

            eps = torch.randn((self.num_pairs, D), generator=self.generator, dtype=self.theta.dtype)
            pos = self.theta.unsqueeze(0) + sigma * eps
            neg = self.theta.unsqueeze(0) - sigma * eps
            candidates = torch.cat([pos, neg], dim=0)  # (P, D)

            with torch.no_grad():
                alloc_batch, pay_batch = self.policy.forward_param_batch(
                    candidates, env.bid_mesh
                )
                init_batch = (
                    cached_strat.unsqueeze(0).expand(P, -1, -1, -1)
                    if (self.warm_start_ibr and cached_strat is not None)
                    else None
                )
                bne_batch = env.evaluate_policy_tables_batch(
                    alloc_batch,
                    pay_batch,
                    ibr_iters=self.ibr_iters,
                    init_strategies=init_batch,
                )
                fitness = self._fitness(bne_batch)

            shaped = _centered_ranks(fitness)
            pos_fit = shaped[: self.num_pairs]
            neg_fit = shaped[self.num_pairs :]
            grad = ((pos_fit - neg_fit).unsqueeze(-1) * eps).mean(dim=0) / max(sigma, 1e-6)
            self._adam_ascent_step(grad)

            best_idx = int(torch.argmax(fitness).item())
            cand_fit = float(fitness[best_idx].item())
            cand_exp = float(bne_batch.exploitability[best_idx].item())
            if cand_fit > self.best_score + 5e-4 and cand_exp <= 0.006:
                self.policy.set_flat_params(candidates[best_idx])
                ver_bne, _ = env.evaluate_mechanism(self.policy, run_hedge=False)
                ver_score = self._scalar_score(ver_bne)
                ver_exp = float(ver_bne.exploitability.item())
                if ver_score > self.best_score and ver_exp <= 0.006:
                    self.best_score = ver_score
                    self.best_bne_revenue = float(ver_bne.revenue.item())
                    self.best_theta = candidates[best_idx].clone()

            if step % eval_every == 0 or step == steps:
                self.policy.set_flat_params(self.theta)
                center_bne, _ = env.evaluate_mechanism(self.policy, run_hedge=False)
                cached_strat = center_bne.strategies.detach().clone()
                c_score = self._scalar_score(center_bne)
                c_rev = float(center_bne.revenue.item())
                c_exp = float(center_bne.exploitability.item())
                if c_score > self.best_score and c_exp <= 0.006:
                    self.best_score = c_score
                    self.best_bne_revenue = c_rev
                    self.best_theta = self.theta.clone()

                entry = StackelbergESMetric(
                    step=step,
                    bne_revenue=c_rev,
                    truthful_revenue=float(center_bne.truthful_revenue.item()),
                    exploitability=c_exp,
                    truthful_regret=float(center_bne.truthful_regret.item()),
                    no_sale_rate=float(center_bne.no_sale_rate.item()),
                    best_bne_revenue=self.best_bne_revenue,
                    sigma=sigma,
                )
                metrics.append(entry)
                if verbose:
                    print(
                        f"step={step:4d} | bne_rev={entry.bne_revenue:.4f} | "
                        f"best={entry.best_bne_revenue:.4f} | reg={entry.truthful_regret:.4f} | "
                        f"exp={entry.exploitability:.5f} | nosale={entry.no_sale_rate:.3f}"
                    )

        self.policy.set_flat_params(self.best_theta)
        return metrics
