from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal

from ..env.stackelberg_env import StackelbergAuctionEnv
from ..policies.continuous_mechanism import ContinuousMechanismPolicy


@dataclass
class MyopicPPOMetric:
    step: int
    train_revenue: float
    bne_revenue: float
    truthful_revenue: float
    exploitability: float
    no_sale_rate: float


class MyopicPPOTrainer:
    """Vectorized PPO seller on ContinuousMechanismPolicy.

    Supports two regimes to contrast against StackelbergESTrainer:
      1. strategic=False (Truthful PPO): Trains against truthful bidders -> learns greedy
         first-price (~0.667 truthful, collapses to ~0.333 under strategic BNE bidders).
      2. strategic=True (Myopic Alternating PPO): Periodically solves BNE bidder strategies
         B*(theta), then holds bids fixed while PPO updates theta. Demonstrates the classic
         Commitment / Nash Trap: without dB*/dtheta foresight, myopic PPO erodes reserves
         and gets stuck near ~0.333 instead of reaching Myerson (~0.417).
    """

    def __init__(
        self,
        policy: ContinuousMechanismPolicy,
        lr: float = 3e-3,
        batch_size: int = 1024,
        ppo_epochs: int = 4,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        strategic: bool = False,
        bidder_refresh_every: int = 5,
        seed: int = 0,
    ) -> None:
        self.policy = policy
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.strategic = strategic
        self.bidder_refresh_every = bidder_refresh_every
        self.generator = torch.Generator().manual_seed(seed)

        self.value_net = nn.Sequential(
            nn.Linear(policy.n_bidders, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.optimizer = optim.Adam(
            list(policy.parameters()) + list(self.value_net.parameters()), lr=lr
        )

    def _sample_bids(self, env: StackelbergAuctionEnv, bidder_marginals: torch.Tensor | None) -> torch.Tensor:
        if not self.strategic or bidder_marginals is None:
            return env.distribution.sample_batch(self.batch_size).to(env.device)

        # Sample independent strategic bids from current BNE marginal distributions q_0, q_1
        cols = []
        for i in range(env.n_bidders):
            probs = bidder_marginals[i].clamp(min=0.0)
            probs = probs / probs.sum().clamp(min=1e-12)
            idx = torch.multinomial(
                probs, num_samples=self.batch_size, replacement=True, generator=self.generator
            )
            cols.append(env.bid_grid[i, idx])
        return torch.stack(cols, dim=-1)

    def train(
        self,
        env: StackelbergAuctionEnv,
        steps: int = 120,
        eval_every: int = 15,
    ) -> List[MyopicPPOMetric]:
        metrics: List[MyopicPPOMetric] = []
        bidder_marginals = None

        for step in range(1, steps + 1):
            if self.strategic and (bidder_marginals is None or (step - 1) % self.bidder_refresh_every == 0):
                bne_now, _ = env.evaluate_mechanism(self.policy, ibr_iters=35, run_hedge=False)
                bidder_marginals = bne_now.bid_marginals.detach()

            bids = self._sample_bids(env, bidder_marginals)  # (B, n)
            x_norm = bids / self.policy.scales

            with torch.no_grad():
                alloc_logits, pay_mean = self.policy.raw_heads(bids)
                pay_std = self.policy.pay_log_std.exp().clamp(0.05, 1.0)
                alloc_dist = Categorical(logits=alloc_logits)
                pay_dist = Normal(pay_mean, pay_std)

                alloc_act = alloc_dist.sample()  # (B,)
                pay_raw = pay_dist.sample()  # (B, n)
                pay_frac = torch.sigmoid(pay_raw)

                old_log_prob = alloc_dist.log_prob(alloc_act) + pay_dist.log_prob(pay_raw).sum(dim=-1)
                values = self.value_net(x_norm).squeeze(-1)

                # Realized immediate seller revenue
                sold = alloc_act < env.n_bidders
                safe_winner = alloc_act.clamp(max=env.n_bidders - 1)
                idx = torch.arange(self.batch_size, device=bids.device)
                winner_bid = bids[idx, safe_winner]
                winner_frac = pay_frac[idx, safe_winner]
                rewards = torch.where(sold, winner_frac * winner_bid, torch.zeros_like(winner_bid))

                advantages = rewards - values
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            for _ in range(self.ppo_epochs):
                alloc_logits, pay_mean = self.policy.raw_heads(bids)
                pay_std = self.policy.pay_log_std.exp().clamp(0.05, 1.0)
                alloc_dist = Categorical(logits=alloc_logits)
                pay_dist = Normal(pay_mean, pay_std)

                log_prob = alloc_dist.log_prob(alloc_act) + pay_dist.log_prob(pay_raw).sum(dim=-1)
                entropy = alloc_dist.entropy() + pay_dist.entropy().sum(dim=-1)
                pred_val = self.value_net(x_norm).squeeze(-1)

                ratio = torch.exp(log_prob - old_log_prob)
                clipped = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()
                value_loss = nn.functional.mse_loss(pred_val, rewards)
                loss = policy_loss + 0.5 * value_loss - self.entropy_coef * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) + list(self.value_net.parameters()), 0.5
                )
                self.optimizer.step()

            if step % eval_every == 0 or step == steps or step == 1:
                bne_eval, _ = env.evaluate_mechanism(self.policy, run_hedge=False)
                metrics.append(
                    MyopicPPOMetric(
                        step=step,
                        train_revenue=float(rewards.mean().item()),
                        bne_revenue=float(bne_eval.revenue.item()),
                        truthful_revenue=float(bne_eval.truthful_revenue.item()),
                        exploitability=float(bne_eval.exploitability.item()),
                        no_sale_rate=float(bne_eval.no_sale_rate.item()),
                    )
                )

        return metrics
