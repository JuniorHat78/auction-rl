from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    optim = None

from ..metrics.regret import episode_regret
from ..metrics.revenue import revenue


@dataclass
class PPOMetrics:
    episode: int
    avg_reward: float
    loss: float
    avg_raw_reward: float = 0.0
    avg_regret: float = 0.0


class PPOBuffer:
    def __init__(self) -> None:
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []

    def add(self, state, action, log_prob, reward_value, value) -> None:
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward_value)
        self.values.append(value)

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()

    def __len__(self) -> int:
        return len(self.states)


class PPOTrainer:
    def __init__(
        self,
        policy,
        lr: float = 3e-4,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        batch_size: int = 256,
        epochs: int = 4,
        regret_weight: float = 0.0,
        regret_steps: int = 21,
        regret_deterministic: bool = True,
        device: str = "cpu",
    ) -> None:
        if torch is None:
            raise RuntimeError("torch is required for PPOTrainer")
        self.policy = policy.to(device)
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.epochs = epochs
        self.regret_weight = regret_weight
        self.regret_steps = regret_steps
        self.regret_deterministic = regret_deterministic
        self.device = device
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.buffer = PPOBuffer()
        self._deviation_grid: Optional[List[float]] = None
        self._grid_cache_key: Optional[Tuple[float, float, int]] = None

    def collect(self, env, steps: int) -> Tuple[List[float], List[float], List[float]]:
        raw_rewards = []
        rewards = []
        regrets = []
        for _ in range(steps):
            state = env.reset()
            action, log_prob, value, _ = self.policy.sample_action(state)
            outcome = env.step(action)
            raw_reward = revenue(outcome)
            regret_value = self._compute_regret(env, state)
            reward_value = raw_reward - self.regret_weight * regret_value

            raw_rewards.append(raw_reward)
            rewards.append(reward_value)
            regrets.append(regret_value)
            self.buffer.add(state, action, log_prob, reward_value, value)
        return raw_rewards, rewards, regrets

    def _compute_regret(self, env, state) -> float:
        if self.regret_weight <= 0.0:
            return 0.0
        valuations = env.get_valuations()
        grid = self._build_deviation_grid(env)
        return episode_regret(
            env,
            self.policy,
            state,
            valuations,
            deviation_grid=grid,
            deterministic=self.regret_deterministic,
        )

    def _build_deviation_grid(self, env) -> List[float]:
        key = (env.spec.min_valuation, env.spec.max_valuation, self.regret_steps)
        if self._deviation_grid is None or self._grid_cache_key != key:
            if self.regret_steps <= 1:
                grid = [env.spec.min_valuation]
            else:
                step = (env.spec.max_valuation - env.spec.min_valuation) / (
                    self.regret_steps - 1
                )
                grid = [
                    env.spec.min_valuation + i * step for i in range(self.regret_steps)
                ]
            self._deviation_grid = grid
            self._grid_cache_key = key
        return list(self._deviation_grid)

    def update(self) -> float:
        if len(self.buffer) == 0:
            return 0.0

        states = torch.tensor(
            [state.bids for state in self.buffer.states],
            dtype=torch.float32,
            device=self.device,
        )
        old_log_probs = torch.tensor(
            self.buffer.log_probs, dtype=torch.float32, device=self.device
        )
        rewards = torch.tensor(self.buffer.rewards, dtype=torch.float32, device=self.device)
        values = torch.tensor(self.buffer.values, dtype=torch.float32, device=self.device)

        advantages = rewards - values
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = rewards

        total_loss = 0.0
        indices = torch.arange(len(rewards), device=self.device)

        for _ in range(self.epochs):
            perm = indices[torch.randperm(len(indices), device=self.device)]
            for start in range(0, len(rewards), self.batch_size):
                batch_idx = perm[start : start + self.batch_size]
                batch_states = states[batch_idx]
                batch_actions = [self.buffer.actions[i] for i in batch_idx.tolist()]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]

                log_probs, entropy, predicted_values = self.policy.evaluate_actions(
                    batch_states, batch_actions
                )
                ratio = torch.exp(log_probs - batch_old_log_probs)
                clipped_ratio = torch.clamp(
                    ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps
                )
                policy_loss = -torch.min(
                    ratio * batch_advantages, clipped_ratio * batch_advantages
                ).mean()
                value_loss = nn.MSELoss()(predicted_values, batch_returns)
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss += float(loss.item())

        self.buffer.clear()
        return total_loss

    def train(self, env, episodes: int, eval_every: int = 1000) -> Sequence[PPOMetrics]:
        if torch is None:
            raise RuntimeError("torch is required for PPOTrainer")
        self.policy.train()

        rewards = []
        raw_rewards = []
        regret_values = []
        metrics = []
        last_loss = 0.0

        for episode in range(episodes):
            collected_raw, collected_rewards, collected_regrets = self.collect(env, 1)
            raw_rewards.extend(collected_raw)
            rewards.extend(collected_rewards)
            regret_values.extend(collected_regrets)
            if len(self.buffer) >= self.batch_size:
                last_loss = self.update()

            if eval_every and (episode + 1) % eval_every == 0:
                window = rewards[-eval_every:]
                raw_window = raw_rewards[-eval_every:]
                regret_window = regret_values[-eval_every:]
                avg_reward = sum(window) / len(window) if window else 0.0
                avg_raw_reward = (
                    sum(raw_window) / len(raw_window) if raw_window else 0.0
                )
                avg_regret = (
                    sum(regret_window) / len(regret_window) if regret_window else 0.0
                )
                metrics.append(
                    PPOMetrics(
                        episode=episode + 1,
                        avg_reward=avg_reward,
                        loss=last_loss,
                        avg_raw_reward=avg_raw_reward,
                        avg_regret=avg_regret,
                    )
                )

        return metrics
