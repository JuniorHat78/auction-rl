import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from auction_rl.algorithms.ppo import PPOTrainer
from auction_rl.eval.runner import evaluate
from auction_rl.experiments.factories import (
    build_baselines,
    build_deviation_grid,
    build_env,
    build_spec,
)
from auction_rl.io.logger import setup_logger
from auction_rl.io.logging import create_run_dir
from auction_rl.io.seeding import seed_all
from auction_rl.metrics.regret import ex_post_regret
from auction_rl.policies.mlp_policy import MLPPolicy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a quick smoke test.")
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--regret-samples", type=int, default=200)
    parser.add_argument("--train-episodes", type=int, default=200)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_all(args.seed)

    log_dir = Path(args.log_dir) if args.log_dir else create_run_dir(base_dir="runs/smoke")
    logger = setup_logger("auction_rl.smoke", log_dir / "smoke.log")
    logger.info("Starting smoke test")
    logger.info("Log directory: %s", log_dir)
    logger.info("Args: %s", vars(args))

    spec = build_spec(n_bidders=2, payment_bins=11, shuffle_bidders=True)
    env = build_env(spec, distribution_name="uniform", beta_alpha=2.0, beta_beta=2.0)
    baselines = build_baselines(spec, "uniform")
    deviation_grid = build_deviation_grid(spec, steps=11)

    second_price = baselines["second"]
    result = evaluate(env, second_price, episodes=args.eval_episodes, deterministic=True)
    regret = ex_post_regret(
        env,
        second_price,
        samples=args.regret_samples,
        deviation_grid=deviation_grid,
    )
    logger.info(
        "baseline second mean_revenue=%.4f std_revenue=%.4f regret=%.4f",
        result.mean_revenue,
        result.std_revenue,
        regret,
    )

    if not args.skip_train:
        policy = MLPPolicy(spec, hidden_dim=32)
        trainer = PPOTrainer(
            policy,
            batch_size=64,
            epochs=1,
            regret_weight=0.0,
            regret_steps=11,
        )
        metrics = trainer.train(
            env, episodes=args.train_episodes, eval_every=max(1, args.train_episodes // 2)
        )
        if metrics:
            last = metrics[-1]
            logger.info(
                "train last episode=%s avg_reward=%.4f avg_regret=%.4f",
                last.episode,
                last.avg_reward,
                last.avg_regret,
            )

    logger.info("Smoke test complete")


if __name__ == "__main__":
    main()
