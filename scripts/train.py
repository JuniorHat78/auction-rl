import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from auction_rl.algorithms.ppo import PPOTrainer
from auction_rl.config.defaults import default_config
from auction_rl.eval.compare import compare_mechanisms
from auction_rl.eval.plots import (
    plot_allocation_heatmap,
    plot_payment_heatmap,
    plot_training_curve,
)
from auction_rl.experiments.factories import (
    build_baselines,
    build_deviation_grid,
    build_env,
    build_spec,
)
from auction_rl.io.checkpoints import save_checkpoint
from auction_rl.io.logger import setup_logger
from auction_rl.io.logging import append_metrics, create_run_dir, write_manifest
from auction_rl.io.seeding import seed_all
from auction_rl.policies.mlp_policy import MLPPolicy


def parse_args() -> argparse.Namespace:
    config = default_config()
    parser = argparse.ArgumentParser(description="Train PPO on the auction environment.")
    parser.add_argument("--episodes", type=int, default=config.training.episodes)
    parser.add_argument("--batch-size", type=int, default=config.training.batch_size)
    parser.add_argument("--eval-every", type=int, default=config.training.eval_every)
    parser.add_argument("--eval-episodes", type=int, default=5000)
    parser.add_argument("--regret-samples", type=int, default=1000)
    parser.add_argument("--deviation-steps", type=int, default=21)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-dir", type=str, default="plots")
    parser.add_argument("--regret-weight", type=float, default=0.0)
    parser.add_argument("--regret-steps", type=int, default=21)
    parser.add_argument(
        "--no-shuffle-bidders",
        action="store_false",
        dest="shuffle_bidders",
        default=True,
        help="Disable per-episode bidder shuffling.",
    )
    parser.add_argument("--n-bidders", type=int, default=config.spec.n_bidders)
    parser.add_argument("--payment-bins", type=int, default=config.spec.payment_bins)
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--distribution", choices=["uniform", "beta"], default=config.distribution)
    parser.add_argument("--beta-alpha", type=float, default=2.0)
    parser.add_argument("--beta-beta", type=float, default=2.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_all(args.seed)

    spec = build_spec(
        n_bidders=args.n_bidders,
        payment_bins=args.payment_bins,
        shuffle_bidders=args.shuffle_bidders,
    )
    env = build_env(
        spec,
        distribution_name=args.distribution,
        beta_alpha=args.beta_alpha,
        beta_beta=args.beta_beta,
    )

    policy = MLPPolicy(spec, hidden_dim=args.hidden_dim)
    trainer = PPOTrainer(
        policy,
        lr=args.lr,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        max_grad_norm=args.max_grad_norm,
        batch_size=args.batch_size,
        epochs=args.epochs,
        regret_weight=args.regret_weight,
        regret_steps=args.regret_steps,
        device=args.device,
    )

    run_dir = create_run_dir()
    logger = setup_logger("auction_rl.train", run_dir / "run.log")
    logger.info("Starting training run")
    logger.info("Run directory: %s", run_dir)
    logger.info("Args: %s", vars(args))
    write_manifest(
        run_dir,
        {
            "spec": asdict(spec),
            "args": vars(args),
        },
    )
    logger.info("Manifest written to %s", run_dir / "manifest.json")

    metrics = trainer.train(env, episodes=args.episodes, eval_every=args.eval_every)
    metrics_path = run_dir / "metrics.csv"
    for entry in metrics:
        append_metrics(
            metrics_path,
            ["episode", "avg_reward", "avg_raw_reward", "avg_regret", "loss"],
            {
                "episode": entry.episode,
                "avg_reward": entry.avg_reward,
                "avg_raw_reward": entry.avg_raw_reward,
                "avg_regret": entry.avg_regret,
                "loss": entry.loss,
            },
        )
        logger.info(
            "metric episode=%s avg_reward=%.4f avg_raw_reward=%.4f avg_regret=%.4f loss=%.4f",
            entry.episode,
            entry.avg_reward,
            entry.avg_raw_reward,
            entry.avg_regret,
            entry.loss,
        )

    policy.eval()
    deviation_grid = build_deviation_grid(spec, args.deviation_steps)

    mechanisms = build_baselines(spec, args.distribution)
    mechanisms["learned"] = policy

    reports = compare_mechanisms(
        env,
        mechanisms,
        episodes=args.eval_episodes,
        regret_samples=args.regret_samples,
        deviation_grid=deviation_grid,
        seed=args.seed,
    )

    eval_path = run_dir / "evaluation.csv"
    for name, report in reports.items():
        append_metrics(
            eval_path,
            ["name", "mean_revenue", "std_revenue", "regret"],
            {
                "name": name,
                "mean_revenue": report.mean_revenue,
                "std_revenue": report.std_revenue,
                "regret": report.regret,
            },
        )
        logger.info(
            "eval %s mean_revenue=%.4f std_revenue=%.4f regret=%.4f",
            name,
            report.mean_revenue,
            report.std_revenue,
            report.regret,
        )

    (run_dir / "evaluation.json").write_text(
        json.dumps({name: asdict(report) for name, report in reports.items()}, indent=2)
    )
    logger.info("Evaluation reports saved to %s", run_dir)

    if args.plot:
        plot_dir = run_dir / args.plot_dir
        plot_dir.mkdir(parents=True, exist_ok=True)
        if metrics:
            plot_training_curve(
                [entry.episode for entry in metrics],
                [entry.avg_reward for entry in metrics],
                plot_dir / "training_curve.png",
            )
        if spec.n_bidders == 2:
            plot_allocation_heatmap(
                policy, spec, plot_dir / "allocation_heatmap.png"
            )
            plot_payment_heatmap(
                policy, spec, plot_dir / "payment_heatmap.png"
            )
        logger.info("Plots saved to %s", plot_dir)

    save_checkpoint(run_dir / "policy.pt", policy.state_dict())
    logger.info("Checkpoint saved to %s", run_dir / "policy.pt")
    logger.info("Run complete. Metrics saved to %s", metrics_path)


if __name__ == "__main__":
    main()
