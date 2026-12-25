import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from auction_rl.config.defaults import default_config
from auction_rl.eval.compare import compare_mechanisms
from auction_rl.eval.plots import plot_allocation_heatmap, plot_payment_heatmap
from auction_rl.eval.runner import evaluate
from auction_rl.experiments.factories import (
    build_baselines,
    build_deviation_grid,
    build_env,
    build_spec,
    load_policy,
)
from auction_rl.io.logger import setup_logger
from auction_rl.io.logging import create_run_dir
from auction_rl.io.seeding import seed_all
from auction_rl.metrics.regret import ex_post_regret


def parse_args() -> argparse.Namespace:
    config = default_config()
    parser = argparse.ArgumentParser(description="Evaluate baseline auction mechanisms.")
    parser.add_argument("--mechanism", choices=["first", "second", "myerson", "random"], default="second")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--distribution", choices=["uniform", "beta"], default="uniform")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--regret-samples", type=int, default=1000)
    parser.add_argument("--deviation-steps", type=int, default=21)
    parser.add_argument("--policy-path", type=str, default=None)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-dir", type=str, default="plots")
    parser.add_argument("--log-dir", type=str, default=None)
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
    parser.add_argument("--beta-alpha", type=float, default=2.0)
    parser.add_argument("--beta-beta", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    log_dir = Path(args.log_dir) if args.log_dir else create_run_dir(base_dir="runs/eval")
    logger = setup_logger("auction_rl.eval", log_dir / "eval.log")
    logger.info("Starting evaluation")
    logger.info("Log directory: %s", log_dir)
    logger.info("Args: %s", vars(args))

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

    deviation_grid = build_deviation_grid(spec, args.deviation_steps)

    plot_mechanism = None
    if args.compare:
        mechanisms = build_baselines(spec, args.distribution)
        if args.policy_path:
            plot_mechanism = load_policy(
                args.policy_path, spec, hidden_dim=args.hidden_dim
            )
            mechanisms["learned"] = plot_mechanism

        reports = compare_mechanisms(
            env,
            mechanisms,
            episodes=args.episodes,
            regret_samples=args.regret_samples,
            deviation_grid=deviation_grid,
            seed=args.seed,
        )

        logger.info("Distribution: %s", args.distribution)
        logger.info("Episodes: %s", args.episodes)
        logger.info("Regret samples: %s", args.regret_samples)
        for name, report in reports.items():
            logger.info(
                "eval %s mean_revenue=%.4f std_revenue=%.4f regret=%.4f",
                name,
                report.mean_revenue,
                report.std_revenue,
                report.regret,
            )
    else:
        mechanisms = build_baselines(spec, args.distribution)
        if args.mechanism not in mechanisms:
            raise ValueError(
                f"unsupported mechanism for distribution: {args.mechanism}"
            )
        mechanism = mechanisms[args.mechanism]
        plot_mechanism = mechanism
        result = evaluate(env, mechanism, episodes=args.episodes, deterministic=True)
        regret = ex_post_regret(
            env,
            mechanism,
            samples=args.regret_samples,
            deviation_grid=deviation_grid,
        )

        logger.info("Mechanism: %s", args.mechanism)
        logger.info("Distribution: %s", args.distribution)
        logger.info("Episodes: %s", args.episodes)
        logger.info("Mean revenue: %.4f", result.mean_revenue)
        logger.info("Std revenue: %.4f", result.std_revenue)
        logger.info("Regret: %.4f", regret)

    if args.plot and plot_mechanism is not None:
        if spec.n_bidders != 2:
            raise ValueError("plots require n_bidders=2")
        plot_dir = Path(args.plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_allocation_heatmap(
            plot_mechanism, spec, plot_dir / "allocation_heatmap.png"
        )
        plot_payment_heatmap(
            plot_mechanism, spec, plot_dir / "payment_heatmap.png"
        )
        logger.info("Plots saved to %s", plot_dir)


if __name__ == "__main__":
    main()
