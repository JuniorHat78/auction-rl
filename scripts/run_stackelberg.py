import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from auction_rl.algorithms.myopic_ppo import MyopicPPOTrainer
from auction_rl.algorithms.stackelberg_es import StackelbergESTrainer
from auction_rl.distributions import BetaDistribution, ProductDistribution, UniformDistribution
from auction_rl.env.stackelberg_env import StackelbergAuctionEnv
from auction_rl.eval.stackelberg_plots import (
    plot_mechanism_dashboard,
    plot_scenario_comparison,
    plot_stackelberg_training_curves,
)
from auction_rl.io.checkpoints import save_checkpoint
from auction_rl.io.logging import create_run_dir
from auction_rl.io.seeding import seed_all
from auction_rl.policies.continuous_mechanism import ContinuousMechanismPolicy


def build_scenario(name: str) -> tuple[str, ProductDistribution]:
    if name == "sym_uniform":
        return (
            "Symmetric U[0, 1] x U[0, 1]",
            ProductDistribution([UniformDistribution(0.0, 1.0), UniformDistribution(0.0, 1.0)]),
        )
    if name == "asym_uniform":
        return (
            "Asymmetric U[0, 1] x U[0, 2]",
            ProductDistribution([UniformDistribution(0.0, 1.0), UniformDistribution(0.0, 2.0)]),
        )
    if name == "sym_beta":
        return (
            "Symmetric Beta(2, 2) x Beta(2, 2)",
            ProductDistribution([BetaDistribution(2.0, 2.0), BetaDistribution(2.0, 2.0)]),
        )
    raise ValueError(f"unknown scenario: {name}")


def run_single_scenario(
    scenario_key: str,
    out_dir: Path,
    es_steps: int,
    ppo_steps: int,
    num_pairs: int,
    hidden_dim: int,
    alloc_logit_scale: float,
    ic_reg_weight: float,
    train_grid: int,
    eval_grid: int,
    seed: int,
) -> Dict[str, float]:
    label, dist = build_scenario(scenario_key)
    scen_dir = out_dir / scenario_key
    scen_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 76}")
    print(f"SCENARIO: {label}")
    print(f"Myerson theoretical reserves: {[round(d.reserve_price(), 4) for d in dist.distributions]}")
    print(f"{'=' * 76}")

    seed_all(seed)
    train_env = StackelbergAuctionEnv(
        dist,
        val_grid_size=train_grid,
        bid_grid_size=train_grid + 1,
        ibr_iters=18,
        eval_ibr_iters=50,
        no_overbidding=True,
    )
    eval_env = StackelbergAuctionEnv(
        dist,
        val_grid_size=eval_grid,
        bid_grid_size=eval_grid + 1,
        ibr_iters=20,
        eval_ibr_iters=70,
        no_overbidding=True,
    )
    exact_myerson = eval_env.exact_myerson_revenue()

    # 1. Exact Baselines (evaluated on fine grid)
    t0 = time.time()
    baselines = eval_env.benchmark_baselines()
    print(f"\n[Baselines on {eval_grid}x{eval_grid + 1} grid ({time.time() - t0:.2f}s) | exact continuous Myerson = {exact_myerson:.4f}]")
    for name, b in baselines.items():
        print(
            f"  {name:28s} | truth_rev={b.truthful_revenue:.4f} | "
            f"bne_rev={b.bne_revenue:.4f} | hedge_rev={b.hedge_revenue:.4f} | "
            f"exp={b.bne_exploitability:.5f} | nosale={b.no_sale_rate:.3f}"
        )

    # 2. Act 1 & 2: Truthful PPO (learns greedy first-price, collapses under strategic BNE!)
    seed_all(seed)
    t0 = time.time()
    truthful_policy = ContinuousMechanismPolicy(
        2, hidden_dim=hidden_dim, scales=dist.max_valuations(), alloc_logit_scale=alloc_logit_scale
    )
    MyopicPPOTrainer(truthful_policy, strategic=False, seed=seed).train(
        train_env, steps=ppo_steps, eval_every=max(1, ppo_steps // 4)
    )
    truth_bne, truth_hedge = eval_env.evaluate_mechanism(truthful_policy, run_hedge=True, hedge_rounds=500)
    print(
        f"\n[Truthful PPO ({time.time() - t0:.1f}s)] "
        f"truth_rev={float(truth_bne.truthful_revenue):.4f} -> "
        f"CRASHES under BNE to {float(truth_bne.revenue):.4f} "
        f"(Hedge={truth_hedge.mean_tail_revenue:.4f}, nosale={float(truth_bne.no_sale_rate):.3f})"
    )

    # 3. Act 2.5: Myopic Alternating PPO (Commitment / Nash Trap!)
    seed_all(seed + 10)
    t0 = time.time()
    myopic_policy = ContinuousMechanismPolicy(
        2, hidden_dim=hidden_dim, scales=dist.max_valuations(), alloc_logit_scale=alloc_logit_scale
    )
    myopic_metrics = MyopicPPOTrainer(myopic_policy, strategic=True, seed=seed + 10).train(
        train_env, steps=ppo_steps, eval_every=max(1, ppo_steps // 8)
    )
    myopic_bne, myopic_hedge = eval_env.evaluate_mechanism(myopic_policy, run_hedge=True, hedge_rounds=500)
    print(
        f"[Myopic Alternating PPO ({time.time() - t0:.1f}s)] "
        f"bne_rev={float(myopic_bne.revenue):.4f} "
        f"(Hedge={myopic_hedge.mean_tail_revenue:.4f}, nosale={float(myopic_bne.no_sale_rate):.3f})"
    )

    # 4. Act 3: Pure Stackelberg RL (unconstrained equilibrium revenue maximization)
    seed_all(seed + 20)
    t0 = time.time()
    es_policy = ContinuousMechanismPolicy(
        2, hidden_dim=hidden_dim, scales=dist.max_valuations(), alloc_logit_scale=alloc_logit_scale
    )
    es_metrics = StackelbergESTrainer(
        es_policy,
        lr=0.05,
        sigma_start=0.18,
        sigma_end=0.025,
        num_pairs=num_pairs,
        ibr_iters=18,
        truthful_regret_weight=0.0,
        seed=seed + 20,
    ).train(train_env, steps=es_steps, eval_every=max(1, es_steps // 8), verbose=True)
    es_bne, es_hedge = eval_env.evaluate_mechanism(es_policy, run_hedge=True, hedge_rounds=500)
    pct_pure = 100.0 * float(es_bne.revenue) / max(exact_myerson, 1e-8)
    print(
        f"[Pure Stackelberg RL ({time.time() - t0:.1f}s)] "
        f"fine_bne={float(es_bne.revenue):.4f} ({pct_pure:.1f}% of exact Myerson {exact_myerson:.4f}) | "
        f"hedge={es_hedge.mean_tail_revenue:.4f} (h_exp={es_hedge.final_exploitability:.4f}) | "
        f"reg={float(es_bne.truthful_regret):.4f} | exp={float(es_bne.exploitability):.5f} | "
        f"ir_viol={float(es_bne.ex_post_ir_violation):.4f} | nosale={float(es_bne.no_sale_rate):.3f}"
    )

    # 5. Act 4: IC-Regularized Stackelberg RL (Revelation Principle -> truthful Myerson!)
    seed_all(seed + 30)
    t0 = time.time()
    ic_policy = ContinuousMechanismPolicy(
        2, hidden_dim=hidden_dim, scales=dist.max_valuations(), alloc_logit_scale=alloc_logit_scale
    )
    ic_metrics = StackelbergESTrainer(
        ic_policy,
        lr=0.05,
        sigma_start=0.18,
        sigma_end=0.025,
        num_pairs=num_pairs,
        ibr_iters=18,
        truthful_regret_weight=ic_reg_weight,
        seed=seed + 30,
    ).train(train_env, steps=es_steps, eval_every=max(1, es_steps // 8), verbose=True)
    ic_bne, ic_hedge = eval_env.evaluate_mechanism(ic_policy, run_hedge=True, hedge_rounds=500)
    pct_ic = 100.0 * float(ic_bne.revenue) / max(exact_myerson, 1e-8)
    print(
        f"[IC-Reg Stackelberg RL ({time.time() - t0:.1f}s)] "
        f"fine_bne={float(ic_bne.revenue):.4f} ({pct_ic:.1f}% of exact Myerson {exact_myerson:.4f}) | "
        f"hedge={ic_hedge.mean_tail_revenue:.4f} (h_exp={ic_hedge.final_exploitability:.4f}) | "
        f"reg={float(ic_bne.truthful_regret):.4f} | exp={float(ic_bne.exploitability):.5f} | "
        f"ir_viol={float(ic_bne.ex_post_ir_violation):.4f} | nosale={float(ic_bne.no_sale_rate):.3f}"
    )

    # Save plots & checkpoints
    plot_mechanism_dashboard(
        es_policy,
        eval_env,
        es_bne,
        scen_dir / "dashboard_stackelberg_pure.png",
        title=f"Pure Stackelberg RL Mechanism — {label}",
    )
    plot_mechanism_dashboard(
        ic_policy,
        eval_env,
        ic_bne,
        scen_dir / "dashboard_stackelberg_ic.png",
        title=f"IC-Regularized Stackelberg RL (w={ic_reg_weight}) — {label}",
    )
    plot_mechanism_dashboard(
        truthful_policy,
        eval_env,
        truth_bne,
        scen_dir / "dashboard_truthful_ppo.png",
        title=f"Truthful PPO Mechanism (Evaluated under BNE) — {label}",
    )
    plot_stackelberg_training_curves(
        es_metrics,
        myopic_metrics,
        float(truth_bne.revenue),
        baselines,
        scen_dir / "training_curves.png",
        title=f"Stackelberg RL vs. Myopic PPO — {label}",
        ic_es_metrics=ic_metrics,
        exact_myerson_rev=exact_myerson,
    )
    save_checkpoint(scen_dir / "stackelberg_pure_policy.pt", es_policy.state_dict())
    save_checkpoint(scen_dir / "stackelberg_ic_policy.pt", ic_policy.state_dict())

    report = {
        "scenario": label,
        "reserves": [d.reserve_price() for d in dist.distributions],
        "exact_myerson": exact_myerson,
        "first_price_truthful": baselines["first_price"].truthful_revenue,
        "first_price_bne": baselines["first_price"].bne_revenue,
        "second_price_bne": baselines["second_price"].bne_revenue,
        "first_price_myerson_reserve_bne": baselines["first_price_myerson_reserve"].bne_revenue,
        "myerson_bne": baselines["myerson"].bne_revenue,
        "myerson_hedge": baselines["myerson"].hedge_revenue,
        "truthful_ppo_truthful": float(truth_bne.truthful_revenue),
        "truthful_ppo_bne": float(truth_bne.revenue),
        "myopic_ppo_bne": float(myopic_bne.revenue),
        "stackelberg_es_bne": float(es_bne.revenue),
        "stackelberg_es_hedge": es_hedge.mean_tail_revenue,
        "stackelberg_es_regret": float(es_bne.truthful_regret),
        "stackelberg_es_exploitability": float(es_bne.exploitability),
        "stackelberg_es_ir_violation": float(es_bne.ex_post_ir_violation),
        "stackelberg_es_no_sale_rate": float(es_bne.no_sale_rate),
        "stackelberg_es_pct_of_myerson": pct_pure,
        "stackelberg_ic_bne": float(ic_bne.revenue),
        "stackelberg_ic_hedge": ic_hedge.mean_tail_revenue,
        "stackelberg_ic_regret": float(ic_bne.truthful_regret),
        "stackelberg_ic_exploitability": float(ic_bne.exploitability),
        "stackelberg_ic_ir_violation": float(ic_bne.ex_post_ir_violation),
        "stackelberg_ic_no_sale_rate": float(ic_bne.no_sale_rate),
        "stackelberg_ic_pct_of_myerson": pct_ic,
        "es_history": [asdict(m) for m in es_metrics],
        "ic_history": [asdict(m) for m in ic_metrics],
        "myopic_history": [asdict(m) for m in myopic_metrics],
    }
    (scen_dir / "results.json").write_text(json.dumps(report, indent=2))
    return {
        "second_price_bne": report["second_price_bne"],
        "first_price_bne": report["first_price_bne"],
        "truthful_ppo_bne": report["truthful_ppo_bne"],
        "myopic_ppo_bne": report["myopic_ppo_bne"],
        "stackelberg_es_bne": report["stackelberg_es_bne"],
        "stackelberg_ic_bne": report["stackelberg_ic_bne"],
        "stackelberg_ic_hedge": report["stackelberg_ic_hedge"],
        "exact_myerson": exact_myerson,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Path B Stackelberg RL auction experiments against strategic BNE & Hedge bidders."
    )
    parser.add_argument(
        "--scenario",
        choices=["sym_uniform", "asym_uniform", "sym_beta", "all"],
        default="all",
    )
    parser.add_argument("--es-steps", type=int, default=160)
    parser.add_argument("--ppo-steps", type=int, default=70)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=24)
    parser.add_argument("--logit-scale", type=float, default=4.0)
    parser.add_argument("--ic-reg-weight", type=float, default=0.5)
    parser.add_argument("--train-grid", type=int, default=32)
    parser.add_argument("--eval-grid", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else create_run_dir(base_dir="runs/stackelberg")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving Stackelberg RL outputs to: {out_dir}")

    keys = (
        ["sym_uniform", "asym_uniform", "sym_beta"]
        if args.scenario == "all"
        else [args.scenario]
    )
    summary: Dict[str, Dict[str, float]] = {}
    for idx, key in enumerate(keys):
        summary[key] = run_single_scenario(
            scenario_key=key,
            out_dir=out_dir,
            es_steps=args.es_steps,
            ppo_steps=args.ppo_steps,
            num_pairs=args.pairs,
            hidden_dim=args.hidden_dim,
            alloc_logit_scale=args.logit_scale,
            ic_reg_weight=args.ic_reg_weight,
            train_grid=args.train_grid,
            eval_grid=args.eval_grid,
            seed=args.seed + 100 * idx,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if len(summary) >= 1:
        plot_scenario_comparison(summary, out_dir / "scenario_comparison.png")
    print(f"\nAll done! Summary written to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
