from pathlib import Path
from typing import Dict, Mapping, Sequence, Union

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch

from ..baselines.myerson import MyersonAuction
from ..bidders.ibr_solver import IBREquilibriumResult
from ..env.stackelberg_env import BaselineBenchmark, StackelbergAuctionEnv


def _alloc_class_grid(alloc_probs: torch.Tensor) -> np.ndarray:
    """Convert (M, M, 3) allocation probabilities into class map: 0=bidder0, 1=bidder1, 2=no_sale."""
    return alloc_probs.argmax(dim=-1).detach().cpu().numpy()


def plot_mechanism_dashboard(
    mechanism,
    env: StackelbergAuctionEnv,
    bne_res: IBREquilibriumResult,
    path: Union[str, Path],
    title: str = "Learned Stackelberg Mechanism",
    grid_size: int = 81,
) -> None:
    """2x2 diagnostic dashboard: 3-class allocation, payment map, bid-shading curves, Myerson ground truth."""
    (lo0, hi0), (lo1, hi1) = env.distribution.supports()
    b0_axis = torch.linspace(lo0, hi0, grid_size, device=env.device)
    b1_axis = torch.linspace(lo1, hi1, grid_size, device=env.device)
    g0, g1 = torch.meshgrid(b0_axis, b1_axis, indexing="ij")
    mesh = torch.stack([g0, g1], dim=-1)  # (G, G, 2): row=b0, col=b1

    with torch.no_grad():
        alloc, cond_pay = mechanism.forward_batch(mesh)
        myerson = MyersonAuction(env.distribution)
        m_alloc, _ = myerson.forward_batch(mesh)

    # Note: imshow expects row=y (b0), col=x (b1) with origin="lower"
    learned_cls = _alloc_class_grid(alloc)
    myerson_cls = _alloc_class_grid(m_alloc)
    exp_rev = (alloc[..., 0] * cond_pay[..., 0] + alloc[..., 1] * cond_pay[..., 1]).detach().cpu().numpy()

    cmap_alloc = ListedColormap(["#2563eb", "#dc2626", "#e5e7eb"])  # blue=B0, red=B1, gray=No-Sale
    extent = [lo1, hi1, lo0, hi0]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # --- Panel 1: Learned 3-Class Allocation ---
    ax = axes[0, 0]
    ax.imshow(learned_cls, origin="lower", extent=extent, cmap=cmap_alloc, vmin=0, vmax=2, aspect="auto")
    # Overlay Myerson reserve lines + exact Myerson winning boundary psi_0(b0) = psi_1(b1)
    d0, d1 = env.distribution.distributions
    r0 = d0.reserve_price()
    r1 = d1.reserve_price()
    ax.axhline(r0, color="black", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.axvline(r1, color="black", linestyle="--", linewidth=1.1, alpha=0.75)
    # Plot exact Myerson iso-virtual-value boundary above reserves
    b0_curve = np.linspace(r0, hi0, 80)
    b1_curve = [d1.inverse_virtual_value(d0.virtual_value(float(b))) for b in b0_curve]
    ax.plot(b1_curve, b0_curve, color="black", linestyle="-", linewidth=1.8, alpha=0.85, label="Myerson boundary")
    ax.set_title("Learned Allocation (black line = exact Myerson boundary)")
    ax.set_xlabel("Bidder 1 bid")
    ax.set_ylabel("Bidder 0 bid")
    legend_handles = [
        Patch(facecolor="#2563eb", label="Bidder 0 wins"),
        Patch(facecolor="#dc2626", label="Bidder 1 wins"),
        Patch(facecolor="#e5e7eb", edgecolor="black", label="No sale"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.92)

    # --- Panel 2: Expected Revenue / Payment Map ---
    ax = axes[0, 1]
    im = ax.imshow(exp_rev, origin="lower", extent=extent, cmap="viridis", aspect="auto")
    ax.axhline(r0, color="white", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axvline(r1, color="white", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.plot(b1_curve, b0_curve, color="white", linestyle="-", linewidth=1.3, alpha=0.7)
    fig.colorbar(im, ax=ax, label="Expected payment")
    ax.set_title(
        f"Expected Payment Map (BNE rev={float(bne_res.revenue):.4f}, no-sale={float(bne_res.no_sale_rate):.2f})"
    )
    ax.set_xlabel("Bidder 1 bid")
    ax.set_ylabel("Bidder 0 bid")

    # --- Panel 3: Equilibrium Bid-Shading Curves b_i(v_i) ---
    ax = axes[1, 0]
    v0 = env.val_grid[0].detach().cpu().numpy()
    v1 = env.val_grid[1].detach().cpu().numpy()
    mb0 = bne_res.mean_bids[0].detach().cpu().numpy()
    mb1 = bne_res.mean_bids[1].detach().cpu().numpy()

    vmax = max(hi0, hi1)
    ax.plot([0, vmax], [0, vmax], "k--", alpha=0.5, label="Truthful (b = v)")
    ax.plot(v0, mb0, color="#2563eb", linewidth=2.2, label="Bidder 0 BNE bid b0(v0)")
    ax.plot(v1, mb1, color="#dc2626", linewidth=2.2, label="Bidder 1 BNE bid b1(v1)")
    ax.axvline(r0, color="#2563eb", linestyle=":", alpha=0.6)
    ax.axvline(r1, color="#dc2626", linestyle=":", alpha=0.6)
    ax.set_xlim(0, vmax)
    ax.set_ylim(0, vmax)
    ax.set_title(
        f"BNE Bid Curves (exp={float(bne_res.exploitability):.4f}, "
        f"regret={float(bne_res.truthful_regret):.4f}, IR_viol={float(bne_res.ex_post_ir_violation):.4f})"
    )
    ax.set_xlabel("True valuation v")
    ax.set_ylabel("Expected equilibrium bid E[b | v]")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)

    # --- Panel 4: Exact Myerson Ground-Truth Allocation ---
    ax = axes[1, 1]
    ax.imshow(myerson_cls, origin="lower", extent=extent, cmap=cmap_alloc, vmin=0, vmax=2, aspect="auto")
    ax.axhline(r0, color="black", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.axvline(r1, color="black", linestyle="--", linewidth=1.1, alpha=0.75)
    ax.plot(b1_curve, b0_curve, color="black", linestyle="-", linewidth=1.5, alpha=0.8)
    ax.set_title(f"Exact Myerson Optimal Allocation (reserves=({r0:.2f}, {r1:.2f}))")
    ax.set_xlabel("Bidder 1 bid")
    ax.set_ylabel("Bidder 0 bid")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_stackelberg_training_curves(
    es_metrics,
    myopic_metrics,
    truthful_bne_rev: float,
    baselines: Mapping[str, BaselineBenchmark],
    path: Union[str, Path],
    title: str = "Stackelberg RL vs. Myopic PPO & Baselines",
    ic_es_metrics=None,
    exact_myerson_rev: float | None = None,
) -> None:
    """Plot BNE equilibrium revenue over normalized training progress."""
    fig, ax = plt.subplots(figsize=(9.8, 5.4))

    es_steps = np.array([m.step for m in es_metrics], dtype=float)
    es_frac = es_steps / max(1.0, es_steps[-1])
    ax.plot(es_frac * 100, [m.bne_revenue for m in es_metrics], color="#2563eb", alpha=0.35, linewidth=1.4)
    ax.plot(
        es_frac * 100,
        [m.best_bne_revenue for m in es_metrics],
        color="#1d4ed8",
        linewidth=2.5,
        label="Pure Stackelberg RL (best verified)",
    )

    if ic_es_metrics:
        ic_steps = np.array([m.step for m in ic_es_metrics], dtype=float)
        ic_frac = ic_steps / max(1.0, ic_steps[-1])
        ax.plot(
            ic_frac * 100,
            [m.best_bne_revenue for m in ic_es_metrics],
            color="#7c3aed",
            linewidth=2.3,
            linestyle="--",
            label="IC-Regularized Stackelberg RL (best verified)",
        )

    if myopic_metrics:
        mp_steps = np.array([m.step for m in myopic_metrics], dtype=float)
        mp_frac = mp_steps / max(1.0, mp_steps[-1])
        ax.plot(
            mp_frac * 100,
            [m.bne_revenue for m in myopic_metrics],
            color="#f59e0b",
            linewidth=2.2,
            linestyle="-.",
            label="Myopic Alternating PPO (Nash/Commitment trap)",
        )

    ax.axhline(
        truthful_bne_rev,
        color="#ef4444",
        linestyle=":",
        linewidth=1.8,
        label=f"Truthful PPO under BNE ({truthful_bne_rev:.4f})",
    )
    ax.axhline(
        baselines["first_price"].bne_revenue,
        color="#6b7280",
        linestyle="--",
        linewidth=1.3,
        label=f"First-Price BNE ({baselines['first_price'].bne_revenue:.4f})",
    )
    ax.axhline(
        baselines["second_price"].bne_revenue,
        color="#9ca3af",
        linestyle="-.",
        linewidth=1.3,
        label=f"Second-Price BNE ({baselines['second_price'].bne_revenue:.4f})",
    )
    my_ref = exact_myerson_rev if exact_myerson_rev is not None else baselines["myerson"].bne_revenue
    ax.axhline(
        my_ref,
        color="#16a34a",
        linestyle="-",
        linewidth=2.2,
        label=f"Exact Continuous Myerson ({my_ref:.4f})",
    )

    ax.set_xlabel("Training progress (%)")
    ax.set_ylabel("Equilibrium seller revenue (BNE)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_scenario_comparison(
    summary: Dict[str, Dict[str, float]],
    path: Union[str, Path],
) -> None:
    """Grouped bar chart comparing all methods across all auction scenarios."""
    scenarios = list(summary.keys())
    methods = [
        ("second_price_bne", "Second-Price", "#94a3b8"),
        ("first_price_bne", "First-Price (BNE)", "#64748b"),
        ("truthful_ppo_bne", "Truthful PPO (under BNE)", "#ef4444"),
        ("myopic_ppo_bne", "Myopic PPO (Nash trap)", "#f59e0b"),
        ("stackelberg_es_bne", "Pure Stackelberg RL (BNE)", "#2563eb"),
        ("stackelberg_ic_bne", "IC-Reg Stackelberg RL (BNE)", "#7c3aed"),
        ("stackelberg_ic_hedge", "IC-Reg RL (Hedge learners)", "#0ea5e9"),
        ("exact_myerson", "Exact Continuous Myerson", "#16a34a"),
    ]

    x = np.arange(len(scenarios))
    width = 0.105
    fig, ax = plt.subplots(figsize=(13.5, 5.8))

    for idx, (key, label, color) in enumerate(methods):
        vals = [summary[s].get(key, 0.0) for s in scenarios]
        offset = (idx - (len(methods) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=label, color=color, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.008,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=10.5)
    ax.set_ylabel("Strategic Equilibrium Seller Revenue (Ex-Post IR)")
    ax.set_title("Auction-RL Path B: Strategic Equilibrium Revenue Across Scenarios (Fine-Grid Eval)")
    ax.set_ylim(0, max(max(d.values()) for d in summary.values()) * 1.18)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)
