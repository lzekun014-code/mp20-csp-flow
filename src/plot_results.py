"""Generate publication-quality figures for the MP-20 CrystalFlow-CSP report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_training_curves(out_dir: Path, fig_dir: Path) -> None:
    hist = out_dir / "train_history.csv"
    if not hist.exists():
        return
    ep, tr_l, tr_k, tr_f, va_l, va_k, va_f = [], [], [], [], [], [], []
    with hist.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ep.append(int(r["epoch"]))
            tr_l.append(float(r["train_loss"]))
            tr_k.append(float(r["train_lat"]))
            tr_f.append(float(r["train_frac"]))
            va_l.append(float(r["val_loss"]))
            va_k.append(float(r["val_lat"]))
            va_f.append(float(r["val_frac"]))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    specs = [
        (axes[0], tr_l, va_l, "Total CFM Loss", "Loss"),
        (axes[1], tr_k, va_k, "Lattice Flow Loss ($\\mathcal{L}_k$)", "MSE (standardized 6D)"),
        (axes[2], tr_f, va_f, "Fractional Flow Loss ($\\mathcal{L}_F$)", "MSE on $\\mathbb{T}^3$"),
    ]
    for ax, tr, va, title, ylabel in specs:
        ax.plot(ep, tr, color="#4C78A8", lw=1.6, alpha=0.85, label="Train")
        ax.plot(ep, va, color="#E45756", lw=2.0, label="Val (EMA)")
        best_i = int(np.argmin(va))
        ax.scatter([ep[best_i]], [va[best_i]], color="#E45756", s=34, zorder=5)
        ax.annotate(
            f"Best: {va[best_i]:.4f}\n(ep {ep[best_i]})",
            xy=(ep[best_i], va[best_i]),
            xytext=(0.56, 0.72),
            textcoords="axes fraction",
            fontsize=8.8,
            color="#B22222",
            arrowprops=dict(arrowstyle="->", color="#B22222", lw=0.9),
        )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_training_curves.png")
    plt.close(fig)


def plot_size_breakdown(metrics_path: Path, fig_dir: Path) -> None:
    if not metrics_path.exists():
        return
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    k = int(m["num_samples"])
    bins = list(m["by_atom_count"].keys())
    counts = [m["by_atom_count"][b]["count"] for b in bins]
    mr1 = [m["by_atom_count"][b]["match_rate_1_pct"] for b in bins]
    mrk = [m["by_atom_count"][b][f"match_rate_{k}_pct"] for b in bins]
    rm1 = [m["by_atom_count"][b]["rmse_1"] or 0.0 for b in bins]
    rmk = [m["by_atom_count"][b][f"rmse_{k}"] or 0.0 for b in bins]

    x = np.arange(len(bins))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    b1 = ax1.bar(x - w / 2, mr1, w, color="#2B6CB0", label="MatchRate@1")
    b2 = ax1.bar(x + w / 2, mrk, w, color="#38A169", label=f"MatchRate@{k}")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b} atoms\n(n={c})" for b, c in zip(bins, counts)], fontsize=9)
    ax1.set_ylabel("MatchRate (%)")
    ax1.set_ylim(0, min(105, max(mrk) + 15))
    ax1.set_title("Test MatchRate Stratified by Unit-Cell Size")
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.legend()

    ax2.plot(x, rm1, "-o", color="#2B6CB0", lw=2.0, ms=6, label="RMSE@1")
    ax2.plot(x, rmk, "-s", color="#38A169", lw=2.0, ms=6, label=f"RMSE@{k}")
    for xi, y1, yk in zip(x, rm1, rmk):
        ax2.text(xi, y1 + 0.004, f"{y1:.3f}", ha="center", va="bottom", fontsize=8.3, color="#2B6CB0")
        ax2.text(xi, yk - 0.006, f"{yk:.3f}", ha="center", va="top", fontsize=8.3, color="#276749")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b} atoms" for b in bins], fontsize=9)
    ax2.set_ylabel("Normalized RMSE (matched crystals)")
    ax2.set_ylim(0, max(rm1) * 1.28)
    ax2.set_title("Matched Structure RMSE by Unit-Cell Size")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_matchrate_by_size.png")
    plt.close(fig)


def plot_lattice_and_rmse(per_crystal_csv: Path, fig_dir: Path) -> None:
    if not per_crystal_csv.exists():
        return
    gt_l, pr_l, gt_ang, pr_ang, rmses = [], [], [], [], []
    with per_crystal_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c_gt, c_pr in (("gt_a", "pred1_a"), ("gt_b", "pred1_b"), ("gt_c", "pred1_c")):
                if r[c_pr]:
                    gt_l.append(float(r[c_gt]))
                    pr_l.append(float(r[c_pr]))
            for c_gt, c_pr in (("gt_alpha", "pred1_alpha"), ("gt_beta", "pred1_beta"), ("gt_gamma", "pred1_gamma")):
                if r[c_pr]:
                    gt_ang.append(float(r[c_gt]))
                    pr_ang.append(float(r[c_pr]))
            if r["rmse_1"]:
                rmses.append(float(r["rmse_1"]))

    gt_l, pr_l = np.array(gt_l), np.array(pr_l)
    gt_ang, pr_ang = np.array(gt_ang), np.array(pr_ang)
    rmses = np.array(rmses)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

    # 1. Lattice lengths parity
    lim_l = np.percentile(gt_l, 99.2)
    mask_l = (gt_l <= lim_l) & (pr_l <= lim_l)
    axes[0].hexbin(gt_l[mask_l], pr_l[mask_l], gridsize=45, cmap="Blues", mincnt=1, bins="log")
    axes[0].plot([0, lim_l], [0, lim_l], "r--", lw=1.3, label="y = x")
    mae_l = float(np.mean(np.abs(pr_l - gt_l)))
    axes[0].set_title(f"Lattice Lengths (a, b, c) | MAE = {mae_l:.3f} A")
    axes[0].set_xlabel("Ground Truth (A)")
    axes[0].set_ylabel("Predicted (A)")
    axes[0].legend(loc="upper left")

    # 2. Lattice angles parity
    axes[1].hexbin(gt_ang, pr_ang, gridsize=45, cmap="Greens", mincnt=1, bins="log")
    axes[1].plot([55, 125], [55, 125], "r--", lw=1.3, label="y = x")
    mae_a = float(np.mean(np.abs(pr_ang - gt_ang)))
    axes[1].set_xlim(55, 125)
    axes[1].set_ylim(55, 125)
    axes[1].set_title(f"Lattice Angles ($\\alpha, \\beta, \\gamma$) | MAE = {mae_a:.2f} deg")
    axes[1].set_xlabel("Ground Truth (deg)")
    axes[1].set_ylabel("Predicted (deg)")
    axes[1].legend(loc="upper left")

    # 3. Matched RMSE histogram
    axes[2].hist(rmses, bins=40, color="#4C78A8", edgecolor="white", alpha=0.9)
    mean_r = float(np.mean(rmses))
    med_r = float(np.median(rmses))
    axes[2].axvline(mean_r, color="#E45756", lw=1.8, ls="-", label=f"Mean = {mean_r:.4f}")
    axes[2].axvline(med_r, color="#2F855A", lw=1.8, ls="--", label=f"Median = {med_r:.4f}")
    axes[2].set_title(f"Matched Test RMSE Distribution (n={len(rmses)})")
    axes[2].set_xlabel("StructureMatcher Normalized RMSE")
    axes[2].set_ylabel("Crystal Count")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_lattice_parity_and_rmse.png")
    plt.close(fig)


def plot_ablation(ablation_json: Path, fig_dir: Path) -> None:
    if not ablation_json.exists():
        return
    rows = json.loads(ablation_json.read_text(encoding="utf-8"))
    labels = [r["label"] for r in rows]
    mrs = [r["match_rate_1_pct"] for r in rows]
    rms = [r["rmse_1"] for r in rows]

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.4))
    colors = ["#718096" if "eta=0" in lb else "#2B6CB0" for lb in labels]
    bars = ax1.bar(x, mrs, color=colors, width=0.62)
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Validation MatchRate@1 (%)")
    ax1.set_ylim(0, max(mrs) * 1.18)
    ax1.set_title("ODE Sampling Ablation: MatchRate@1 (↑)")
    ax1.grid(axis="y", alpha=0.25, ls="--")

    bars2 = ax2.bar(x, rms, color=colors, width=0.62)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Validation Matched RMSE@1 (↓)")
    ax2.set_ylim(0, max(rms) * 1.18)
    ax2.set_title("ODE Sampling Ablation: RMSE@1 (↓)")
    ax2.grid(axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_sampling_ablation.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--fig_dir", type=Path, required=True)
    parser.add_argument("--test_tag", type=str, default="test_final")
    args = parser.parse_args()

    set_style()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(args.out_dir, args.fig_dir)
    plot_size_breakdown(args.out_dir / f"metrics_{args.test_tag}.json", args.fig_dir)
    plot_lattice_and_rmse(args.out_dir / f"per_crystal_{args.test_tag}.csv", args.fig_dir)
    plot_ablation(args.out_dir / "val_ablation_summary.json", args.fig_dir)
    print(f"Saved figures to {args.fig_dir}")


if __name__ == "__main__":
    main()
