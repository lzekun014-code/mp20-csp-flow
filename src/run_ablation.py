"""Run ODE sampling hyperparameter ablation on the MP-20 validation set (never touches test set).

Compares:
  - ODE steps: 20, 50, 100
  - Anti-annealing factor eta on fractional velocity: 0.0 (pure ODE), 2.0, 4.0, 6.0
  - Integrator: Euler vs Heun (RK2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model import CrystalFlowCSPNet
from sample_and_eval import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--max_crystals", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = CrystalFlowCSPNet(
        lat6_mean=ckpt["lat6_mean"],
        lat6_std=ckpt["lat6_std"],
        **ckpt["model_cfg"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    val_data = torch.load(args.cache_dir / "val.pt", map_location="cpu", weights_only=False)

    configs = [
        ("Euler 20, eta=0", 20, 0.0, "euler"),
        ("Euler 50, eta=0", 50, 0.0, "euler"),
        ("Euler 100, eta=0", 100, 0.0, "euler"),
        ("Euler 100, eta=2", 100, 2.0, "euler"),
        ("Euler 100, eta=5", 100, 5.0, "euler"),
        ("Euler 100, eta=8", 100, 8.0, "euler"),
        ("Heun 50, eta=5", 50, 5.0, "heun"),
        ("Euler 200, eta=8", 200, 8.0, "euler"),
        ("Euler 200, eta=10", 200, 10.0, "euler"),
        ("Euler 200, eta=12", 200, 12.0, "euler"),
        ("Euler 200, eta=15", 200, 15.0, "euler"),
        ("Euler 300, eta=12", 300, 12.0, "euler"),
    ]

    summary = []
    for label, steps, eta, method in configs:
        metrics, _ = run_evaluation(
            model=model,
            split_data=val_data,
            device=device,
            steps=steps,
            eta=eta,
            method=method,
            num_samples=1,
            batch_size=args.batch_size,
            workers=args.workers,
            max_crystals=args.max_crystals,
            seed=args.seed,
        )
        row = {
            "label": label,
            "steps": steps,
            "eta": eta,
            "method": method,
            "validity_1_pct": metrics["structural_validity_1_pct"],
            "match_rate_1_pct": metrics["match_rate_1_pct"],
            "rmse_1": metrics["rmse_1"],
            "gen_seconds": metrics["gen_seconds"],
        }
        summary.append(row)
        print(
            f"[{label:18s}] Valid={row['validity_1_pct']:5.2f}% | "
            f"MatchRate@1={row['match_rate_1_pct']:5.2f}% | "
            f"RMSE@1={row['rmse_1']:.5f} | gen={row['gen_seconds']:.1f}s",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "val_ablation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    best = max(summary, key=lambda r: (r["match_rate_1_pct"], -(r["rmse_1"] or 1.0)))
    print("Best validation sampling config:", json.dumps(best))


if __name__ == "__main__":
    main()
