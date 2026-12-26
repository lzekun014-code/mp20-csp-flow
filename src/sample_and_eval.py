"""Generate crystal structures via ODE flow integration and evaluate MP-20 CSP metrics.

Evaluates standard MP-20 CSP metrics with pymatgen StructureMatcher:
  StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
  - MatchRate (↑): fraction of ground-truth test crystals matched by generated structure(s)
  - RMSE (↓): mean normalized RMS displacement over matched structures
Also computes structural validity, lattice parameter MAE, size-stratified breakdown,
and anti-annealing / ODE-step ablation studies.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from geometry import center_masked, decode_structure, wrap_frac
from model import CrystalFlowCSPNet

warnings.filterwarnings("ignore")


@torch.no_grad()
def sample_batch_ode(
    model: CrystalFlowCSPNet,
    atom_types: torch.Tensor,
    num_atoms: torch.Tensor,
    node_mask: torch.Tensor,
    steps: int = 100,
    eta: float = 0.0,
    method: str = "euler",
    use_bf16: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate the learned conditional flow ODE from t=0 to t=1.

    Args:
        eta: FlowMM-style anti-annealing scale factor (1 + eta * t) on fractional velocity.
             eta=0 corresponds to the exact pure ODE; eta>0 sharpens local crystal symmetry.
    """
    device = atom_types.device
    B, M = atom_types.shape
    kt = torch.randn((B, 6), device=device, dtype=torch.float32)
    ft = torch.rand((B, M, 3), device=device, dtype=torch.float32) * node_mask.unsqueeze(-1).float()

    dt = 1.0 / float(steps)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32

    for s in range(steps):
        t_val = s * dt
        t = torch.full((B,), t_val, device=device, dtype=torch.float32)
        scale_f = 1.0 + eta * t_val

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_bf16 and device.type == "cuda")):
            vk1, vf1 = model(kt, ft, atom_types, num_atoms, node_mask, t)
        vk1, vf1 = vk1.float(), center_masked(vf1.float(), node_mask)

        if method == "heun" and s < steps - 1:
            kt_mid = kt + dt * vk1
            ft_mid = wrap_frac(ft + dt * scale_f * vf1) * node_mask.unsqueeze(-1).float()
            t_next = torch.full((B,), (s + 1) * dt, device=device, dtype=torch.float32)
            scale_f2 = 1.0 + eta * ((s + 1) * dt)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_bf16 and device.type == "cuda")):
                vk2, vf2 = model(kt_mid, ft_mid, atom_types, num_atoms, node_mask, t_next)
            vk2, vf2 = vk2.float(), center_masked(vf2.float(), node_mask)
            kt = kt + 0.5 * dt * (vk1 + vk2)
            ft = wrap_frac(ft + 0.5 * dt * (scale_f * vf1 + scale_f2 * vf2)) * node_mask.unsqueeze(-1).float()
        else:
            kt = kt + dt * vk1
            ft = wrap_frac(ft + dt * scale_f * vf1) * node_mask.unsqueeze(-1).float()

    lat6_raw = model.denormalize_lat6(kt).cpu().numpy()
    frac_np = ft.cpu().numpy()
    return lat6_raw, frac_np


def _eval_one_crystal(args: Tuple[int, str, np.ndarray, List[Tuple[np.ndarray, np.ndarray]], float, float, float]) -> Dict[str, Any]:
    idx, gt_cif, atom_types, preds, stol, angle_tol, ltol = args
    gt = Structure.from_str(gt_cif, fmt="cif")
    matcher = StructureMatcher(stol=stol, angle_tol=angle_tol, ltol=ltol)

    # First-sample metrics (MatchRate@1 / RMSE@1) and best-of-K metrics (MatchRate@K / RMSE@K)
    valid_flags = []
    rmses: List[float | None] = []
    best_struct_cif = ""
    first_struct_cif = ""
    first_lat_abc = [np.nan, np.nan, np.nan]
    first_lat_ang = [np.nan, np.nan, np.nan]

    for k_i, (lat6_raw, frac) in enumerate(preds):
        pred = decode_structure(lat6_raw, frac, atom_types)
        is_valid = False
        rms_val = None
        if pred is not None:
            # Standard structural validity check: volume > 0.1 A^3 and min interatomic distance > 0.5 A
            try:
                if pred.volume > 0.1:
                    if len(pred) == 1:
                        is_valid = True
                    else:
                        dmat = pred.distance_matrix
                        np.fill_diagonal(dmat, np.inf)
                        is_valid = float(dmat.min()) > 0.5
            except Exception:
                is_valid = False

            if k_i == 0:
                first_lat_abc = list(pred.lattice.abc)
                first_lat_ang = list(pred.lattice.angles)
                first_struct_cif = pred.to(fmt="cif")

            try:
                res = matcher.get_rms_dist(pred, gt)
                if res is not None:
                    rms_val = float(res[0])
            except Exception:
                rms_val = None

        valid_flags.append(is_valid)
        rmses.append(rms_val)

    valid_rmses = [(r, i) for i, r in enumerate(rmses) if r is not None]
    matched_k = len(valid_rmses) > 0
    best_rmse_k = min(r for r, _ in valid_rmses) if matched_k else None
    if matched_k:
        best_idx = min(valid_rmses, key=lambda x: x[0])[1]
        best_s = decode_structure(preds[best_idx][0], preds[best_idx][1], atom_types)
        if best_s is not None:
            best_struct_cif = best_s.to(fmt="cif")

    gt_niggli = gt
    try:
        red = gt.get_reduced_structure(reduction_algo="niggli")
        if len(red) == len(gt):
            gt_niggli = red
    except Exception:
        pass

    return {
        "idx": idx,
        "num_atoms": len(gt),
        "valid_1": valid_flags[0],
        "valid_any": any(valid_flags),
        "matched_1": rmses[0] is not None,
        "rmse_1": rmses[0],
        "matched_k": matched_k,
        "rmse_k": best_rmse_k,
        "gt_abc": list(gt_niggli.lattice.abc),
        "gt_ang": list(gt_niggli.lattice.angles),
        "pred1_abc": first_lat_abc,
        "pred1_ang": first_lat_ang,
        "first_cif": first_struct_cif,
        "best_cif": best_struct_cif if best_struct_cif else first_struct_cif,
    }


def run_evaluation(
    model: CrystalFlowCSPNet,
    split_data: Dict[str, Any],
    device: torch.device,
    steps: int,
    eta: float,
    method: str,
    num_samples: int,
    batch_size: int,
    workers: int,
    max_crystals: int | None,
    seed: int,
    stol: float = 0.5,
    angle_tol: float = 10.0,
    ltol: float = 0.3,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_total = len(split_data["material_ids"])
    if max_crystals is not None:
        n_total = min(n_total, max_crystals)

    ptr = split_data["ptr"]
    atom_types_all = split_data["atom_types"]
    num_atoms_all = split_data["num_atoms"]
    raw_cifs = split_data["raw_cifs"]

    # Collect per-crystal predictions: list of list of (lat6_raw, frac_coords)
    preds_per_crystal: List[List[Tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_total)]

    t_gen0 = time.perf_counter()
    for sample_idx in range(num_samples):
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            B = end - start
            na = num_atoms_all[start:end]
            M = int(na.max().item())
            at_pad = torch.zeros((B, M), dtype=torch.long)
            mask = torch.zeros((B, M), dtype=torch.bool)
            for bi, gi in enumerate(range(start, end)):
                s, e = int(ptr[gi]), int(ptr[gi + 1])
                n = e - s
                at_pad[bi, :n] = atom_types_all[s:e]
                mask[bi, :n] = True

            lat6_np, frac_np = sample_batch_ode(
                model,
                at_pad.to(device),
                na.to(device),
                mask.to(device),
                steps=steps,
                eta=eta,
                method=method,
                use_bf16=(device.type == "cuda"),
            )
            for bi, gi in enumerate(range(start, end)):
                n = int(na[bi].item())
                preds_per_crystal[gi].append((lat6_np[bi], frac_np[bi, :n]))

    gen_seconds = time.perf_counter() - t_gen0

    t_eval0 = time.perf_counter()
    tasks = []
    for gi in range(n_total):
        s, e = int(ptr[gi]), int(ptr[gi + 1])
        tasks.append(
            (
                gi,
                raw_cifs[gi],
                atom_types_all[s:e].numpy(),
                preds_per_crystal[gi],
                stol,
                angle_tol,
                ltol,
            )
        )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_eval_one_crystal, tasks, chunksize=32))
    results.sort(key=lambda r: r["idx"])
    eval_seconds = time.perf_counter() - t_eval0

    # Aggregate summary metrics
    m1 = [r["matched_1"] for r in results]
    mk = [r["matched_k"] for r in results]
    r1 = [r["rmse_1"] for r in results if r["rmse_1"] is not None]
    rk = [r["rmse_k"] for r in results if r["rmse_k"] is not None]
    v1 = [r["valid_1"] for r in results]

    # Lattice parameter MAE on sample 1 (against Niggli ground truth)
    abc_errs, ang_errs = [], []
    for r in results:
        if np.all(np.isfinite(r["pred1_abc"])):
            abc_errs.append(np.abs(np.array(r["pred1_abc"]) - np.array(r["gt_abc"])))
            ang_errs.append(np.abs(np.array(r["pred1_ang"]) - np.array(r["gt_ang"])))
    abc_mae = float(np.mean(abc_errs)) if abc_errs else float("nan")
    ang_mae = float(np.mean(ang_errs)) if ang_errs else float("nan")

    # Size-stratified breakdown
    bins = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
    by_size = {}
    for lo, hi in bins:
        sub = [r for r in results if lo <= r["num_atoms"] <= hi]
        if not sub:
            continue
        sub_r1 = [r["rmse_1"] for r in sub if r["rmse_1"] is not None]
        sub_rk = [r["rmse_k"] for r in sub if r["rmse_k"] is not None]
        by_size[f"{lo}-{hi}"] = {
            "count": len(sub),
            "match_rate_1_pct": round(100.0 * np.mean([r["matched_1"] for r in sub]), 2),
            "rmse_1": round(float(np.mean(sub_r1)), 5) if sub_r1 else None,
            f"match_rate_{num_samples}_pct": round(100.0 * np.mean([r["matched_k"] for r in sub]), 2),
            f"rmse_{num_samples}": round(float(np.mean(sub_rk)), 5) if sub_rk else None,
        }

    metrics = {
        "n_evaluated": n_total,
        "num_samples": num_samples,
        "steps": steps,
        "eta": eta,
        "ode_method": method,
        "matcher": {"stol": stol, "angle_tol": angle_tol, "ltol": ltol},
        "structural_validity_1_pct": round(100.0 * float(np.mean(v1)), 2),
        "match_rate_1_pct": round(100.0 * float(np.mean(m1)), 2),
        "rmse_1": round(float(np.mean(r1)), 5) if r1 else None,
        "rmse_1_median": round(float(np.median(r1)), 5) if r1 else None,
        f"match_rate_{num_samples}_pct": round(100.0 * float(np.mean(mk)), 2),
        f"rmse_{num_samples}": round(float(np.mean(rk)), 5) if rk else None,
        "lattice_length_mae_A": round(abc_mae, 4),
        "lattice_angle_mae_deg": round(ang_mae, 3),
        "gen_seconds": round(gen_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "by_atom_count": by_size,
    }
    return metrics, results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--method", type=str, default="euler", choices=["euler", "heun"])
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--max_crystals", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="test_eval")
    parser.add_argument("--save_sample_cifs", type=int, default=20)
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

    split_data = torch.load(args.cache_dir / f"{args.split}.pt", map_location="cpu", weights_only=False)
    metrics, results = run_evaluation(
        model=model,
        split_data=split_data,
        device=device,
        steps=args.steps,
        eta=args.eta,
        method=args.method,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        workers=args.workers,
        max_crystals=args.max_crystals,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics["checkpoint_epoch"] = ckpt["epoch"]
    metrics["checkpoint_val_loss"] = round(float(ckpt["val_loss"]), 6)

    with (args.out_dir / f"metrics_{args.tag}.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save per-crystal CSV
    csv_path = args.out_dir / f"per_crystal_{args.tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "idx",
                "material_id",
                "formula",
                "spacegroup",
                "num_atoms",
                "valid_1",
                "matched_1",
                "rmse_1",
                f"matched_{args.num_samples}",
                f"rmse_{args.num_samples}",
                "gt_a",
                "gt_b",
                "gt_c",
                "gt_alpha",
                "gt_beta",
                "gt_gamma",
                "pred1_a",
                "pred1_b",
                "pred1_c",
                "pred1_alpha",
                "pred1_beta",
                "pred1_gamma",
            ]
        )
        for r in results:
            gi = r["idx"]
            w.writerow(
                [
                    gi,
                    split_data["material_ids"][gi],
                    split_data["formulas"][gi],
                    int(split_data["spacegroups"][gi].item()),
                    r["num_atoms"],
                    int(r["valid_1"]),
                    int(r["matched_1"]),
                    "" if r["rmse_1"] is None else f"{r['rmse_1']:.6f}",
                    int(r["matched_k"]),
                    "" if r["rmse_k"] is None else f"{r['rmse_k']:.6f}",
                    *[f"{x:.4f}" for x in r["gt_abc"]],
                    *[f"{x:.3f}" for x in r["gt_ang"]],
                    *[f"{x:.4f}" for x in r["pred1_abc"]],
                    *[f"{x:.3f}" for x in r["pred1_ang"]],
                ]
            )

    # Save representative generated CIF examples (matched + unmatched)
    if args.save_sample_cifs > 0:
        cif_dir = args.out_dir / f"sample_cifs_{args.tag}"
        cif_dir.mkdir(parents=True, exist_ok=True)
        matched_examples = [r for r in results if r["matched_1"]][: args.save_sample_cifs]
        for r in matched_examples:
            gi = r["idx"]
            mid = split_data["material_ids"][gi]
            form = split_data["formulas"][gi]
            (cif_dir / f"{mid}_{form}_pred.cif").write_text(r["first_cif"], encoding="utf-8")
            (cif_dir / f"{mid}_{form}_gt.cif").write_text(split_data["raw_cifs"][gi], encoding="utf-8")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
