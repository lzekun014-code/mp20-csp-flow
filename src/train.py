"""Train CrystalFlow-CSP on preprocessed MP-20 caches using Conditional Flow Matching.

Uses GPU-resident pre-padded crystal tensors (total ~15 MB VRAM for all 27,136 MP-20
training crystals) to eliminate CPU DataLoader overhead and saturate RTX 4090 Tensor Cores.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from geometry import center_masked, wrap_diff, wrap_frac
from model import CrystalFlowCSPNet


class GPUResidentMP20:
    """Pre-padded crystal dataset residing directly on GPU/CPU memory for zero-overhead batching."""

    def __init__(self, pt_path: Path, device: torch.device) -> None:
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        num_atoms = data["num_atoms"]
        ptr = data["ptr"]
        atom_types_flat = data["atom_types"]
        frac_flat = data["frac_coords"]
        lat6 = data["lat6"]

        N = len(num_atoms)
        M = int(num_atoms.max().item())
        atom_types = torch.zeros((N, M), dtype=torch.long)
        frac_coords = torch.zeros((N, M, 3), dtype=torch.float32)
        node_mask = torch.zeros((N, M), dtype=torch.bool)

        for i in range(N):
            s, e = int(ptr[i]), int(ptr[i + 1])
            n = e - s
            atom_types[i, :n] = atom_types_flat[s:e]
            frac_coords[i, :n] = frac_flat[s:e]
            node_mask[i, :n] = True

        self.n = N
        self.atom_types = atom_types.to(device)
        self.frac_coords = frac_coords.to(device)
        self.lat6 = lat6.to(device)
        self.num_atoms = num_atoms.to(device)
        self.node_mask = node_mask.to(device)

    def get_batch(self, idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        na = self.num_atoms[idx]
        m = int(na.max().item())
        return {
            "atom_types": self.atom_types[idx, :m],
            "frac_coords": self.frac_coords[idx, :m],
            "lat6": self.lat6[idx],
            "num_atoms": na,
            "node_mask": self.node_mask[idx, :m],
        }


def compute_cfm_loss(
    model: CrystalFlowCSPNet,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    lambda_lat: float,
    lambda_frac: float,
    use_bf16: bool,
) -> tuple[torch.Tensor, float, float]:
    atom_types = batch["atom_types"]
    f1 = batch["frac_coords"]
    lat6_raw = batch["lat6"]
    num_atoms = batch["num_atoms"]
    node_mask = batch["node_mask"]

    B = f1.shape[0]
    t = torch.rand(B, device=device)

    # 1. Lattice Euclidean CFM in standardized 6D space
    k1 = model.normalize_lat6(lat6_raw)
    k0 = torch.randn_like(k1)
    kt = (1.0 - t.unsqueeze(-1)) * k0 + t.unsqueeze(-1) * k1
    u_k = k1 - k0

    # 2. Fractional coordinate geodesic CFM on flat torus T^3 (zero-mean velocity)
    f0 = torch.rand_like(f1)
    df_shortest = wrap_diff(f1 - f0)
    u_f = center_masked(df_shortest, node_mask)
    ft = wrap_frac(f0 + t.view(B, 1, 1) * u_f) * node_mask.unsqueeze(-1).float()

    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
        v_k, v_f = model(kt, ft, atom_types, num_atoms, node_mask, t)
        loss_k = ((v_k.float() - u_k) ** 2).mean()
        m_f = node_mask.unsqueeze(-1).float()
        loss_f = (((v_f.float() - u_f) ** 2) * m_f).sum() / (m_f.sum() * 3.0).clamp_min(1.0)
        loss = lambda_lat * loss_k + lambda_frac * loss_f

    return loss, float(loss_k.item()), float(loss_f.item())


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_val(
    model: CrystalFlowCSPNet,
    val_ds: GPUResidentMP20,
    batch_size: int,
    device: torch.device,
    lambda_lat: float,
    lambda_frac: float,
    use_bf16: bool,
    seed: int = 1234,
) -> tuple[float, float, float]:
    model.eval()
    rng_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tot_l, tot_k, tot_f, n_batches = 0.0, 0.0, 0.0, 0
    all_idx = torch.arange(val_ds.n, device=device)
    for start in range(0, val_ds.n, batch_size):
        batch = val_ds.get_batch(all_idx[start : start + batch_size])
        loss, lk, lf = compute_cfm_loss(model, batch, device, lambda_lat, lambda_frac, use_bf16)
        tot_l += float(loss.item())
        tot_k += lk
        tot_f += lf
        n_batches += 1

    torch.random.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    model.train()
    return tot_l / max(n_batches, 1), tot_k / max(n_batches, 1), tot_f / max(n_batches, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--ckpt_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--edge_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_freqs", type=int, default=16)
    parser.add_argument("--num_rbf", type=int, default=24)
    parser.add_argument("--lambda_lat", type=float, default=1.0)
    parser.add_argument("--lambda_frac", type=float, default=15.0)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_bf16", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and (not args.no_bf16)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with (args.cache_dir / "stats.json").open("r", encoding="utf-8") as f:
        stats = json.load(f)

    lat6_mean = torch.tensor(stats["lat6_mean"], dtype=torch.float32)
    lat6_std = torch.tensor(stats["lat6_std"], dtype=torch.float32)

    train_ds = GPUResidentMP20(args.cache_dir / "train.pt", device=device)
    val_ds = GPUResidentMP20(args.cache_dir / "val.pt", device=device)

    model_cfg = dict(
        hidden_dim=args.hidden_dim,
        edge_dim=args.edge_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_freqs=args.num_freqs,
        num_rbf=args.num_rbf,
        max_z=max(int(stats.get("max_z", 100)) + 4, 104),
    )
    model = CrystalFlowCSPNet(lat6_mean=lat6_mean, lat6_std=lat6_std, **model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"CrystalFlowCSPNet initialized: {n_params:,} params | device={device} | bf16={use_bf16} | "
        f"train={train_ds.n} val={val_ds.n} | epochs={args.epochs} bs={args.batch_size} lr={args.lr}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(10, max(1, args.epochs // 20))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(args.epochs - warmup_epochs, 1))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    hist_path = args.out_dir / "train_history.csv"
    with hist_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "lr", "train_loss", "train_lat", "train_frac", "val_loss", "val_lat", "val_frac", "elapsed_s"]
        )

    best_val = float("inf")
    last_val = (float("nan"), float("nan"), float("nan"))
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(train_ds.n, device=device)
        tr_l, tr_k, tr_f, nb = 0.0, 0.0, 0.0, 0
        for start in range(0, train_ds.n, args.batch_size):
            batch = train_ds.get_batch(perm[start : start + args.batch_size])
            optimizer.zero_grad(set_to_none=True)
            loss, lk, lf = compute_cfm_loss(
                model, batch, device, args.lambda_lat, args.lambda_frac, use_bf16
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            decay = min(args.ema_decay, (1.0 + epoch) / (10.0 + epoch))
            update_ema(ema_model, model, decay)
            tr_l += float(loss.item())
            tr_k += lk
            tr_f += lf
            nb += 1

        scheduler.step()
        tr_l /= nb
        tr_k /= nb
        tr_f /= nb

        do_val = (epoch == 1) or (epoch % args.val_every == 0) or (epoch == args.epochs)
        if do_val:
            val_l, val_k, val_f = evaluate_val(
                ema_model, val_ds, args.batch_size, device, args.lambda_lat, args.lambda_frac, use_bf16
            )
            last_val = (val_l, val_k, val_f)
        else:
            val_l, val_k, val_f = last_val

        elapsed = time.perf_counter() - t_start
        cur_lr = optimizer.param_groups[0]["lr"]

        if do_val:
            with hist_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [epoch, f"{cur_lr:.6e}", f"{tr_l:.6f}", f"{tr_k:.6f}", f"{tr_f:.6f}", f"{val_l:.6f}", f"{val_k:.6f}", f"{val_f:.6f}", f"{elapsed:.1f}"]
                )

            is_best = val_l < best_val
            if is_best:
                best_val = val_l
                torch.save(
                    {
                        "epoch": epoch,
                        "val_loss": val_l,
                        "val_lat": val_k,
                        "val_frac": val_f,
                        "model_cfg": model_cfg,
                        "lat6_mean": lat6_mean,
                        "lat6_std": lat6_std,
                        "state_dict": ema_model.state_dict(),
                        "raw_state_dict": model.state_dict(),
                        "train_args": vars(args),
                    },
                    args.ckpt_dir / "best_ema.pt",
                )

            if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs or (is_best and epoch % 10 == 0):
                star = " *BEST*" if is_best else ""
                print(
                    f"Ep {epoch:03d}/{args.epochs} | lr={cur_lr:.2e} | "
                    f"train={tr_l:.4f} (L={tr_k:.4f}, F={tr_f:.4f}) | "
                    f"val_ema={val_l:.4f} (L={val_k:.4f}, F={val_f:.4f}) | "
                    f"{elapsed:.1f}s{star}",
                    flush=True,
                )

    summary = {
        "n_params": n_params,
        "epochs": args.epochs,
        "best_val_loss": best_val,
        "total_train_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "model_cfg": model_cfg,
    }
    with (args.out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Training complete in {summary['total_train_seconds']}s | best_val={best_val:.5f}")


if __name__ == "__main__":
    main()
