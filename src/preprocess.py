"""Preprocess MP-20 CSV splits into fast PyTorch tensor caches.

Reads train.csv, val.csv, test.csv, parses the primitive CIF column with pymatgen,
optionally applies Niggli reduction for canonical lattice representation, computes
train-only normalization statistics, and writes compact .pt caches.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Lattice, Structure

warnings.filterwarnings("ignore")


def parse_row(args: tuple[int, str, str, str, int, bool]) -> dict[str, Any]:
    idx, material_id, formula, cif_str, sg_num, use_niggli = args
    struct = Structure.from_str(cif_str, fmt="cif")
    raw_struct = struct
    if use_niggli:
        try:
            reduced = struct.get_reduced_structure(reduction_algo="niggli")
            # Keep reduced cell only if atom count is preserved and angles are valid
            if len(reduced) == len(struct):
                a, b, c = reduced.lattice.abc
                al, be, ga = reduced.lattice.angles
                if min(a, b, c) > 0.5 and 20.0 < min(al, be, ga) and max(al, be, ga) < 160.0:
                    struct = reduced
        except Exception:
            struct = raw_struct

    num_atoms = len(struct)
    atom_types = np.array([site.specie.Z for site in struct], dtype=np.int64)
    frac_coords = np.mod(np.array(struct.frac_coords, dtype=np.float32), 1.0)
    a, b, c = struct.lattice.abc
    al, be, ga = struct.lattice.angles
    # Canonical 6D lattice parameters: log(len / N^(1/3)) and angles in radians
    scale = float(num_atoms) ** (1.0 / 3.0)
    lat6 = np.array(
        [
            math.log(max(a, 1e-4) / scale),
            math.log(max(b, 1e-4) / scale),
            math.log(max(c, 1e-4) / scale),
            math.radians(al),
            math.radians(be),
            math.radians(ga),
        ],
        dtype=np.float32,
    )
    lat_mat = np.array(
        Lattice.from_parameters(a, b, c, al, be, ga).matrix, dtype=np.float32
    )
    return {
        "idx": idx,
        "material_id": material_id,
        "pretty_formula": formula,
        "spacegroup": sg_num,
        "num_atoms": num_atoms,
        "atom_types": atom_types,
        "frac_coords": frac_coords,
        "lat6": lat6,
        "lat_mat": lat_mat,
        "raw_cif": cif_str,
    }


def process_split(
    csv_path: Path, use_niggli: bool, num_workers: int
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tasks = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            sg_raw = row.get("spacegroup.number", "0")
            try:
                sg_num = int(float(sg_raw))
            except Exception:
                sg_num = 0
            tasks.append(
                (
                    i,
                    row["material_id"],
                    row.get("pretty_formula", ""),
                    row["cif"],
                    sg_num,
                    use_niggli,
                )
            )

    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        records = list(ex.map(parse_row, tasks, chunksize=64))

    records.sort(key=lambda r: r["idx"])
    n_crystals = len(records)
    num_atoms = torch.tensor([r["num_atoms"] for r in records], dtype=torch.long)
    ptr = torch.zeros(n_crystals + 1, dtype=torch.long)
    ptr[1:] = torch.cumsum(num_atoms, dim=0)

    atom_types = torch.from_numpy(np.concatenate([r["atom_types"] for r in records], axis=0))
    frac_coords = torch.from_numpy(np.concatenate([r["frac_coords"] for r in records], axis=0))
    lat6 = torch.from_numpy(np.stack([r["lat6"] for r in records], axis=0))
    lat_mat = torch.from_numpy(np.stack([r["lat_mat"] for r in records], axis=0))
    spacegroups = torch.tensor([r["spacegroup"] for r in records], dtype=torch.long)

    dt = time.perf_counter() - t0
    print(
        f"[{csv_path.name}] parsed {n_crystals} crystals "
        f"(atoms: min={int(num_atoms.min())}, max={int(num_atoms.max())}, "
        f"mean={float(num_atoms.float().mean()):.2f}) in {dt:.1f}s"
    )
    return {
        "material_ids": [r["material_id"] for r in records],
        "formulas": [r["pretty_formula"] for r in records],
        "spacegroups": spacegroups,
        "num_atoms": num_atoms,
        "ptr": ptr,
        "atom_types": atom_types,
        "frac_coords": frac_coords,
        "lat6": lat6,
        "lat_mat": lat_mat,
        "raw_cifs": [r["raw_cif"] for r in records],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no_niggli", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    use_niggli = not args.no_niggli

    stats: dict[str, Any] = {"use_niggli": use_niggli}
    for split in ("train", "val", "test"):
        csv_path = args.data_dir / f"{split}.csv"
        bundle = process_split(csv_path, use_niggli=use_niggli, num_workers=args.workers)
        if split == "train":
            lat6 = bundle["lat6"]
            mean = lat6.mean(dim=0)
            std = lat6.std(dim=0).clamp_min(1e-6)
            stats["lat6_mean"] = mean.tolist()
            stats["lat6_std"] = std.tolist()
            stats["max_z"] = int(bundle["atom_types"].max().item())
            stats["train_count"] = len(bundle["material_ids"])
            print("Train lat6 mean:", [round(x, 4) for x in stats["lat6_mean"]])
            print("Train lat6 std: ", [round(x, 4) for x in stats["lat6_std"]])
        else:
            stats[f"{split}_count"] = len(bundle["material_ids"])

        # Only keep raw_cifs in val/test caches (saves RAM during training)
        if split == "train":
            bundle.pop("raw_cifs")
        torch.save(bundle, args.out_dir / f"{split}.pt")

    with (args.out_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved preprocessed caches and stats.json to {args.out_dir}")


if __name__ == "__main__":
    main()
