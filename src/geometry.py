"""Crystal geometry utilities: torus wrapping, canonical lattice matrices, and pymatgen conversion."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
from pymatgen.core import Lattice, Structure


# Precomputed 27 periodic lattice shifts in {-1, 0, 1}^3
_SHIFTS_27 = torch.tensor(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=torch.float32,
)


def wrap_frac(f: torch.Tensor) -> torch.Tensor:
    """Wrap fractional coordinates onto the flat 3-torus [0, 1)^3."""
    return torch.remainder(f, 1.0)


def wrap_diff(df: torch.Tensor) -> torch.Tensor:
    """Shortest signed displacement on the flat torus [-0.5, 0.5)."""
    return torch.remainder(df + 0.5, 1.0) - 0.5


def center_masked(v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Subtract per-crystal mean over valid atoms so global translation velocity is zero.

    Args:
        v: (B, M, 3) fractional velocities.
        mask: (B, M) boolean mask of valid atoms.
    """
    m = mask.unsqueeze(-1).to(v.dtype)
    denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (v * m).sum(dim=1, keepdim=True) / denom
    return (v - mean) * m


def lat6_to_lengths_angles(
    lat6: torch.Tensor, num_atoms: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode raw 6D lattice parameters into positive lengths (Angstrom) and angles (rad).

    lat6[..., 0:3] = log(lengths / N^(1/3))
    lat6[..., 3:6] = (alpha, beta, gamma) in radians
    """
    scale = num_atoms.to(lat6.dtype).clamp_min(1.0).pow(1.0 / 3.0).unsqueeze(-1)
    log_l = lat6[..., :3].clamp(-2.0, 3.0)
    lengths = torch.exp(log_l) * scale
    # Keep angles in a physically valid interior range (25 deg to 155 deg)
    min_rad = math.radians(25.0)
    max_rad = math.radians(155.0)
    angles = lat6[..., 3:6].clamp(min_rad, max_rad)
    return lengths, angles


def params_to_lattice_matrix(
    lengths: torch.Tensor, angles_rad: torch.Tensor
) -> torch.Tensor:
    """Convert (a, b, c) and (alpha, beta, gamma) [rad] to row-vector 3x3 lattice matrices.

    Follows standard crystallography / pymatgen Lattice.from_parameters convention:
      a along x-axis, b in xy-plane, c completes right-handed frame.
    Returns shape (..., 3, 3) where rows are lattice vectors a_vec, b_vec, c_vec.
    """
    a, b, c = lengths[..., 0], lengths[..., 1], lengths[..., 2]
    alpha, beta, gamma = angles_rad[..., 0], angles_rad[..., 1], angles_rad[..., 2]

    cos_a = torch.cos(alpha)
    cos_b = torch.cos(beta)
    cos_g = torch.cos(gamma)
    sin_g = torch.sin(gamma).clamp_min(1e-4)

    # Row 0: [a, 0, 0]
    # Row 1: [b cos(gamma), b sin(gamma), 0]
    # Row 2: [c cos(beta), c (cos(alpha) - cos(beta) cos(gamma)) / sin(gamma), c_z]
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz_sq = (c * c - cx * cx - cy * cy).clamp_min(1e-6)
    cz = torch.sqrt(cz_sq)

    zeros = torch.zeros_like(a)
    row0 = torch.stack([a, zeros, zeros], dim=-1)
    row1 = torch.stack([b * cos_g, b * sin_g, zeros], dim=-1)
    row2 = torch.stack([cx, cy, cz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def lattice_metric_features(
    L: torch.Tensor, num_atoms: torch.Tensor
) -> torch.Tensor:
    """Rotation-invariant lattice features: scale-normalized Gram tensor (6) + log(V/N) (1).

    Args:
        L: (B, 3, 3) row-vector lattice matrices.
        num_atoms: (B,) atom counts.
    Returns:
        (B, 7) rotation-invariant features.
    """
    # Gram matrix G = L @ L^T has entries a_i . a_j (invariant to 3D rotations of Cartesian frame)
    G = torch.bmm(L, L.transpose(-1, -2))  # (B, 3, 3)
    scale2 = num_atoms.to(L.dtype).clamp_min(1.0).pow(2.0 / 3.0).view(-1, 1, 1)
    G_norm = G / scale2
    # Extract 6 symmetric entries
    g6 = torch.stack(
        [
            G_norm[:, 0, 0],
            G_norm[:, 1, 1],
            G_norm[:, 2, 2],
            G_norm[:, 0, 1],
            G_norm[:, 0, 2],
            G_norm[:, 1, 2],
        ],
        dim=-1,
    )
    # Log volume per atom
    vol = torch.abs(torch.linalg.det(L.float())).to(L.dtype).clamp_min(1e-4)
    log_vpa = torch.log(vol / num_atoms.to(L.dtype).clamp_min(1.0)).unsqueeze(-1)
    # Compress large diagonal Gram values smoothly via signed log1p
    g6_scaled = torch.sign(g6) * torch.log1p(torch.abs(g6))
    return torch.cat([g6_scaled, log_vpa], dim=-1)


def periodic_min_image_dist(
    df_wrapped: torch.Tensor, L: torch.Tensor
) -> torch.Tensor:
    """Compute exact 3D minimum-image Euclidean distances over the 27 periodic cells.

    Args:
        df_wrapped: (B, M, M, 3) wrapped fractional differences in [-0.5, 0.5).
        L: (B, 3, 3) row-vector lattice matrices (Cartesian = df @ L).
    Returns:
        d_min: (B, M, M) minimum periodic Cartesian distance in Angstroms.
    """
    shifts = _SHIFTS_27.to(device=df_wrapped.device, dtype=df_wrapped.dtype)  # (27, 3)
    # Base Cartesian displacement: (B, M, M, 3)
    cart_base = torch.einsum("bmij,bjk->bmik", df_wrapped, L)
    # Periodic lattice shift vectors in Cartesian: (B, 27, 3)
    cart_shifts = torch.einsum("sk,bkd->bsd", shifts, L)
    # Exact algebraic expansion ||c + s||^2 = ||c||^2 + ||s||^2 + 2 c.s (avoids 5D tensor)
    c_sq = (cart_base * cart_base).sum(dim=-1, keepdim=True)  # (B, M, M, 1)
    s_sq = (cart_shifts * cart_shifts).sum(dim=-1)[:, None, None, :]  # (B, 1, 1, 27)
    cross = 2.0 * torch.einsum("bmid,bsd->bmis", cart_base, cart_shifts)  # (B, M, M, 27)
    d2_min = (c_sq + s_sq + cross).min(dim=-1).values.clamp_min(1e-8)
    return torch.sqrt(d2_min)


def decode_structure(
    lat6_raw: np.ndarray, frac_coords: np.ndarray, atom_types: np.ndarray
) -> Structure | None:
    """Decode raw 6D lattice parameters + fractional coords + atomic numbers into pymatgen Structure."""
    n = len(atom_types)
    scale = float(n) ** (1.0 / 3.0)
    a, b, c = [float(np.exp(np.clip(x, -2.0, 3.0)) * scale) for x in lat6_raw[:3]]
    al, be, ga = [float(np.degrees(np.clip(x, math.radians(25.0), math.radians(155.0)))) for x in lat6_raw[3:6]]

    # Check Gram determinant positivity for valid 3D cell
    ca, cb, cg = math.cos(math.radians(al)), math.cos(math.radians(be)), math.cos(math.radians(ga))
    gram_det = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
    if gram_det <= 1e-5 or min(a, b, c) < 0.5 or max(a, b, c) > 100.0:
        # Gently pull angles toward 90 deg if numerically degenerate
        al = 90.0 + 0.5 * (al - 90.0)
        be = 90.0 + 0.5 * (be - 90.0)
        ga = 90.0 + 0.5 * (ga - 90.0)

    try:
        lattice = Lattice.from_parameters(a, b, c, al, be, ga)
        if lattice.volume <= 1e-3 or not np.isfinite(lattice.volume):
            return None
        frac = np.mod(np.asarray(frac_coords, dtype=np.float64), 1.0)
        species = [int(z) for z in atom_types]
        return Structure(lattice, species, frac, coords_are_cartesian=False)
    except Exception:
        return None
