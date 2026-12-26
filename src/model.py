"""CrystalFlow-CSP: Periodic Conditional Flow Matching with Symmetry-Preserving GNN.

Symmetries preserved by construction:
  1. Permutation equivariance (atoms) / invariance (lattice) via masked pairwise GNN.
  2. O(3) rotation invariance via 6D canonical lattice parameters, Gram metric tensor,
     and 3D minimum-image interatomic distances.
  3. Periodic translation invariance on the flat 3-torus T^3 via multi-frequency
     sinusoidal Fourier encoding of fractional displacements and zero-mean velocity.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from geometry import (
    center_masked,
    lat6_to_lengths_angles,
    lattice_metric_features,
    params_to_lattice_matrix,
    periodic_min_image_dist,
    wrap_diff,
)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class GaussianRBF(nn.Module):
    def __init__(self, num_rbf: int = 24, d_min: float = 0.4, d_max: float = 8.0) -> None:
        super().__init__()
        centers = torch.linspace(d_min, d_max, num_rbf)
        width = (d_max - d_min) / max(num_rbf - 1, 1)
        self.register_buffer("centers", centers)
        self.gamma = 0.5 / (width * width)

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        # d: (B, M, M)
        diff = d.unsqueeze(-1) - self.centers.to(dtype=d.dtype)
        return torch.exp(-self.gamma * diff * diff)


class PeriodicFourierEmbedding(nn.Module):
    """Multi-frequency periodic Fourier features of fractional displacements in T^3."""

    def __init__(self, num_freqs: int = 16) -> None:
        super().__init__()
        freqs = torch.arange(1, num_freqs + 1, dtype=torch.float32) * (2.0 * math.pi)
        self.register_buffer("freqs", freqs)
        self.out_dim = 6 * num_freqs

    def forward(self, df: torch.Tensor) -> torch.Tensor:
        # df: (B, M, M, 3) -> (B, M, M, 6 * num_freqs)
        angles = df.unsqueeze(-1) * self.freqs.to(dtype=df.dtype)  # (B, M, M, 3, K)
        sin_f = torch.sin(angles)
        cos_f = torch.cos(angles)
        feat = torch.cat([sin_f, cos_f], dim=-1)  # (B, M, M, 3, 2K)
        return feat.flatten(start_dim=-2)


class PeriodicCSPLayer(nn.Module):
    """Gated periodic message-passing + AdaLN-conditioned residual node/edge update."""

    def __init__(self, hidden_dim: int, edge_dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm_h1 = nn.LayerNorm(hidden_dim)
        self.norm_e = nn.LayerNorm(edge_dim)

        # Pairwise message MLP (CSPNet-style gated message passing)
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        # Edge-biased multi-head attention over periodic neighbors
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.e_bias = nn.Linear(edge_dim, num_heads)
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        # Time-conditioned AdaLN modulation (shift, scale, gate)
        self.ada_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 6),
        )
        # Feed-forward block
        self.norm_h2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        t_emb: torch.Tensor,
        node_mask: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        h: (B, M, D)
        e: (B, M, M, E)
        t_emb: (B, D)
        node_mask: (B, M) bool
        pair_mask: (B, M, M) bool (valid i, j with i != j)
        """
        B, M, D = h.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_mlp(t_emb).chunk(6, dim=-1)

        h_norm = self.norm_h1(h) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        e_norm = self.norm_e(e)

        # 1. Gated pairwise message passing (local + multi-frequency geometry)
        hi = h_norm.unsqueeze(2).expand(B, M, M, D)
        hj = h_norm.unsqueeze(1).expand(B, M, M, D)
        m_raw = self.msg_mlp(torch.cat([hi, hj, e_norm], dim=-1))
        m_val, m_gate = m_raw.chunk(2, dim=-1)
        m = m_val * torch.sigmoid(m_gate) * pair_mask.unsqueeze(-1).to(h.dtype)
        denom = pair_mask.sum(dim=2, keepdim=True).clamp_min(1.0).to(h.dtype)
        agg_msg = m.sum(dim=2) / denom  # (B, M, D)

        # 2. Edge-biased multi-head self-attention (includes self-loop for N=1 safety)
        attn_mask = node_mask.unsqueeze(1).expand(B, M, M)  # valid keys j
        q = self.q_proj(h_norm).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_norm).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_norm).view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + self.e_bias(e_norm).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~attn_mask.unsqueeze(1), -1e4)
        attn = torch.softmax(logits, dim=-1)
        agg_attn = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, M, D)

        h = h + gate1.unsqueeze(1) * self.out_proj(torch.cat([agg_msg, agg_attn], dim=-1))
        h = h * node_mask.unsqueeze(-1).to(h.dtype)

        # 3. Feed-forward residual
        h2 = self.norm_h2(h) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        h = h + gate2.unsqueeze(1) * self.ffn(h2)
        return h * node_mask.unsqueeze(-1).to(h.dtype)


class CrystalFlowCSPNet(nn.Module):
    """Joint Conditional Flow Matching velocity network v_theta(k_t, F_t, A, t)."""

    def __init__(
        self,
        lat6_mean: torch.Tensor,
        lat6_std: torch.Tensor,
        hidden_dim: int = 256,
        edge_dim: int = 128,
        num_layers: int = 6,
        num_heads: int = 8,
        num_freqs: int = 16,
        num_rbf: int = 24,
        max_z: int = 104,
    ) -> None:
        super().__init__()
        self.register_buffer("lat6_mean", lat6_mean.float())
        self.register_buffer("lat6_std", lat6_std.float())

        self.atom_emb = nn.Embedding(max_z + 1, hidden_dim, padding_idx=0)
        self.time_emb = SinusoidalTimeEmbedding(hidden_dim)
        self.global_init = nn.Sequential(
            nn.Linear(6 + 7 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.ft_emb = PeriodicFourierEmbedding(num_freqs=num_freqs)
        self.rbf_emb = GaussianRBF(num_rbf=num_rbf, d_min=0.4, d_max=8.0)
        raw_edge_dim = self.ft_emb.out_dim + num_rbf + 6 + 7
        self.edge_proj = nn.Sequential(
            nn.Linear(raw_edge_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )

        self.layers = nn.ModuleList(
            [PeriodicCSPLayer(hidden_dim, edge_dim, num_heads=num_heads) for _ in range(num_layers)]
        )

        # Fractional coordinate velocity head: node MLP + pairwise periodic directional head
        self.coord_norm = nn.LayerNorm(hidden_dim)
        self.coord_node_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        self.coord_edge_weight = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6),  # 3 weights for sin(2pi df) + 3 weights for wrap(df)
        )

        # Lattice 6D velocity head (permutation-invariant mean + max pooling)
        self.lat_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim + 6 + 7 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6),
        )

    def normalize_lat6(self, lat6: torch.Tensor) -> torch.Tensor:
        return (lat6 - self.lat6_mean.to(lat6.dtype)) / self.lat6_std.to(lat6.dtype)

    def denormalize_lat6(self, lat6_norm: torch.Tensor) -> torch.Tensor:
        return lat6_norm * self.lat6_std.to(lat6_norm.dtype) + self.lat6_mean.to(lat6_norm.dtype)

    def forward(
        self,
        lat6_norm: torch.Tensor,
        frac_coords: torch.Tensor,
        atom_types: torch.Tensor,
        num_atoms: torch.Tensor,
        node_mask: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict conditional velocities (v_lat6_norm, v_frac).

        Args:
            lat6_norm: (B, 6) standardized 6D lattice parameters at time t.
            frac_coords: (B, M, 3) fractional coordinates in [0, 1) at time t.
            atom_types: (B, M) atomic numbers (0 for padding).
            num_atoms: (B,) number of valid atoms per crystal.
            node_mask: (B, M) bool mask.
            t: (B,) flow time in [0, 1].
        """
        B, M, _ = frac_coords.shape
        dtype = lat6_norm.dtype

        # Reconstruct canonical 3x3 lattice matrix & rotation-invariant metric features
        lat6_raw = self.denormalize_lat6(lat6_norm)
        lengths, angles = lat6_to_lengths_angles(lat6_raw, num_atoms)
        L = params_to_lattice_matrix(lengths, angles)  # (B, 3, 3)
        metric_feat = lattice_metric_features(L, num_atoms)  # (B, 7)
        log_n = torch.log(num_atoms.to(dtype).clamp_min(1.0)).unsqueeze(-1)  # (B, 1)

        t_emb = self.time_emb(t.to(dtype))  # (B, D)
        g_feat = torch.cat([lat6_norm, metric_feat, log_n], dim=-1)  # (B, 14)

        h = self.atom_emb(atom_types) + self.global_init(g_feat).unsqueeze(1)
        h = h * node_mask.unsqueeze(-1).to(dtype)

        # Build pairwise periodic features (strictly translation-invariant)
        eye = torch.eye(M, device=frac_coords.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & (~eye)

        df = wrap_diff(frac_coords.unsqueeze(1) - frac_coords.unsqueeze(2))  # f_j - f_i, (B, M, M, 3)
        d_min = periodic_min_image_dist(df, L)  # (B, M, M)
        ft = self.ft_emb(df)  # (B, M, M, 6*K)
        rbf = self.rbf_emb(d_min)  # (B, M, M, R)
        lat_pair = torch.cat([lat6_norm, metric_feat], dim=-1)[:, None, None, :].expand(B, M, M, 13)
        e = self.edge_proj(torch.cat([ft, rbf, lat_pair], dim=-1))
        e = e * pair_mask.unsqueeze(-1).to(dtype)

        for layer in self.layers:
            h = layer(h, e, t_emb, node_mask, pair_mask)

        # 1. Fractional velocity head (node + pairwise directional residual, centered per crystal)
        h_out = self.coord_norm(h)
        v_node = self.coord_node_head(h_out)

        hi = h_out.unsqueeze(2).expand(B, M, M, h_out.shape[-1])
        hj = h_out.unsqueeze(1).expand(B, M, M, h_out.shape[-1])
        w6 = self.coord_edge_weight(torch.cat([hi, hj, e], dim=-1))
        w_sin, w_lin = w6.chunk(2, dim=-1)
        dir_sin = torch.sin(2.0 * math.pi * df)
        pair_vec = (w_sin * dir_sin + w_lin * df) * pair_mask.unsqueeze(-1).to(dtype)
        denom = pair_mask.sum(dim=2, keepdim=True).clamp_min(1.0).to(dtype)
        v_pair = pair_vec.sum(dim=2) / denom

        v_frac = center_masked(v_node + v_pair, node_mask)

        # 2. Lattice velocity head (mean + max pooling over valid atoms)
        m_f = node_mask.unsqueeze(-1).to(dtype)
        n_denom = m_f.sum(dim=1).clamp_min(1.0)
        h_mean = (h_out * m_f).sum(dim=1) / n_denom
        h_max = h_out.masked_fill(~node_mask.unsqueeze(-1), -1e4).max(dim=1).values
        v_lat = self.lat_head(torch.cat([h_mean, h_max, t_emb, g_feat], dim=-1))

        return v_lat, v_frac
