# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raon_mHC multi-stream residual (torch reference, `modeling_raon1_mini.RaonMHC`).

The hidden state is `n` streams per token ([T, n, C], bf16). Each attention
and MLP site:

- route: selector GEMV `[n * C] -> 2n + (n - 1)^2` in bf16, scaled by the RMS
  of the token's streams, then per row group `alpha * z + b` (fp32):
  `h_pre = sigmoid`, `h_post = post_factor * sigmoid`, and the residual chart
  `E = Q Z Q^T` (Helmert Q), `rho = max(0, max(-E / B))`,
  `Phi = B + E / (1 + rho)`, `h_res = (1 - gamma) I + gamma Phi`,
  `B = (I + 11^T / n) / 2`, `gamma = sigmoid(eta)`;
- aggregate: branch input `h_pre . streams` (fp32, rounded to bf16), then the
  site's RMSNorm (fp32 statistics and weight, one rounding);
- mix: `h_res @ streams + h_post * branch_out` (fp32, one rounding).

Plain torch, graph-capture safe. Parameters are stored merged: `phi` [17, nC]
(pre, post, z rows), `alpha` [3] and `bias` [17] (fp32), `eta` (fp32).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.utils import set_weight_attrs

# Checkpoint field -> (merged parameter, row slice or index) for n streams.
_MHC_FIELDS = (
    "phi_pre",
    "phi_post",
    "res.phi_z",
    "alpha_pre",
    "alpha_post",
    "res.alpha_z",
    "b_pre",
    "b_post",
    "res.b_z",
    "res.eta",
)


def helmert_basis(n: int) -> torch.Tensor:
    """Orthonormal Q [n, n-1] with Q^T Q = I and Q^T 1 = 0."""
    q = torch.zeros(n, n - 1, dtype=torch.float32)
    for k in range(1, n):
        q[:k, k - 1] = 1.0
        q[k, k - 1] = -float(k)
        q[:, k - 1] /= math.sqrt(k * (k + 1.0))
    return q


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """`modeling_raon1_mini.Raon1MiniRMSNorm`: fp32 statistics, fp32 weight,
    rounded once to x's dtype."""
    value = x.float()
    normed = value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


def mhc_aggregate(stream_f32: torch.Tensor, h_pre: torch.Tensor, dtype) -> torch.Tensor:
    """[T, n, C] fp32 streams -> [T, C] branch input."""
    return torch.einsum("bn,bnc->bc", h_pre, stream_f32).to(dtype)


def mhc_mix(
    stream_f32: torch.Tensor,
    branch_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    dtype,
) -> torch.Tensor:
    """Residual mix plus the branch write-back, rounded once: [T, n, C]."""
    mixed = torch.einsum("bij,bjc->bic", h_res, stream_f32)
    return (mixed + h_post.unsqueeze(-1) * branch_out.float().unsqueeze(1)).to(dtype)


class RaonMHC(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        n, c = config.raon_mhc_streams, config.hidden_size
        self.num_streams = n
        self.num_z = (n - 1) ** 2
        rows = 2 * n + self.num_z
        self.eps = float(config.raon_mhc_selector_eps)
        self.post_factor = float(config.raon_mhc_post_factor)
        self.phi = nn.Parameter(torch.empty(rows, n * c, dtype=torch.bfloat16), False)
        self.alpha = nn.Parameter(torch.empty(3, dtype=torch.float32), False)
        self.bias = nn.Parameter(torch.empty(rows, dtype=torch.float32), False)
        self.eta = nn.Parameter(torch.empty((), dtype=torch.float32), False)
        for p in (self.phi, self.alpha, self.bias, self.eta):
            set_weight_attrs(p, {"weight_loader": self._load})
        # alpha broadcast to the selector rows (filled after loading).
        self.register_buffer(
            "row_scale", torch.empty(rows, dtype=torch.float32), persistent=False
        )
        eye = torch.eye(n, dtype=torch.float32)
        self.register_buffer(
            "helmert", helmert_basis(n).to(eye.device), persistent=False
        )
        self.register_buffer("eye", eye, persistent=False)
        self.register_buffer(
            "chart_b", 0.5 * (eye + torch.full_like(eye, 1.0 / n)), persistent=False
        )

    def field_slot(self, field: str) -> tuple[nn.Parameter, slice | int | None]:
        """Merged parameter and slot of a checkpoint field."""
        n, m = self.num_streams, self.num_z
        return {
            "phi_pre": (self.phi, slice(0, n)),
            "phi_post": (self.phi, slice(n, 2 * n)),
            "res.phi_z": (self.phi, slice(2 * n, 2 * n + m)),
            "alpha_pre": (self.alpha, 0),
            "alpha_post": (self.alpha, 1),
            "res.alpha_z": (self.alpha, 2),
            "b_pre": (self.bias, slice(0, n)),
            "b_post": (self.bias, slice(n, 2 * n)),
            "res.b_z": (self.bias, slice(2 * n, 2 * n + m)),
            "res.eta": (self.eta, None),
        }[field]

    @staticmethod
    def _load(param: nn.Parameter, loaded: torch.Tensor, slot=None) -> None:
        dst = param.data if slot is None else param.data[slot]
        assert dst.numel() == loaded.numel(), (tuple(dst.shape), tuple(loaded.shape))
        dst.copy_(loaded.view(dst.shape))

    def load_field(self, field: str, loaded: torch.Tensor) -> None:
        param, slot = self.field_slot(field)
        self._load(param, loaded, slot)

    def process_weights_after_loading(self) -> None:
        n, m = self.num_streams, self.num_z
        a = self.alpha.data
        self.row_scale.copy_(
            torch.cat([a[0].expand(n), a[1].expand(n), a[2].expand(m)])
        )

    def route(
        self, flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`flat` [T, n * C] bf16 -> fp32 h_pre [T, n], h_post [T, n],
        h_res [T, n, n]."""
        n = self.num_streams
        rows = flat.shape[0]
        # RMS scale after the (bf16) selector GEMM, as in training.
        inv = torch.rsqrt(flat.float().pow(2).mean(-1, keepdim=True) + self.eps)
        z = F.linear(flat, self.phi).float() * inv
        t = self.row_scale * z + self.bias
        h_pre = torch.sigmoid(t[:, :n])
        h_post = self.post_factor * torch.sigmoid(t[:, n : 2 * n])
        e = torch.einsum(
            "im,bmk,jk->bij",
            self.helmert,
            t[:, 2 * n :].reshape(rows, n - 1, n - 1),
            self.helmert,
        )
        rho = (-e / self.chart_b).amax(dim=(-2, -1)).clamp_min(0.0)
        phi = self.chart_b + e / (1.0 + rho)[:, None, None]
        gamma = torch.sigmoid(self.eta)
        h_res = (1.0 - gamma) * self.eye + gamma * phi
        return h_pre, h_post, h_res
