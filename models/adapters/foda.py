# -*- coding: utf-8 -*-
"""Innovation 1: Frequency-Orientation Decoupled Adapter (FODA), W_up Orthogonality, and Low-Rank GCTI.

Implements:
- SemanticAwareAdapter (cls branch: low-rank + GAP/GMP global context channel recalibration)
- FODAAdapter (seg/det branches: low-rank + 2D Haar DWT/IDWT high-freq + Strip DWConv 1xk / kx1)
- LowRankGCTI (lightweight zero-init cross-task gated interaction inside r_s subspace)
- compute_weight_orth_loss (||W_up_i^T W_up_j||_F^2 / r_s^2, adapter-only, zero backbone grad)
- MultiTaskAdapterBank (unified 4-stage wrapper supporting 'foda' and 'none' Hard-Sharing)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.adapters.haar_dwt import HaarDWT2D, HaarIDWT2D
from models.baselines.attentions import AttentionTaskAdapter

DEFAULT_STRIP_KERNELS: Tuple[int, int, int, int] = (11, 11, 7, 5)
SUPPORTED_ADAPTER_TYPES = ("foda", "none", "residual", "se", "eca", "cbam", "ca", "simam")


def compute_stage_rank(base_rank: int, in_channels: int) -> int:
    """Stage-adaptive low-rank clamping: r_s = min(r, max(C_s // 2, 8))."""
    return int(min(base_rank, max(in_channels // 2, 8)))


def make_group_norm(num_channels: int) -> nn.GroupNorm:
    """Pick the largest valid GroupNorm group count in [8, 4, 2, 1] dividing num_channels."""
    for g in (8, 4, 2, 1):
        if num_channels % g == 0:
            return nn.GroupNorm(g, num_channels)
    return nn.GroupNorm(1, num_channels)


class SemanticAwareAdapter(nn.Module):
    """Low-frequency global semantic adapter tailored for image-level classification."""

    def __init__(self, in_channels: int, rank: int, init_scale: float = 0.01) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.rank = int(rank)

        self.down_proj = nn.Sequential(
            nn.Conv2d(self.in_channels, self.rank, kernel_size=1, bias=False),
            make_group_norm(self.rank),
            nn.GELU(),
        )
        mid = max(self.rank // 2, 4)
        self.ctx_mlp = nn.Sequential(
            nn.Conv2d(self.rank * 2, mid, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid, self.rank, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.local_smooth = nn.Conv2d(
            self.rank, self.rank, kernel_size=3, padding=1, groups=self.rank, bias=False
        )
        self.up_proj = nn.Conv2d(self.rank, self.in_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.up_proj.weight, a=5**0.5)
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def encode_low_rank(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z = self.down_proj(x)
        gap = F.adaptive_avg_pool2d(z, 1)
        gmp = F.adaptive_max_pool2d(z, 1)
        gate_c = self.ctx_mlp(torch.cat([gap, gmp], dim=1))
        u = z * gate_c + self.local_smooth(z)
        return u, None

    def decode_up(self, u: torch.Tensor) -> torch.Tensor:
        return self.gamma * self.up_proj(u)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, _ = self.encode_low_rank(x)
        return x + self.decode_up(u)


class FODAAdapter(nn.Module):
    """Frequency-Orientation Decoupled Adapter for dense localization (seg / det)."""

    def __init__(
        self,
        in_channels: int,
        rank: int,
        strip_kernel: int = 11,
        use_haar: bool = True,
        use_strip: bool = True,
        init_scale: float = 0.01,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.rank = int(rank)
        self.strip_kernel = int(strip_kernel)
        self.use_haar = bool(use_haar)
        self.use_strip = bool(use_strip)

        self.down_proj = nn.Sequential(
            nn.Conv2d(self.in_channels, self.rank, kernel_size=1, bias=False),
            make_group_norm(self.rank),
            nn.GELU(),
        )

        # Branch A: Parameter-free 2D Haar DWT/IDWT pure high-frequency extraction
        if self.use_haar:
            self.dwt = HaarDWT2D()
            self.idwt = HaarIDWT2D()
            self.hf_refine = nn.Sequential(
                nn.Conv2d(self.rank * 3, self.rank, kernel_size=1, bias=False),
                make_group_norm(self.rank),
                nn.GELU(),
                nn.Conv2d(self.rank, self.rank, kernel_size=3, padding=1, groups=self.rank, bias=False),
                nn.Conv2d(self.rank, self.rank * 3, kernel_size=1, bias=False),
            )
        else:
            self.dwt = None
            self.idwt = None
            self.hf_refine = None

        # Branch B: Horizontal & vertical large-kernel strip depthwise convolution
        if self.use_strip:
            pad = self.strip_kernel // 2
            self.strip_h = nn.Conv2d(
                self.rank, self.rank, kernel_size=(1, self.strip_kernel), padding=(0, pad), groups=self.rank, bias=False
            )
            self.strip_v = nn.Conv2d(
                self.rank, self.rank, kernel_size=(self.strip_kernel, 1), padding=(pad, 0), groups=self.rank, bias=False
            )
            self.strip_fuse = nn.Sequential(
                make_group_norm(self.rank),
                nn.GELU(),
                nn.Conv2d(self.rank, self.rank, kernel_size=1, bias=False),
            )
        else:
            self.strip_h = None
            self.strip_v = None
            self.strip_fuse = None

        # Dual-domain fusion
        if self.use_haar and self.use_strip:
            self.branch_fuse = nn.Sequential(
                nn.Conv2d(self.rank * 2, self.rank, kernel_size=1, bias=False),
                make_group_norm(self.rank),
                nn.GELU(),
            )
        else:
            self.branch_fuse = None

        self.up_proj = nn.Conv2d(self.rank, self.in_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.up_proj.weight, a=5**0.5)
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def encode_low_rank(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z = self.down_proj(x)
        z_freq: Optional[torch.Tensor] = None
        z_strip: Optional[torch.Tensor] = None

        if self.use_haar and self.dwt is not None and self.idwt is not None and self.hf_refine is not None:
            ll, lh, hl, hh, target_hw = self.dwt(z)
            hf_in = torch.cat([lh, hl, hh], dim=1)
            hf_out = self.hf_refine(hf_in)
            lh_p, hl_p, hh_p = torch.chunk(hf_out, 3, dim=1)
            zeros_ll = torch.zeros_like(ll)
            z_freq = self.idwt(zeros_ll, lh_p, hl_p, hh_p, target_hw=target_hw)

        if self.use_strip and self.strip_h is not None and self.strip_v is not None and self.strip_fuse is not None:
            z_strip = self.strip_fuse(self.strip_h(z) + self.strip_v(z))

        if z_freq is not None and z_strip is not None and self.branch_fuse is not None:
            u = z + self.branch_fuse(torch.cat([z_freq, z_strip], dim=1))
        elif z_freq is not None:
            u = z + z_freq
        elif z_strip is not None:
            u = z + z_strip
        else:
            # Pure low-rank bottleneck ablation mode
            u = z
        return u, z_freq

    def decode_up(self, u: torch.Tensor) -> torch.Tensor:
        return self.gamma * self.up_proj(u)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, _ = self.encode_low_rank(x)
        return x + self.decode_up(u)


class LowRankGCTI(nn.Module):
    """Lightweight zero-init Gated Cross-Task Interaction operating strictly in low-rank r_s space."""

    def __init__(self, tasks: Sequence[str], rank: int) -> None:
        super().__init__()
        self.tasks = list(tasks)
        self.rank = int(rank)
        self.gates = nn.ModuleDict()
        self.alphas = nn.ParameterDict()

        for dst in self.tasks:
            for src in self.tasks:
                if src == dst:
                    continue
                key = f"{src}_to_{dst}"
                self.gates[key] = nn.Sequential(
                    nn.Conv2d(self.rank * 2, self.rank, kernel_size=1, bias=True),
                    nn.Sigmoid(),
                )
                self.alphas[key] = nn.Parameter(torch.zeros(1))

    def forward(self, low_rank_feats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if len(self.tasks) < 2:
            return low_rank_feats
        out: Dict[str, torch.Tensor] = {}
        for dst in self.tasks:
            u_dst = low_rank_feats[dst]
            agg = u_dst
            for src in self.tasks:
                if src == dst:
                    continue
                key = f"{src}_to_{dst}"
                u_src = low_rank_feats[src]
                gate = self.gates[key](torch.cat([u_dst, u_src], dim=1))
                agg = agg + self.alphas[key] * (gate * u_src)
            out[dst] = agg
        return out


def compute_weight_orth_loss(
    stage_up_weights: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute column-normalized channel subspace orthogonality on adapter up-projection matrices.

    L_orth = mean_{s, i < j} (1 / r_s^2) * || W_up_i^(s)^T W_up_j^(s) ||_F^2  in [0, 1].

    Depends strictly on adapter W_up leaf parameters -> ZERO gradient flows into shared backbone.
    """
    terms: List[torch.Tensor] = []
    for w_dict in stage_up_weights:
        task_names = sorted(w_dict.keys())
        if len(task_names) < 2:
            continue
        normed: Dict[str, torch.Tensor] = {}
        for t in task_names:
            w = w_dict[t]
            # (C_s, r_s, 1, 1) -> (C_s, r_s), normalize each of the r_s basis columns in R^{C_s}
            w_mat = w.reshape(w.shape[0], -1).float()
            normed[t] = F.normalize(w_mat, p=2, dim=0, eps=1e-8)

        for idx_i in range(len(task_names)):
            for idx_j in range(idx_i + 1, len(task_names)):
                wi = normed[task_names[idx_i]]
                wj = normed[task_names[idx_j]]
                gram = torch.matmul(wi.t(), wj)  # (r_s, r_s)
                r_s = wi.shape[1]
                terms.append(gram.pow(2).sum() / float(r_s * r_s))

    if not terms:
        return torch.zeros((), device=device, dtype=dtype)
    return torch.stack(terms).mean()


class MultiTaskAdapterBank(nn.Module):
    """4-stage task-specific adapter bank with W_up orthogonality and optional low-rank GCTI."""

    def __init__(
        self,
        in_channels: Sequence[int],
        tasks: Sequence[str],
        adapter_type: str = "foda",
        rank: int = 32,
        strip_kernels: Sequence[int] = DEFAULT_STRIP_KERNELS,
        use_haar: bool = True,
        use_strip: bool = True,
        use_gcti: bool = True,
        orth_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_channels = list(in_channels)
        self.tasks = list(tasks)
        self.adapter_type = adapter_type.strip().lower()
        self.base_rank = int(rank)
        self.use_gcti = bool(use_gcti) and len(self.tasks) >= 2 and self.adapter_type != "none"
        self.orth_weight = float(orth_weight)
        self.stage_ranks = [compute_stage_rank(self.base_rank, c) for c in self.in_channels]

        if self.adapter_type not in SUPPORTED_ADAPTER_TYPES:
            raise ValueError(
                f"MultiTaskAdapterBank supports {SUPPORTED_ADAPTER_TYPES}, got '{adapter_type}'"
            )

        self.stage_adapters = nn.ModuleList()
        self.stage_gcti = nn.ModuleList()

        if self.adapter_type != "none":
            for s_idx, c_s in enumerate(self.in_channels):
                r_s = self.stage_ranks[s_idx]
                k_s = int(strip_kernels[s_idx])
                per_task = nn.ModuleDict()
                for t in self.tasks:
                    if self.adapter_type == "foda":
                        if t == "cls":
                            per_task[t] = SemanticAwareAdapter(in_channels=c_s, rank=r_s)
                        else:
                            per_task[t] = FODAAdapter(
                                in_channels=c_s,
                                rank=r_s,
                                strip_kernel=k_s,
                                use_haar=use_haar,
                                use_strip=use_strip,
                            )
                    else:
                        per_task[t] = AttentionTaskAdapter(
                            in_channels=c_s,
                            rank=r_s,
                            attn_type=self.adapter_type,
                        )
                self.stage_adapters.append(per_task)
                if self.use_gcti:
                    self.stage_gcti.append(LowRankGCTI(self.tasks, rank=r_s))

    def get_task_params(self, task: str) -> List[nn.Parameter]:
        """Collect task-owned adapter parameters (excluding shared backbone)."""
        if self.adapter_type == "none":
            return []
        params: List[nn.Parameter] = []
        for stage_mod in self.stage_adapters:
            if task in stage_mod:
                params.extend(p for p in stage_mod[task].parameters() if p.requires_grad)
        if self.use_gcti:
            for gcti in self.stage_gcti:
                for key, mod in gcti.gates.items():
                    if key.endswith(f"_to_{task}"):
                        params.extend(p for p in mod.parameters() if p.requires_grad)
                for key, param in gcti.alphas.items():
                    if key.endswith(f"_to_{task}") and param.requires_grad:
                        params.append(param)
        return params

    def compute_orth_loss(self, device: torch.device) -> torch.Tensor:
        """Compute W_up channel subspace orthogonality loss (zero if single-task or 'none')."""
        if self.adapter_type == "none" or len(self.tasks) < 2 or self.orth_weight <= 0.0:
            return torch.zeros((), device=device, dtype=torch.float32)

        stage_weights: List[Dict[str, torch.Tensor]] = []
        for stage_mod in self.stage_adapters:
            w_dict = {t: stage_mod[t].up_proj.weight for t in self.tasks}
            stage_weights.append(w_dict)
        return compute_weight_orth_loss(stage_weights, device=device, dtype=torch.float32)

    def forward(
        self,
        shared_feats: List[torch.Tensor],
        return_diagnostics: bool = False,
    ) -> Tuple[Dict[str, List[torch.Tensor]], torch.Tensor, Optional[Dict[str, Any]]]:
        device = shared_feats[0].device

        if self.adapter_type == "none":
            # Hard-Sharing: every active task directly receives the shared multi-scale pyramid
            task_feats = {t: list(shared_feats) for t in self.tasks}
            l_orth = torch.zeros((), device=device, dtype=torch.float32)
            diag = (
                {
                    "decoupled_low_rank": {t: [f.detach() for f in shared_feats] for t in self.tasks},
                    "haar_high_freq": None,
                    "gcti_alphas": [],
                }
                if return_diagnostics
                else None
            )
            return task_feats, l_orth, diag

        task_feats: Dict[str, List[torch.Tensor]] = {t: [] for t in self.tasks}
        diag_u: Dict[str, List[torch.Tensor]] = {t: [] for t in self.tasks}
        diag_hf: Dict[str, List[Optional[torch.Tensor]]] = {t: [] for t in self.tasks}

        for s_idx, f_s in enumerate(shared_feats):
            stage_mod = self.stage_adapters[s_idx]
            low_rank_dict: Dict[str, torch.Tensor] = {}

            for t in self.tasks:
                u_t, hf_t = stage_mod[t].encode_low_rank(f_s)
                low_rank_dict[t] = u_t
                if return_diagnostics:
                    diag_u[t].append(u_t.detach())
                    diag_hf[t].append(hf_t.detach() if hf_t is not None else None)

            if self.use_gcti:
                routed_dict = self.stage_gcti[s_idx](low_rank_dict)
            else:
                routed_dict = low_rank_dict

            for t in self.tasks:
                delta_t = stage_mod[t].decode_up(routed_dict[t])
                task_feats[t].append(f_s + delta_t)

        l_orth = self.compute_orth_loss(device=device)
        diag = (
            {
                "decoupled_low_rank": diag_u,
                "haar_high_freq": diag_hf,
                "gcti_alphas": [
                    {k: float(p.detach().item()) for k, p in g.alphas.items()} for g in self.stage_gcti
                ]
                if self.use_gcti
                else [],
            }
            if return_diagnostics
            else None
        )
        return task_feats, l_orth, diag
