"""Public polygon-set signed distance and analytical pose gradient API."""

from __future__ import annotations

import torch
from torch import Tensor

from . import psdf_cuda
from .psdf_torch import PSDFTorch


class PSDF(PSDFTorch):
    """Compute distance [B] and world-frame pose gradient [B, 3].

    Use backend="auto" for fused CUDA on supported inputs and PyTorch
    elsewhere. "torch" always uses tensor operations. "cuda" requires a
    CUDA FP32/FP64 query, a CCW quadrilateral and 1–16 obstacle edge slots.
    Pass a boolean mask [K,E] for padding and optionally cluster_mask [K].
    """

    # Instances serialized before backend selection have no instance attribute.
    backend = "auto"

    def __init__(self, verts: Tensor, eps: float = 1e-8, *, backend: str = "auto"):
        if backend not in ("auto", "torch", "cuda"):
            raise ValueError(f"Unknown PSDF backend {backend!r}. Expected auto, torch or cuda.")
        super().__init__(verts, eps)
        self.backend = backend

    @torch.no_grad()
    def forward(self, A: Tensor, B: Tensor, mask: Tensor, poses: Tensor, *,
                cluster_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.backend != "torch":
            required = self.backend == "cuda"
            if psdf_cuda.supports_cuda(self.V, A, poses):
                valid = mask if cluster_mask is None else mask & cluster_mask[:, None]
                result = psdf_cuda.evaluate(self, A, B, valid, poses, required=required)
                if result is not None:
                    if cluster_mask is None:
                        return result
                    # Preserve the original all-clusters-disabled convention.
                    distance, gradient = result
                    return distance.masked_fill(~cluster_mask.any(), torch.inf), gradient
            elif required:
                raise ValueError("PSDF backend='cuda' requires nonempty CUDA FP32/FP64 inputs, "
                                 "four footprint vertices, 1–16 edge slots and autocast disabled.")
        return super().forward(A, B, mask, poses, cluster_mask=cluster_mask)
