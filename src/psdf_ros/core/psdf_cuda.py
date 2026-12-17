"""Lazy CUDA extension for batched convex quadrilateral PSDF queries."""

from functools import lru_cache
from pathlib import Path
import warnings

import torch


def supports_cuda(verts, edges, poses):
    return (
        edges.is_cuda and verts.shape == (4, 2)
        and 1 <= edges.size(1) <= 16 and edges.size(0) > 0 and poses.size(0) > 0
        and edges.dtype in (torch.float32, torch.float64)
        and not torch.is_autocast_enabled()
    )


@lru_cache(maxsize=1)
def load_kernel():
    """Load once, before graph capture. CPU and torch-only calls skip JIT."""
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("cuda") / "psdf.cu"
    # The standalone MPC project registers a different operator signature.
    load(name="psdf_ros_witness_2d", sources=[str(source)],
         extra_cuda_cflags=["-O3", "--fmad=false"], is_python_module=False)
    return torch.ops.psdf_ros_witness_2d.evaluate.default


@lru_cache(maxsize=1)
def _optional_kernel():
    try:
        return load_kernel()
    except (ImportError, OSError, RuntimeError) as exc:
        warnings.warn(f"PSDF CUDA extension unavailable, using PyTorch: {exc}",
                      RuntimeWarning, stacklevel=3)
        return None


def evaluate(model, A, B, mask, poses, *, required):
    """Return packed [pose, distance, gradient] rows, or None for fallback."""
    # Only loading failures may fall back. Errors from a running kernel
    # must reach the caller, including when backend='auto'.
    kernel = load_kernel() if required else _optional_kernel()
    if kernel is None:
        return None
    return kernel(A.contiguous(), B.contiguous(), mask.contiguous(), poses.contiguous(),
                  model.V, model.n, model._lengths, model.poly_min)
