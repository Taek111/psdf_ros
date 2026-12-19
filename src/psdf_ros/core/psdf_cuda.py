"""Lazy CUDA extension shared by tensor queries and mapped MPC graphs."""

from functools import lru_cache
from pathlib import Path
import warnings

import torch


def supports_cuda(verts, edges, batch_size):
    return (
        edges.is_cuda and verts.shape == (4, 2)
        and 1 <= edges.size(1) <= 16 and edges.size(0) > 0 and batch_size > 0
        and edges.dtype in (torch.float32, torch.float64)
        and not torch.is_autocast_enabled()
    )


@lru_cache(maxsize=1)
def _load_extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("cuda") / "psdf.cu"
    return load(name="psdf_ros_cuda_2d", sources=[str(source)],
                extra_cuda_cflags=["-O3", "--fmad=false"])


@lru_cache(maxsize=2)
def extension(*, required):
    """Only auto mode may fall back on a loading failure, never on a query error."""
    if required:
        return _load_extension()
    try:
        return _load_extension()
    except (ImportError, OSError, RuntimeError) as exc:
        warnings.warn(f"PSDF CUDA extension unavailable, using PyTorch: {exc}",
                      RuntimeWarning, stacklevel=3)
        return None


def evaluate(model, A, B, mask, poses, *, required):
    """Return packed [pose, distance, gradient] rows, or None for fallback."""
    if extension(required=required) is None:
        return None
    kernel = torch.ops.psdf_ros_witness_2d.evaluate.default
    return kernel(A.contiguous(), B.contiguous(), mask.contiguous(), poses.contiguous(),
                  model.V, model.n, model._lengths, model.poly_min)
