"""Native FP32 distance queries for the two CPU MPC baselines."""

import numpy as np
import torch


CPU_BACKENDS = ("psdf_cpu", "gjk_epa_cpu")


def _scene_type(backend):
    # Import at setup, even with an empty map. A benchmark must never silently
    # substitute a different algorithm or device when an extension is missing.
    try:
        if backend == "psdf_cpu":
            from psdf_ros._psdf_cpu import Scene32
            return Scene32
        if backend == "gjk_epa_cpu":
            from psdf_ros._gjk_muli32 import Scene
            return Scene
    except ImportError as exc:
        raise ImportError(
            f"Cannot load {backend}. Build with 'catkin_make psdf_cpu_backends' "
            "using a C++20 compiler and source devel/setup.bash."
        ) from exc
    raise ValueError(f"Unknown CPU distance backend {backend!r}")


def _polygon(starts, ends, max_edges):
    """Read one closed ROS edge chain, preserving its geometry and cluster order."""
    vertices = np.asarray(starts, dtype=np.float32)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or not 3 <= len(vertices) <= max_edges:
        raise ValueError(f"Expected a polygon with 3..{max_edges} edges")
    if not np.array_equal(np.asarray(ends, dtype=np.float32), np.roll(vertices, -1, axis=0)):
        raise ValueError("CPU distances require closed, ordered obstacle edges")

    # Scout laser caps are clockwise, while CARLA boxes can be CCW. Translate
    # before computing the area to avoid cancellation on thin, distant caps.
    x, y = (vertices.astype(float) - vertices[0]).T
    if x[:-1] @ y[1:] < y[:-1] @ x[1:]:
        vertices = vertices[::-1]
    return np.ascontiguousarray(vertices)


def _packed_edges(starts, ends):
    """Batch the same uniform CPU endpoints as the CUDA backend."""
    if isinstance(starts, (torch.Tensor, np.ndarray)) and isinstance(ends, (torch.Tensor, np.ndarray)):
        return (np.ascontiguousarray(starts, dtype=np.float32),
                np.ascontiguousarray(ends, dtype=np.float32))
    if isinstance(starts[0], (torch.Tensor, np.ndarray)) and isinstance(ends[0], type(starts[0])):
        shape = starts[0].shape
        if any(a.shape != shape for a in starts) or any(b.shape != shape for b in ends):
            return None
        if isinstance(starts[0], np.ndarray):
            return np.asarray(starts, dtype=np.float32), np.asarray(ends, dtype=np.float32)
        # Stack once per endpoint array. NumPy shares the resulting CPU
        # storage, so no per-polygon Python/NumPy conversion is needed.
        return (torch.stack(starts).to(dtype=torch.float32).numpy(),
                torch.stack(ends).to(dtype=torch.float32).numpy())
    return None


class CpuDistanceWrapper:
    """Rebuild the native scene on obstacle updates and query once per horizon."""

    def __init__(self, vertices, K_max, E_max, backend):
        if K_max < 0 or E_max < 3:
            raise ValueError("CPU backends need nonnegative max_clusters and at least three edge slots")
        self.backend = backend
        self._scene_type = _scene_type(backend)
        self._robot = np.ascontiguousarray(vertices, dtype=np.float32)
        self.K_max, self.E_max = K_max, E_max
        self.active_clusters = 0
        self._scene = None
        self._valid = True

    def update_edge_clusters(self, clusters_A, clusters_B):
        # ROS logs callback exceptions and continues serving requests. Don't
        # plan against stale geometry after a rejected update.
        self._valid = False
        if len(clusters_A) != len(clusters_B) or len(clusters_A) > self.K_max:
            raise ValueError("Mismatched edge clusters or max_clusters exceeded")
        count = len(clusters_A)
        packed = _packed_edges(clusters_A, clusters_B) if count else None
        if not count:
            self._scene = None
        elif packed is not None:
            starts, ends = packed
            if starts.ndim != 3 or starts.shape[1] > self.E_max:
                raise ValueError(f"Expected polygons with 3..{self.E_max} edges")
            self._scene = self._scene_type.from_edges(self._robot, starts, ends)
        else:
            # Mixed-size geometry keeps its original reduction and tie order.
            polygons = [_polygon(a, b, self.E_max) for a, b in zip(clusters_A, clusters_B)]
            self._scene = self._scene_type(self._robot, polygons)
        self.active_clusters = count
        self._valid = True

    def cpu_params(self, poses):
        """Pack [nominal pose, signed distance, world pose gradient] for acados."""
        if not self._valid:
            raise RuntimeError("Invalid obstacle update, waiting for a valid set of polygons")
        if self._scene is not None:
            return self._scene.query_params(poses)
        rows = np.ascontiguousarray(poses, dtype=np.float32)
        if not np.isfinite(rows).all():
            raise ValueError("pose values must be finite in model precision")
        params = np.empty((len(rows), 7), dtype=float)
        # Match psdf_mpc: PSDF linearizes at the FP32 query pose, while Muli
        # preserves the original double-precision nominal in the affine model.
        params[:, :3] = rows if self.backend == "psdf_cpu" else poses
        params[:, 3] = 1000.0
        params[:, 4:] = 0.0
        return params
