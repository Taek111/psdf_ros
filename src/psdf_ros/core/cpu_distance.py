"""Native FP32 distance queries for the two CPU MPC baselines."""

import numpy as np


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
        polygons = [_polygon(a, b, self.E_max) for a, b in zip(clusters_A, clusters_B)]
        self._scene = self._scene_type(self._robot, polygons) if polygons else None
        self.active_clusters = len(polygons)
        self._valid = True

    def cpu_params(self, poses):
        """Pack [nominal pose, signed distance, world pose gradient] for acados."""
        if not self._valid:
            raise RuntimeError("Invalid obstacle update, waiting for a valid set of polygons")
        rows = np.ascontiguousarray(poses, dtype=np.float32)
        params = np.empty((len(rows), 7), dtype=float)
        # Match psdf_mpc: PSDF linearizes at the FP32 query pose, while Muli
        # preserves the original double-precision nominal in the affine model.
        params[:, :3] = rows if self.backend == "psdf_cpu" else poses
        if self._scene is None:
            params[:, 3] = 1000.0
            params[:, 4:] = 0.0
        else:
            params[:, 3], params[:, 4:] = self._scene.query(rows)
        return params
