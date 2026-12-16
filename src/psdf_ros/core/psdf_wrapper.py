"""Buffered PSDF queries for ROS and the original distance-only model API."""

from __future__ import annotations

from threading import Lock

import torch
import torch.nn as nn
from .psdf import PSDF


_CUDA_GRAPH_LOCK = Lock()


class _CudaGraphEvaluation:
    def __init__(self, psdf, inputs, poses, stream):
        self.stream = stream
        with torch.inference_mode(False), torch.no_grad():
            self.poses = torch.empty(poses.shape, dtype=poses.dtype, device=poses.device)
            self.poses.copy_(poses)
            warmup = torch.cuda.Stream(device=poses.device)
            warmup.wait_stream(stream)
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    psdf(*inputs, self.poses)
            stream.wait_stream(warmup)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=warmup):
                self.distance, self.gradient = psdf(*inputs, self.poses)

    def replay(self, poses):
        self.poses.copy_(poses)
        self.graph.replay()
        # Callers can keep the returned tensors across replays and for backward.
        return self.distance.clone(), self.gradient.clone()


class psdfWrapper(nn.Module):
    """Distance-only API from the source model, with an analytic backward pass.

    By default, use the footprint's device and prefer fused CUDA when supported.
    Pass graph_batch_size to keep a fixed graph for the MPC horizon even
    when the number of obstacles changes between service calls.
    """

    def __init__(self, verts, K_max: int, E_max: int, device: str | torch.device | None = None, *,
                 use_cuda_graph: bool = True, graph_batch_size: int | None = None,
                 backend: str = "auto"):
        super().__init__()
        if graph_batch_size is not None and graph_batch_size <= 0:
            raise ValueError("graph_batch_size must be positive")
        self.psdf = PSDF(verts, backend=backend).to(verts.device if device is None else device)
        self.use_cuda_graph = use_cuda_graph
        self._graph_batch_size = graph_batch_size
        self._cuda_graph = None
        self._cuda_graph_key = None

        self.K_max = K_max
        self.E_max = E_max
        self._edge_slots = min(E_max, 16)

        self.register_buffer("A", self.psdf.V.new_zeros((K_max, E_max, 2)))
        self.register_buffer("B", self.psdf.V.new_zeros((K_max, E_max, 2)))
        self.register_buffer("mask", torch.zeros(K_max, E_max, dtype=torch.bool, device=self.device))
        self.active_clusters = 0

    @property
    def device(self):
        return self.A.device

    def _reset_cuda_graph(self):
        if self._cuda_graph is not None:
            self._cuda_graph.stream.synchronize()
            self._cuda_graph = None
            self._cuda_graph_key = None

    def _apply(self, fn, recurse=True):
        self._reset_cuda_graph()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._reset_cuda_graph()
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__()
        state["_cuda_graph"] = None
        state["_cuda_graph_key"] = None
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__.setdefault("use_cuda_graph", True)
        self.__dict__.setdefault("_graph_batch_size", None)
        self.__dict__.setdefault("_edge_slots", self.E_max)
        self.__dict__.setdefault("_cuda_graph", None)
        self.__dict__.setdefault("_cuda_graph_key", None)

    @torch.no_grad()
    def update_edge_clusters(self, clusters_A, clusters_B, clusters_mask=None):
        """Replace the ROI with ragged lists or padded (K, E, 2) tensors."""
        ragged = isinstance(clusters_A, list)
        if ragged:
            K_roi = len(clusters_A)
            E_roi = max((cluster.size(0) for cluster in clusters_A), default=0)
        else:
            K_roi, E_roi = clusters_A.shape[:2]
        if K_roi > self.K_max or E_roi > self.E_max:
            raise ValueError(f"ROI ({K_roi}, {E_roi}) exceeds capacity ({self.K_max}, {self.E_max})")

        # Fixed-size graphs also read inactive rows. Clear all previous masks.
        self.mask.zero_()
        if ragged:
            for k in range(K_roi):
                E_k = clusters_A[k].shape[0]
                self.A[k, :E_k].copy_(clusters_A[k])
                self.B[k, :E_k].copy_(clusters_B[k])
                if clusters_mask is None:
                    self.mask[k, :E_k] = True
                else:
                    self.mask[k, :E_k].copy_(clusters_mask[k][:E_k])
        else:
            self.A[:K_roi, :E_roi].copy_(clusters_A)
            self.B[:K_roi, :E_roi].copy_(clusters_B)
            if clusters_mask is None:
                # Only all-zero endpoint pairs represent implicit padding.
                clusters_mask = ((clusters_A != 0) | (clusters_B != 0)).any(dim=-1)
            self.mask[:K_roi, :E_roi].copy_(clusters_mask)

        self.active_clusters = K_roi
        # Large ROS buffer capacities should not disable fusion for small polygons.
        self._edge_slots = max(E_roi, min(self.E_max, 16))

    def forward(self, pose):
        """Return signed distance with the analytic first-order pose derivative."""
        distance, gradient = self.distance_and_gradient(pose)
        if torch.is_grad_enabled() and pose.requires_grad:
            pose_t = pose.reshape(-1, 3).to(distance)
            distance = distance + ((pose_t - pose_t.detach()) * gradient).sum(dim=1, keepdim=True)
        return distance

    @torch.no_grad()
    def distance_and_gradient(self, pose):
        """Evaluate signed distance (B,1) and analytic pose gradient (B,3).

        CUDA calls reuse a graph while the batch and active ROI have the same shape.
        """
        pose_t = pose.to(self.A)
        if pose_t.shape in ((3,), (3, 1)):
            pose_t = pose_t.reshape(1, 3)
        elif pose_t.ndim != 2 or pose_t.size(-1) != 3:
            raise ValueError(f"Expected pose shape (B, 3), (3,), or (3, 1), got {pose_t.shape}")

        if self.active_clusters == 0 or pose_t.size(0) == 0:
            return pose_t.new_full((pose_t.size(0), 1), 1000.0), torch.zeros_like(pose_t)

        distance, gradient = self._evaluate(pose_t, self.active_clusters)
        return distance.unsqueeze(1), gradient

    @torch.no_grad()
    def warmup(self):
        """Compile and capture before the first MPC request, without changing the ROI."""
        if self.psdf.backend == "cuda" and not self.A.is_cuda:
            raise ValueError("PSDF backend='cuda' requires a CUDA device")
        if self.A.is_cuda and self.K_max and self.E_max:
            poses = self.A.new_zeros((self._graph_batch_size or 1, 3))
            self._evaluate(poses, self.K_max)

    def _evaluate(self, poses, active):
        fixed_batch = poses.size(0) == self._graph_batch_size
        graph = poses.is_cuda and self.use_cuda_graph and (self._graph_batch_size is None or fixed_batch)
        rows = self.K_max if graph and fixed_batch else active
        slots = self._edge_slots
        inputs = (self.A[:rows, :slots], self.B[:rows, :slots], self.mask[:rows, :slots])
        if not graph:
            return self.psdf(*inputs, poses)

        with torch.cuda.device(poses.device):
            # A caller capturing a larger graph already owns the capture.
            if torch.cuda.is_current_stream_capturing():
                return self.psdf(*inputs, poses)

            stream = torch.cuda.current_stream()
            autocast = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None
            key = (poses.shape, poses.dtype, rows, slots, stream, autocast,
                   torch.get_float32_matmul_precision(), getattr(self.psdf, "backend", None))
            with _CUDA_GRAPH_LOCK:
                if self._cuda_graph_key != key:
                    self._cuda_graph = _CudaGraphEvaluation(self.psdf, inputs, poses, stream)
                    self._cuda_graph_key = key
                return self._cuda_graph.replay(poses)

    def add_rectangle_obstacle(self, left, right, down, up):
        """Replace the active clusters with one rectangular obstacle."""
        vertices = self.A.new_tensor([[left, down], [right, down], [right, up], [left, up]])
        self.update_edge_clusters([vertices], [vertices.roll(-1, 0)])

    def clear_clusters(self):
        """Remove all edge clusters."""
        self.A.zero_()
        self.B.zero_()
        self.mask.zero_()
        self.active_clusters = 0

    def get_cluster_info(self):
        """Return counts for the active clusters and edges."""
        info = {
            'active_clusters': self.active_clusters,
            'K_max': self.K_max,
            'E_max': self.E_max,
            'total_active_edges': self.mask[:self.active_clusters].sum().item()
        }

        for k in range(self.active_clusters):
            active_edges_k = self.mask[k].sum().item()
            info[f'cluster_{k}_edges'] = active_edges_k

        return info


class PSDFWrapper(psdfWrapper):
    """ROS API used by the optimizer and the CasADi linearization bridge."""

    def forward(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return distance (B,) and world-frame pose gradient (B, 3)."""
        distance, gradient = self.distance_and_gradient(pose)
        return distance.squeeze(1), gradient
