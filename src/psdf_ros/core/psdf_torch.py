"""Tensor implementation of signed distance with matched boundary witnesses."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]


def _edge_geometry(edges: Tensor) -> tuple[Tensor, Tensor]:
    length = torch.hypot(edges[..., 0], edges[..., 1])
    normal = torch.stack((-edges[..., 1], edges[..., 0]), -1)
    return length, normal / torch.where(length > 0, length, 1.0)[..., None]


def _point_segment(point, start, end, length, normal):
    """Vector from the closest segment point to the query point."""
    offset = point - start
    along = _cross(offset, normal)
    interior = (along > 0) & (along < length)
    endpoint = torch.where((along > 0)[..., None], point - end, offset)
    perpendicular = _dot(offset, normal)[..., None] * normal
    return torch.where(interior[..., None], perpendicular, endpoint)


def _interval(values, valid):
    return (values.masked_fill(~valid, torch.inf).amin(-1),
            values.masked_fill(~valid, -torch.inf).amax(-1))


def _face_limits(start, end, normals, owners, opposite, opposite_valid):
    """Moment range on a polygon for each active normal.

    A generating edge contributes both endpoints even if the computed
    projections differ by rounding. Union collinear generating edges.
    Otherwise take the support vertices found in the opposite SAT pool.
    """
    first, last = _cross(start, normals), _cross(end, normals)
    lo = torch.minimum(first, last).unsqueeze(-2).masked_fill(~owners, torch.inf).amin(-1)
    hi = torch.maximum(first, last).unsqueeze(-2).masked_fill(~owners, -torch.inf).amax(-1)
    other_lo, other_hi = _interval(opposite, opposite_valid)
    generated = owners.any(-1)
    return torch.where(generated, lo, other_lo), torch.where(generated, hi, other_hi)


class PSDFTorch(nn.Module):
    """Convex CCW footprint, closed convex obstacles, boolean edge mask."""

    def __init__(self, verts: Tensor, eps: float = 1e-8):
        """Keep the public footprint buffers and legacy eps argument."""
        super().__init__()
        vertices = verts.detach().clone().contiguous()
        ends = torch.roll(vertices, -1, 0)
        edges = ends - vertices
        lengths, normals = _edge_geometry(edges)
        self.register_buffer("V", vertices)
        self.register_buffer("S", edges)
        self.register_buffer("LS", edges.square().sum(-1, keepdim=True))
        self.register_buffer("n", normals)
        self.register_buffer("c", -(normals * vertices).sum(-1))
        self.register_buffer("_ends", ends, persistent=False)
        self.register_buffer("_lengths", lengths, persistent=False)
        projections = _dot(vertices[:, None], normals)
        self.register_buffer("poly_min", projections.amin(0))
        self.register_buffer("poly_max", projections.amax(0))

    def _separation(self, A, B, lengths, normals, points, mask, point_mask):
        # Both pools give robot minus obstacle. The translation residual
        # is unique in separation, even when the closest pair is not.
        robot = _point_segment(self.V, A.unsqueeze(-2), B.unsqueeze(-2),
                               lengths[..., None], normals.unsqueeze(-2))
        obstacle = -_point_segment(points.unsqueeze(-2), self.V, self._ends, self._lengths, self.n)
        robot_sq = _dot(robot, robot).masked_fill(~mask[..., None], torch.inf)
        obstacle_sq = _dot(obstacle, obstacle).masked_fill(~point_mask[..., None], torch.inf)
        distance_sq = torch.minimum(robot_sq.amin((-2, -1)), obstacle_sq.amin((-2, -1)))
        robot_tied = robot_sq == distance_sq[..., None, None]
        obstacle_tied = obstacle_sq == distance_sq[..., None, None]

        # Endpoints of the closest interval occur among the vertex/edge
        # witnesses. Repeated vertices must not change its midpoint.
        rlo, rhi = _interval(_cross(self.V, robot).flatten(-2), robot_tied.flatten(-2))
        olo, ohi = _interval(_cross(points.unsqueeze(-2), obstacle).flatten(-2),
                             obstacle_tied.flatten(-2))
        yaw = 0.5 * torch.minimum(rlo, olo) + 0.5 * torch.maximum(rhi, ohi)
        total = (robot.masked_fill(~robot_tied[..., None], 0).sum((-3, -2))
                 + obstacle.masked_fill(~obstacle_tied[..., None], 0).sum((-3, -2)))
        count = robot_tied.sum((-2, -1)) + obstacle_tied.sum((-2, -1))
        residual = total / count.clamp_min(1)[..., None]
        distance = distance_sq.sqrt()
        grad = torch.cat((residual, yaw[..., None]), -1)
        return distance, grad / torch.where(distance > 0, distance, 1.)[..., None]

    def _sat(self, A, B, axes, lengths, mask):
        # Generate one oriented normal per edge. The footprint's inward
        # normal and the obstacle's outward normal both increase distance.
        proj = _dot(axes.unsqueeze(-2), A.unsqueeze(-3))
        low, high = _interval(proj, mask[:, None, :])
        own = proj.diagonal(dim1=-2, dim2=-1)
        flip = own - low < high - own
        outward = torch.where(flip[..., None], -axes, axes)
        directions = torch.cat((self.n.expand(*A.shape[:2], -1, -1), outward), -2)
        m = self.V.size(0)
        n = directions.unsqueeze(-2)
        robot_proj = _dot(self.V, n)
        obs_proj = _dot(A.unsqueeze(-3), n)
        rmin = robot_proj.amin(-1)
        omax = obs_proj.masked_fill(~mask[:, None, :], -torch.inf).amax(-1)
        # Both endpoints are represented in A for a closed polygon.
        robot_gap = (self.poly_min - omax[..., :m]).masked_fill(self._lengths == 0, -torch.inf)
        obs_gap = (rmin[..., m:] - torch.where(flip, -low, high)).masked_fill(lengths == 0, -torch.inf)
        gaps = torch.cat((robot_gap, obs_gap), -1)
        best = gaps.amax(-1)
        active = (gaps == best[..., None]) & torch.isfinite(best[..., None])

        # One vote per distinct oriented normal within this obstacle.
        x, y = directions.unbind(-1)
        same = (x[..., :, None] == x[..., None, :]) & (y[..., :, None] == y[..., None, :])
        owners = same & active.unsqueeze(-2)
        weights = active.to(A.dtype) / owners.sum(-1).clamp_min(1)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        rlo, rhi = _face_limits(self.V, self._ends, self.n, owners[..., :m],
                                _cross(self.V, n), robot_proj == rmin[..., None])
        olo, ohi = _face_limits(A, B, outward, owners[..., m:], _cross(A.unsqueeze(-3), n),
                                mask[:, None, :] & (obs_proj == omax[..., None]))
        lo, hi = torch.maximum(rlo, olo), torch.minimum(rhi, ohi)
        limit = torch.where(owners[..., :m].any(-1), omax, rmin)
        tol = 16 * torch.finfo(A.dtype).eps * (lo.abs() + hi.abs() + limit.abs() + best.abs()[..., None])
        moment = (0.5 * lo + 0.5 * hi).masked_fill(lo > hi + tol, torch.nan)
        yaw = (weights * moment.masked_fill(~active, 0.)).sum(-1, keepdim=True)
        xy = (weights[..., None] * directions).sum(-2)
        return best, torch.cat((xy, yaw), -1)

    @torch.no_grad()
    def forward(self, A: Tensor, B: Tensor, mask: Tensor, poses: Tensor, *,
                cluster_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        batch, clusters, edges = poses.size(0), *A.shape[:2]
        if not batch or not clusters or not edges:
            distance = poses.new_full((batch,), 1e6)
            if cluster_mask is not None:
                distance.masked_fill_(~cluster_mask.any(), torch.inf)
            return distance, torch.zeros_like(poses)
        if cluster_mask is not None:
            mask = mask & cluster_mask[:, None]
        cos, sin = poses[:, 2].cos(), poses[:, 2].sin()
        rotation = torch.stack((torch.stack((cos, sin), 1), torch.stack((-sin, cos), 1)), 1)
        xy = poses[:, None, None, :2]
        valid = mask[..., None]

        def local(v):
            return torch.bmm(v.reshape(batch, -1, 2), rotation.transpose(1, 2)).view(batch, clusters, edges, 2)

        # Form edge normals before translating to avoid losing short edges.
        lengths, normals = _edge_geometry((B - A).masked_fill(~valid, 0.))
        axes = local(normals.expand(batch, -1, -1, -1))
        a = local((A - xy).masked_fill(~valid, 0.))
        b = local((B - xy).masked_fill(~valid, 0.))
        distance, grad = self._separation(a, b, lengths, axes, torch.cat((a, b), 2),
                                          mask, torch.cat((mask, mask), 1))
        gap, sat_grad = self._sat(a, b, axes, lengths, mask)
        separated = gap > 0
        per_cluster = torch.where(separated, distance, gap).masked_fill(~mask.any(1), torch.inf)
        per_grad = torch.where(separated[..., None], grad, sat_grad)
        minimum = per_cluster.amin(1)
        chosen = (per_cluster == minimum[:, None]) & torch.isfinite(per_cluster)
        body = per_grad.masked_fill(~chosen[..., None], 0.).sum(1) / chosen.sum(1, keepdim=True).clamp_min(1)
        world = torch.bmm(body[:, None, :2], rotation).squeeze(1)
        result = minimum.masked_fill(~mask.any(), 1e6)
        if cluster_mask is not None:
            result = result.masked_fill(~cluster_mask.any(), torch.inf)
        return result, torch.cat((world, body[:, 2:]), -1)
