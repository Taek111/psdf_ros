import numpy as np
from typing import List
import rospy
from std_msgs.msg import Header
from psdf_ros.msg import EdgeClusters, EdgeCluster, EdgeSegment
from laser_line_extraction.msg import LineSegment

# ------------------------------
# Utility functions for LineSegment → EdgeClusters conversion
# ------------------------------
def _cap_vertices_symmetric(p1: np.ndarray, p2: np.ndarray, margin: float) -> np.ndarray:
    """
    Return clockwise corners of a rectangle spanning both sides of the segment.
    """
    direction = p2 - p1
    length = np.linalg.norm(direction)
    if length < 1e-6:
        return np.array([])

    unit_dir = direction / length
    normal = np.array([-unit_dir[1], unit_dir[0]])

    v1 = p1 + normal * margin
    v2 = p2 + normal * margin
    v3 = p2 - normal * margin
    v4 = p1 - normal * margin

    return np.array([v1, v2, v3, v4])  # CW


def _vertices_to_edge_segments(vertices: np.ndarray) -> List[EdgeSegment]:
    """Connect consecutive vertices into a closed list of segment messages."""
    segs: List[EdgeSegment] = []
    if vertices.size == 0:
        return segs
    n = len(vertices)
    for i in range(n):
        a = vertices[i]
        b = vertices[(i + 1) % n]
        seg = EdgeSegment()
        seg.x1 = float(a[0])
        seg.y1 = float(a[1])
        seg.x2 = float(b[0])
        seg.y2 = float(b[1])
        segs.append(seg)
    return segs


def line_segments_to_edgeclusters(
    line_segments: List[LineSegment],
    d_safe: float,
    max_clusters: int,
    max_edges_per_cluster: int,
    frame_id: str
) -> EdgeClusters:
    """
    Inflate each segment by d_safe on either side to form a four-edge cluster.
    The message is bounded by max_clusters and max_edges_per_cluster.
    """
    ec_msg = EdgeClusters()
    ec_msg.header = Header()
    ec_msg.header.stamp = rospy.Time.now()
    ec_msg.header.frame_id = frame_id

    if not line_segments:
        return ec_msg

    K = min(len(line_segments), max_clusters)
    for i in range(K):
        ls = line_segments[i]
        p1 = np.array([ls.start[0], ls.start[1]], dtype=np.float32)
        p2 = np.array([ls.end[0], ls.end[1]], dtype=np.float32)

        verts = _cap_vertices_symmetric(p1, p2, d_safe)
        segs = _vertices_to_edge_segments(verts)

        # Enforce per-cluster edge cap
        if max_edges_per_cluster > 0:
            segs = segs[:max_edges_per_cluster]

        cl = EdgeCluster()
        cl.segments = segs
        ec_msg.clusters.append(cl)

    return ec_msg


def edgeclusters_to_tensors(msg: EdgeClusters, max_clusters: int, max_edges_per_cluster: int):
    """Build the CPU endpoint arrays consumed by all three MPC backends."""
    import torch

    starts, ends = [], []
    for cluster in msg.clusters[:max_clusters]:
        segments = cluster.segments[:max_edges_per_cluster]
        if segments:
            starts.append(torch.tensor([[s.x1, s.y1] for s in segments], dtype=torch.float32))
            ends.append(torch.tensor([[s.x2, s.y2] for s in segments], dtype=torch.float32))
    return starts, ends
