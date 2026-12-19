#!/usr/bin/env python3
"""Replay real Scout /line_segments detections without a running ROS master.

All cases use the same recorded frames in extraction order. File decoding,
solver setup and warm-up are excluded. Each timed cycle starts with the raw
segment endpoints on the CPU and ends when PSDFOptimizer.solve returns.
"""

import argparse
import csv
import gzip
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rospy
import yaml
from laser_line_extraction.msg import LineSegment

from psdf_ros.core.cpu_distance import CPU_BACKENDS
from psdf_ros.core.obstacle_detector import edgeclusters_to_tensors, line_segments_to_edgeclusters
from psdf_ros.core.psdf_optimizer import PSDFOptimizer, PSDFOptimizerConfig
from psdf_ros.core.utils import DifferentialDriveSystem, State


CONFIG = Path(__file__).resolve().parents[2] / "config" / "scout"
BACKENDS = ("cuda", *CPU_BACKENDS)


def load_frames(path, min_count, total):
    """Keep distinct full scans, never padding a short scan or cycling a trace."""
    frames, seen = [], set()
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for line in stream:
            frame = json.loads(line)
            stamp = frame["scan_stamp_ns"]
            if stamp in seen or len(frame["segments"]) < min_count:
                continue
            seen.add(stamp)
            frames.append(frame)
            if len(frames) == total:
                return frames
    raise ValueError(f"{path} contains {len(frames)} distinct scans with at least "
                     f"{min_count} detections, need {total} including warm-up")


def make_config(backend, count):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown benchmark backend: {backend}")
    path = CONFIG / "psdf_local_planner.yaml"
    data = yaml.safe_load(path.read_text())
    cfg = PSDFOptimizerConfig.from_yaml(str(path))
    cfg.mat_Q, cfg.mat_R = np.diag(data["Q"]), np.diag(data["R"])
    cfg.robot_base = data["robot_base"]
    cfg.ref_ds = max(0.05, data["ref_ds"] or cfg.vmax * data["dt"])
    cfg.max_clusters = count
    cfg.device = "cpu" if backend in CPU_BACKENDS else "cuda"
    cfg.psdf_backend = backend
    return cfg


def require_cuda_graph(opt):
    """Ensure a forced CUDA benchmark uses the production MPC graph."""
    wrapper = opt.psdf_wrapper
    if not wrapper.A.is_cuda or wrapper.psdf.backend != "cuda" or wrapper._mpc_graph is None:
        raise RuntimeError("Expected the native CUDA MPC graph")
    return wrapper._mpc_graph


def make_scout(cfg, goal_distance=0.10):
    """The stationary recorded robot is the origin of every base_link scan."""
    footprint = yaml.safe_load((CONFIG / "robot_footprint.yaml").read_text())["footprint"]
    state = State(np.zeros(3), np.zeros(2))
    system = DifferentialDriveSystem(state._x, state._u, vertices=footprint)
    ref = np.zeros((cfg.horizon, 3))
    # No velocity command is applied to the stationary sensor rig. Use a
    # nearby endpoint, repeating it over the rest of the tracking horizon.
    ref[:, 0] = np.minimum(goal_distance, cfg.ref_ds * np.arange(1, cfg.horizon + 1))
    return system, state, ref


def preprocess(frame, cfg):
    """Replay line_segment_cb's planar transform and both real ROS conversions."""
    tx, ty, yaw = frame["sensor_to_base"]
    c, s = np.cos(yaw), np.sin(yaw)
    segments = []
    for x1, y1, x2, y2 in frame["segments"]:
        segment = LineSegment()
        segment.start = [c*x1 - s*y1 + tx, s*x1 + c*y1 + ty]
        segment.end = [c*x2 - s*y2 + tx, s*x2 + c*y2 + ty]
        segments.append(segment)
    clusters = line_segments_to_edgeclusters(
        segments, cfg.d_safe, cfg.max_clusters, cfg.max_edges_per_cluster, cfg.robot_base)
    return edgeclusters_to_tensors(clusters, cfg.max_clusters, cfg.max_edges_per_cluster)


def benchmark(args, backend, count, frames):
    cfg = make_config(backend, count)
    system, state, ref = make_scout(cfg)
    gpu = cfg.device == "cuda"
    optimizer = PSDFOptimizer()
    conversion, update, solve = np.zeros((3, len(frames)), dtype=np.int64)
    success = np.zeros(len(frames), dtype=bool)
    try:
        optimizer.setup(cfg, system, np.zeros_like(ref), [])
        wrapper = optimizer.psdf_wrapper
        if (optimizer._batch_data is not None) != cfg.batch_solver_updates:
            raise RuntimeError("acados update mode does not match configuration")
        if gpu:
            require_cuda_graph(optimizer)

        for i, frame in enumerate(frames):
            start = perf_counter_ns()
            edges = preprocess(frame, cfg)
            converted = perf_counter_ns()
            optimizer.update_edge_clusters(*edges)
            uploaded = perf_counter_ns()
            ok, _, _, info = optimizer.solve(state, ref)
            end = perf_counter_ns()
            conversion[i], update[i], solve[i] = converted-start, uploaded-converted, end-uploaded
            success[i] = ok
            active = optimizer.last_active_clusters
            if active != count or wrapper.K_max != count:
                raise RuntimeError(f"Scan {frame['scan_stamp_ns']} expected K={count}, "
                                   f"got {active}/{wrapper.K_max}. Solver reported {info}")
        if gpu and int(wrapper.mask.sum().item()) != 4 * count:
            raise RuntimeError("Incomplete CUDA obstacle mask")
    finally:
        optimizer.cleanup()

    passed = int(success[args.warmup:].sum())
    row = dict(backend=backend, active_clusters=active, horizon=cfg.horizon,
               batch_solver_updates=cfg.batch_solver_updates, warmup=args.warmup, steps=args.steps,
               successes=passed, failures=args.steps - passed,
               first_scan_ns=frames[args.warmup]["scan_stamp_ns"], last_scan_ns=frames[-1]["scan_stamp_ns"])
    cycle = conversion + update + solve
    for name, samples in (("preprocess", conversion), ("update", update), ("solve", solve), ("cycle", cycle)):
        ms = samples[args.warmup:] / 1e6
        row[f"{name}_mean_ms"] = ms.mean()
        row[f"{name}_p50_ms"], row[f"{name}_p95_ms"] = np.percentile(ms, [50, 95])
    return row, zip(*(a[args.warmup:] for a in (conversion, update, solve, cycle, success)))


def cases(args):
    # Alternate ascending/descending K and rotate the first backend to spread
    # any warm-cache or thermal drift across methods. Each case owns its solver.
    for repeat in range(args.repeats):
        counts = args.counts[::-1] if repeat % 2 else args.counts
        for index, count in enumerate(counts):
            offset = (index + repeat) % len(args.backends)
            for backend in args.backends[offset:] + args.backends[:offset]:
                yield repeat + 1, count, backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", required=True, type=Path, help="Raw detection JSONL or JSONL.gz")
    parser.add_argument("--counts", type=int, nargs="+", default=[5, 10, 20, 30, 40, 50])
    parser.add_argument("--backends", nargs="+", choices=BACKENDS,
                        default=(*CPU_BACKENDS, "cuda"))
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=1, help="Repeat the whole sweep with fresh solvers")
    parser.add_argument("--output", type=Path, default=Path("mpc_scaling.csv"))
    parser.add_argument("--samples", type=Path, help="Store each timed sample in a gzip CSV")
    args = parser.parse_args()
    if min(args.counts) < 1 or args.steps < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("counts, steps and repeats must be positive, warmup must be nonnegative")
    if len(args.backends) != len(set(args.backends)):
        parser.error("Each backend must appear only once")
    if len({p.resolve() for p in (args.detections, args.output, args.samples) if p}) != 2 + bool(args.samples):
        parser.error("input and output files must be distinct")
    frames = load_frames(args.detections, max(args.counts), args.warmup + args.steps)
    # The live conversion stamps its EdgeClusters header with rospy.Time.now().
    rospy.rostime.set_rostime_initialized(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.samples:
        args.samples.parent.mkdir(parents=True, exist_ok=True)
    raw = gzip.open(args.samples, "wt", newline="") if args.samples else nullcontext()
    with args.output.open("w", newline="") as stream, raw as samples:
        if samples:
            sample_writer = csv.writer(samples)
            sample_writer.writerow(("repeat", "active_clusters", "backend", "step", "scan_stamp_ns",
                                    "detected_segments", "preprocess_ns", "update_ns", "solve_ns",
                                    "cycle_ns", "success"))
        writer = None
        for repeat, count, backend in cases(args):
            case, timings = benchmark(args, backend, count, frames)
            row = dict(repeat=repeat, **case)
            if samples:
                for i, values in enumerate(timings):
                    frame = frames[args.warmup + i]
                    sample_writer.writerow((repeat, count, backend, i, frame["scan_stamp_ns"],
                                            len(frame["segments"]), *values))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"repeat={repeat} {backend} K={count} solve={row['solve_mean_ms']:.4f} ms "
                  f"cycle={row['cycle_mean_ms']:.4f} ms failures={row['failures']}", flush=True)


if __name__ == "__main__":
    main()
