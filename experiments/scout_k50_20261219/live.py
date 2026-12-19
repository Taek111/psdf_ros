#!/usr/bin/env python3
"""Compare MPC backends on fresh detections while the dense Scout world is running.

Each accepted scan goes to all three solvers in rotating order. The stationary
robot never executes the commands. This test does not read a file of obstacles.
"""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "scout"))
from benchmark_mpc_scaling import BACKENDS, make_config, make_scout, preprocess, require_cuda_graph
from record_dense_detections import dense_launch, record
from psdf_ros.core.psdf_optimizer import PSDFOptimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--min-line-points", type=int, required=True)
    parser.add_argument("--panels", type=int, required=True)
    parser.add_argument("--goal-distance", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    args.output = args.directory / "live_detections.jsonl"
    args.frames, args.min_count = args.steps + args.warmup, 50
    solvers = {}
    rows = []

    def measure(frame):
        i = len(rows) // len(BACKENDS)
        offset = i % len(BACKENDS)
        for order, name in enumerate(BACKENDS[offset:] + BACKENDS[:offset]):
            opt, state, ref = solvers[name]
            t0 = perf_counter_ns()
            edges = preprocess(frame, opt.param)
            t1 = perf_counter_ns()
            opt.update_edge_clusters(*edges)
            t2 = perf_counter_ns()
            ok, _, _, info = opt.solve(state, ref)
            t3 = perf_counter_ns()
            if opt.last_active_clusters != 50 or "error" in info:
                raise RuntimeError(f"Invalid live solver call: {info}")
            rows.append(dict(step=i-args.warmup, backend=name, order=order,
                             scan_stamp_ns=frame["scan_stamp_ns"], detected_segments=len(frame["segments"]),
                             active_clusters=opt.last_active_clusters, preprocess_ns=t1-t0,
                             update_ns=t2-t1, solve_ns=t3-t2, cycle_ns=t3-t0, success=ok))

    try:
        for name in BACKENDS:
            cfg = make_config(name, 50)
            system, state, ref = make_scout(cfg, args.goal_distance)
            opt = PSDFOptimizer()
            solvers[name] = (opt, state, ref)
            opt.setup(cfg, system, np.zeros_like(ref), [])
            if cfg.device == "cuda":
                require_cuda_graph(opt)
        with dense_launch(args.panels, args.seed, args.min_line_points, gated=True) as parent:
            record(args, parent, on_frame=measure)
    finally:
        for opt, _, _ in solvers.values():
            opt.cleanup()
    with (args.directory / "live.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for row in rows if row["step"] >= 0)


if __name__ == "__main__":
    main()
