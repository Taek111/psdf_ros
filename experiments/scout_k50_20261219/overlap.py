#!/usr/bin/env python3
"""Paired Scout experiment. Change only where the pending GPU query is finished."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rospy

from query_latency import WARMUP, TOTAL, write_rows
from benchmark_mpc_scaling import load_frames, make_config, make_scout, preprocess, require_cuda_graph
from dispatch_bench import live_orders
from psdf_ros.core.psdf_optimizer import PSDFOptimizer
from record_dense_detections import dense_launch, record

# backend, batch acados writes, overlap
MODES = {
    "psdf_cpu": ("psdf_cpu", True, False),
    "gjk_epa_cpu": ("gjk_epa_cpu", True, False),
    "cuda_serial": ("cuda", True, False),
    "cuda_overlap": ("cuda", True, True),
    "scalar_serial": ("cuda", False, False),
    "scalar_overlap": ("cuda", False, True),
}


class SerialGPU(PSDFOptimizer):
    """One replay and one finish, like production, but no independent work between them."""
    def _query_and_update_bounds(self, nominal):
        pending = self.psdf_model.start_params(nominal)
        if pending is None:
            raise RuntimeError("Expected a CUDA graph query")
        params = pending.finish(dtype=float)
        self._update_state_bounds(nominal)
        return params


def instrument(opt):
    # Put identical clocks outside the two tasks. No timers inserted between
    # launch, bounds and finish in either schedule.
    original = opt._query_and_update_bounds

    def timed(nominal):
        t0 = perf_counter_ns()
        params = original(nominal)
        opt.stage_ns = perf_counter_ns() - t0
        return params

    opt._query_and_update_bounds = timed


def setup():
    opts = {}
    for name, (backend, batch, overlap) in MODES.items():
        cfg = make_config(backend, 50)
        cfg.batch_solver_updates = batch
        system, state, ref = make_scout(cfg)
        opt = SerialGPU() if cfg.device == "cuda" and not overlap else PSDFOptimizer()
        opt.setup(cfg, system, np.zeros_like(ref), [])
        assert (opt._batch_data is not None) == batch
        if cfg.device == "cuda":
            require_cuda_graph(opt)
        instrument(opt)
        opts[name] = opt, state, ref
    return opts


def check(opts, results):
    """Compare status, parameter rows, controls and trajectories after timing."""
    ref = None
    gpu_result = None
    max_nominal_delta = 0.
    for name, (opt, _, _) in opts.items():
        ok, u, x, info = results[name]
        if "error" in info or opt.last_active_clusters != 50 or x is None:
            raise RuntimeError(f"{name}: {info}")
        p = opt.solver.get_flat("p").reshape(16, 7)
        assert np.isfinite(p).all()
        if ref is None:
            ref = p[:, :3]
        max_nominal_delta = max(max_nominal_delta, float(np.max(np.abs(p[:, :3] - ref))))
        if opt.param.device == "cuda":
            graph = opt.psdf_wrapper._mpc_graph
            assert not graph.pending
            values = (int(opt.solver.get_status()), ok, p.tobytes(),
                      np.asarray(u).tobytes(), x.tobytes(), opt.solver.get_flat("u").tobytes())
            if gpu_result is None:
                gpu_result = values
            if values != gpu_result:
                raise AssertionError(f"GPU arithmetic or trajectory changed for {name}")
    if max_nominal_delta > 1e-6:
        raise AssertionError(f"CPU/GPU nominal mismatch: {max_nominal_delta}")
    return max_nominal_delta


def trial(opts, repeat, frames, directory):
    for opt, _, _ in opts.values():
        opt._next_nominal = None
        opt.solver.reset()
    rows = []
    schedule = live_orders(list(opts), TOTAL-WARMUP, 20261219 + repeat)
    step = -WARMUP

    def measure(frame):
        nonlocal step
        edges = preprocess(frame, opts["psdf_cpu"][0].param)
        assert len(edges[0]) == 50
        order = list(opts) if step < 0 else next(schedule)
        results = {}
        for slot, name in enumerate(order):
            opt, state, ref = opts[name]
            opt.stage_ns = None
            # Each backend receives only the current scan, including a fresh
            # synchronous obstacle upload for every GPU arm.
            opt.update_edge_clusters(*edges)
            t0 = perf_counter_ns()
            result = opt.solve(state, ref)
            solve_ns = perf_counter_ns() - t0
            results[name] = result
            if step >= 0:
                rows.append(dict(repeat=repeat, step=step, scan_stamp_ns=frame["scan_stamp_ns"],
                                 slot=slot, mode=name, stage_ns=opt.stage_ns, solve_ns=solve_ns,
                                 success=int(result[0])))
        delta = check(opts, results)
        if step >= 0:
            for row in rows[-len(opts):]:
                row["max_nominal_delta"] = delta
        step += 1

    if frames is None:
        config = argparse.Namespace(frames=TOTAL, min_count=50, min_line_points=5, panels=56,
                                    seed=20261219, timeout=180., output=directory/"detections.jsonl")
        with dense_launch(config.panels, config.seed, config.min_line_points, gated=True) as parent:
            record(config, parent, on_frame=measure)
    else:
        for frame in frames:
            measure(frame)
    assert step == TOTAL-WARMUP
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--detections", type=Path, help="Replay these detections. Omit for live Gazebo.")
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    frames = None
    if args.detections:
        rospy.rostime.set_rostime_initialized(True)
        frames = load_frames(args.detections, 50, TOTAL)
    opts = setup()
    try:
        rows = []
        for r in range(1, (args.repeats if frames else 1) + 1):
            part = trial(opts, r, frames, args.directory)
            rows.extend(part)
            print("repeat", r, "failures", sum(1-x["success"] for x in part),
                  "mean solve us", [round(np.mean([x["solve_ns"] for x in part if x["mode"] == m])/1e3, 2)
                                    for m in MODES], flush=True)
        write_rows(args.directory/"calls.csv.gz", rows)
    finally:
        for opt, _, _ in opts.values():
            opt.cleanup()


if __name__ == "__main__":
    main()
