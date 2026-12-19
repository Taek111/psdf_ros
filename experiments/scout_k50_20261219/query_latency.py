#!/usr/bin/env python3
"""Isolate the N+1 distance/gradient query after every fresh Scout detection."""

import argparse
import csv
import gzip
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "scout"))
from benchmark_mpc_scaling import BACKENDS, make_config, make_scout, preprocess, require_cuda_graph
from record_dense_detections import dense_launch, record
from psdf_ros.core.psdf_optimizer import PSDFOptimizer

WARMUP, TOTAL = 30, 230


def prepare(name, k, solver=False):
    cfg = make_config(name, k)
    system, state, ref = make_scout(cfg)
    opt = PSDFOptimizer()
    if solver:
        opt.setup(cfg, system, np.zeros_like(ref), [])
    else:
        opt.param, opt.N = cfg, cfg.horizon
        opt.initialize_psdf_model(system, [], cfg.max_edges_per_cluster, k, cfg.device,
                                  backend=cfg.psdf_backend)
    if cfg.device == "cuda":
        require_cuda_graph(opt)
    return opt, state, ref


def query(model, nominal):
    # Same launch and result format as solve_nlp, with no acados work in between.
    start = perf_counter_ns()
    pending = model.start_params(nominal)
    if pending is not None:
        params = pending.finish(dtype=float)
    else:
        params = model.get_params(nominal).astype(float, copy=False)
    elapsed = perf_counter_ns() - start
    if model.device.type == "cuda" and pending is None:
        raise RuntimeError("CUDA timing requires the native MPC graph")
    assert params.shape == (16, 7) and np.isfinite(params).all()
    return elapsed, params


def write_rows(path, rows):
    with gzip.open(path, "wt", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def live(dest):
    opts = {b: prepare(b, 50, solver=b == "psdf_cpu") for b in BACKENDS}
    reference, state, ref = opts["psdf_cpu"]
    rows = []

    def measure(frame):
        step = len(rows) // len(BACKENDS)
        # All three queries use exactly the same RTI nominal, including the
        # terminal pose. The original stationary initial braking rollout is zero.
        nominal = np.zeros((16, 3)) if step == 0 else reference._next_nominal[0]
        edges = preprocess(frame, reference.param)
        offset = step % len(BACKENDS)
        for order, b in enumerate(BACKENDS[offset:] + BACKENDS[:offset]):
            opt = opts[b][0]
            opt.update_edge_clusters(*edges)
            assert opt.psdf_wrapper.active_clusters == 50
            elapsed, params = query(opt.psdf_model, nominal)
            expected = nominal if b == "gjk_epa_cpu" else nominal.astype(np.float32)
            assert np.array_equal(params[:, :3], expected)
            rows.append(dict(step=step-WARMUP, scan_stamp_ns=frame["scan_stamp_ns"],
                             backend=b, order=order, query_ns=elapsed))
        # Advance the common nominal only after the three measurements.
        ok, _, _, info = reference.solve(state, ref)
        if not ok:
            raise RuntimeError(info)
        assert np.array_equal(reference.solver.get_flat("p").reshape(16, 7)[:, :3],
                              nominal.astype(np.float32))

    args = argparse.Namespace(frames=TOTAL, min_count=50, min_line_points=5, panels=56,
                              seed=20261219, timeout=180., output=dest/"query_detections.jsonl")
    try:
        with dense_launch(args.panels, args.seed, args.min_line_points, gated=True) as parent:
            record(args, parent, on_frame=measure)
        write_rows(dest/"query_live.csv.gz", rows[WARMUP*len(BACKENDS):])
    finally:
        for opt, _, _ in opts.values():
            opt.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    live(args.directory)
