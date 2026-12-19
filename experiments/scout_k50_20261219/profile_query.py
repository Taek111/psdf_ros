#!/usr/bin/env python3
"""Replay the same K=50 live detections for isolated C++ loop and CUDA kernel times."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import rospy
import torch

from query_latency import BACKENDS, TOTAL, WARMUP, prepare, query, write_rows
from benchmark_mpc_scaling import load_frames, preprocess


def reference_rows(frames):
    """Reconstruct the common 16-pose warm start used by the online test."""
    opt, state, ref = prepare("psdf_cpu", 50, solver=True)
    nominal = []
    try:
        for frame in frames:
            opt.update_edge_clusters(*preprocess(frame, opt.param))
            nominal.append(np.zeros((16, 3)) if not nominal else opt._next_nominal[0].copy())
            ok, _, _, info = opt.solve(state, ref)
            if not ok:
                raise RuntimeError(info)
            assert np.array_equal(nominal[-1].astype(np.float32),
                                  opt.solver.get_flat("p").reshape(16, 7)[:, :3])
    finally:
        opt.cleanup()
    return nominal


def measure(frames, nominal, name, k, repeat):
    opt, _, _ = prepare(name, k)
    gpu = opt.param.device == "cuda"
    wrapper = opt.psdf_wrapper
    rows, outputs = [], []
    try:
        # Production latency pass, without any profiler callbacks.
        for i, (frame, poses) in enumerate(zip(frames, nominal)):
            opt.update_edge_clusters(*preprocess(frame, opt.param))
            assert wrapper.active_clusters == wrapper.K_max == k
            elapsed, params = query(opt.psdf_model, poses)
            outputs.append(params[:, 3:].copy())
            rows.append(dict(repeat=repeat, k=k, backend=name, step=i-WARMUP,
                             scan_stamp_ns=frame["scan_stamp_ns"], query_ns=elapsed))

        # Rebuild each scene from the same frame again. Measure the native work
        # alone without timing Python or graph dispatch.
        if not gpu:
            import _psdf_cpu
            import _gjk_muli32
            wrapper._scene_type = _psdf_cpu.Scene32 if name == "psdf_cpu" else _gjk_muli32.Scene
        with (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
              if gpu else nullcontext()) as prof:
            for i, (frame, poses) in enumerate(zip(frames, nominal)):
                opt.update_edge_clusters(*preprocess(frame, opt.param))
                if gpu:
                    _, params = query(opt.psdf_model, poses)
                    computed = params[:, 3:]
                else:
                    d, g, ns = wrapper._scene.query(np.ascontiguousarray(poses, dtype=np.float32))
                    rows[i]["native_ns"] = ns
                    computed = np.column_stack((d, g))
                assert np.array_equal(computed, outputs[i]), (name, k, i)
        if gpu:
            kernels = [e for e in prof.events() if "batch_query<" in e.name
                       and e.device_type == torch.autograd.DeviceType.CUDA]
            assert len(kernels) == len(rows), (len(kernels), len(rows))
            for row, event in zip(rows, sorted(kernels, key=lambda e: e.time_range.start)):
                row["native_ns"] = round(event.time_range.elapsed_us() * 1000)
        assert all(r["native_ns"] > 0 for r in rows)
        return rows[WARMUP:]
    finally:
        opt.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detections", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", type=int, nargs="+", default=[5, 10, 20, 30, 40, 50])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    rospy.rostime.set_rostime_initialized(True)
    frames = load_frames(args.detections, 50, TOTAL)
    nominal = reference_rows(frames)
    rows = []
    for r in range(args.repeats):
        for idx, k in enumerate(args.counts[::-1] if r % 2 else args.counts):
            offset = (r+idx) % len(BACKENDS)
            for name in BACKENDS[offset:] + BACKENDS[:offset]:
                batch = measure(frames, nominal, name, k, r+1)
                rows.extend(batch)
                print("query", r+1, k, name, "wall/native us",
                      *[round(np.mean([x[m] for x in batch])/1000, 3)
                        for m in ("query_ns", "native_ns")], flush=True)
    write_rows(args.output, rows)
