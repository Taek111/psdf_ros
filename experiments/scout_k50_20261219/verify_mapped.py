#!/usr/bin/env python3
"""Check each mapped MPC query against a direct fused CUDA evaluation, without timing."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import rospy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "scout"))
from benchmark_mpc_scaling import load_frames, make_config, make_scout, preprocess, require_cuda_graph
from psdf_ros.core.psdf_optimizer import PSDFOptimizer


class CheckedOptimizer(PSDFOptimizer):
    """Inspect the actual graph result before solve_nlp tightens the intercept."""

    def _query_and_update_bounds(self, nominal):
        params = super()._query_and_update_bounds(nominal)
        w = self.psdf_wrapper
        poses = torch.as_tensor(nominal, dtype=w.A.dtype, device=w.A.device)
        phi, gradient = w.psdf(w.A, w.B, w.mask, poses)
        direct = torch.cat((poses, phi[:, None], gradient), dim=1).cpu().numpy().astype(float)
        if not np.isfinite(params).all() or params.tobytes() != direct.tobytes():
            raise AssertionError("Mapped graph and direct fused pose/distance/gradient rows differ")
        self.checked += 1
        return params


def verify(frames, count):
    cfg = make_config("cuda", count)
    system, state, ref = make_scout(cfg)
    statuses = Counter()
    opt = CheckedOptimizer()
    opt.checked = 0
    try:
        opt.setup(cfg, system, np.zeros_like(ref), [])
        graph = require_cuda_graph(opt)
        wrapper = opt.psdf_wrapper
        for i, frame in enumerate(frames):
            edges = preprocess(frame, cfg)
            opt.update_edge_clusters(*edges)
            ok, command, trajectory, info = opt.solve(state, ref)
            if "error" in info or trajectory is None or opt.last_active_clusters != count:
                raise RuntimeError(f"K={count} frame={i}: {info}")
            if graph is not wrapper._mpc_graph or graph.pending or opt.checked != i+1:
                raise RuntimeError("Unexpected graph replacement or incomplete query")
            if int(wrapper.mask.sum().item()) != 4 * count:
                raise RuntimeError("Incomplete laser cap mask")
            for buffer, points in zip((wrapper.A, wrapper.B), edges):
                if not torch.equal(buffer[:, :4].cpu(), torch.stack(points)):
                    raise RuntimeError(f"K={count} frame={i}: stale obstacle coordinates")
            status = int(opt.solver.get_status())
            if ok != (status == 0) or (not ok and (command != [0., 0.] or opt._next_nominal is not None)):
                raise RuntimeError(f"Inconsistent solver status or failure handling: {status}")
            if ok and not all(np.isfinite(a).all() for a in (
                    command, trajectory, opt.solver.get_flat("u"), opt.solver.get_flat("p"))):
                raise RuntimeError(f"K={count} frame={i}: nonfinite solution")
            statuses[status] += 1
        return dict(active_clusters=count, frames=len(frames), horizon=cfg.horizon,
                    acados_status_counts=statuses, bit_exact_fused_queries=opt.checked)
    finally:
        opt.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", "--frames", type=Path, required=True,
                        help="Gazebo detection JSONL or JSONL.gz")
    parser.add_argument("--warmup", type=int, default=0, help="Also check these initial benchmark frames")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[5, 10, 20, 30, 40, 50])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or min(args.counts) < 1 or args.warmup < 0:
        parser.error("steps and counts must be positive, warmup must be nonnegative")
    if args.output and args.output.resolve() == args.detections.resolve():
        parser.error("input and output must be distinct")
    rospy.rostime.set_rostime_initialized(True)
    frames = load_frames(args.detections, max(args.counts), args.warmup + args.steps)
    results = [verify(frames, k) for k in args.counts]
    report = json.dumps(dict(source=args.detections.name, warmup_included=args.warmup,
                             first_scan_ns=frames[0]["scan_stamp_ns"],
                             last_scan_ns=frames[-1]["scan_stamp_ns"], results=results), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
