#!/usr/bin/env python3
"""Separate unprofiled wall time from CUPTI batch_query time and paced replay."""

import argparse
import csv
from pathlib import Path
import subprocess
from time import perf_counter_ns, sleep

import numpy as np
import rospy

from profile_query import measure, reference_rows
from query_latency import HERE, TOTAL, WARMUP, prepare, query, write_rows
from benchmark_mpc_scaling import BACKENDS, load_frames, preprocess


def profile(frames, dest):
    nominal = reference_rows(frames)
    rows = []
    for repeat in range(1, 5):
        batch = measure(frames, nominal, "cuda", 50, repeat)
        rows.extend(batch)
        print("cuda", repeat, "wall, kernel us",
              *[round(np.mean([row[key] for row in batch])/1e3, 3)
                for key in ("query_ns", "native_ns")], flush=True)
    write_rows(dest/"profile.csv.gz", rows)


def paced(frames, dest):
    # Run 50 solves then 50 independent queries, each with a new detection.
    # Direct queries use the nominal following the last solve.
    rows = []
    warmup, steps = 20, 100
    for name in BACKENDS:
        opt, state, ref = prepare(name, 50, solver=True)
        monitor = None
        path = dest/(name + "_gpu.csv")
        try:
            with path.open("w") as gpu:
                start = perf_counter_ns()
                for i, frame in enumerate(frames[:warmup+steps]):
                    target = start + i*100_000_000
                    sleep(max(0, (target-perf_counter_ns())*1e-9))
                    if i == warmup:
                        monitor = subprocess.Popen([
                            "nvidia-smi", "-i", "0", "--query-gpu=timestamp,utilization.gpu,power.draw,clocks.sm",
                            "--format=csv,nounits", "-lms", "200"], stdout=gpu)
                    nominal = np.zeros((16, 3)) if opt._next_nominal is None else opt._next_nominal[0].copy()
                    t0 = perf_counter_ns()
                    edges = preprocess(frame, opt.param)
                    t1 = perf_counter_ns()
                    opt.update_edge_clusters(*edges)
                    t2 = perf_counter_ns()
                    if i >= warmup + steps//2:
                        elapsed, _ = query(opt.psdf_model, nominal)
                        phase = "query"
                    else:
                        ok, _, x, info = opt.solve(state, ref)
                        elapsed = perf_counter_ns() - t2
                        if not ok or x is None:
                            raise RuntimeError(info)
                        phase = "solve"
                    assert opt.psdf_wrapper.active_clusters == 50
                    if i >= warmup:
                        rows.append(dict(mode=name, step=i-warmup, phase=phase,
                                         scan_stamp_ns=frame["scan_stamp_ns"],
                                         late_ns=t0-target, preprocess_ns=t1-t0, update_ns=t2-t1,
                                         elapsed_ns=elapsed))
                sleep(max(0, (start + (warmup+steps)*100_000_000 - perf_counter_ns())*1e-9))
        finally:
            if monitor is not None:
                monitor.terminate()
                monitor.wait(timeout=5)
            opt.cleanup()
        with path.open() as f:
            samples = list(csv.reader(f))[1:]
        assert len(samples) > 30
        metrics = np.array([row[1:] for row in samples], dtype=float)
        print(name, "GPU %, W, MHz", np.round(metrics.mean(axis=0), 2), flush=True)
        for phase in ("query", "solve"):
            group = [r for r in rows if r["mode"] == name and r["phase"] == phase]
            us = np.array([r["elapsed_ns"] for r in group])/1e3
            print(name, phase, "mean/p95 us", np.round([us.mean(), np.percentile(us, 95)], 2),
                  flush=True)
    write_rows(dest/"paced.csv.gz", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--paced", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    rospy.rostime.set_rostime_initialized(True)
    sequence = load_frames(HERE/"raw/query_detections.jsonl.gz", 50, TOTAL)
    (paced if args.paced else profile)(sequence, args.directory)
