#!/usr/bin/env python3
"""Replay K=50 once per process. Compare the two digests.csv files with cmp.

Run this script with --baseline-package DIR for the archived implementation,
then without it in a fresh process for the current build. DIR contains core/
and both CPU extensions. Generated ROS messages and services come from catkin.
"""

import argparse
import csv
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
TRACE = HERE / "raw/query_detections.jsonl.gz"


def select_package(baseline):
    import psdf_ros

    extensions = ("psdf_ros._psdf_cpu", "psdf_ros._gjk_muli32")
    if any(name.startswith("psdf_ros.core") or name in extensions for name in sys.modules):
        raise RuntimeError("Select the package in a fresh process before importing the optimizer")
    roots = [Path(p).resolve() for p in psdf_ros.__path__]
    if baseline:
        psdf_ros.__path__.insert(0, str(baseline))
    core = (baseline or HERE.parents[1] / "src/psdf_ros") / "core"
    files = {}
    for name in ("psdf_ros.msg", "psdf_ros.srv", *extensions, "psdf_ros.core.cpu_distance",
                 "psdf_ros.core.analytic_psdf_casadi", "psdf_ros.core.obstacle_detector",
                 "psdf_ros.core.psdf_optimizer", "psdf_ros.core.psdf_wrapper"):
        path = Path(import_module(name).__file__).resolve()
        if name in extensions:
            valid = path.parent == baseline if baseline else path.parent in roots
        elif name.startswith("psdf_ros.core."):
            valid = path.parent == core
        else:
            valid = path.parent.parent in roots
        if not valid:
            raise RuntimeError(f"Unexpected module location for {name}: {path}")
        files[name] = dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest())
        print(name, path)
    return files


def digest(nominal, result):
    # measure() returns raw parameter bytes, plus status, success, first command,
    # state trajectory and all control inputs for a solve. Preserve signed zeros.
    h = sha256()
    for part in (nominal.tobytes(), *result):
        data = part if isinstance(part, bytes) else str(int(part)).encode("ascii")
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(mode, rows):
    # Summarize the update and conversion from the full solve pass. The
    # standalone query uses its own fresh conversion/update on the same frames.
    solves = [row for row in rows if row["mode"] == mode and row["phase"] == "solve"]
    queries = [row for row in rows if row["mode"] == mode and row["phase"] == "query"]
    out = dict(mode=mode, solves=len(solves), queries=len(queries),
               failures=sum(row["success"] == 0 for row in solves))
    for key in ("preprocess", "update", "query", "in_solve_query", "solve", "update_solve", "cycle"):
        group = queries if key == "query" else solves
        us = np.array([row[key + "_ns"] for row in group]) / 1000
        out[key + "_mean_us"] = us.mean()
        out[key + "_p95_us"] = np.percentile(us, 95)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline-package", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    files = select_package(args.baseline_package.resolve() if args.baseline_package else None)

    # These modules import psdf_ros.core at module scope.
    from dispatch_bench import BACKENDS, TOTAL, WARMUP, arm, load_frames, measure, nominal_of, rotate
    from query_latency import write_rows
    import rospy

    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(modules=files, trace_sha256=sha256(TRACE.read_bytes()).hexdigest(),
                    repeats=args.repeats, warmup=WARMUP, steps=TOTAL-WARMUP, backends=BACKENDS)
    (args.output / "modules.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rospy.rostime.set_rostime_initialized(True)
    frames = load_frames(TRACE, 50, TOTAL)
    rows, expected, nominals = [], {}, []
    for repeat in range(1, args.repeats + 1):
        for slot, mode in enumerate(rotate(BACKENDS, repeat - 1)):
            with arm(mode) as instance:
                for phase in ("solve", "query"):
                    distinct = set()
                    for i, frame in enumerate(frames):
                        # Use each solver's actual warm start for solve checks,
                        # and the first CUDA block's poses for all direct queries.
                        nominal = nominal_of(instance) if phase == "solve" else nominals[i]
                        if i == len(nominals):
                            nominals.append(nominal)
                        result, distances, stats = measure(instance, frame, phase, nominals[i])
                        key = (mode, phase, i-WARMUP, frame["scan_stamp_ns"])
                        signature = digest(nominal, result)
                        if expected.setdefault(key, signature) != signature:
                            raise AssertionError(f"Nonrepeatable output at {key}, repeat {repeat}")
                        if i < WARMUP:
                            continue
                        distinct.add(distances)
                        combined = stats["update_ns"] + stats["solve_ns"] if phase == "solve" else None
                        rows.append(dict(repeat=repeat, mode=mode, phase=phase, step=i-WARMUP,
                                         scan_stamp_ns=key[-1], slot=slot, **stats,
                                         update_solve_ns=combined,
                                         cycle_ns=stats["preprocess_ns"] + combined if combined is not None else None))
                    if len(distinct) < 2:
                        raise RuntimeError(f"Unchanging distance and gradient rows for {mode} {phase}")
            print("completed", repeat, mode, flush=True)

    write_rows(args.output / "calls.csv.gz", rows)
    write_csv(args.output / "digests.csv", [
        dict(mode=mode, phase=phase, step=step, scan_stamp_ns=stamp, sha256=signature)
        for (mode, phase, step, stamp), signature in sorted(expected.items())])
    summaries = [summary(mode, rows) for mode in BACKENDS]
    write_csv(args.output / "summary.csv", summaries)
    for row in summaries:
        print(row["mode"], "mean/p95 us", " ".join(
            f"{k}={row[k+'_mean_us']:.3f}/{row[k+'_p95_us']:.3f}"
            for k in ("preprocess", "update", "query", "in_solve_query", "solve", "update_solve", "cycle")))


if __name__ == "__main__":
    main()
