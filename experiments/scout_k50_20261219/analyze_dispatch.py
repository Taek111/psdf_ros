#!/usr/bin/env python3
"""Summarize dispatch replay, offline profiling and isolated 10 Hz runs."""

import csv
import gzip
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RAW = HERE / "raw/dispatch"
summary = []


def load(name):
    with gzip.open(RAW/(name + ".csv.gz"), "rt") as src:
        return list(csv.DictReader(src))


def summarize(experiment, mode, metric, values):
    data = np.asarray(values, dtype=float)
    assert np.isfinite(data).all() and (data > 0).all()
    summary.append(dict(experiment=experiment, mode=mode, metric=metric, n=data.size,
                        mean=round(data.mean(), 4), p50=round(np.median(data), 4),
                        p95=round(np.percentile(data, 95), 4), p99=round(np.percentile(data, 99), 4),
                        maximum=round(data.max(), 4)))
    return data.mean()


def groups(rows):
    for name in dict.fromkeys(r["mode"] for r in rows):
        yield name, [r for r in rows if r["mode"] == name]


def calls(experiment):
    rows = load(experiment)
    by_pass = {}
    common = None
    if experiment == "balanced":
        for phase in ("query", "solve"):
            subset = [r for r in rows if r["phase"] == phase]
            assert set(Counter((r["mode"], r["slot"]) for r in subset).values()) == {20}
            pairs = Counter()
            for step in {r["step"] for r in subset}:
                order = [r["mode"] for r in sorted(subset, key=lambda r: int(r["slot"])) if r["step"] == step]
                pairs.update(zip(order, order[1:]))
            assert len(pairs) == 20 and set(pairs.values()) == {20}
    for mode, group in groups(rows):
        keys = [(int(r["repeat"]), r["phase"], int(r["step"]), int(r["scan_stamp_ns"])) for r in group]
        assert len(keys) == len(set(keys))
        if common is None:
            common = set(keys)
        assert set(keys) == common
        assert all(int(r["active_clusters"]) == 50 and int(r["detected_segments"]) >= 50 for r in group)
        assert all(r["success"] == "1" for r in group if r["phase"] == "solve")
        for key in ("query", "in_solve_query", "solve", "update"):
            subset = [r for r in group if r[key+"_ns"]]
            summarize(experiment, mode, key+"_us", [int(r[key+"_ns"])/1000 for r in subset])
            by_pass[mode, key] = np.array([
                np.mean([int(r[key+"_ns"]) for r in subset if int(r["repeat"]) == i])/1000
                for i in sorted({int(r["repeat"]) for r in subset})])
        print(experiment, mode, "restarts", sum(int(r["restarts"]) for r in group),
              "max nominal delta", max(float(r.get("nominal_delta", 0)) for r in group))
    if experiment == "poll256":
        return
    for metric in ("query", "solve"):
        a, b = (by_pass[m, metric] for m in ("torch_copy", "native_mapped"))
        print(experiment, metric, "reduction %", round((1-b.mean()/a.mean())*100, 3))
        if a.size > 1:
            indices = np.random.default_rng(20261219).integers(a.size, size=(20000, a.size))
            reduction = 100*(1-b[indices].mean(axis=1)/a[indices].mean(axis=1))
            print("paired repeat 95% interval", np.percentile(reduction, [2.5, 97.5]))


def main():
    for mode, group in groups(load("profile")):
        wall = summarize("profile", mode, "query_us", [int(r["query_ns"])/1000 for r in group])
        kernel = summarize("profile", mode, "kernel_us", [int(r["native_ns"])/1000 for r in group])
        # Different passes. Only the difference of means is interpretable.
        summary.append(dict(experiment="profile", mode=mode, metric="nonkernel_estimate_us",
                            n=len(group), mean=round(wall-kernel, 4)))
    calls("replay")
    calls("live")
    calls("balanced")
    calls("poll256")
    for mode, group in groups(load("paced")):
        for phase in ("solve", "query"):
            subset = [r for r in group if r["phase"] == phase]
            summarize("10Hz", mode, phase+"_us", [int(r["elapsed_ns"])/1000 for r in subset])
        with (RAW/(mode+"_gpu.csv")).open() as src:
            samples = list(csv.reader(src))[1:]
        for i, metric in enumerate(("gpu_util_pct", "power_W", "sm_MHz"), 1):
            summarize("10Hz", mode, metric, [float(r[i]) for r in samples])
        print("10Hz", mode, "restarts", sum(int(r["restarts"]) for r in group))
    with (HERE/"dispatch_summary.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
