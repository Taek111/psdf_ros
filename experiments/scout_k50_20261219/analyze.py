"""Rebuild the pooled tables and scaling figure from the archived call logs."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"


def read_csv(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(name, rows):
    with (BASE / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def timing(row, name, ms):
    values = np.asarray(ms, dtype=float)
    assert np.isfinite(values).all() and (values >= 0).all()
    for metric, value in zip(("mean", "p50", "p95", "p99", "max"),
                             (values.mean(), *np.percentile(values, (50, 95, 99)), values.max())):
        row[f"{name}_{metric}_ms"] = round(float(value), 7)


def gazebo():
    table, starts = [], {}
    for label in ("original", "graph", "mapped", "graph_cd", "mapped_cd"):
        path = RAW / label
        trials = read_csv(path / "trials.csv")
        solvers = read_csv(path / "solver_calls.csv.gz")
        controllers = read_csv(path / "controller_calls.csv.gz")
        for t in trials:
            key = (t["task"], t["trial"])
            pose = tuple(float(t["initial_pose_" + axis]) for axis in ("x", "y", "yaw"))
            assert starts.setdefault(key, pose) == pose, "mismatched initial pose"
            for log, count in ((solvers, "solver_sample_count"), (controllers, "controller_sample_count")):
                calls = [r for r in log if r["run_id"] == t["run_id"]]
                assert len(calls) == int(t[count]) > 0 and all(r["planner"] == t["planner"] for r in calls)
        for planner in sorted({r["planner"] for r in trials}):
            group = [t for t in trials if t["planner"] == planner]
            solve = [r for r in solvers if r["planner"] == planner]
            control = [r for r in controllers if r["planner"] == planner]
            k = np.array([int(r["active_clusters"]) for r in solve])
            assert k.min() >= 0 and k.max() <= 50
            errors = sum(r["solver_success"] == "False" for r in solve)
            assert errors == sum(int(t["solver_failure_count"]) for t in group)
            row = dict(run=label, planner=planner, attempts=len(group),
                       reached=sum(int(t["success"]) for t in group),
                       active_mean=round(k.mean(), 3), active_min=k.min(), active_max=k.max(),
                       solver_calls=len(solve), solver_failures=errors, controller_calls=len(control),
                       controller_over_100ms=sum(float(r["duration_sec"]) > .1 for r in control))
            timing(row, "solve", [float(r["duration_sec"]) * 1000 for r in solve])
            timing(row, "controller", [float(r["duration_sec"]) * 1000 for r in control])
            table.append(row)
    save_csv("gazebo_summary.csv", table)


def scan_ids(filename):
    with gzip.open(RAW / filename, "rt") as f:
        frames = [json.loads(line) for line in f]
    scans = {f["scan_stamp_ns"]: len(f["segments"]) for f in frames}
    assert len(frames) == len(scans) and min(scans.values()) >= 50
    assert all(f["frame_id"] == "base_link" and f["min_line_points"] == 5 for f in frames)
    return scans


def summarize_calls(k, backend, calls, scans, repeats):
    row = dict(active_clusters=k, backend=backend, repeats=repeats, samples=len(calls),
               failures=sum(c["success"] != "True" for c in calls))
    for c in calls:
        assert int(c["active_clusters"]) == k <= int(c["detected_segments"])
        assert scans[int(c["scan_stamp_ns"])] == int(c["detected_segments"])
        assert int(c["cycle_ns"]) == sum(int(c[n + "_ns"]) for n in ("solve", "preprocess", "update"))
    for name in ("solve", "preprocess", "update", "cycle"):
        timing(row, name, [int(c[name + "_ns"]) / 1e6 for c in calls])
    return row


def live(label):
    scans = scan_ids(f"{label}_detections.jsonl.gz")
    calls = read_csv(RAW / f"{label}.csv")
    rows = []
    for backend in sorted(set(r["backend"] for r in calls)):
        group = [c for c in calls if c["backend"] == backend]
        assert [int(c["scan_stamp_ns"]) for c in group] == list(scans)[30:]
        assert all(sum(c["order"] == str(i) for c in group) == 50 for i in range(4))
        rows.append(summarize_calls(50, backend, group, scans, 1))
    assert len(rows) == 4 and len(calls) == 800
    save_csv(f"{label}_summary.csv", rows)


def scaling():
    scans = scan_ids("detections.jsonl.gz")
    grouped = defaultdict(list)
    for r in read_csv(RAW / "samples.csv.gz"):
        grouped[int(r["active_clusters"]), r["backend"]].append(r)
    summary = read_csv(RAW / "runs.csv")
    rows = []
    for (k, backend), calls in sorted(grouped.items()):
        runs = [r for r in summary if int(r["active_clusters"]) == k and r["backend"] == backend]
        assert len(runs) == len(set(r["repeat"] for r in calls)) == 3
        row = summarize_calls(k, backend, calls, scans, len(runs))
        for run in runs:
            part = [c for c in calls if c["repeat"] == run["repeat"]]
            assert len(part) == int(run["steps"])
            start = int(run["warmup"])
            assert [int(c["scan_stamp_ns"]) for c in part] == list(scans)[start:start+len(part)]
            assert sum(c["success"] == "True" for c in part) == int(run["successes"])
            for name in ("solve", "preprocess", "update", "cycle"):
                mean = np.mean([int(c[name + "_ns"]) for c in part]) / 1e6
                assert abs(mean - float(run[name + "_mean_ms"])) < 1e-9
        for name in ("solve", "preprocess", "update", "cycle"):
            means = [float(r[name + "_mean_ms"]) for r in runs]
            row[name + "_mean_min_ms"] = round(min(means), 7)
            row[name + "_mean_max_ms"] = round(max(means), 7)
        rows.append(row)
    assert len(summary) == sum(r["repeats"] for r in rows) == 90
    save_csv("scaling_summary.csv", rows)
    return rows


def queries():
    scans = list(scan_ids("query_detections.jsonl.gz"))[30:]
    assert len(scans) == 200
    summary = []
    for mode, repeats in (("live", 1), ("replay", 3)):
        grouped = defaultdict(list)
        for r in read_csv(RAW / f"query_{mode}.csv.gz"):
            grouped[int(r.get("k", 50)), r["backend"]].append(r)
        assert len(grouped) == (4 if mode == "live" else 24)
        for (k, backend), calls in sorted(grouped.items()):
            assert len(calls) == repeats * 200
            for i in range(1, repeats + 1):
                part = [c for c in calls if int(c.get("repeat", 1)) == i]
                assert [int(c["scan_stamp_ns"]) for c in part] == scans
                if mode == "live":
                    assert all(sum(c["order"] == str(j) for c in part) == 50 for j in range(4))
            row = dict(mode=mode, k=k, backend=backend, samples=len(calls))
            for field in ("query", "native"):
                for metric in ("mean", "p50", "p95"):
                    row[f"{field}_{metric}_us"] = ""
                if field + "_ns" in calls[0]:
                    us = np.array([int(c[field + "_ns"]) for c in calls]) / 1000
                    assert np.all(us > 0)
                    for metric, v in zip(("mean", "p50", "p95"), (us.mean(), *np.percentile(us, (50, 95)))):
                        row[f"{field}_{metric}_us"] = round(float(v), 4)
            summary.append(row)
    save_csv("query_summary.csv", summary)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    series = [
        ("cuda", "PSDF GPU", "#00746E", "o", "-"),
        ("psdf_cpu", "PSDF CPU", "#315DB2", "s", "-"),
        ("gjk_epa_cpu", "GJK–EPA CPU", "#CC5922", "^", "-"),
        ("cuda_original", "PSDF GPU before batching", "#7C8190", "D", "--"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.55))
    fig.subplots_adjust(top=.72, bottom=.23, left=.075, right=.98, wspace=.21)
    fig.text(.042, .919, "Scout MPC latency by detected cluster count",
             fontsize=20, weight="bold", color="#162435")
    fig.text(.043, .86, "Matched Gazebo laser detections   /   15-step horizon   /   200 frames × 3 runs per setting",
             fontsize=11, color="#455668")
    for ax, metric, label in zip(axes, ("solve", "cycle"),
                                 ("MPC solve", "Conversion + obstacle update + MPC solve")):
        for key, name, color, marker, style in series:
            group = [r for r in rows if r["backend"] == key]
            xs = [r["active_clusters"] for r in group]
            means = [r[metric + "_mean_ms"] for r in group]
            ax.fill_between(xs, [r[metric + "_mean_min_ms"] for r in group],
                            [r[metric + "_mean_max_ms"] for r in group], color=color, alpha=.13, lw=0)
            ax.plot(xs, means, label=name, color=color, ls=style, lw=2.25, marker=marker, ms=6.4,
                    markeredgewidth=.7, markeredgecolor="white")
        ax.set_title(label, loc="left", fontsize=13, color="#162435", weight="bold", pad=12)
        ax.set_xlabel("Active clusters", fontsize=10, color="#394C60", labelpad=6)
        ax.set_ylabel("Mean time (ms)", fontsize=10, color="#394C60", labelpad=7)
        ax.set_xticks(xs)
        ax.set_ylim(0, ax.get_ylim()[1]*1.04)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(length=0, pad=6, colors="#394C60")
        ax.grid(axis="y", color="#E2E7EB", lw=.8)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(.50, .055), fontsize=10)
    fig.text(.5, .026, "Shading spans the three run means. Each frame is processed and transferred anew. Sensor extraction and ROS transport are excluded.",
             ha="center", fontsize=9, color="#455668")
    fig.savefig(BASE / "scaling.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    gazebo()
    live("live")
    live("long")
    plot(scaling())
    queries()
