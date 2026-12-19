"""Pool complete Scout controller calls and time the corresponding in-solve queries."""
import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = {"gjk_epa_cpu": "GJK-EPA-MPC (CPU)", "psdf_cpu": "PSDF-MPC (CPU)", "psdf": "PSDF-MPC (GPU)"}


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def summarize(trials, solvers, controllers, period_ms=100.0):
    starts, data = {}, []
    for trial in trials:
        assert trial["result"] in ("success", "failure")
        pose = tuple(trial["initial_pose_" + axis] for axis in ("x", "y", "yaw"))
        assert starts.setdefault(trial["task"], pose) == pose
        for calls, key in ((controllers, "controller"), (solvers, "solver")):
            group = [c for c in calls if c["run_id"] == trial["run_id"]]
            assert len(group) == int(trial[key + "_sample_count"]) > 0
            assert all(c["planner"] == trial["planner"] for c in group)
            if key == "controller":
                assert [int(c["call_index"]) for c in group] == list(range(1, len(group)+1))
                assert all(c["scope"] == "computeVelocityCommands" for c in group)
            else:
                assert all(0 <= float(c["query_sec"]) <= float(c["duration_sec"]) for c in group)
    for planner, name in METHODS.items():
        runs = [t for t in trials if t["planner"] == planner]
        if not runs:
            continue
        ids = {t["run_id"] for t in runs}
        q = [c for c in solvers if c["run_id"] in ids]
        query = np.array([float(c["query_sec"]) * 1000 for c in q])
        clusters = np.array([int(c["active_clusters"]) for c in q])
        control = np.array([float(c["duration_sec"])*1000 for c in controllers if c["run_id"] in ids])
        assert np.isfinite(control).all() and (control >= 0).all()
        data.append(dict(method=name, mean_query_ms=round(query.mean(), 6),
                         mean_computation_time_ms=round(control.mean(), 6),
                         p95_computation_time_ms=round(np.percentile(control, 95), 6),
                         deadline_miss_pct=round(100*np.mean(control > period_ms), 6),
                         computation_budget_ms=period_ms, over_budget=int(sum(control > period_ms)),
                         max_computation_time_ms=round(control.max(), 6), controller_calls=len(control),
                         query_calls=len(q), solver_failures=sum(c["solver_success"] == "False" for c in q),
                         mean_clusters=round(clusters.mean(), 3), max_clusters=clusters.max(),
                         reached=sum(int(t["success"]) for t in runs), attempts=len(runs)))
    return data


if __name__ == "__main__":
    trials = read(ROOT / "trials.csv")
    assert len(trials) == 9 and all({t["task"] for t in trials if t["planner"] == name}
                                   == {"A_to_B", "B_to_C", "C_to_D"} for name in METHODS)
    solvers = read(ROOT / "solver_calls.csv.gz")
    controllers = read(ROOT / "controller_calls.csv.gz")
    common = {t["task"] for t in trials} - {t["task"] for t in trials if t["result"] != "success"}
    for filename, subset in (("controller_table.csv", trials),
                             ("completed_segments.csv", [t for t in trials if t["task"] in common])):
        if not subset:
            continue
        data = summarize(subset, solvers, controllers)
        with (ROOT / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
