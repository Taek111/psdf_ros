"""Recompute paired latency differences and percentile intervals for the Scout paper."""

import numpy as np
from analyze import BASE, RAW, read_csv, save_csv, scan_ids

MODES = ["psdf_cpu", "gjk_epa_cpu", "cuda_serial", "cuda_overlap", "mapped_serial",
         "mapped_overlap", "scalar_serial", "scalar_overlap"]
PAIRS = [
    ("cuda_serial", "cuda_overlap"), ("mapped_serial", "mapped_overlap"),
    ("scalar_serial", "scalar_overlap"), ("cuda_serial", "mapped_overlap"),
    ("cuda_overlap", "mapped_overlap"), ("cuda_serial", "mapped_serial"),
    ("psdf_cpu", "cuda_overlap"), ("gjk_epa_cpu", "cuda_overlap"),
    ("psdf_cpu", "mapped_overlap"), ("gjk_epa_cpu", "mapped_overlap"),
]


def summarize(source):
    replay = source == "replay"
    repeats = 16 if replay else 1
    scans = list(scan_ids(("query" if replay else "overlap") + "_detections.jsonl.gz"))[30:]
    calls = read_csv(RAW / f"overlap_{source}.csv.gz")
    assert len(calls) == len(MODES) * repeats * len(scans) and len(scans) == 200
    assert max(float(c["max_nominal_delta"]) for c in calls) <= 1e-6
    values = {m: np.full((repeats, 200, 2), np.nan) for m in MODES}
    order = np.full((repeats, 200, 8), -1)
    for c in calls:
        r, i, m, s = int(c["repeat"])-1, int(c["step"]), c["mode"], int(c["slot"])
        assert int(c["scan_stamp_ns"]) == scans[i]
        assert order[r, i, s] < 0 and 0 < int(c["stage_ns"]) < int(c["solve_ns"])
        order[r, i, s] = MODES.index(m)
        values[m][r, i] = int(c["stage_ns"])/1000, int(c["solve_ns"])/1000
    assert np.all(np.sort(order, axis=2) == np.arange(8))
    for m, mat in values.items():
        assert np.isfinite(mat).all() and np.all((order == MODES.index(m)).sum(axis=1) == 25)
    summary, comparisons = [], []
    for m, mat in values.items():
        row = dict(source=source, mode=m, calls=repeats*200,
                   failures=sum(c["success"] != "1" for c in calls if c["mode"] == m))
        for j, name in enumerate(("stage", "solve")):
            t = mat[:, :, j]
            for key, v in zip(("mean", "p50", "p95", "p99"), (t.mean(), *np.percentile(t, [50, 95, 99]))):
                row[f"{name}_{key}_us"] = round(float(v), 4)
        summary.append(row)
    # Resample matched passes, never 3,200 independent samples. Online data
    # are a single run, so leave its between-run interval empty.
    ids = np.random.default_rng(20261219).integers(repeats, size=(20000, repeats))
    for a, b in PAIRS:
        for j, name in enumerate(("stage", "solve")):
            before, after = (values[m][:, :, j].mean(axis=1) for m in (a, b))
            x, y = before[ids].mean(axis=1), after[ids].mean(axis=1)
            row = dict(source=source, metric=name, baseline=a, variant=b,
                       runs=repeats, faster_runs=int((before > after).sum()))
            for metric, point, boot in (("saved_us", (before-after).mean(), x-y),
                                        ("reduction_pct", 100*(1-after.mean()/before.mean()), 100*(1-y/x))):
                row[metric] = round(float(point), 4)
                for label, v in zip(("low", "high"), np.percentile(boot, [2.5, 97.5])):
                    row[metric+"_95_"+label] = round(float(v), 4) if replay else ""
            comparisons.append(row)
    return summary, comparisons


if __name__ == "__main__":
    replay, paired = summarize("replay")
    live, online = summarize("live")
    save_csv("overlap_summary.csv", replay + live)
    save_csv("overlap_effects.csv", paired + online)
