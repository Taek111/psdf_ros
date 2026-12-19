#!/usr/bin/env python3
"""Verify A/B/B/A input and result identity, then pool the actual timed calls."""
import argparse
import csv
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np


def read_csv(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().directory
    combined = {"before": [], "after": []}
    modes = ("psdf_cpu", "gjk_epa_cpu", "cuda")
    trace = Path(__file__).resolve().parents[1]/"raw/query_detections.jsonl.gz"
    trace_hash = sha256(trace.read_bytes()).hexdigest()
    reference = (root/"before/digests.csv").read_bytes()
    keys = read_csv(root/"before/digests.csv")
    assert len(keys) == 230 * 2 * len(modes)
    assert len({r["scan_stamp_ns"] for r in keys}) == 230
    expected = {(r["mode"], r["phase"], r["step"], r["scan_stamp_ns"]) for r in keys if int(r["step"]) >= 0}
    assert len(expected) == 200 * 2 * len(modes)
    for run in ("before", "after", "after2", "before2"):
        path = root/run
        meta = json.loads((path/"modules.json").read_text())
        assert meta["trace_sha256"] == trace_hash
        assert (path/"digests.csv").read_bytes() == reference, f"Mismatch in {run}"
        rows = read_csv(path/"calls.csv.gz")
        assert all(int(r["detected_segments"]) >= 50 and r["active_clusters"] == "50" for r in rows)
        counts = Counter((r["mode"], r["phase"], r["step"], r["scan_stamp_ns"]) for r in rows)
        assert set(counts) == expected and set(counts.values()) == {meta["repeats"]}
        assert max(float(r["nominal_delta"]) for r in rows) <= 1e-6
        for r in rows:
            if r["phase"] == "solve":
                assert int(r["update_ns"])+int(r["solve_ns"]) == int(r["update_solve_ns"])
                assert int(r["preprocess_ns"])+int(r["update_solve_ns"]) == int(r["cycle_ns"])
        combined[run.rstrip("2")].extend(rows)
    print("Matched", len(keys), "per-frame result digests across all four runs, including warmup")
    summary = []
    for version, rows in combined.items():
        for mode in modes:
            solves = [r for r in rows if r["mode"] == mode and r["phase"] == "solve"]
            queries = [r for r in rows if r["mode"] == mode and r["phase"] == "query"]
            out = dict(version=version, backend=mode, solves=len(solves), queries=len(queries),
                       failures=sum(int(r["success"]) != 1 for r in solves))
            for metric in ("preprocess", "update", "query", "solve", "update_solve", "cycle"):
                group = queries if metric == "query" else solves
                data = np.array([int(r[metric+"_ns"]) for r in group])/1000
                out[metric+"_mean_us"] = round(data.mean(), 4)
                out[metric+"_p95_us"] = round(np.percentile(data, 95), 4)
            summary.append(out)
    with (root/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for old, new in zip(summary[:3], summary[3:]):
        print(new["backend"], "reductions (%)", {k: round(100*(1-new[k]/old[k]), 2)
              for k in new if k.endswith("_mean_us")})
    if (root/"profile.csv.gz").is_file():
        rows = read_csv(root/"profile.csv.gz")
        for mode in modes:
            group = [r for r in rows if r["backend"] == mode]
            wall, native = (np.mean([int(r[key]) for r in group])/1000 for key in ("query_ns", "native_ns"))
            print(mode, "query / loop or kernel / estimated extra us", np.round([wall, native, wall-native], 3))


if __name__ == "__main__":
    main()
