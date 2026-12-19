#!/usr/bin/env python3
"""K=50 CUDA and CPU comparison. Replay in backend blocks or pair live Scout scans.

Each arm sees a fresh CPU conversion and obstacle upload immediately before
each measurement. Direct queries have their own pass. In live mode they use
alternating scans, so an extra query never primes the measured solve.
"""

import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rospy

from query_latency import TOTAL, WARMUP, prepare, query, write_rows
from benchmark_mpc_scaling import BACKENDS, load_frames, preprocess
from record_dense_detections import dense_launch, record


HERE = Path(__file__).resolve().parent


@contextmanager
def arm(name):
    opt, state, ref = prepare(name, 50, solver=True)
    try:
        assert opt._batch_data is not None and opt.N == 15
        yield opt, state, ref
    finally:
        opt.cleanup()


def measure(instance, frame, phase, nominal):
    opt, state, ref = instance
    wrapper = opt.psdf_wrapper
    graph = getattr(wrapper, "_mpc_graph", None)
    own_nominal = nominal_of(instance) if phase == "solve" else nominal
    nominal_delta = float(np.max(np.abs(own_nominal - nominal)))
    if nominal_delta > 1e-6:
        raise AssertionError(f"Different solver warm starts: {nominal_delta}")
    query_ns = in_solve_ns = solve_ns = success = None
    t0 = perf_counter_ns()
    edges = preprocess(frame, opt.param)
    t1 = perf_counter_ns()
    opt.update_edge_clusters(*edges)
    t2 = perf_counter_ns()
    if phase == "query":
        query_ns, params = query(opt.psdf_model, nominal)
        result = (params.tobytes(),)
    else:
        ok, command, x, info = opt.solve(state, ref)
        solve_ns = perf_counter_ns() - t2
        if "error" in info or x is None or opt.last_active_clusters != 50:
            raise RuntimeError(f"Invalid solve: {info}")
        in_solve_ns = round(opt.last_query_sec * 1e9)
        success = int(ok)
        # Check the returned controls, trajectory and acados parameters after timing.
        params = opt.solver.get_flat("p").reshape(16, 7)
        result = (params.tobytes(), int(opt.solver.get_status()), ok,
                  np.asarray(command).tobytes(), x.tobytes(), opt.solver.get_flat("u").tobytes())
        assert 0 < in_solve_ns <= solve_ns and np.isfinite(x).all()
    assert graph is None or (wrapper._mpc_graph is graph and not graph.pending)
    assert wrapper.K_max == wrapper.active_clusters == len(edges[0]) == 50
    expected = own_nominal if opt.param.psdf_backend == "gjk_epa_cpu" else own_nominal.astype(np.float32)
    assert np.isfinite(params).all() and np.array_equal(params[:, :3], expected)
    stats = dict(detected_segments=len(frame["segments"]), active_clusters=wrapper.active_clusters,
                 preprocess_ns=t1-t0, update_ns=t2-t1, query_ns=query_ns,
                 in_solve_query_ns=in_solve_ns, solve_ns=solve_ns, success=success,
                 nominal_delta=nominal_delta)
    return result, params[:, 3:].tobytes(), stats


def nominal_of(instance):
    shifted = instance[0]._next_nominal
    return np.zeros((16, 3)) if shifted is None else shifted[0].copy()


def rotate(modes, offset):
    n = offset % len(modes)
    return modes[n:] + modes[:n]


def live_orders(modes, steps, seed):
    """Balance position and preceding backend, including odd-sized designs."""
    rng = np.random.default_rng(seed)
    n = len(modes)
    pattern = [0] + [((i+1)//2 if i % 2 else n-i//2) for i in range(1, n)]
    while steps > 0:
        names = list(modes)
        rng.shuffle(names)
        block = [[names[(j+i) % n] for j in pattern] for i in range(n)]
        if n % 2:
            block += [order[::-1] for order in block]
        rng.shuffle(block)
        yield from block[:steps]
        steps -= len(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--live", action="store_true", help="One paired live run (460 fresh scans)")
    source.add_argument("--detections", type=Path, default=HERE / "raw/query_detections.jsonl.gz")
    parser.add_argument("--repeats", type=int, default=8, help="Number of paired replay passes")
    parser.add_argument("--modes", choices=BACKENDS, nargs="+", default=list(BACKENDS))
    parser.add_argument("--live-steps", type=int, default=TOTAL-WARMUP)
    parser.add_argument("--balanced", action="store_true", help="Balance predecessor and slot in live scans")
    args = parser.parse_args()
    if args.repeats < 1 or args.live_steps < 2 or len(set(args.modes)) != len(args.modes):
        parser.error("Expected positive repeat count and unique modes")
    args.directory.mkdir(parents=True, exist_ok=False)
    rows, expected = [], {}
    geometries = {"query": set(), "solve": set()}
    outputs = {(phase, name): set() for phase in geometries for name in args.modes}

    def sample(instance, frame, phase, nominal, name, slot, i, repeat):
        result, distances, stats = measure(instance, frame, phase, nominal)
        stamp = frame["scan_stamp_ns"]
        geometry = np.asarray(frame["segments"][:50], dtype=np.float32).tobytes()
        if i >= WARMUP:
            geometries[phase].add(geometry)
            outputs[phase, name].add(distances)
        # Each backend must reproduce its own outputs on every matched pass.
        key, values = (phase, i, name), (stamp, geometry, result)
        if expected.setdefault(key, values) != values:
            raise AssertionError(f"Frame or bitwise output mismatch: {name} {repeat=} {phase=} {i=}")
        if i >= WARMUP:
            rows.append(dict(repeat=repeat, step=i-WARMUP, phase=phase, scan_stamp_ns=stamp,
                             mode=name, slot=slot, **stats))

    if args.live:
        config = argparse.Namespace(frames=2*(args.live_steps+WARMUP), min_count=50, min_line_points=5, panels=56,
                                    seed=20261219, timeout=300., output=args.directory/"detections.jsonl")
        scans = set()
        schedule = list(live_orders(args.modes, WARMUP + args.live_steps, 20261219))
        with ExitStack() as stack:
            opts = {name: stack.enter_context(arm(name)) for name in args.modes}

            def live_frame(frame):
                i, direct = divmod(len(scans), 2)
                stamp = frame["scan_stamp_ns"]
                if stamp in scans:
                    raise RuntimeError(f"Duplicate scan {stamp}")
                scans.add(stamp)
                nominal = nominal_of(opts[args.modes[0]])
                phase = "query" if direct else "solve"
                order = schedule[i] if args.balanced else rotate(args.modes, i)
                for slot, name in enumerate(order):
                    sample(opts[name], frame, phase, nominal, name, slot, i, 1)

            with dense_launch(config.panels, config.seed, config.min_line_points, gated=True) as parent:
                record(config, parent, on_frame=live_frame)
    else:
        rospy.rostime.set_rostime_initialized(True)
        frames = load_frames(args.detections, 50, TOTAL)
        # Use the first solver's poses for every independent query. Rotate
        # the run order while validating each solver's own shifted nominal.
        nominals = []
        for repeat in range(1, args.repeats+1):
            for slot, name in enumerate(rotate(args.modes, repeat-1)):
                with arm(name) as instance:
                    for i, frame in enumerate(frames):
                        if i == len(nominals):
                            nominals.append(nominal_of(instance))
                        sample(instance, frame, "solve", nominals[i], name, slot, i, repeat)
                    for i, frame in enumerate(frames):
                        sample(instance, frame, "query", nominals[i], name, slot, i, repeat)
                print("completed", repeat, name, flush=True)

    assert len(rows) == 2 * len(args.modes) * (args.live_steps if args.live else (TOTAL-WARMUP)*args.repeats)
    for phase, seen in geometries.items():
        distinct = {name: len(outputs[phase, name]) for name in args.modes}
        if len(seen) < 2 or min(distinct.values()) < 2:
            raise RuntimeError(f"Static geometry or stale distances during {phase}")
        print(phase, len(seen), "distinct geometries, distinct distance/gradient arrays", distinct)
    write_rows(args.directory/"calls.csv.gz", rows)
    for name in args.modes:
        group = [row for row in rows if row["mode"] == name]
        for key in ("query_ns", "in_solve_query_ns", "solve_ns", "update_ns"):
            us = np.array([row[key] for row in group if row[key] is not None]) / 1e3
            print(name, key[:-3], "mean/p50/p95 us", np.round([us.mean(), *np.percentile(us, [50, 95])], 3))
        print(name, "failures", sum(row["success"] == 0 for row in group), flush=True)


if __name__ == "__main__":
    main()
