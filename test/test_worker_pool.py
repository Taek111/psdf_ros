"""Real pathos worker regression tests; every scenario has an external deadline."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psdf_ros.core.worker_pool import ros_worker_pool, stop_worker_pool  # noqa: E402

try:
    import multiprocess
    import pathos  # noqa: F401
except ImportError:
    multiprocess = None


QUEUE = None


def ros_style_signal(signum, frame):
    """Model rospy's non-exiting handler inherited by forked workers."""


def solver_initializer(token, stubborn):
    """Check signal setup precedes the existing solver's initializer."""
    QUEUE.put(("ready", os.getpid(), token,
               int(signal.getsignal(signal.SIGINT)), int(signal.getsignal(signal.SIGTERM))))
    if stubborn:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)


def busy_solver():
    QUEUE.put(("busy", os.getpid()))
    time.sleep(30)


def scenario(mode):
    global QUEUE
    multiprocess.set_start_method("fork", force=True)
    signal.signal(signal.SIGINT, ros_style_signal)
    signal.signal(signal.SIGTERM, ros_style_signal)
    summaries = []
    for trial in range(3 if mode == "repeat" else 1):
        QUEUE = multiprocess.Queue()
        stubborn = mode == "stubborn"
        pool = ros_worker_pool(processes=4, initializer=solver_initializer,
                               initargs=("solver_init", stubborn))
        workers = list(pool._pool)
        for _ in workers:
            ready = QUEUE.get(timeout=3)
            assert ready[0] == "ready" and ready[2:] == ("solver_init", signal.SIG_IGN, signal.SIG_DFL)
        assert signal.getsignal(signal.SIGINT) is ros_style_signal
        assert signal.getsignal(signal.SIGTERM) is ros_style_signal
        if mode != "idle":
            pool.apply_async(busy_solver)
            assert QUEUE.get(timeout=3)[0] == "busy"
        # roslaunch signals the whole process group, including workers.
        os.killpg(os.getpgrp(), signal.SIGINT)
        started = time.monotonic()
        forced = stop_worker_pool(pool, timeout=0.2 if stubborn else 1.0)
        elapsed = time.monotonic() - started
        assert all(not worker.is_alive() for worker in workers)
        assert bool(forced) == stubborn
        assert elapsed < (1.5 if stubborn else 1.0), elapsed
        summaries.append({"trial": trial, "seconds": elapsed, "forced": forced})
        QUEUE.close()
        QUEUE.join_thread()
    print(json.dumps(summaries), flush=True)


class PoolDeadlineTests(unittest.TestCase):
    def test_timeout_covers_terminate_itself(self):
        release = threading.Event()
        pool = SimpleNamespace(_pool=[], terminate=release.wait, join=lambda: None)
        started = time.monotonic()
        try:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                stop_worker_pool(pool, timeout=0.05, kill_timeout=0.05)
        finally:
            release.set()
        self.assertLess(time.monotonic() - started, 0.5)


@unittest.skipUnless(multiprocess is not None and sys.platform == "linux",
                     "requires pathos/multiprocess on Linux")
class WorkerPoolTests(unittest.TestCase):
    def run_scenario(self, mode):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        process = subprocess.Popen([sys.executable, __file__, "--scenario", mode],
                                   env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, stdout + stderr)
            return json.loads(stdout)
        finally:
            # This isolated group contains only processes created by this test.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)

    def test_idle_workers_exit_after_group_sigint(self):
        self.run_scenario("idle")

    def test_repeated_trials_stop_while_solver_work_is_in_flight(self):
        self.assertEqual(len(self.run_scenario("repeat")), 3)

    def test_unresponsive_worker_is_killed_within_deadline(self):
        self.assertTrue(self.run_scenario("stubborn")[0]["forced"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--scenario":
        scenario(sys.argv[2])
    else:
        unittest.main()
