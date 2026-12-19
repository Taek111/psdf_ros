"""Regression tests for the Scout controller and solver timing scopes."""

import unittest

from psdf_ros.core.experiment import controller_metrics, summarize, validate_config


def trial(run_id, count, result="success", planner="psdf", task="A_to_B"):
    return dict(run_id=run_id, planner=planner, task=task, result=result,
                navigation_time_sec=10, controller_sample_count=count, solver_sample_count=0)


def call(run_id, ms, ok=True, planner="psdf"):
    return dict(run_id=run_id, planner=planner, duration_sec=ms / 1000, returned_ok=ok)


class ExperimentTimingTests(unittest.TestCase):
    def test_mpc_backends_keep_separate_solver_samples(self):
        planners = ["psdf", "psdf_cpu", "gjk_epa_cpu"]
        config = dict(frame_id="map", planners=planners, limits={},
                      poses={p: dict(x=i, y=0, z=0, yaw=0) for i, p in enumerate("AB")},
                      tasks=[dict(name="A_to_B", start="A", goal="B", trials=1)])
        self.assertEqual(validate_config(config)["planners"], planners)
        trials, samples = [], []
        for ms, planner in enumerate(planners, 1):
            row = trial(str(ms), 0, planner=planner)
            row.update(solver_sample_count=1, solver_time_mean_sec=ms / 1000,
                       solver_time_stddev_sec=0, solver_time_max_sec=ms / 1000)
            trials.append(row)
            samples.append(call(str(ms), ms, planner=planner))
        samples.append(call("2", 500, planner="psdf"))
        rows = summarize(trials, solver_calls=samples)
        self.assertEqual({r["planner"]: r["solver_time_p95_sec"] for r in rows},
                         {"psdf": 0.001, "psdf_cpu": 0.002, "gjk_epa_cpu": 0.003})

    def test_pooled_calls_include_failed_returns_and_failed_trials(self):
        trials = [trial("a", 3), trial("b", 1, "failure"), trial("c", 1, "error")]
        calls = [call("a", 1), call("a", 2), call("a", 3), call("b", 10, False),
                 call("c", 100), call("other", 200), call("a", 300, planner="teb")]
        row, = summarize(trials, controller_calls=calls)
        self.assertEqual(row["controller_sample_count"], 4)
        self.assertTrue(row["controller_timing_complete"])
        self.assertAlmostEqual(row["computation_time_mean_ms"], 4)
        self.assertAlmostEqual(row["computation_time_p95_ms"], 8.95)
        self.assertEqual(row["navigation_sample_count"], 1)
        self.assertEqual(row["navigation_success_rate"], 0.5)

    def test_separate_by_planner_and_task(self):
        trials = [trial("a", 1), trial("b", 1, planner="teb"), trial("c", 1, task="B_to_C")]
        calls = [call("a", 4), call("b", 5, planner="teb"), call("c", 6)]
        rows = summarize(trials, controller_calls=calls)
        self.assertEqual({(r["planner"], r["task"]): r["computation_time_mean_ms"] for r in rows},
                         {("psdf", "A_to_B"): 4, ("teb", "A_to_B"): 5, ("psdf", "B_to_C"): 6})

    def test_partial_or_legacy_logs_cannot_supply_controller_timings(self):
        row = trial("a", 2)
        row.update(solver_sample_count=1, solver_time_mean_sec=0.0005,
                   solver_time_stddev_sec=0, solver_time_max_sec=0.0005)
        for calls in ([call("a", 10)], None):
            summary, = summarize([row], [call("a", 0.5)], calls)
            self.assertFalse(summary["controller_timing_complete"])
            self.assertIsNone(summary["computation_time_mean_ms"])
            self.assertIsNone(summary["computation_time_p95_ms"])
            self.assertEqual(summary["solver_time_mean_sec"], 0.0005)
            self.assertEqual(summary["solver_time_p95_sec"], 0.0005)

    def test_zero_duration_is_distinct_from_no_call(self):
        self.assertEqual(controller_metrics([0])["computation_time_p95_ms"], 0)
        self.assertIsNone(controller_metrics([])["computation_time_p95_ms"])
        for invalid in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                controller_metrics([invalid])


if __name__ == "__main__":
    unittest.main()
