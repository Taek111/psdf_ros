#!/usr/bin/env python3
"""Deterministic experiment tests; runnable without ROS or a simulator."""

import ast
import copy
import csv
import datetime
import math
import os
import random
import statistics
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as Namespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psdf_ros.core.experiment import (  # noqa: E402
    ProgressWindow, describe, perturb_initial_pose, pose_close, summarize, validate_config,
)


def runner_class(**dependencies):
    """Load the real orchestration class with injected ROS boundaries, not ROS imports."""
    tree = ast.parse((ROOT / "scripts/scout/experiment_runner.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ExperimentRunner")
    namespace = dict(math=math, describe=describe, datetime=datetime,
                     perturb_initial_pose=perturb_initial_pose)
    namespace.update(dependencies)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "experiment_runner.py", "exec"), namespace)
    return namespace["ExperimentRunner"]


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "config/scout/experiment_tasks.yaml").read_text())

    def test_default_schedule_has_900_attempts(self):
        validate_config(self.config)
        self.assertEqual(self.config["planners"], ["psdf", "teb", "rda"])
        self.assertEqual(sum(t["trials"] for t in self.config["tasks"]) * 3, 900)
        self.assertEqual([(t["start"], t["goal"]) for t in self.config["tasks"]],
                         [("A", "B"), ("B", "C"), ("C", "D")])

    def test_invalid_schedule_rejected(self):
        for trials in (0, -1, 1.5, True):
            config = copy.deepcopy(self.config)
            config["tasks"][0]["trials"] = trials
            with self.assertRaises(ValueError):
                validate_config(config)
        self.config["tasks"][0]["goal"] = "missing"
        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_zero_or_omitted_trials_override_preserves_task_specific_counts(self):
        for task, trials in zip(self.config["tasks"], (2, 7, 13)):
            task["trials"] = trials
        for kwargs in ({}, {"trials_override": 0}):
            with self.subTest(kwargs=kwargs):
                effective = validate_config(copy.deepcopy(self.config), **kwargs)
                self.assertEqual([task["trials"] for task in effective["tasks"]], [2, 7, 13])

    def test_positive_trials_override_is_saved_and_used_for_every_planner_segment(self):
        for task, trials in zip(self.config["tasks"], (2, 7, 13)):
            task["trials"] = trials
        effective = validate_config(self.config, trials_override=3)
        # The same effective config is serialized by the runner as experiment.yaml.
        saved = yaml.safe_load(yaml.safe_dump(effective, sort_keys=False))
        self.assertEqual([task["trials"] for task in saved["tasks"]], [3, 3, 3])
        self.assertEqual(saved["poses"], self.config["poses"])

        ros = Namespace(is_shutdown=lambda: False, loginfo=lambda *args: None,
                        logerr=lambda *args: self.fail("The overridden schedule must finish"))
        cls = runner_class(rospy=ros)
        node = cls.__new__(cls)
        node.config, node.config_path, node.output_dir = saved, "experiment.yaml", "unused"
        node.start_requested = threading.Event()
        node.start_requested.set()
        node.wait_until = lambda *args: None
        node.event = lambda *args, **kwargs: None
        node.stop_navigation = lambda: None
        node.results = []
        node.run_trial = lambda planner, task, trial: node.results.append(
            (planner, task["name"], trial))
        node.run()
        self.assertTrue(node.finished)
        self.assertEqual(len(node.results), 27)
        for planner in saved["planners"]:
            for task in saved["tasks"]:
                with self.subTest(planner=planner, task=task["name"]):
                    self.assertEqual([trial for actual_planner, actual_task, trial in node.results
                                      if (actual_planner, actual_task) == (planner, task["name"])],
                                     [1, 2, 3])

    def test_positive_trials_override_replaces_yaml_counts_before_validation(self):
        for task, trials in zip(self.config["tasks"], (0, -1, "unset")):
            task["trials"] = trials
        effective = validate_config(self.config, trials_override=1)
        self.assertEqual([task["trials"] for task in effective["tasks"]], [1, 1, 1])

    def test_trials_override_rejects_non_integer_negative_and_boolean_values(self):
        for value in (-1, 0.0, 1.0, 1.5, True, False, "0", "3", None, math.nan):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_config(copy.deepcopy(self.config), trials_override=value)

    def test_nonfinite_pose_rejected(self):
        self.config["poses"]["A"]["x"] = float("nan")
        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_initial_pose_stddev_defaults_and_validation(self):
        self.assertEqual(validate_config(self.config)["initial_pose_stddev"], [0.02, 0.02, 0.05])
        for value in ([], [0.02, 0.02], [0, 0, 0, 0], "0.02,0.02,0.05", None,
                      [-0.02, 0.02, 0.05], [0.02, math.nan, 0.05],
                      [0.02, 0.02, math.inf], [True, 0.02, 0.05], ["0.02", 0.02, 0.05]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                config = copy.deepcopy(self.config)
                config["initial_pose_stddev"] = value
                validate_config(config)
        self.config["initial_pose_stddev"] = [0.0, 0.0, 0.0]
        validate_config(self.config)

    def test_initial_pose_noise_has_requested_independent_gaussian_distribution(self):
        nominal = dict(self.config["poses"]["A"])
        rng = random.Random(42)
        stddev = [0.02, 0.02, 0.05]
        samples = [perturb_initial_pose(nominal, stddev, rng) for _ in range(10000)]
        self.assertEqual(nominal, self.config["poses"]["A"])
        self.assertTrue(all(pose["z"] == nominal["z"] for pose in samples))
        offsets = [[pose[axis] - nominal[axis] for pose in samples]
                   for axis in ("x", "y", "yaw")]
        for axis, sigma in zip(offsets, stddev):
            self.assertAlmostEqual(statistics.mean(axis), 0.0, delta=sigma * 0.05)
            self.assertAlmostEqual(statistics.pstdev(axis), sigma, delta=sigma * 0.05)
        for first, second in ((0, 1), (0, 2), (1, 2)):
            cross_moment = statistics.mean(a * b for a, b in zip(offsets[first], offsets[second]))
            self.assertAlmostEqual(cross_moment, 0.0, delta=stddev[first] * stddev[second] * 0.05)

    def test_zero_stddev_preserves_initial_pose(self):
        nominal = self.config["poses"]["A"]
        actual = perturb_initial_pose(nominal, [0.0, 0.0, 0.0], random.Random(42))
        self.assertEqual(actual, nominal)
        self.assertIsNot(actual, nominal)

    def test_optional_command_and_dispatch_limits_have_defaults(self):
        self.config["limits"].pop("min_cmd_vel", None)
        self.config["limits"].pop("goal_send_delay_sec", None)
        result = validate_config(self.config)
        self.assertEqual(result["limits"]["min_cmd_vel"], 1e-5)
        self.assertEqual(result["limits"]["goal_send_delay_sec"], 1.0)
        for key in ("min_cmd_vel", "goal_send_delay_sec"):
            result["limits"][key] = 0.0
        validate_config(result)

    def test_optional_limits_reject_negative_and_nonfinite_values(self):
        for key in ("min_cmd_vel", "goal_send_delay_sec"):
            for value in (-0.1, math.inf, math.nan, True):
                with self.subTest(key=key, value=value):
                    config = copy.deepcopy(self.config)
                    config["limits"][key] = value
                    with self.assertRaises(ValueError):
                        validate_config(config)

    def test_wrapped_goal_yaw(self):
        self.assertTrue(pose_close((1, 2, math.pi - 0.01),
                                  dict(x=1, y=2, yaw=-math.pi + 0.01), 0.1, 0.1))

    def test_stuck_detection_handles_irregular_sampling(self):
        window = ProgressWindow(10, 0.05)
        for stamp in (0, 0.7, 5.2, 9.8):
            self.assertFalse(window.update(stamp, 1, 2))
        self.assertTrue(window.update(10.3, 1, 2))
        self.assertTrue(window.update(11.4, 1, 2))

    def test_motion_and_clock_reset_do_not_look_stuck(self):
        window = ProgressWindow(10, 0.05)
        for stamp, x in ((0, 0), (5, 1), (10.1, 0)):
            self.assertFalse(window.update(stamp, x, 0))
        self.assertFalse(window.update(0, 0, 0))

    def test_stuck_detector_distinguishes_motion_commands_from_deliberate_stop(self):
        window = ProgressWindow(10, 0.05, min_cmd_vel=1e-5)
        self.assertFalse(window.update(0, 0, 0, command_magnitude=0.2))
        self.assertFalse(window.update(10, 0, 0, command_magnitude=0.0))
        self.assertFalse(window.update(11, 0, 0, command_magnitude=1e-6))
        self.assertTrue(window.update(12, 0, 0, command_magnitude=0.2))
        self.assertFalse(window.update(13, 0.1, 0, command_magnitude=0.2))

    def test_summary_denominators_and_call_weighted_timing(self):
        rows = []
        for index, (outcome, navigation, durations) in enumerate([
                ("success", 10, [1]), ("failure", 100, [3, 3, 3]),
                ("error", None, []), ("success", 20, [])]):
            stats = describe(durations)
            rows.append(dict(run_id=str(index), planner="psdf", task="A_to_B", result=outcome,
                             navigation_time_sec=navigation, solver_sample_count=stats["count"],
                             solver_time_mean_sec=stats["mean"], solver_time_stddev_sec=stats["stddev"],
                             solver_time_max_sec=stats["max"]))
        summary = summarize(rows)[0]
        self.assertEqual(summary["attempts"], 4)
        self.assertEqual(summary["navigation_attempts"], 3)
        self.assertEqual(summary["errors"], 1)
        self.assertAlmostEqual(summary["success_rate"], 2 / 4)
        self.assertAlmostEqual(summary["navigation_success_rate"], 2 / 3)
        self.assertEqual(summary["navigation_time_mean_sec"], 15)
        self.assertEqual(summary["solver_sample_count"], 4)
        self.assertEqual(summary["solver_time_mean_sec"], 2.5)
        self.assertAlmostEqual(summary["solver_time_stddev_sec"], math.sqrt(0.75))
        self.assertIsNone(summary["solver_time_p95_sec"])
        self.assertFalse(summary["solver_p95_complete"])

    def test_no_samples_are_missing_not_zero(self):
        self.assertEqual(describe([])["count"], 0)
        self.assertIsNone(describe([])["mean"])
        self.assertIsNone(describe([])["p95"])

    def test_p95_uses_linear_interpolation_in_seconds(self):
        self.assertAlmostEqual(describe([0.3, 0.1, 0.2])["p95"], 0.29)
        self.assertAlmostEqual(describe(range(1, 21))["p95"], 19.05)
        self.assertEqual(describe([0.0])["p95"], 0.0)
        self.assertEqual(describe(value for value in [0.125])["stddev"], 0.0)
        for value in (math.nan, math.inf, -math.inf, -0.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                describe([value])

    @staticmethod
    def result_row(run_id, outcome, durations, navigation=None, wall=None):
        """Create summary inputs without rounding the original timing values."""
        stats = describe(durations)
        return dict(run_id=run_id, planner="rda", task="A_to_B", result=outcome,
                    navigation_time_sec=navigation, navigation_wall_time_sec=wall,
                    solver_sample_count=stats["count"], solver_time_mean_sec=stats["mean"],
                    solver_time_stddev_sec=stats["stddev"], solver_time_max_sec=stats["max"],
                    solver_time_p95_sec=stats["p95"])

    def test_exact_pooled_p95_uses_all_outcomes_and_matching_raw_calls(self):
        fixtures = [("success", [1.0]), ("failure", [3.0, 3.0, 3.0]),
                    ("error", [100.0])]
        results, samples = [], []
        for index, (outcome, durations) in enumerate(fixtures):
            run_id = str(index)
            results.append(self.result_row(run_id, outcome, durations,
                                           navigation=10 if outcome == "success" else 100,
                                           wall=25 if outcome == "success" else 200))
            samples.extend(dict(run_id=run_id, planner="rda", duration_sec=value)
                           for value in durations)
        # Unrelated runs and a mismatched publisher must not corrupt this group.
        samples.extend([dict(run_id="previous_session", planner="rda", duration_sec=math.nan),
                        dict(run_id="0", planner="psdf", duration_sec=10000)])
        summary = summarize(results, samples)[0]
        expected = describe([1.0, 3.0, 3.0, 3.0, 100.0])
        self.assertEqual(summary["attempts"], 3)
        self.assertAlmostEqual(summary["success_rate"], 1 / 3)
        self.assertEqual(summary["navigation_success_rate"], 0.5)
        self.assertEqual(summary["navigation_sample_count"], 1)
        self.assertEqual(summary["navigation_time_mean_sec"], 10)
        self.assertEqual(summary["navigation_wall_time_mean_sec"], 25)
        self.assertEqual(summary["solver_sample_count"], 5)
        self.assertEqual(summary["solver_time_mean_sec"], expected["mean"])
        self.assertAlmostEqual(summary["solver_time_p95_sec"], 80.6)
        self.assertAlmostEqual(summary["solver_time_stddev_sec"], expected["stddev"])
        self.assertTrue(summary["solver_p95_complete"])

    def test_missing_raw_calls_do_not_invent_aggregate_percentiles(self):
        results = [self.result_row("a", "success", [1, 2], navigation=10),
                   self.result_row("b", "failure", [3, 4], navigation=100)]
        for samples in (None, [], [dict(run_id="a", duration_sec=1)]):
            with self.subTest(samples=samples):
                summary = summarize(results, samples)[0]
                self.assertEqual(summary["solver_sample_count"], 4)
                self.assertEqual(summary["solver_time_mean_sec"], 2.5)
                self.assertIsNone(summary["solver_time_p95_sec"])
                self.assertFalse(summary["solver_p95_complete"])
        # Equal totals cannot hide missing samples in one trial and extras in another.
        misplaced = [dict(run_id="a", duration_sec=value) for value in [1, 2, 3, 4]]
        self.assertIsNone(summarize(results, misplaced)[0]["solver_time_p95_sec"])

    def test_error_only_group_keeps_success_denominator_and_blank_metrics(self):
        result = summarize([self.result_row("error", "error", [])], [])[0]
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["success_rate"], 0.0)
        self.assertEqual(result["navigation_attempts"], 0)
        self.assertIsNone(result["navigation_success_rate"])
        self.assertIsNone(result["navigation_time_mean_sec"])
        self.assertEqual(result["trials_without_solver_samples"], 1)
        self.assertEqual(result["solver_sample_count"], 0)
        self.assertIsNone(result["solver_time_mean_sec"])
        self.assertIsNone(result["solver_time_p95_sec"])
        self.assertEqual(summarize([]), [])

    def test_duplicate_run_ids_and_invalid_solver_metrics_are_rejected(self):
        result = self.result_row("a", "success", [1], navigation=10)
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize([result, result], [])
        for duration in (math.nan, math.inf, -1):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                summarize([result], [dict(run_id="a", duration_sec=duration)])
        result["solver_time_mean_sec"] = None
        with self.assertRaisesRegex(ValueError, "finite timing"):
            summarize([result])

    def test_csv_roundtrip_retains_every_trial_and_blank_missing_timings(self):
        cls = runner_class(csv=csv, os=os, summarize=summarize)
        node = cls.__new__(cls)
        node.results = [self.result_row("a", "success", [0.001, 0.003], 10, 11),
                        self.result_row("b", "failure", [], 100, 101),
                        self.result_row("c", "error", [])]
        unmeasured = self.result_row("d", "error", [])
        unmeasured["planner"] = "teb"
        node.results.append(unmeasured)
        node.solver_samples = [dict(run_id="a", planner="rda", duration_sec=value)
                               for value in (0.001, 0.003)]
        with tempfile.TemporaryDirectory() as directory:
            node.output_dir = directory
            node.append_csv("trials.csv", node.results[:2])
            node.append_csv("trials.csv", node.results[2:])
            node.write_summary()
            with open(Path(directory) / "trials.csv", newline="") as handle:
                trials = list(csv.DictReader(handle))
            self.assertEqual(len(trials), 4)
            self.assertEqual([row["run_id"] for row in trials], ["a", "b", "c", "d"])
            self.assertEqual(trials[1]["solver_sample_count"], "0")
            self.assertEqual(trials[1]["solver_time_mean_sec"], "")
            self.assertEqual(trials[1]["solver_time_p95_sec"], "")
            with open(Path(directory) / "summary.csv", newline="") as handle:
                summary = {row["planner"]: row for row in csv.DictReader(handle)}
            self.assertEqual(summary["rda"]["attempts"], "3")
            self.assertEqual(summary["rda"]["errors"], "1")
            self.assertAlmostEqual(float(summary["rda"]["success_rate"]), 1 / 3)
            self.assertAlmostEqual(float(summary["rda"]["solver_time_p95_sec"]), 0.0029)
            self.assertEqual(summary["teb"]["solver_sample_count"], "0")
            self.assertEqual(summary["teb"]["solver_time_mean_sec"], "")
            self.assertEqual(summary["teb"]["solver_time_p95_sec"], "")
            self.assertFalse((Path(directory) / "summary.csv.tmp").exists())

    def test_timing_rejects_other_trials_and_out_of_window_samples(self):
        cls = runner_class(DiagnosticStatus=Namespace(OK=0))
        node = cls.__new__(cls)
        node.lock = threading.RLock()
        node.collecting = True
        node.goal_stamp = 10
        node.goal_end_stamp = None
        node.active_run, node.active_planner = "current", "teb"
        node.active_samples, node.failure_streak, node.timing_error = [], 0, ""
        node.max_failure_streak = 0

        def deliver(stamp=11, run_id="current", name="teb", value="0.02", level=0,
                    success_scope="computeVelocityCommands"):
            status = Namespace(name=name, hardware_id=run_id, level=level, message="plan",
                               values=[Namespace(key="duration_sec", value=value),
                                       Namespace(key="success_scope", value=success_scope)])
            node.timing_callback(Namespace(header=Namespace(stamp=Namespace(to_sec=lambda: stamp)),
                                           status=[status]))

        deliver(stamp=9)
        deliver(run_id="previous")
        deliver(name="rda")
        self.assertEqual(node.active_samples, [])
        deliver(level=2)
        self.assertEqual(node.failure_streak, 1)
        deliver()
        self.assertEqual(node.failure_streak, 0)
        self.assertEqual(node.max_failure_streak, 1)
        self.assertEqual(len(node.active_samples), 2)
        node.goal_end_stamp = 11.0
        deliver(stamp=12.0)
        self.assertEqual(len(node.active_samples), 2)
        node.collecting = False
        deliver()
        self.assertEqual(len(node.active_samples), 2)
        node.collecting = True
        deliver(value="nan")
        self.assertTrue(node.timing_error)
        node.timing_error = ""
        deliver(success_scope="")
        self.assertIn("rebuild teb_local_planner", node.timing_error)
        self.assertEqual(len(node.active_samples), 2)

    def test_timing_drain_stops_motion_and_only_accepts_preterminal_publications(self):
        def drain(duration):
            self.assertEqual(duration, 0.1)
            self.assertFalse(node.gate_open)
            for stamp in (10.9, 11.1):
                status = Namespace(name="rda", hardware_id="trial", level=0, message="MPC.control",
                                   values=[Namespace(key="duration_sec", value="0.02")])
                node.timing_callback(Namespace(
                    header=Namespace(stamp=Namespace(to_sec=lambda: stamp)), status=[status]))

        cls = runner_class(time=Namespace(sleep=drain), Twist=lambda: "zero",
                           DiagnosticStatus=Namespace(OK=0))
        node = cls.__new__(cls)
        node.lock = threading.RLock()
        node.gate_open = node.collecting = True
        node.last_command_magnitude = 0.4
        node.goal_stamp, node.goal_end_stamp = 10.0, None
        node.active_run, node.active_planner = "trial", "rda"
        node.active_samples = []
        node.failure_streak = node.max_failure_streak = 0
        node.timing_error = ""
        commands = []
        node.velocity_pub = Namespace(publish=commands.append)
        node.finish_timing(11.0)
        self.assertEqual([sample["ros_stamp"] for sample in node.active_samples], [10.9])
        self.assertFalse(node.collecting)
        self.assertFalse(node.gate_open)
        self.assertEqual(commands, ["zero", "zero"])

    def test_navigation_time_excludes_reset_and_startup(self):
        validate_config(self.config)
        nominal_poses = copy.deepcopy(self.config["poses"])
        rng = random.Random(42)
        clock = Namespace(now=0.0)
        ros = Namespace(Time=Namespace(now=lambda: Namespace(to_sec=lambda: clock.now)),
                        loginfo=lambda *args: None)

        def goal_message():
            return Namespace(target_pose=Namespace(header=Namespace(), pose=Namespace(
                position=Namespace(), orientation=Namespace())))

        cls = runner_class(rospy=ros, time=Namespace(monotonic=lambda: clock.now),
                           MoveBaseGoal=goal_message,
                           perturb_initial_pose=lambda pose, stddev: perturb_initial_pose(pose, stddev, rng),
                           quaternion_from_euler=lambda *args: (0, 0, 0, 1))
        node = cls.__new__(cls)
        node.session, node.config, node.lock = "test", self.config, threading.RLock()
        node.limits, node.use_amcl, node.solver_samples = self.config["limits"], True, []
        node.active_run, node.active_samples, node.results = "", [], []
        node.event = lambda *args, **kwargs: None
        node.close_gate = lambda: None
        node.finish_timing = lambda end_stamp: None
        node.append_csv = lambda *args: None
        node.write_summary = lambda: None
        reset_poses = []

        def reset(pose):
            reset_poses.append(dict(pose))
            clock.now = 30.0

        node.resetter = Namespace(reset=reset)
        node.start_navigation = lambda *args: setattr(clock, "now", 80.0)
        node.wait_until = lambda *args: setattr(clock, "now", clock.now + 3.0)
        goals = []
        node.client = Namespace(send_goal=goals.append, get_state=lambda: 3)
        stopped = []
        node.stop_navigation = lambda: stopped.append(True)

        def monitor(*args):
            clock.now += 12.5
            node.active_samples.append(dict(run_id=node.active_run, planner="psdf",
                                            duration_sec=0.02, solver_success=True))
            return "success", "goal_reached"

        node.monitor = monitor
        node.run_trial("psdf", self.config["tasks"][0], 1)
        self.assertEqual(node.results[0]["navigation_time_sec"], 12.5)
        self.assertEqual(node.results[0]["navigation_wall_time_sec"], 12.5)
        self.assertTrue(node.results[0]["reset_ok"])
        self.assertTrue(node.results[0]["goal_dispatched"])
        self.assertEqual(node.results[0]["success"], 1)
        self.assertEqual(node.results[0]["move_base_state"], 3)
        self.assertEqual(stopped, [True])
        self.assertNotEqual(reset_poses[0], nominal_poses["A"])
        for axis in ("x", "y", "yaw"):
            self.assertEqual(node.results[0]["initial_pose_" + axis], reset_poses[0][axis])
        self.assertEqual(goals[0].target_pose.pose.position.x, nominal_poses["B"]["x"])
        self.assertEqual(goals[0].target_pose.pose.position.y, nominal_poses["B"]["y"])

        # Infrastructure failure must be recorded, cleaned up, and abort the run.
        def failed_start(*args):
            raise RuntimeError("timing publisher missing")

        node.start_navigation = failed_start
        with self.assertRaisesRegex(RuntimeError, "infrastructure error"):
            node.run_trial("teb", self.config["tasks"][0], 2)
        self.assertEqual(node.results[-1]["result"], "error")
        self.assertIsNone(node.results[-1]["navigation_time_sec"])
        self.assertEqual(node.results[-1]["solver_sample_count"], 0)
        self.assertIsNone(node.results[-1]["solver_time_p95_sec"])
        self.assertEqual(node.results[-1]["success"], 0)
        self.assertFalse(node.results[-1]["goal_dispatched"])
        self.assertEqual(len(stopped), 2)
        self.assertNotEqual(reset_poses[0], reset_poses[1])
        self.assertEqual(self.config["poses"], nominal_poses)
        for axis in ("x", "y", "yaw"):
            self.assertEqual(node.results[1]["initial_pose_" + axis], reset_poses[1][axis])

    def test_move_base_success_does_not_require_another_amcl_update(self):
        status = Namespace(SUCCEEDED=3, ABORTED=4, REJECTED=5, RECALLED=8, PREEMPTED=2, LOST=9)
        ros = Namespace(is_shutdown=lambda: False,
                        Time=Namespace(now=lambda: Namespace(to_sec=lambda: 11.0)))
        cls = runner_class(rospy=ros, time=Namespace(monotonic=lambda: 11.0), GoalStatus=status,
                           ProgressWindow=ProgressWindow, pose_close=pose_close)
        node = cls.__new__(cls)
        node.limits, node.lock = self.config["limits"], threading.RLock()
        node.line_received = node.scan_received = node.last_command_wall = 11
        node.obstacles_received, node.active_planner = {"teb": 11, "rda": 11}, "psdf"
        node.last_command_magnitude = 0.0
        node.pose_snapshot = lambda: ((0, 0, 0), 9, 9)
        node.client = Namespace(get_state=lambda: status.SUCCEEDED)
        node.active_samples, node.failure_streak, node.timing_error = [dict()], 0, ""
        node.odom = (0, 0, 11, 11)
        self.assertEqual(node.monitor(self.config["poses"]["B"], 10, 10),
                         ("success", "goal_reached"))

    def monitor_fixture(self, planner="rda", command=0.2, at_goal_xy=False):
        """Bound a real monitor loop with deterministic clock and fresh sensors."""
        status = Namespace(SUCCEEDED=3, ABORTED=4, REJECTED=5, RECALLED=8,
                           PREEMPTED=2, LOST=9, ACTIVE=1)
        clock = Namespace(now=11.0, steps=0, action=status.ACTIVE)
        ros = Namespace(is_shutdown=lambda: clock.steps >= 5,
                        Time=Namespace(now=lambda: Namespace(to_sec=lambda: clock.now)))
        cls = runner_class(rospy=ros, GoalStatus=status, ProgressWindow=ProgressWindow,
                           pose_close=pose_close)
        node = cls.__new__(cls)
        node.limits = dict(self.config["limits"], stuck_window_sec=2.0, min_cmd_vel=1e-5)
        node.lock = threading.RLock()
        node.active_planner, node.obstacles_received = planner, {"teb": 11, "rda": 11}
        node.line_received = node.scan_received = node.last_command_wall = clock.now
        node.last_command_magnitude = command
        node.active_samples, node.failure_streak, node.timing_error = [dict()], 0, ""
        node.odom = (0, 0, clock.now, clock.now, 0)
        goal = self.config["poses"]["B"]
        actual = (goal["x"], goal["y"], goal["yaw"] + 1.0) if at_goal_xy else (0, 0, 0)
        node.pose_snapshot = lambda: (actual, clock.now, clock.now)
        node.client = Namespace(get_state=lambda: clock.action)

        def advance(_duration):
            clock.steps += 1
            clock.now += 1.0
            node.line_received = node.scan_received = node.last_command_wall = clock.now
            node.obstacles_received = {"teb": clock.now, "rda": clock.now}
            node.odom = (0, 0, clock.now, clock.now, 0)

        cls.monitor.__globals__["time"] = Namespace(monotonic=lambda: clock.now, sleep=advance)
        return node, goal, clock

    def test_monitor_stuck_requires_a_motion_command_and_xy_progress(self):
        node, goal, _ = self.monitor_fixture(command=0.2)
        self.assertEqual(node.monitor(goal, 10, 10), ("failure", "stuck"))
        node, goal, _ = self.monitor_fixture(command=0.0)
        self.assertEqual(node.monitor(goal, 10, 10), ("error", "interrupted"))
        node, goal, _ = self.monitor_fixture(command=0.2, at_goal_xy=True)
        self.assertEqual(node.monitor(goal, 10, 10), ("success", "goal_reached"))

    def test_each_planner_completes_by_xy_without_waiting_for_yaw_or_action(self):
        for planner in ("psdf", "teb", "rda"):
            with self.subTest(planner=planner):
                node, goal, clock = self.monitor_fixture(planner=planner, at_goal_xy=True)
                # The pose differs in yaw by 1 radian and move_base stays ACTIVE.
                self.assertGreater(1.0, node.limits["goal_yaw_tolerance"])
                self.assertEqual(node.monitor(goal, 10, 10), ("success", "goal_reached"))
                self.assertEqual(clock.action, 1)
                self.assertEqual(clock.steps, 0, "XY arrival must not wait for another poll")

    def test_xy_success_includes_radial_boundary_but_excludes_points_outside(self):
        # Binary-exact fixture radii avoid coordinate rounding at the boundary.
        # They are independent of the user's configured production radius.
        for radius in (0.25, 0.625):
            for point, reached in (((radius, 0.0), True),
                                   ((radius + 1e-12, 0.0), False),
                                   ((radius, radius), False)):
                with self.subTest(radius=radius, point=point):
                    node, _, clock = self.monitor_fixture(command=0.0)
                    node.limits["goal_xy_tolerance"] = radius
                    node.limits["navigation_timeout_sec"] = 1.0
                    goal = dict(x=0.0, y=0.0, yaw=0.0)
                    node.pose_snapshot = lambda: ((*point, math.pi), clock.now, clock.now)
                    expected = (("success", "goal_reached") if reached
                                else ("failure", "navigation_timeout"))
                    self.assertEqual(node.monitor(goal, 10, 10), expected)
                    self.assertEqual(clock.steps, 0)

    def test_xy_completion_rejects_pose_from_before_goal_dispatch(self):
        node, goal, clock = self.monitor_fixture(command=0.0)
        node.limits["navigation_timeout_sec"] = 1.0
        node.pose_snapshot = lambda: ((goal["x"], goal["y"], math.pi), 9.0, 9.0)
        self.assertEqual(node.monitor(goal, 10, 10), ("failure", "navigation_timeout"))
        self.assertEqual(clock.action, 1)
        self.assertEqual(clock.steps, 0)

    def test_xy_completion_precedes_timeout_and_stuck_checks(self):
        node, goal, clock = self.monitor_fixture(at_goal_xy=True)
        node.limits["navigation_timeout_sec"] = 1.0

        def check_stuck(*args):
            self.fail("A robot inside the goal radius must finish before checking stuck")

        node.monitor.__globals__["ProgressWindow"] = lambda *args: Namespace(update=check_stuck)
        self.assertEqual(node.monitor(goal, 10, 10), ("success", "goal_reached"))
        self.assertEqual(clock.steps, 0)

    def test_monitor_requires_fresh_scan_and_active_converted_obstacles(self):
        node, goal, _ = self.monitor_fixture()
        node.scan_received = 0
        self.assertEqual(node.monitor(goal, 10, 10), ("error", "laser_scan_stale"))
        node, goal, _ = self.monitor_fixture()
        node.obstacles_received["rda"] = 0
        self.assertEqual(node.monitor(goal, 10, 10), ("error", "converted_obstacles_stale"))
        node, goal, _ = self.monitor_fixture(planner="psdf")
        node.obstacles_received = {"teb": 0, "rda": 0}
        self.assertEqual(node.monitor(goal, 10, 10), ("failure", "stuck"))

    def test_empty_observations_are_fresh_but_repeated_scan_stamps_are_not(self):
        clock = Namespace(now=10.0)
        cls = runner_class(time=Namespace(monotonic=lambda: clock.now))
        node = cls.__new__(cls)
        node.line_received = node.scan_received = 0.0
        node.scan_stamp, node.obstacles_received = None, {"teb": 0.0, "rda": 0.0}
        node.line_callback(Namespace(line_segments=[]))
        node.obstacle_callback(Namespace(obstacles=[]), "rda")
        self.assertEqual(node.line_received, 10.0)
        self.assertEqual(node.obstacles_received["rda"], 10.0)
        scan = Namespace(header=Namespace(stamp=Namespace(to_sec=lambda: 5.0)))
        node.scan_callback(scan)
        self.assertEqual(node.scan_received, 10.0)
        clock.now = 20.0
        node.scan_callback(scan)
        self.assertEqual(node.scan_received, 10.0)
        scan.header.stamp = Namespace(to_sec=lambda: 6.0)
        node.scan_callback(scan)
        self.assertEqual(node.scan_received, 20.0)

    def test_stop_navigation_closes_gate_and_child_when_goal_cancel_fails(self):
        events = []
        cls = runner_class(rosnode=Namespace(get_node_names=lambda: []), Twist=lambda: "zero")
        node = cls.__new__(cls)
        node.limits = self.config["limits"]
        node.close_gate = lambda: events.append("close_gate")
        node.child = Namespace(shutdown=lambda: events.append("shutdown_child"))
        node.shutdown_child = lambda child: child.shutdown()
        node.velocity_pub = Namespace(publish=lambda message: events.append(message))

        def cancel():
            events.append("cancel_goal")
            raise RuntimeError("cancel transport failed")

        node.client = Namespace(cancel_all_goals=cancel)
        with self.assertRaisesRegex(RuntimeError, "cancel transport"):
            node.stop_navigation()
        self.assertEqual(events, ["close_gate", "cancel_goal", "shutdown_child", "zero"])
        self.assertIsNone(node.client)
        self.assertIsNone(node.child)

    def test_ros_parameter_loader_uses_dataclass_factory_defaults(self):
        tree = ast.parse((ROOT / "src/psdf_ros/core/ros_params.py").read_text())
        tree.body = [n for n in tree.body if not (
            isinstance(n, ast.Import) and any(a.name == "rospy" for a in n.names))]
        configured = {"~Q": [10.0, 10.0, 1.0], "~R": [1.0, 1.0]}
        namespace = {"rospy": Namespace(get_param=lambda name, default=None: configured.get(name, default))}
        exec(compile(tree, "ros_params.py", "exec"), namespace)
        params = namespace["PsdfRosParams"].from_ros()
        self.assertEqual(params.Q, configured["~Q"])
        self.assertEqual(params.R, configured["~R"])


if __name__ == "__main__":
    unittest.main()
