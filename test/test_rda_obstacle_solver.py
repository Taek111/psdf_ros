#!/usr/bin/env python3
"""Optional numerical RDA obstacle regression without ROS or Gazebo.

Run ``python3.8 -m unittest discover -s test -p test_rda_obstacle_solver.py -v``.
Requires the actual RDA-planner checkout, CVXPY, ECOS, and pathos. Set
RDA_PLANNER_SOURCE when the checkout is outside the usual locations. Missing
optional dependencies skip these tests. The fixture deliberately holds the
2026-09-17 tuning values fixed instead of following later YAML edits.

Set RDA_SOLVER_AUDIT_JSON to a file path to retain numerical diagnostics.
The service contract checks that finite, successful optimizer commands pass
through without modification;
it does not enforce obstacle avoidance or require any collision to occur.
"""

import json
import os
import sys
import time
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MPC = None
RDA_MODULE = None
DEPENDENCY_ERROR = ""


def find_planner_source():
    """Locate an optional external checkout without importing ROS."""
    override = os.environ.get("RDA_PLANNER_SOURCE")
    candidates = ([Path(override).expanduser()] if override else [
        ROOT.parent / "RDA-planner",
        Path.home() / "projects/RDA-planner",
        *[Path(entry) / "RDA_planner/mpc.py" for entry in sys.path if entry],
    ])
    for candidate in candidates:
        source = candidate / "RDA_planner/mpc.py" if candidate.is_dir() else candidate
        if source.is_file():
            return source
    return None


try:
    import numpy as np
    import cvxpy as cp
    import pathos  # noqa: F401 - required by the actual solver

    source = find_planner_source()
    if source is None:
        raise ImportError("RDA-planner checkout absent; set RDA_PLANNER_SOURCE")
    if "ECOS" not in cp.installed_solvers():
        raise ImportError("ECOS is not installed")
    sys.path.insert(0, str(source.parents[1]))
    from RDA_planner.mpc import MPC
    from RDA_planner import rda_solver as RDA_MODULE
except ImportError as exc:
    DEPENDENCY_ERROR = str(exc)
    MPC = None

Robot = namedtuple("Robot", "G h cone_type wheelbase max_speed max_acce dynamics")
Obstacle = namedtuple("Obstacle", "center radius vertex cone_type velocity")


def rectangle(x_min, x_max, y_min, y_max):
    """Return a counterclockwise 2-by-4 rectangle."""
    return np.array([[x_min, x_max, x_max, x_min],
                     [y_min, y_min, y_max, y_max]], dtype=float)


def halfspaces(vertices):
    """Match rda_core.generate_Gh, including its unnormalized edge normals."""
    edges = np.roll(vertices, -1, axis=1) - vertices
    matrix = np.column_stack((edges[1], -edges[0]))
    bounds = np.sum(matrix * vertices.T, axis=1).reshape(-1, 1)
    return matrix, bounds


def shutdown_pool():
    """Release numerical workers even when an assertion or setup fails."""
    if RDA_MODULE is not None and RDA_MODULE.pool is not None:
        pool = RDA_MODULE.pool
        RDA_MODULE.pool = None
        pool.terminate()
        pool.join()


def make_mpc():
    """Use the service's robot size and the current audit's explicit tuning."""
    footprint = rectangle(-0.31, 0.31, -0.34, 0.34)
    matrix, bounds = halfspaces(footprint)
    robot = Robot(matrix, bounds, "Rpositive", 0.0,
                  [0.6, 1.0], [0.5, 1.0], "diff")
    # The local core crops the nearest five Navfn points, then resamples 30
    # points over ref_speed * sample_time * 2 * receding = 2.4 metres.
    reference = [np.array([[x], [0.0], [0.0], [1.0]])
                 for x in np.linspace(0.25, 2.65, 30)]
    controller = MPC(
        robot, reference, receding=15, sample_time=0.1, iter_num=4,
        enable_reverse=True, max_edge_num=4, max_obs_num=20, process_num=4,
        accelerated=True, iter_threshold=0.1, slack_gain=3,
        max_sd=0.05, min_sd=0.001, ws=10.0, wu=5.0, ro1=200, ro2=1.0,
        time_print=False,
    )
    return controller, footprint


@unittest.skipUnless(MPC is not None, "optional numerical dependencies: " + DEPENDENCY_ERROR)
class RdaNumericalObstacleContracts(unittest.TestCase):
    """Exercise real optimizer output separately from the mocked ROS tests."""

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(shutdown_pool)
        cls.controller, cls.footprint = make_mpc()
        cls.state = np.zeros((3, 1))
        # Exactly the converter's 1 mm half-width around a detected line.
        cls.wall = Obstacle(None, None, rectangle(0.499, 0.501, -2.0, 2.0),
                            "Rpositive", np.zeros((2, 1)))
        cls.results = {}
        for name, obstacles in (("free", []), ("thin_wall", [cls.wall])):
            started = time.perf_counter()
            velocity, info = cls.controller.control(cls.state, 0.8, obstacles)
            cls.results[name] = {
                "velocity": velocity.copy(),
                "states": [state.copy() for state in info["opt_state_list"]],
                "status": cls.controller.rda.prob_su.status,
                "resi_dual": float(info["resi_dual"]),
                "resi_pri": float(info["resi_pri"]),
                "seconds": time.perf_counter() - started,
            }
        cls.evidence = {name: {
            "velocity": result["velocity"][:, 0].tolist(),
            "status": result["status"],
            "resi_dual": result["resi_dual"],
            "resi_pri": result["resi_pri"],
            "seconds": result["seconds"],
        } for name, result in cls.results.items()}
        print("RDA numerical obstacle audit: " + json.dumps(cls.evidence, sort_keys=True))
        output = os.environ.get("RDA_SOLVER_AUDIT_JSON")
        if output:
            Path(output).write_text(json.dumps(cls.evidence, indent=2) + "\n")

    def test_real_solver_receives_nonempty_wall_halfspaces(self):
        solver = self.controller.rda
        expected_a, expected_b = halfspaces(self.wall.vertex)
        self.assertEqual(solver.max_obs_num, 20)
        self.assertEqual(solver.process_num, 4)
        self.assertEqual(solver.obstacle_num, 20)
        for obstacle in solver.para_obstacle_list:
            np.testing.assert_allclose(obstacle["A"][1].value, expected_a)
            np.testing.assert_allclose(obstacle["b"][1].value, expected_b)
            np.testing.assert_allclose(obstacle["cone_type"].value, [1, 0])
        center = np.mean(self.wall.vertex, axis=1, keepdims=True)
        self.assertTrue(np.all(expected_a @ center <= expected_b + 1e-10))
        self.assertGreater(np.linalg.norm(expected_a), 0.0)

    def test_numerical_fixture_is_finite_and_bounded(self):
        for result in self.results.values():
            with self.subTest(status=result["status"]):
                self.assertIn(result["status"], ("optimal", "optimal_inaccurate"))
                self.assertEqual(result["velocity"].shape, (2, 1))
                self.assertTrue(np.isfinite(result["velocity"]).all())
                self.assertEqual(len(result["states"]), 16)
                self.assertTrue(np.isfinite(np.hstack(result["states"])).all())
                # Includes initial ECOS problem compilation; not a control-rate
                # promise. Keep this optional offline fixture's work bounded.
                self.assertLess(result["seconds"], 30.0)

    def test_service_passes_through_successful_optimizer_commands(self):
        from test_rda_mpc_service import (CORE_SOURCE, make_adapter,
                                          obstacle_message, path, pose)
        if CORE_SOURCE is None:
            self.skipTest("local rda_ros source absent; set RDA_ROS_SOURCE")
        node, _, _, _ = make_adapter()
        node.rda_opt = self.controller
        node.robot_info_tuple = self.controller.car_tuple
        node.receding, node.sample_time, node.ref_speed = 15, 0.1, 0.8
        node.max_obstacle_num, node.max_edge_num, node.min_sd = 20, 4, 0.001
        node.enable_reverse = True
        reference = path([pose(index * 0.05) for index in range(101)])
        request = SimpleNamespace(current_pose=pose(), reference_path=reference)
        actual_control = self.controller.control
        captured = []

        def solve(*args, **kwargs):
            velocity, info = actual_control(*args, **kwargs)
            captured.append((velocity.copy(), info, self.controller.rda.prob_su.status))
            return velocity, info

        with patch.object(self.controller, "control", side_effect=solve):
            node.obstacle_callback(obstacle_message(frame="map", velocity=(0.0, 0.0)))
            free_response = node.handle_request(request)
            self.assertEqual(len(captured), 1)

            node.obstacle_callback(obstacle_message(
                points=self.wall.vertex.T.tolist(), frame="map", velocity=(0.0, 0.0)))
            wall_response = node.handle_request(request)
            self.assertEqual(len(captured), 2,
                             "the service must actually invoke the numerical solver")
            for name, response, result in zip(
                    ("free", "thin_wall"), (free_response, wall_response), captured):
                with self.subTest(obstacles=name):
                    velocity, _, status = result
                    self.assertIn(status, ("optimal", "optimal_inaccurate"))
                    self.assertTrue(np.isfinite(velocity).all())
                    self.assertTrue(response.success)
                    self.assertEqual(response.cmd_vel.twist.linear.x, velocity[0, 0])
                    self.assertEqual(response.cmd_vel.twist.angular.z, velocity[1, 0])
            self.evidence["service"] = {
                "free_success": free_response.success,
                "wall_success": wall_response.success,
                "raw_wall_velocity": captured[-1][0][:, 0].tolist(),
                "returned_wall_velocity": [wall_response.cmd_vel.twist.linear.x,
                                           wall_response.cmd_vel.twist.angular.z],
            }
            print("RDA service numerical audit: " + json.dumps(self.evidence["service"]))
            output = os.environ.get("RDA_SOLVER_AUDIT_JSON")
            if output:
                Path(output).write_text(json.dumps(self.evidence, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
