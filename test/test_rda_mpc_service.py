#!/usr/bin/env python3
"""RDA service contracts using real preprocessing/MPC and fake ROS/solver I/O.

Run with ``python3 -m unittest discover -s test -p test_rda_mpc_service.py``.
The local rda_ros and RDA-planner checkouts are optional; set RDA_ROS_SOURCE
and RDA_PLANNER_SOURCE to their directory or source file when elsewhere.
These tests do not exercise ROS transport, numerical optimization, or Gazebo.
"""

import ast
import copy
import math
import os
import sys
import threading
import time
import unittest
from collections import namedtuple
from pathlib import Path as FilePath
from types import SimpleNamespace as Namespace
from unittest.mock import patch

import numpy as np
import yaml


ROOT = FilePath(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psdf_ros.core.worker_pool import stop_worker_pool  # noqa: E402


def find_source(variable, candidates, relative):
    """Find an optional external checkout without importing ROS or the solver."""
    override = os.environ.get(variable)
    paths = [FilePath(override).expanduser()] if override else candidates
    for candidate in paths:
        source = candidate / relative if candidate.is_dir() else candidate
        if source.is_file():
            return source
    return None


CORE_SOURCE = find_source("RDA_ROS_SOURCE", [ROOT.parent / "rda_ros"], "src/rda_core.py")
MPC_SOURCE = find_source("RDA_PLANNER_SOURCE", [
    ROOT.parent / "RDA-planner",
    FilePath.home() / "projects/RDA-planner",
    *[FilePath(entry) / "RDA_planner/mpc.py" for entry in sys.path if entry],
], "RDA_planner/mpc.py")


def load_class(source, name, namespace):
    """Execute actual class bodies, replacing only their imported boundaries."""
    tree = ast.parse(source.read_text())
    node = next(item for item in tree.body
                if isinstance(item, ast.ClassDef) and item.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


def pose(x=0.0, y=0.0, yaw=0.0, frame="map"):
    return Namespace(header=Namespace(frame_id=frame, stamp=0), pose=Namespace(
        position=Namespace(x=x, y=y, z=0.0), orientation=Namespace(
            x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))


def path(poses=None, frame="map"):
    return Namespace(header=Namespace(frame_id=frame, stamp=0), poses=poses or [])


def twist():
    return Namespace(linear=Namespace(x=0.0, y=0.0, z=0.0),
                     angular=Namespace(x=0.0, y=0.0, z=0.0))


def response():
    return Namespace(success=False, cmd_vel=Namespace(
        header=Namespace(frame_id="", stamp=0), twist=twist()))


def obstacle_message(points=None, frame="odom", velocity=(1.0, 0.0)):
    obstacles = []
    if points is not None:
        velocity_twist = twist()
        velocity_twist.linear.x, velocity_twist.linear.y = velocity
        obstacles.append(Namespace(
            polygon=Namespace(points=[Namespace(x=x, y=y, z=0.0) for x, y in points]),
            radius=0.3, velocities=Namespace(twist=velocity_twist)))
    return Namespace(header=Namespace(frame_id=frame, stamp=Namespace(to_sec=lambda: 0.0)),
                     obstacles=obstacles)


class Publisher:
    def __init__(self, topic):
        self.topic, self.messages = topic, []

    def publish(self, message):
        self.messages.append(message)


class SolverBoundary:
    """Replace numerical work while retaining real MPC reference processing."""

    def __init__(self, receding, *args, **kwargs):
        self.receding = receding
        self.prob_su = Namespace(status="optimal")
        self.calls = []

    def iterative_solve(self, state, velocity, refs, speed, obstacles, **kwargs):
        self.calls.append((copy.deepcopy(refs), speed, copy.deepcopy(obstacles)))
        return np.full((2, self.receding), 0.25), {
            "opt_state_list": [state[:, 0:1]], "ref_traj_list": refs,
        }


class Listener:
    def __init__(self):
        self.robot = [0.0, 0.0, 0.0]
        self.translation, self.yaw = [10.0, -4.0, 0.0], math.pi / 2
        self.obstacle_lookups = []
        self.fail_obstacles = False

    def lookupTransform(self, target, source, stamp):
        if source == "base_link":
            return self.robot[:], [0.0, 0.0, 0.0, 1.0]
        self.obstacle_lookups.append((target, source))
        if self.fail_obstacles:
            raise LookupError("obstacle transform unavailable")
        return self.translation[:], [0.0, 0.0, math.sin(self.yaw / 2), math.cos(self.yaw / 2)]


def make_adapter():
    params = yaml.safe_load((ROOT / "config/scout/rda_planner_scout.yaml").read_text())
    params.update(solver_timing_topic="/timing", solver_timing_run_id="test")
    listener, publications, timings = Listener(), [], []

    def publisher(topic, *args, **kwargs):
        result = Publisher(topic)
        publications.append(result)
        return result

    class RosTime:
        def __init__(self, *args):
            pass

        @staticmethod
        def now():
            return Namespace(to_sec=lambda: 123.0)

    ros = Namespace(
        Publisher=publisher, Subscriber=lambda *args: None,
        Service=lambda *args: Namespace(), on_shutdown=lambda callback: None,
        get_param=lambda key, default=None: params.get(key.lstrip("~"), default),
        init_node=lambda *args, **kwargs: None, is_shutdown=lambda: False,
        Time=RosTime, get_rostime=RosTime.now,
        loginfo=lambda *args: None, loginfo_once=lambda *args: None,
        loginfo_throttle=lambda *args: None, logwarn=lambda *args: None,
        logwarn_throttle=lambda *args: None, logerr_throttle=lambda *args: None,
        logerr=lambda *args: None,
    )
    namespace = dict(np=np, copy=copy, math=math, threading=threading,
                     time=time, sys=sys, rospy=ros, Twist=twist, Path=path,
                     stop_worker_pool=stop_worker_pool,
                     PoseStamped=pose, Point=object, ObstacleArrayMsg=object,
                     Marker=object, MarkerArray=object, LaserScan=object,
                     DiagnosticArray=object, PsdfMpc=object, PsdfMpcResponse=response,
                     RDA_solver=SolverBoundary,
                     curve_generator=lambda: Namespace(),
                     robot_tuple=namedtuple("robot", "G h cone_type wheelbase max_speed max_acce dynamics"),
                     rda_obs_tuple=namedtuple("obstacle", "center radius vertex cone_type velocity"),
                     rdaobs=namedtuple("rdaobs", "A b cone_type center vertex"),
                     tf=Namespace(TransformListener=lambda: listener,
                                  LookupException=LookupError, ConnectivityException=LookupError,
                                  ExtrapolationException=LookupError),
                     publish_solver_timing=lambda *args: timings.append(args))
    namespace.update({name: getattr(math, name)
                      for name in ("inf", "sqrt", "pi", "sin", "cos", "tan", "atan2")})
    load_class(MPC_SOURCE, "MPC", namespace)
    load_class(CORE_SOURCE, "rda_core", namespace)
    adapter_class = load_class(ROOT / "scripts/scout/rda_mpc_service.py",
                               "RdaMpcService", namespace)
    adapter = adapter_class()
    return adapter, listener, publications, timings


@unittest.skipUnless(CORE_SOURCE and MPC_SOURCE,
                     "local RDA sources absent; set RDA_ROS_SOURCE and RDA_PLANNER_SOURCE")
class RdaServiceContracts(unittest.TestCase):
    def setUp(self):
        self.node, self.listener, self.publications, self.timings = make_adapter()

    def long_path(self):
        return path([pose(index * 0.05, yaw=0.01 * index) for index in range(201)])

    def request(self, reference=None):
        self.node.obstacle_callback(obstacle_message(frame="map"))
        return Namespace(current_pose=pose(*self.listener.robot),
                         reference_path=reference or self.long_path())

    def test_reverse_mode_uses_explicit_forward_gear_and_original_speed(self):
        curved = path([pose(index * 0.05, (index * 0.05) ** 2 * 0.02)
                       for index in range(201)])
        speed = self.node.update_reference(curved)
        self.assertEqual(len(self.node.rda_opt.curve_list), 1)
        self.assertTrue(all(point.shape == (4, 1) for point in self.node.ref_path_list))
        self.assertTrue(all(point[3, 0] == 1.0 for point in self.node.ref_path_list))
        velocity, _ = self.node.rda_opt.control(self.node.robot_state, speed, [])
        self.assertEqual(self.node.rda_opt.rda.calls[-1][1], self.node.ref_speed)
        self.assertGreater(velocity[0, 0], 0)

    def test_repeated_global_paths_follow_robot_progress(self):
        for robot_x in (3.0, 6.0, 6.0):
            self.listener.robot[0] = robot_x
            self.node.robot_state[0, 0] = robot_x
            self.node.update_reference(self.long_path())
            first_x = self.node.ref_path_list[0][0, 0]
            self.assertGreaterEqual(first_x, robot_x)
            self.assertLess(first_x, robot_x + 0.5)
            self.assertEqual(len(self.node.rda_opt.curve_list), 1)

    def test_reference_keeps_endpoint_yaw_and_aligns_at_current_position(self):
        goal = pose(1.0, 0.0, 1.2)
        self.node.update_reference(path([pose(), goal]))
        self.assertAlmostEqual(self.node.ref_path_list[-1][2, 0], 1.2)
        self.listener.robot[0] = 0.99
        self.node.robot_state = np.array([0.99, 0.0, 0.0]).reshape(3, 1)
        speed = self.node.update_reference(path([goal]))
        self.assertEqual(speed, 0.0)
        for point in self.node.ref_path_list:
            np.testing.assert_allclose(point[:3, 0], [0.99, 0.0, 1.2])
        _, info = self.node.rda_opt.control(self.node.robot_state, speed, [])
        self.assertFalse(info["arrive"], "MPC must allow final yaw alignment")

    def test_obstacles_transform_polygon_velocity_and_circle_exactly_once(self):
        for points in ([(1.0, 2.0)], [(1.0, 2.0), (2.0, 2.0), (2.0, 3.0)]):
            with self.subTest(points=points):
                message = obstacle_message(points)
                original = copy.deepcopy(message)
                before = len(self.listener.obstacle_lookups)
                self.node.obstacle_callback(message)
                self.assertEqual(len(self.listener.obstacle_lookups), before)
                converted = self.node.request_obstacles()
                self.assertEqual(len(self.listener.obstacle_lookups), before + 1)
                expected = np.array([[10 - y, -4 + x] for x, y in points]).T
                actual = converted[0].center if len(points) == 1 else converted[0].vertex
                np.testing.assert_allclose(actual, expected, atol=1e-12)
                np.testing.assert_allclose(converted[0].velocity[:, 0], [0, 1], atol=1e-12)
                self.assertEqual(message, original, "cached input must remain in source frame")
                self.listener.translation[0] += 1.0
                converted = self.node.request_obstacles()
                expected[0, :] += 1.0
                actual = converted[0].center if len(points) == 1 else converted[0].vertex
                np.testing.assert_allclose(actual, expected, atol=1e-12)
                self.listener.translation[0] -= 1.0

    def test_empty_obstacle_update_clears_old_obstacles(self):
        self.node.obstacle_callback(obstacle_message([(1, 2)], frame="map"))
        self.assertEqual(len(self.node.request_obstacles()), 1)
        self.node.obstacle_callback(obstacle_message(frame="map"))
        self.assertEqual(self.node.request_obstacles(), [])
        self.assertEqual(self.node.obstacle_list, [])

    def test_missing_and_stale_obstacles_fail_closed(self):
        with self.assertRaises(RuntimeError):
            self.node.request_obstacles()
        with patch.object(time, "monotonic", return_value=100.0):
            self.node.obstacle_callback(obstacle_message(frame="map"))
        with patch.object(time, "monotonic", return_value=200.0):
            with self.assertRaises(RuntimeError):
                self.node.request_obstacles()

    def test_unavailable_obstacle_tf_returns_failed_zero_command(self):
        request = self.request()
        self.node.obstacle_callback(obstacle_message([(1, 2)]))
        self.listener.fail_obstacles = True
        result = self.node.handle_request(request)
        self.assertFalse(result.success)
        self.assertEqual(result.cmd_vel.twist.linear.x, 0.0)
        self.assertEqual(result.cmd_vel.twist.angular.z, 0.0)
        self.assertEqual(self.node.rda_opt.rda.calls, [])

    def test_recently_received_old_obstacle_timestamp_is_still_rejected(self):
        message = obstacle_message(frame="map")
        message.header.stamp = Namespace(to_sec=lambda: 1.0)
        self.node.obstacle_callback(message)
        with self.assertRaisesRegex(RuntimeError, "timestamp"):
            self.node.request_obstacles()

    def test_failed_solver_status_does_not_return_warm_start_command(self):
        for status in (None, "infeasible", "unbounded", "solver_error"):
            with self.subTest(status=status):
                self.node.rda_opt.rda.prob_su.status = status
                result = self.node.handle_request(self.request())
                self.assertFalse(result.success)
                self.assertEqual(result.cmd_vel.twist.linear.x, 0.0)
                self.assertEqual(result.cmd_vel.twist.angular.z, 0.0)
                self.assertFalse(self.timings[-1][4])

    def test_invalid_velocity_shapes_and_nonfinite_values_fail(self):
        for velocity in (None, np.array([0.2, 0.1]), np.ones((2, 2)),
                         np.array([[float("nan")], [0.1]]),
                         np.array([[0.1], [float("inf")]])):
            with self.subTest(velocity=velocity):
                self.node.rda_opt.control = lambda *args: (velocity, {})
                result = self.node.handle_request(self.request())
                self.assertFalse(result.success)
                self.assertEqual(result.cmd_vel.twist.linear.x, 0.0)
                self.assertFalse(self.timings[-1][4])


    def test_visualization_failure_preserves_valid_command_without_publishing_velocity(self):
        def broken_publisher(message):
            raise RuntimeError("visualization unavailable")

        self.node.rda_path_pub.publish = broken_publisher
        self.node.rda_opt.rda.prob_su.status = "optimal_inaccurate"
        result = self.node.handle_request(self.request())
        self.assertTrue(result.success)
        self.assertGreater(result.cmd_vel.twist.linear.x, 0.0)
        self.assertTrue(self.timings[-1][4])
        for publisher in self.publications:
            if "cmd_vel" in publisher.topic:
                self.assertEqual(publisher.messages, [])

    def test_solver_command_passes_through_without_collision_postcheck(self):
        request = self.request()
        self.node.obstacle_callback(obstacle_message(
            [(0.499, -2), (0.501, -2), (0.501, 2), (0.499, 2)],
            frame="map", velocity=(0, 0)))
        velocity = np.array([[0.6], [0.0]])
        info = {"opt_state_list": [np.array([[0.06 * i], [0.0], [0.0]])
                                    for i in range(16)]}
        self.node.rda_opt.control = lambda *args: (velocity, info)
        result = self.node.handle_request(request)
        self.assertTrue(result.success)
        self.assertEqual(result.cmd_vel.twist.linear.x, velocity[0, 0])
        self.assertEqual(result.cmd_vel.twist.angular.z, velocity[1, 0])
        self.assertTrue(self.timings[-1][4])

    def test_service_leaves_obstacle_selection_to_rda(self):
        request = self.request()
        message = obstacle_message(
            [(2, -0.01), (2.01, -0.01), (2.01, 0.01), (2, 0.01)],
            frame="map", velocity=(0, 0))
        message.obstacles += obstacle_message(
            [(0.499, -10), (0.501, -10), (0.501, 10), (0.499, 10)],
            frame="map", velocity=(0, 0)).obstacles
        self.node.obstacle_callback(message)
        self.node.max_obstacle_num = 1
        result = self.node.handle_request(request)
        self.assertTrue(result.success)
        converted = self.node.rda_opt.rda.calls[-1][2]
        # Native MPC sees both inputs and uses its own vertex-distance order;
        # the service must not select one by a separate footprint-distance rule.
        self.assertEqual(len(converted), 2)
        self.assertGreater(converted[0].vertex[0].min(), 1)

    def test_shutdown_releases_worker_pool_once(self):
        calls = []
        solver_module = Namespace(pool=Namespace(
            _pool=[], terminate=lambda: calls.append("terminate"),
            join=lambda: calls.append("join")))
        with patch.dict(sys.modules, {"RDA_planner.rda_solver": solver_module}):
            self.node.shutdown_optimizer()
            self.node.shutdown_optimizer()
        self.assertEqual(calls, ["terminate", "join"])
        self.assertIsNone(solver_module.pool)

    def test_shutdown_rejects_requests_without_waiting_for_inflight_solve(self):
        request = self.request()
        self.node.solve_lock.acquire()
        try:
            with patch.dict(sys.modules, {"RDA_planner.rda_solver": Namespace(pool=None)}):
                self.node.shutdown_optimizer()
            response = self.node.handle_request(request)
        finally:
            self.node.solve_lock.release()
        self.assertFalse(response.success)
        self.assertEqual(response.cmd_vel.twist.linear.x, 0.0)
        self.assertEqual(self.node.rda_opt.rda.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
