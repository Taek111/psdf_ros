#!/usr/bin/env python3
"""Exercise model replacement and failure handling without a running simulator."""

import ast
import math
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as Namespace
from unittest.mock import Mock, patch

import yaml


ROOT = Path(__file__).resolve().parents[1]


def twist():
    return Namespace(linear=Namespace(x=0.0, y=0.0, z=0.0),
                     angular=Namespace(x=0.0, y=0.0, z=0.0))


def make_pose(x=0.0, y=0.0, z=0.01, yaw=0.0):
    return Namespace(position=Namespace(x=x, y=y, z=z),
                     orientation=Namespace(x=0.0, y=0.0,
                                           z=math.sin(yaw / 2), w=math.cos(yaw / 2)))


def reset_namespace(ros, clock=time):
    """Execute actual reset orchestration and utilities at fake ROS boundaries."""
    tree = ast.parse((ROOT / "src/psdf_ros/core/experiment_reset.py").read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    scope = dict(rospy=ros, math=math, threading=threading, time=clock, Twist=twist,
                 SetModelStateRequest=lambda: Namespace(model_state=Namespace(pose=make_pose())),
                 PoseWithCovarianceStamped=lambda: Namespace(header=Namespace(), pose=Namespace()),
                 quaternion_from_euler=lambda roll, pitch, yaw: (0, 0, math.sin(yaw / 2), math.cos(yaw / 2)),
                 pose_close=lambda actual, target, position, angle: (
                     math.hypot(actual[0] - target["x"], actual[1] - target["y"]) <= position
                     and abs(math.atan2(math.sin(actual[2] - target["yaw"]),
                                        math.cos(actual[2] - target["yaw"]))) <= angle))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "experiment_reset.py", "exec"), scope)
    return scope


def respawner_class(ros):
    """Inject ROS service boundaries into the actual orchestration class."""
    tree = ast.parse((ROOT / "scripts/scout/respawn_scout.py").read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    utility = reset_namespace(ros)
    scope = dict(rospy=ros, math=math, time=time, ET=ET,
                 wall_service_call=utility["wall_service_call"],
                 pose_matches=utility["pose_matches"],
                 ListControllers=object, GetWorldProperties=object, Odometry=object,
                 LoadController=object, SwitchController=object,
                 DeleteModel=object, SpawnModel=object, GetPhysicsProperties=object,
                 Empty=object, SetModelState=object, GetModelState=object,
                 ModelState=Namespace, Twist=twist, Pose=make_pose)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "respawn_scout.py", "exec"), scope)
    return scope["ScoutRespawner"]


class ScoutRespawnTests(unittest.TestCase):
    def setUp(self):
        self.ros = Namespace(is_shutdown=lambda: False, loginfo=Mock(), logerr=Mock(), Duration=float,
                             Time=Namespace(now=lambda: Namespace(to_sec=lambda: 10.0)))
        cls = respawner_class(self.ros)
        self.node = cls.__new__(cls)
        self.node.model_name = "scout"
        self.node.mode = "respawn"
        self.node.cmd_vel_topic = "/cmd_vel"
        self.node.robot_namespace = "/"
        self.node.odom_topic = "/odom"
        self.node.odom = None
        self.node.description = "<robot name='scout'/>"
        self.node.pose = Namespace(position=Namespace(x=2.0, y=3.0, z=0.01),
                                   orientation=Namespace(x=0.0, y=0.0, z=0.0, w=1.0))
        self.node.timeout = 0.1
        self.node.reset_amcl = False
        self.node.controllers = ["scout_state_controller", "scout_motor_fr_controller"]
        self.events = []
        self.present = True
        self.node.world = lambda: Namespace(success=True, model_names=["scout"] if self.present else [])
        self.node.delete = Mock(side_effect=self.delete)
        self.node.spawn = Mock(side_effect=self.spawn)
        self.node.service = lambda name, kind: {
            "/gazebo/delete_model": self.node.delete,
            "/gazebo/spawn_urdf_model": self.node.spawn,
            "/gazebo/get_physics_properties": lambda: Namespace(success=True, pause=False),
        }[name]
        self.node.restore_controllers = Mock(side_effect=lambda: self.events.append("controllers"))
        self.node.publish_initial_pose = Mock(side_effect=lambda: self.events.append("amcl"))
        self.node.stop_robot = Mock(side_effect=lambda: self.events.append("stop"))
        self.node.wait_ready = Mock(side_effect=lambda *args: self.events.append("ready"))

    def delete(self, name):
        self.events.append("delete")
        self.present = False
        return Namespace(success=True)

    def spawn(self, **request):
        self.assertFalse(self.present)
        self.events.append("spawn")
        self.present = True
        return Namespace(success=True)

    def test_replace_and_restore_at_requested_world_pose(self):
        self.node.reset_amcl = True
        self.node.run()
        self.assertEqual(self.events, ["stop", "delete", "spawn", "controllers", "ready", "amcl"])
        self.node.spawn.assert_called_once_with(
            model_name="scout", model_xml=self.node.description,
            robot_namespace="/", initial_pose=self.node.pose, reference_frame="world")

    def test_absent_robot_is_spawned_without_deletion(self):
        self.node.mode = "reset"
        self.present = False
        self.node.run()
        self.node.delete.assert_not_called()
        self.assertEqual(self.events, ["spawn", "controllers", "ready"])

    def test_failed_deletion_never_spawns_duplicate_robot(self):
        self.node.delete.side_effect = None
        self.node.delete.return_value = Namespace(success=False, status_message="delete failed")
        with self.assertRaisesRegex(RuntimeError, "delete failed"):
            self.node.run()
        self.node.spawn.assert_not_called()

    def test_failed_query_is_not_treated_as_missing_robot(self):
        self.node.world = lambda: Namespace(success=False, status_message="query failed")
        with self.assertRaisesRegex(RuntimeError, "query failed"):
            self.node.run()
        self.node.delete.assert_not_called()
        self.node.spawn.assert_not_called()

    def test_failed_spawn_does_not_start_controllers(self):
        self.node.spawn.side_effect = None
        self.node.spawn.return_value = Namespace(success=False, status_message="invalid model")
        with self.assertRaisesRegex(RuntimeError, "invalid model"):
            self.node.run()
        self.node.restore_controllers.assert_not_called()

    def test_delete_must_be_observed_before_spawn(self):
        self.node.delete.side_effect = lambda name: Namespace(success=True)
        with patch.object(time, "monotonic", side_effect=[0.0, 1.0]):
            with self.assertRaisesRegex(RuntimeError, "model deletion"):
                self.node.run()
        self.node.spawn.assert_not_called()

    def test_controllers_reload_in_robot_namespace(self):
        load = Mock(return_value=Namespace(ok=True))
        switch = Mock(return_value=Namespace(ok=True))
        listing = Mock(side_effect=[Namespace(controller=[]), Namespace(controller=[
            Namespace(name=name, state="running") for name in self.node.controllers])])
        self.node.robot_namespace = "/robot/"
        self.node.service = Mock(side_effect=[listing, load, switch])
        type(self.node).restore_controllers(self.node)
        self.assertEqual([call.args[0] for call in self.node.service.call_args_list],
                         ["/robot/controller_manager/list_controllers",
                          "/robot/controller_manager/load_controller",
                          "/robot/controller_manager/switch_controller"])
        self.assertEqual([call.args[0] for call in load.call_args_list], self.node.controllers)
        self.assertEqual(switch.call_args.kwargs["start_controllers"], self.node.controllers)
        self.assertEqual(switch.call_args.kwargs["strictness"], 2)

    def test_controller_load_failure_aborts_switch(self):
        load = Mock(return_value=Namespace(ok=False))
        switch = Mock()
        listing = Mock(return_value=Namespace(controller=[]))
        self.node.service = Mock(side_effect=[listing, load, switch])
        with self.assertRaisesRegex(RuntimeError, "Failed to reload"):
            type(self.node).restore_controllers(self.node)
        switch.assert_not_called()

    def test_already_running_controllers_are_not_loaded_or_switched_again(self):
        listing = Mock(return_value=Namespace(controller=[
            Namespace(name=name, state="running") for name in self.node.controllers]))
        load, switch = Mock(), Mock()
        self.node.service = Mock(side_effect=[listing, load, switch])
        type(self.node).restore_controllers(self.node)
        load.assert_not_called()
        switch.assert_not_called()

    def test_switch_success_requires_controllers_to_report_running(self):
        listing = Mock(return_value=Namespace(controller=[
            Namespace(name=name, state="stopped") for name in self.node.controllers]))
        self.node.timeout = 0.001
        self.node.service = Mock(side_effect=[listing, Mock(), Mock(return_value=Namespace(ok=True))])
        with patch.object(time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "controllers to report running"):
                type(self.node).restore_controllers(self.node)

    def test_paused_world_rejects_replacement_before_deletion(self):
        old_service = self.node.service
        self.node.service = lambda name, kind: (
            (lambda: Namespace(success=True, pause=True))
            if name.endswith("get_physics_properties") else old_service(name, kind))
        with self.assertRaisesRegex(RuntimeError, "physics is paused"):
            self.node.run()
        self.node.delete.assert_not_called()
        self.node.spawn.assert_not_called()

    def test_readiness_rejects_old_odom_even_with_a_new_connection(self):
        self.node.timeout = 0.001
        publisher = Namespace(publish=Mock(), get_num_connections=lambda: 1)
        self.ros.Publisher = Mock(return_value=publisher)
        self.node.odom = (9.0, time.monotonic())
        with patch.object(time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "fresh post-reset /odom"):
                type(self.node).wait_ready(self.node, 9.5, 0.0)

    def test_namespace_defaults_apply_to_odom_and_cmd_vel(self):
        params = {"~robot_namespace": "fleet/scout/", "/robot_description": "<robot name='scout'/>"}
        self.ros.get_param = lambda key, default=None: params.get(key, default)
        self.ros.Subscriber = Mock()
        cls = respawner_class(self.ros)
        with patch.object(cls, "service", return_value=Mock()):
            node = cls()
        self.assertEqual(node.robot_namespace, "/fleet/scout")
        self.assertEqual(node.cmd_vel_topic, "/fleet/scout/cmd_vel")
        self.assertEqual(node.odom_topic, "/fleet/scout/odom")

    def test_invalid_urdf_is_rejected_before_contacting_gazebo(self):
        params = {"/robot_description": "<sdf/>"}
        self.ros.get_param = lambda key, default=None: params.get(key, default)
        self.ros.wait_for_service = Mock()
        with self.assertRaisesRegex(ValueError, "URDF"):
            respawner_class(self.ros)()
        self.ros.wait_for_service.assert_not_called()

    def prepare_pose_reset(self, paused=False, reset_success=True):
        """Expose only nondestructive Gazebo services for default reset tests."""
        self.node.mode = "reset"
        self.node.stop_robot = lambda: type(self.node).stop_robot(self.node)
        self.velocity = Mock()
        self.velocity.get_num_connections.return_value = 1
        self.ros.Publisher = Mock(return_value=self.velocity)
        self.physics = Mock(return_value=Namespace(success=True, pause=paused))
        self.pause = Mock()
        self.unpause = Mock()
        self.set_state = Mock(return_value=Namespace(success=reset_success, status_message="reset error"))
        self.get_state = Mock(return_value=Namespace(success=True, pose=self.node.pose))
        services = dict(get_physics_properties=self.physics, pause_physics=self.pause,
                        unpause_physics=self.unpause, set_model_state=self.set_state,
                        get_model_state=self.get_state)
        self.node.service = lambda name, kind: services[name.rsplit("/", 1)[1]]

    def test_default_reset_keeps_plugins_and_clears_velocity(self):
        self.prepare_pose_reset()
        with patch.object(time, "sleep"):
            self.node.run()
        self.node.delete.assert_not_called()
        self.node.spawn.assert_not_called()
        self.node.restore_controllers.assert_not_called()
        self.pause.assert_called_once()
        self.unpause.assert_called_once()
        state = self.set_state.call_args.args[0]
        self.assertEqual(state.model_name, "scout")
        self.assertEqual(state.reference_frame, "world")
        self.assertIs(state.pose, self.node.pose)
        for vector in (state.twist.linear, state.twist.angular):
            self.assertEqual((vector.x, vector.y, vector.z), (0.0, 0.0, 0.0))
        self.assertGreater(self.velocity.publish.call_count, 0)
        self.assertEqual(self.ros.Publisher.call_args.args[0], "/cmd_vel")

    def test_reset_preserves_already_paused_world(self):
        self.prepare_pose_reset(paused=True)
        with patch.object(time, "sleep"):
            self.node.run()
        self.pause.assert_not_called()
        self.unpause.assert_not_called()
        self.node.wait_ready.assert_not_called()

    def test_reset_failure_unpauses_without_falling_back_to_deletion(self):
        self.prepare_pose_reset(reset_success=False)
        with patch.object(time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "reset error"):
                self.node.run()
        self.unpause.assert_called_once()
        self.node.delete.assert_not_called()
        self.node.spawn.assert_not_called()

    def test_reset_verifies_applied_position(self):
        self.prepare_pose_reset()
        self.get_state.return_value.pose = Namespace(position=Namespace(x=100.0, y=3.0, z=0.01),
                                                    orientation=self.node.pose.orientation)
        with patch.object(time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "did not apply"):
                self.node.run()
        self.unpause.assert_called_once()

    def test_reset_verifies_applied_orientation(self):
        self.prepare_pose_reset()
        self.get_state.return_value.pose = Namespace(position=self.node.pose.position,
                                                    orientation=Namespace(x=0.0, y=0.0, z=1.0, w=0.0))
        with patch.object(time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "did not apply"):
                self.node.run()
        self.unpause.assert_called_once()

    def test_transport_error_names_service_and_is_not_retried(self):
        class ServiceError(Exception):
            pass

        self.ros.ROSException = ServiceError
        self.ros.ServiceException = ServiceError
        self.ros.wait_for_service = Mock()
        proxy = Mock(side_effect=ServiceError("unable to receive data from sender"))
        self.ros.ServiceProxy = Mock(return_value=proxy)
        call = type(self.node).service(self.node, "/gazebo/delete_model", object)
        with self.assertRaisesRegex(RuntimeError, "/gazebo/delete_model.*unable to receive"):
            call("scout")
        proxy.assert_called_once_with("scout")

    def test_service_response_timeout_is_wall_bounded_and_never_retried(self):
        release = threading.Event()
        calls = []

        def stalled():
            calls.append("delete")
            release.wait(1.0)

        bounded = reset_namespace(self.ros)["wall_service_call"]
        started = time.monotonic()
        try:
            with self.assertRaisesRegex(TimeoutError, "no retry issued"):
                bounded(stalled, "/gazebo/delete_model", 0.02)
        finally:
            release.set()
        self.assertLess(time.monotonic() - started, 0.2)
        self.assertEqual(calls, ["delete"])

    def test_all_manual_launches_enable_same_respawn_include(self):
        for planner in ("psdf", "teb", "rda"):
            root = ET.parse(ROOT / ("launch/scout/test_%s.launch" % planner)).getroot()
            arguments = {item.attrib["name"]: item.attrib.get("default") for item in root.findall("arg")}
            self.assertEqual(arguments["respawn_robot"], "true")
            self.assertEqual(arguments["reset_mode"], "reset")
            self.assertEqual(arguments["gazebo_model_name"], "scout")
            self.assertEqual(arguments["spawn_point"], "custom")
            self.assertEqual(arguments["spawn_points_file"],
                             "$(find psdf_ros)/config/scout/experiment_tasks.yaml")
            include = next(item for item in root.findall("include")
                           if item.attrib["file"].endswith("/respawn_scout.launch"))
            self.assertEqual(include.attrib["if"], "$(arg respawn_robot)")
            passed = {item.attrib["name"]: item.attrib["value"] for item in include.findall("arg")}
            self.assertEqual(passed["reset_mode"], "$(arg reset_mode)")
            self.assertEqual(passed["spawn_point"], "$(arg spawn_point)")
            self.assertEqual(passed["spawn_points_file"], "$(arg spawn_points_file)")
            for coordinate in ("x", "y", "z", "yaw"):
                self.assertEqual(passed[coordinate], "$(arg %s)" % coordinate)

    def test_named_spawn_points_use_experiment_coordinates_over_explicit_arguments(self):
        poses = yaml.safe_load((ROOT / "config/scout/experiment_tasks.yaml").read_text())["poses"]
        for point in ("A", "B", "C", "D"):
            with self.subTest(point=point):
                params = {"~spawn_point": point, "~spawn_config/poses": poses,
                          "~x": 99.0, "~y": 99.0, "~z": 99.0, "~yaw": 99.0}
                self.ros.get_param = lambda key, default=None: params.get(key, default)
                self.assertEqual(self.node.spawn_coordinates(),
                                 [poses[point][key] for key in ("x", "y", "z", "yaw")])

    def test_custom_spawn_keeps_explicit_coordinates_and_old_defaults(self):
        params = {"~x": 3.0, "~yaw": 1.57}
        self.ros.get_param = lambda key, default=None: params.get(key, default)
        self.assertEqual(self.node.spawn_coordinates(), [3.0, 0.0, 0.01, 1.57])

    def test_named_spawn_accepts_lowercase(self):
        params = {"~spawn_point": " b ", "~spawn_config/poses": {
            "B": dict(x=1.0, y=2.0, z=0.01, yaw=0.5)}}
        self.ros.get_param = lambda key, default=None: params.get(key, default)
        self.assertEqual(self.node.spawn_coordinates(), [1.0, 2.0, 0.01, 0.5])

    def test_named_spawn_rejects_typo_missing_pose_and_invalid_coordinates(self):
        for params, error in (
                ({"~spawn_point": "E"}, "spawn_point must be"),
                ({"~spawn_point": "B"}, "must define poses/B"),
                ({"~spawn_point": "A", "~spawn_config/poses": {"A": {"x": 1}}},
                 "must define x, y, z, yaw"),
                ({"~spawn_point": "A", "~spawn_config/poses": {
                    "A": dict(x=float("nan"), y=0, z=0.01, yaw=0)}}, "must be finite")):
            with self.subTest(params=params):
                self.ros.get_param = lambda key, default=None: params.get(key, default)
                with self.assertRaisesRegex(ValueError, error):
                    self.node.spawn_coordinates()


class FakeClock:
    def __init__(self):
        self.wall, self.ros, self.paused, self.frozen = 0.0, 10.0, False, False

    def monotonic(self):
        return self.wall

    def sleep(self, duration):
        self.wall += duration
        if not self.paused and not self.frozen:
            self.ros += duration


class ExperimentResetTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.ros = Namespace(is_shutdown=lambda: False, logerr=Mock(),
                             wait_for_service=Mock(),
                             Time=Namespace(now=lambda: Namespace(to_sec=lambda: self.clock.ros)))
        self.scope = reset_namespace(self.ros, self.clock)
        # Service response waiting has its own real-time test above. Use immediate
        # boundaries here so simulated paused/frozen clocks remain deterministic.
        self.scope["wall_service_call"] = lambda proxy, name, timeout, *args: proxy(*args)
        cls = self.scope["ExperimentReset"]
        self.node = cls.__new__(cls)
        self.node.model_name = "scout"
        self.node.limits = dict(startup_timeout_sec=1.0, localization_timeout_sec=0.5,
                                reset_settle_sec=0.1, localization_position_tolerance=0.2,
                                localization_yaw_tolerance=0.15)
        self.target = dict(x=2.0, y=3.0, z=0.01, yaw=0.7)
        self.pose = make_pose(**self.target)
        self.node.use_amcl = False
        self.node.initialpose_pub = Namespace(publish=Mock(), get_num_connections=lambda: 1)
        self.node.velocity_pub = Namespace(publish=Mock(), get_num_connections=lambda: 1)
        self.node.get_physics = Mock(return_value=Namespace(success=True, pause=False))
        self.node.get_model = Mock(return_value=Namespace(success=True, pose=self.pose))
        self.events = []

        def pause():
            self.events.append("pause")
            self.clock.paused = True

        def unpause():
            self.events.append("unpause")
            self.clock.paused = False

        def set_model(request):
            self.events.append("set_model")
            self.request = request
            return Namespace(success=True)

        self.node.pause, self.node.unpause, self.node.set_model = Mock(side_effect=pause), Mock(side_effect=unpause), Mock(side_effect=set_model)
        self.node.pose_snapshot = lambda: ((2.0, 3.0, 0.7), self.clock.ros, self.clock.wall)
        self.node.odom_snapshot = lambda: (2.0, 3.0, self.clock.ros, self.clock.wall, 0.7)

    def test_ground_truth_reset_is_exact_zero_twist_and_waits_new_odom(self):
        self.node.reset(self.target)
        state = self.request.model_state
        self.assertEqual((state.pose.position.x, state.pose.position.y, state.pose.position.z),
                         (2.0, 3.0, 0.01))
        self.assertAlmostEqual(state.pose.orientation.z, math.sin(0.7 / 2))
        self.assertEqual(state.twist.linear.x, 0)
        self.assertEqual(state.twist.angular.z, 0)
        self.assertEqual(self.events, ["pause", "set_model", "unpause"])
        self.assertGreaterEqual(self.clock.wall, 0.35)
        self.node.initialpose_pub.publish.assert_not_called()

    def test_failed_teleport_unpauses_and_does_not_publish_amcl(self):
        self.node.set_model = Mock(return_value=Namespace(success=False, status_message="model missing"))
        with self.assertRaisesRegex(RuntimeError, "model missing"):
            self.node.reset(self.target)
        self.node.unpause.assert_called_once()
        self.node.initialpose_pub.publish.assert_not_called()

    def test_reset_verifies_z_and_nonfinite_pose(self):
        for actual in (make_pose(2, 3, 1.0, 0.7), make_pose(math.nan, 3, 0.01, 0.7)):
            with self.subTest(actual=actual):
                self.node.get_model.return_value.pose = actual
                with self.assertRaisesRegex(RuntimeError, "requested start pose"):
                    self.node.reset(self.target)
                self.assertFalse(self.clock.paused)

    def test_initially_paused_world_fails_before_teleport(self):
        self.node.get_physics.return_value.pause = True
        with self.assertRaisesRegex(RuntimeError, "physics is paused"):
            self.node.reset(self.target)
        self.node.pause.assert_not_called()
        self.node.set_model.assert_not_called()

    def test_old_odom_cannot_complete_reset_with_fresh_localization(self):
        self.node.odom_snapshot = lambda: (2, 3, 9.0, 0.0)
        with self.assertRaisesRegex(RuntimeError, "fresh post-reset odometry"):
            self.node.reset(self.target)
        self.assertLess(self.clock.wall, 1.0)

    def test_frozen_sim_clock_still_hits_wall_deadline(self):
        self.clock.frozen = True
        with self.assertRaisesRegex(RuntimeError, "fresh post-reset odometry"):
            self.node.reset(self.target)
        self.assertLess(self.clock.wall, 1.0)

    def test_amcl_initialization_has_no_added_covariance_and_requires_fresh_pose(self):
        self.node.use_amcl = True
        self.node.reset(self.target)
        messages = self.node.initialpose_pub.publish.call_args_list
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0].args[0].pose.covariance, [0.0] * 36)

    def test_stale_amcl_does_not_pass_even_when_odom_is_fresh(self):
        self.node.use_amcl = True
        self.node.pose_snapshot = lambda: ((2, 3, 0.7), 9.0, 0.0)
        with self.assertRaisesRegex(RuntimeError, "Localization did not settle"):
            self.node.reset(self.target)

    def test_timed_out_mutation_aborts_without_later_unpause_or_retry(self):
        error = TimeoutError("unknown set_model result")
        error.service_name = "/gazebo/set_model_state"
        self.node.set_model = Mock(side_effect=error)
        with self.assertRaisesRegex(TimeoutError, "unknown set_model"):
            self.node.reset(self.target)
        self.node.set_model.assert_called_once()
        self.node.unpause.assert_not_called()
        self.assertTrue(self.clock.paused)


if __name__ == "__main__":
    unittest.main()
