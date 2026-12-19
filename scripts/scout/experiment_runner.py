#!/usr/bin/env python3
"""Run independent Scout trials with fresh controllers and inspectable metrics."""

import csv
import datetime
import json
import math
import os
import random
import re
import threading
import time

import actionlib
import rosgraph
import roslaunch
import rosnode
import rospkg
import rospy
import yaml
from actionlib_msgs.msg import GoalStatus
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from laser_line_extraction.msg import LineSegmentList
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger, TriggerResponse
from tf.transformations import euler_from_quaternion, quaternion_from_euler

from psdf_ros.core.experiment import (
    PSDF_SERVICE_PLANNERS, ProgressWindow, controller_metrics, describe,
    perturb_initial_pose, summarize, validate_config,
)
from psdf_ros.core.experiment_reset import ExperimentReset
from psdf_ros.msg import ControllerTiming


class ExperimentRunner:
    """Own navigation launch lifetimes; never restart Gazebo or reset its clock."""

    def __init__(self):
        self.config_path = rospy.get_param("~experiment_config")
        with open(self.config_path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if rospy.has_param("~planners"):
            config["planners"] = rospy.get_param("~planners")
        if rospy.has_param("~initial_pose_stddev"):
            config["initial_pose_stddev"] = rospy.get_param("~initial_pose_stddev")
        self.config = validate_config(config, trials_override=rospy.get_param("~trials", 0))
        self.limits = self.config["limits"]
        self.package_path = rospkg.RosPack().get_path("psdf_ros")
        self.config_dir = rospy.get_param("~config_dir", os.path.dirname(self.config_path))
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.scan_topic = rospy.get_param("~scan_topic", "/scan")
        self.use_amcl = rospy.get_param("~use_amcl", True)
        self.launch_uuid = roslaunch.rlutil.get_or_generate_uuid(None, False)
        roslaunch.configure_logging(self.launch_uuid)
        # Include microseconds to distinguish sessions started in the same second.
        session = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        tasks = self.config["tasks"]
        counts = {task["trials"] for task in tasks}
        if len(counts) == 1:
            trials_label = str(tasks[0]["trials"])
        else:
            trials_label = "_".join(
                "{}-{}".format(re.sub(r"[^A-Za-z0-9_-]", "-", task["name"]), task["trials"])
                for task in tasks)
        self.session = session + "_" + trials_label
        self.output_dir = os.path.join(os.path.expanduser(rospy.get_param("~output_dir")), self.session)
        os.makedirs(self.output_dir, exist_ok=False)
        with open(os.path.join(self.output_dir, "experiment.yaml"), "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config, handle, sort_keys=False)
        # Save the actual tuning files with the results for reproducibility.
        import shutil
        shutil.copytree(self.config_dir, os.path.join(self.output_dir, "planner_configs"))
        self.results = []
        self.solver_samples = []
        self.controller_samples = []
        self.lock = threading.RLock()
        self.pose = None
        self.odom = None
        self.line_received = 0.0
        self.scan_received = 0.0
        self.scan_stamp = None
        self.obstacles_received = {"teb": 0.0, "rda": 0.0}
        self.gate_open = False
        self.last_command_wall = 0.0
        self.last_command_magnitude = 0.0
        self.collecting = False
        self.active_run = ""
        self.active_planner = ""
        self.active_samples = []
        self.active_controller_samples = []
        self.failure_streak = 0
        self.max_failure_streak = 0
        self.timing_error = ""
        self.controller_timing_error = ""
        self.goal_stamp = 0.0
        self.goal_end_stamp = None
        self.child = None
        self.client = None
        self.finished = False
        self.start_requested = threading.Event()
        occupied = set(rosnode.get_node_names()) & {"/move_base", "/psdf_ros_node", "/rda_control", "/rda_mpc_service"}
        if occupied:
            raise RuntimeError("Stop existing navigation nodes before autorun: " + ", ".join(sorted(occupied)))
        self.velocity_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/experiment/controller_cmd_vel", Twist, self.command_callback, queue_size=1)
        if self.use_amcl:
            rospy.Subscriber("/amcl_pose", PoseWithCovarianceStamped, self.pose_callback, queue_size=10)
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        rospy.Subscriber(self.scan_topic, LaserScan, self.scan_callback, queue_size=1)
        rospy.Subscriber("/line_segments", LineSegmentList, self.line_callback, queue_size=1)
        self.timing_sub = rospy.Subscriber("/experiment/solver_stats", DiagnosticArray,
                                           self.timing_callback, queue_size=1000)
        self.controller_timing_sub = rospy.Subscriber(
            "/experiment/controller_stats", ControllerTiming,
            self.controller_timing_callback, queue_size=1000)
        for planner, topic in (("teb", "/move_base/TebLocalPlannerROS/obstacles"),
                               ("rda", "/experiment/rda_obstacles")):
            if planner not in self.config["planners"]:
                continue
            # PSDF consumes laser line segments directly.
            from costmap_converter.msg import ObstacleArrayMsg
            rospy.Subscriber(topic, ObstacleArrayMsg, self.obstacle_callback,
                             callback_args=planner, queue_size=1)
        # ROS timers stop with /clock; command expiry must also work when paused.
        self.watchdog_stop = threading.Event()
        self.watchdog = threading.Thread(target=self.watch_commands, daemon=True)
        self.watchdog.start()
        rospy.on_shutdown(self.shutdown)
        self.resetter = ExperimentReset(self.config["robot_model_name"], self.limits,
                                        self.pose_snapshot, self.velocity_pub,
                                        odom_snapshot=self.odom_snapshot, use_amcl=self.use_amcl)
        self.start_service = rospy.Service("~start", Trigger, self.request_start)
        if rospy.get_param("~autostart", True):
            self.start_requested.set()
        rospy.loginfo("Experiment results: %s", self.output_dir)

    def request_start(self, _request):
        """The ROS service only signals; roslaunch runs on the main thread."""
        if self.start_requested.is_set() or self.finished:
            return TriggerResponse(False, "This session has already started")
        self.start_requested.set()
        return TriggerResponse(True, "Experiment queued")

    def pose_callback(self, message):
        if message.header.frame_id.lstrip("/") != "map":
            return
        p, q = message.pose.pose.position, message.pose.pose.orientation
        actual = (p.x, p.y, euler_from_quaternion([q.x, q.y, q.z, q.w])[2])
        with self.lock:
            self.pose = (actual, message.header.stamp.to_sec(), time.monotonic())

    def pose_snapshot(self):
        with self.lock:
            return self.pose

    def odom_callback(self, message):
        p, q = message.pose.pose.position, message.pose.pose.orientation
        yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
        stamp, received = message.header.stamp.to_sec(), time.monotonic()
        with self.lock:
            self.odom = (p.x, p.y, stamp, received, yaw)
            if not self.use_amcl and message.header.frame_id.lstrip("/") == "odom":
                self.pose = ((p.x, p.y, yaw), stamp, received)

    def odom_snapshot(self):
        with self.lock:
            return self.odom

    def scan_callback(self, message):
        # The line extractor can repeatedly publish an old scan with new stamps.
        stamp = message.header.stamp.to_sec()
        if stamp != self.scan_stamp:
            self.scan_stamp = stamp
            self.scan_received = time.monotonic()

    def line_callback(self, message):
        # An empty observation is valid; freshness is independent of count.
        self.line_received = time.monotonic()

    def obstacle_callback(self, message, planner):
        self.obstacles_received[planner] = time.monotonic()

    def command_callback(self, message):
        with self.lock:
            if self.gate_open:
                self.last_command_wall = time.monotonic()
                self.last_command_magnitude = max(abs(message.linear.x), abs(message.linear.y),
                                                  abs(message.angular.z))
                self.velocity_pub.publish(message)

    def watch_commands(self):
        while not self.watchdog_stop.wait(0.05):
            self.command_watchdog(None)

    def shutdown(self):
        self.watchdog_stop.set()
        self.close_gate()

    def command_watchdog(self, _event):
        with self.lock:
            if not self.gate_open or time.monotonic() - self.last_command_wall > 0.5:
                self.velocity_pub.publish(Twist())

    def close_gate(self):
        with self.lock:
            self.gate_open = False
            self.collecting = False
            self.last_command_magnitude = 0.0
            self.velocity_pub.publish(Twist())

    def in_goal_window(self, stamp):
        return (self.collecting and stamp >= self.goal_stamp
                and (self.goal_end_stamp is None or stamp <= self.goal_end_stamp))

    def controller_timing_callback(self, message):
        """Collect full calls separately from solver diagnostics and failure streaks."""
        with self.lock:
            stamp = message.header.stamp.to_sec()
            if (not self.in_goal_window(stamp) or message.run_id != self.active_run
                    or message.planner != self.active_planner):
                return
            duration = message.wall_duration.to_sec()
            if not math.isfinite(duration) or duration < 0:
                self.controller_timing_error = "Invalid controller duration"
                return
            # Each trial starts a fresh plugin and dispatches exactly one goal.
            expected = len(self.active_controller_samples) + 1
            if message.call_index != expected and not self.controller_timing_error:
                self.controller_timing_error = "Expected controller call {}, received {}".format(
                    expected, message.call_index)
            self.active_controller_samples.append({
                "run_id": self.active_run, "planner": self.active_planner,
                "call_index": message.call_index, "ros_stamp": stamp,
                "duration_sec": duration, "returned_ok": message.returned_ok,
                "scope": "computeVelocityCommands",
            })

    def timing_callback(self, message):
        with self.lock:
            stamp = message.header.stamp.to_sec()
            if not self.in_goal_window(stamp):
                return
            for status in message.status:
                if status.name != self.active_planner or status.hardware_id != self.active_run:
                    continue
                try:
                    values = {item.key: item.value for item in status.values}
                    duration = float(values["duration_sec"])
                    if not math.isfinite(duration) or duration < 0:
                        raise ValueError("invalid solver duration")
                    query_sec = None
                    if "query_sec" in values:
                        query_sec = float(values["query_sec"])
                        if not math.isfinite(query_sec) or not 0 <= query_sec <= duration:
                            raise ValueError("invalid query duration")
                    active_clusters = None
                    if "active_clusters" in values:
                        active_clusters = int(values["active_clusters"])
                        if active_clusters < 0:
                            raise ValueError("invalid active cluster count")
                    if (self.active_planner == "teb"
                            and values.get("success_scope") != "computeVelocityCommands"):
                        raise ValueError("TEB timing instrumentation is outdated; rebuild teb_local_planner")
                except (KeyError, ValueError) as exc:
                    self.timing_error = str(exc)
                    continue
                success = status.level == DiagnosticStatus.OK
                self.failure_streak = 0 if success else self.failure_streak + 1
                self.max_failure_streak = max(self.max_failure_streak, self.failure_streak)
                self.active_samples.append({
                    "run_id": self.active_run, "planner": self.active_planner,
                    "ros_stamp": message.header.stamp.to_sec(),
                    "duration_sec": duration, "solver_success": success,
                    "scope": status.message,
                    "success_scope": values.get("success_scope", status.message),
                    "active_clusters": active_clusters, "query_sec": query_sec,
                })

    def finish_timing(self, end_stamp):
        """Stop motion immediately, then receive already-published diagnostics.

        The short wall-time drain is excluded from navigation time. Publication
        stamps beyond the terminal time are rejected even if a solve is in flight.
        """
        with self.lock:
            self.gate_open = False
            self.last_command_magnitude = 0.0
            self.velocity_pub.publish(Twist())
            self.goal_end_stamp = end_stamp
            collecting = self.collecting
        if collecting:
            time.sleep(0.1)
        self.close_gate()

    def append_csv(self, filename, rows):
        if not rows:
            return
        path = os.path.join(self.output_dir, filename)
        exists = os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            if not exists:
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())

    def event(self, name, **values):
        with open(os.path.join(self.output_dir, "events.jsonl"), "a", encoding="utf-8") as handle:
            json.dump(dict(event=name, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                           ros_time=rospy.Time.now().to_sec(), **values), handle)
            handle.write("\n")

    def write_summary(self):
        rows = summarize(self.results, self.solver_samples, self.controller_samples)
        if not rows:
            return
        path = os.path.join(self.output_dir, "summary.csv")
        with open(path + ".tmp", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(path + ".tmp", path)

    def wait_until(self, predicate, timeout, description):
        deadline = time.monotonic() + timeout
        while not predicate():
            if rospy.is_shutdown():
                raise RuntimeError("ROS shutdown while waiting for " + description)
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for " + description)
            time.sleep(0.05)

    def start_navigation(self, planner, run_id):
        # The parent launch owns localization and RViz. Only the runner may
        # forward trial commands to the simulator while the command gate is open.
        args = ["controller_only:=true", "cmd_vel_topic:=/experiment/controller_cmd_vel",
                "planner:=" + planner, "run_id:=" + run_id,
                "config_dir:=" + self.config_dir,
                "odom_topic:=" + self.odom_topic,
                "goal_xy_tolerance:=" + str(self.limits["goal_xy_tolerance"]),
                "goal_yaw_tolerance:=" + str(self.limits["goal_yaw_tolerance"])]
        launch_file = os.path.join(self.package_path, "launch/scout/experiment_navigation.launch")
        self.child = roslaunch.parent.ROSLaunchParent(self.launch_uuid, [(launch_file, args)])
        self.child.start(auto_terminate=False)
        self.client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
        client = self.client
        ready = threading.Event()

        def wait_for_action():
            if client.wait_for_server():
                ready.set()

        threading.Thread(target=wait_for_action, daemon=True).start()
        timeout = self.limits["startup_timeout_sec"]
        self.wait_until(ready.is_set, timeout, "move_base action server")
        if planner in PSDF_SERVICE_PLANNERS:
            rospy.wait_for_service("/psdf_mpc", timeout=timeout)
        elif planner == "rda":
            rospy.wait_for_service("/rda_mpc", timeout=timeout)
        self.wait_until(lambda: self.timing_sub.get_num_connections() > 0, timeout,
                        "solver timing publisher (rebuild instrumented TEB if missing)")
        self.wait_until(lambda: self.controller_timing_sub.get_num_connections() > 0, timeout,
                        "computeVelocityCommands timing publisher")
        # Wait for fresh obstacle data after all planner subscribers are ready.
        now = time.monotonic()
        self.wait_until(lambda: self.scan_received > now, 10.0, "fresh laser scan")
        if planner in PSDF_SERVICE_PLANNERS:
            self.wait_until(lambda: self.line_received > now, 10.0, "PSDF line segments")
        else:
            self.wait_until(lambda: self.obstacles_received[planner] > now, 10.0,
                            planner + " obstacle input")
        self.event("controller_ready", planner=planner, run_id=run_id)

    def stop_navigation(self):
        self.close_gate()
        try:
            try:
                if self.client is not None:
                    self.client.cancel_all_goals()
            finally:
                self.client = None
                if self.child is not None:
                    child, self.child = self.child, None
                    self.shutdown_child(child)
        finally:
            self.velocity_pub.publish(Twist())

    def shutdown_child(self, child):
        """Wait for owned OS processes, then remove only their stale registrations."""
        processes, registrations = {}, {}
        try:
            if child.pm is not None:
                with child.pm.plock:
                    for process in child.pm.procs:
                        if getattr(process, "popen", None) is not None:
                            # roslaunch uses '<fully qualified node name>-<counter>'.
                            name = "/" + process.name.rsplit("-", 1)[0].lstrip("/")
                            processes[name] = process.popen
            if processes and not rospy.is_shutdown():
                master = rosgraph.Master(rospy.get_name())
                registrations = {
                    name: rosnode.get_api_uri(master, name, skip_cache=True)
                    for name in processes
                }
        finally:
            # LocalProcess.stop() clears its popen, even after SIGKILL. Keep the
            # captured Popen handles to verify exit instead of trusting ROS names.
            child.shutdown()
        self.wait_until(lambda: all(p.poll() is not None for p in processes.values()),
                        5.0, "previous controller processes to exit")
        if rospy.is_shutdown():
            return
        for name, old_uri in registrations.items():
            current_uri = rosnode.get_api_uri(master, name, skip_cache=True)
            if current_uri is None:
                continue
            if old_uri is None or current_uri != old_uri:
                raise RuntimeError("Controller node replaced during shutdown: " + name)
            # Process exit is proven; an unchanged URI belongs to this trial.
            rosnode.cleanup_master_blacklist(master, [name])
            rospy.logwarn("Removed stale registration after controller exit: %s", name)

    def monitor(self, goal, start_ros, start_wall):
        progress = ProgressWindow(self.limits["stuck_window_sec"], self.limits["min_progress_m"],
                                  self.limits.get("min_cmd_vel", 1e-5))
        last_ros = start_ros
        last_pose_stamp = start_ros
        terminal_failures = (GoalStatus.ABORTED, GoalStatus.REJECTED,
                             GoalStatus.RECALLED, GoalStatus.PREEMPTED, GoalStatus.LOST)
        while not rospy.is_shutdown():
            now_ros = rospy.Time.now().to_sec()
            now_wall = time.monotonic()
            if now_ros < last_ros:
                return "error", "simulation_clock_rewound"
            last_ros = now_ros
            if now_wall - start_wall >= self.limits["wall_timeout_sec"]:
                return "error", "wall_watchdog_timeout"
            if now_wall - self.line_received > 5.0:
                return "error", "obstacle_input_stale"
            if now_wall - self.scan_received > 5.0:
                return "error", "laser_scan_stale"
            if (self.active_planner in self.obstacles_received
                    and now_wall - self.obstacles_received[self.active_planner] > 5.0):
                return "error", "converted_obstacles_stale"
            snapshot = self.pose_snapshot()
            if snapshot is None:
                return "error", "localization_missing"
            actual, stamp, _ = snapshot
            state = self.client.get_state()
            with self.lock:
                failed = self.failure_streak >= self.limits["solver_failure_limit"]
                if self.timing_error:
                    return "error", "invalid_solver_timing"
                if self.controller_timing_error:
                    return "error", "invalid_controller_timing"
                odom = self.odom
                command_magnitude = (self.last_command_magnitude
                                     if now_wall - self.last_command_wall <= 0.5 else 0.0)
            if odom is None or now_wall - odom[3] > 5.0:
                return "error", "odometry_stale"
            # Finish an experiment on XY proximity, without waiting for the
            # controller to align the final yaw or report action success.
            # Keep native action success for a robot whose AMCL stopped updating.
            distance = math.hypot(actual[0] - goal["x"], actual[1] - goal["y"])
            reached = state == GoalStatus.SUCCEEDED or (
                stamp >= start_ros and distance <= self.limits["goal_xy_tolerance"])
            if reached:
                # Validate sample availability after the terminal diagnostic drain.
                return "success", "goal_reached"
            if now_ros - start_ros >= self.limits["navigation_timeout_sec"]:
                return "failure", "navigation_timeout"
            if failed:
                return "failure", "consecutive_solver_failures"
            if state in terminal_failures:
                return "failure", "move_base_state_" + str(state)
            if odom[2] > last_pose_stamp:
                last_pose_stamp = odom[2]
                stuck = progress.update(odom[2], odom[0], odom[1], command_magnitude)
                if stuck and distance > self.limits["goal_xy_tolerance"]:
                    return "failure", "stuck"
            time.sleep(0.05)
        return "error", "interrupted"

    def run_trial(self, planner, task, trial):
        run_id = "{}_{}_{}_{:03d}".format(self.session, planner, task["name"], trial)
        # A fixed seed pairs the reset errors across planners and separate runs.
        seed = self.config.get("initial_pose_seed")
        rng = random.Random(f"{seed}/{task['name']}/{trial}") if seed is not None else None
        initial_pose = perturb_initial_pose(self.config["poses"][task["start"]],
                                            self.config["initial_pose_stddev"], rng)
        row = dict(run_id=run_id, planner=planner, task=task["name"], trial=trial,
                   start_pose=task["start"], goal_pose=task["goal"], result="error", reason="startup_failed",
                   initial_pose_x=initial_pose["x"], initial_pose_y=initial_pose["y"],
                   initial_pose_yaw=initial_pose["yaw"],
                   success=0, reset_ok=False, goal_dispatched=False, cleanup_error="",
                   detail="",
                   localization_mode="amcl" if self.use_amcl else "ground_truth",
                   started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   ended_utc="", move_base_state=None,
                   navigation_time_sec=None, navigation_wall_time_sec=None,
                   controller_returned_false_count=0,
                   **controller_metrics([]),
                   solver_sample_count=0, solver_failure_count=0, solver_time_mean_sec=None,
                   solver_time_p95_sec=None, solver_time_stddev_sec=None, solver_time_max_sec=None,
                   max_solver_failure_streak=0)
        self.event("trial_start", **row)
        start_ros = start_wall = None
        try:
            self.close_gate()
            with self.lock:
                self.active_run, self.active_planner = run_id, planner
                self.active_samples = []
                self.active_controller_samples = []
                self.failure_streak = self.max_failure_streak = 0
                self.timing_error = ""
                self.controller_timing_error = ""
                self.goal_end_stamp = None
            self.resetter.reset(initial_pose)
            row["reset_ok"] = True
            self.start_navigation(planner, run_id)
            # Wait after reset and controller readiness before dispatching the goal.
            ready_at = time.monotonic() + self.limits.get("goal_send_delay_sec", 1.0)
            self.wait_until(lambda: time.monotonic() >= ready_at,
                            self.limits["startup_timeout_sec"], "goal dispatch delay")
            goal = self.config["poses"][task["goal"]]
            message = MoveBaseGoal()
            message.target_pose.header.frame_id = "map"
            message.target_pose.header.stamp = rospy.Time.now()
            message.target_pose.pose.position.x = goal["x"]
            message.target_pose.pose.position.y = goal["y"]
            q = quaternion_from_euler(0, 0, goal["yaw"])
            orientation = message.target_pose.pose.orientation
            orientation.x, orientation.y, orientation.z, orientation.w = q
            start_ros, start_wall = rospy.Time.now().to_sec(), time.monotonic()
            with self.lock:
                self.goal_stamp = start_ros
                self.collecting = self.gate_open = True
                self.last_command_wall = start_wall
            self.client.send_goal(message)
            row["goal_dispatched"] = True
            row["result"], row["reason"] = self.monitor(goal, start_ros, start_wall)
            row["move_base_state"] = self.client.get_state()
        except Exception as exc:
            row["result"], row["reason"] = "error", str(exc)
        finally:
            end_ros = rospy.Time.now().to_sec()
            if start_ros is not None:
                row["navigation_time_sec"] = max(0.0, end_ros - start_ros)
                row["navigation_wall_time_sec"] = time.monotonic() - start_wall
            self.finish_timing(end_ros)
            with self.lock:
                samples = list(self.active_samples) if self.active_run == run_id else []
                calls = list(self.active_controller_samples) if self.active_run == run_id else []
                row["max_solver_failure_streak"] = self.max_failure_streak
                row["detail"] = self.timing_error or self.controller_timing_error
                if self.timing_error:
                    row["result"], row["reason"] = "error", "invalid_solver_timing"
                elif self.controller_timing_error:
                    row["result"], row["reason"] = "error", "invalid_controller_timing"
                elif row["result"] == "success" and not calls:
                    row["result"], row["reason"] = "error", "missing_controller_samples"
                elif row["result"] == "success" and not samples:
                    row["result"], row["reason"] = "error", "missing_solver_samples"
            # Always stop controllers before disk I/O or the next model reset.
            try:
                self.stop_navigation()
            except Exception as exc:
                row["cleanup_error"] = str(exc)
                row["result"], row["reason"] = "error", "controller_shutdown_failed"
            durations = describe([sample["duration_sec"] for sample in samples])
            row.update(controller_metrics(call["duration_sec"] for call in calls))
            row["controller_returned_false_count"] = sum(not call["returned_ok"] for call in calls)
            row.update(solver_sample_count=durations["count"],
                       solver_failure_count=sum(not sample["solver_success"] for sample in samples),
                       solver_time_mean_sec=durations["mean"],
                       solver_time_p95_sec=durations["p95"],
                       solver_time_stddev_sec=durations["stddev"],
                       solver_time_max_sec=durations["max"])
            row["success"] = int(row["result"] == "success")
            row["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self.append_csv("controller_calls.csv", calls)
            self.append_csv("solver_calls.csv", samples)
            self.append_csv("trials.csv", [row])
            self.results.append(row)
            self.controller_samples.extend(calls)
            self.solver_samples.extend(samples)
            self.write_summary()
            self.event("trial_end", **row)
        rospy.loginfo("%s %s %d/%d: %s (%s)", planner, task["name"], trial,
                      task["trials"], row["result"], row["reason"])
        if row["result"] == "error":
            raise RuntimeError("Experiment stopped on infrastructure error: " + row["reason"])

    def run(self):
        """Called on the main thread, including every ROSLaunchParent start/stop."""
        while not self.start_requested.wait(0.1):
            if rospy.is_shutdown():
                return
        try:
            self.wait_until(lambda: rospy.Time.now().to_sec() > 0, 30.0, "Gazebo clock")
            self.event("experiment_start", config=self.config_path)
            for planner in self.config["planners"]:
                for task in self.config["tasks"]:
                    for trial in range(1, task["trials"] + 1):
                        if rospy.is_shutdown():
                            raise RuntimeError("Experiment interrupted")
                        self.run_trial(planner, task, trial)
            self.event("experiment_complete", attempts=len(self.results))
            rospy.loginfo("Experiment complete: %d attempts, %s", len(self.results), self.output_dir)
        except Exception as exc:
            self.event("experiment_aborted", reason=str(exc))
            rospy.logerr("%s", exc)
        finally:
            try:
                self.stop_navigation()
            finally:
                self.finished = True


if __name__ == "__main__":
    rospy.init_node("experiment_runner")
    runner = ExperimentRunner()
    runner.run()
    rospy.spin()
