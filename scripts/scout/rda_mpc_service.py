#!/usr/bin/env python3
"""Expose the existing rda_ros controller through the move_base service bridge.

Uses the local rda_core's path resampling and obstacle conversion, while
move_base owns the control rate and goal lifecycle. Navfn paths have no gear
field, so the adapter supplies a forward gear explicitly to RDA's reverse mode.
"""

import copy
import math
import os
import sys
import threading
import time

import numpy as np
import rospkg
import rospy
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path

from psdf_ros.core.solver_timing import publish_solver_timing
from psdf_ros.core.worker_pool import ros_worker_pool, stop_worker_pool
from psdf_ros.srv import PsdfMpc, PsdfMpcResponse

# rda_ros currently installs scripts rather than an importable Python package.
sys.path.insert(0, os.path.join(rospkg.RosPack().get_path("rda_ros"), "src"))
from rda_core import rda_core  # noqa: E402


class RdaMpcService(rda_core):
    """Reuse RDA preprocessing, but accept reference paths only from the service."""

    def __init__(self):
        # The base constructor subscribes immediately. Set callback state first.
        self.solve_lock = threading.Lock()
        self.stopping = threading.Event()
        self.obstacle_lock = threading.Lock()
        self.obstacle_message = None
        self.obstacle_received_wall = 0.0
        super().__init__()
        if rospy.get_param("~use_scan_obstacle", False):
            raise ValueError("RDA service requires polygon obstacles (use_scan_obstacle=false)")
        if self.target_frame != "map":
            raise ValueError("The local rda_core path resampling requires target_frame=map")
        self.goal_xy_tolerance = float(rospy.get_param("~goal_xy_tolerance", 0.2))
        self.obstacle_timeout_sec = float(rospy.get_param("~obstacle_timeout_sec", 5.0))
        for value in (self.goal_xy_tolerance, self.obstacle_timeout_sec):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("RDA service tolerances and timeouts must be positive")
        timing_topic = rospy.get_param("~solver_timing_topic", "")
        self.timing_pub = (rospy.Publisher(timing_topic, DiagnosticArray, queue_size=100)
                           if timing_topic else None)
        self.run_id = rospy.get_param("~solver_timing_run_id", "")
        rospy.on_shutdown(self.shutdown_optimizer)
        # Build the optimizer before advertising readiness, as PSDF does.
        deadline = time.monotonic() + 90.0
        while self.robot_state is None and not rospy.is_shutdown():
            self.read_robot_state()
            if time.monotonic() > deadline:
                raise RuntimeError("RDA startup could not obtain the robot transform")
            time.sleep(0.05)
        if rospy.is_shutdown():
            return
        path = Path()
        path.header.frame_id = self.target_frame
        x, y, yaw = self.robot_state[:, 0]
        for index in range(max(2 * self.receding + 6, 40)):
            offset = index * 0.05
            pose = PoseStamped()
            pose.header.frame_id = self.target_frame
            pose.pose.position.x = x + offset * math.cos(yaw)
            pose.pose.position.y = y + offset * math.sin(yaw)
            pose.pose.orientation.z = math.sin(yaw / 2.0)
            pose.pose.orientation.w = math.cos(yaw / 2.0)
            path.poses.append(pose)
        self.update_reference(path, align_goal=False)
        self.service = rospy.Service("/rda_mpc", PsdfMpc, self.handle_request)
        rospy.loginfo("RDA MPC service ready: /rda_mpc (frame=%s)", self.target_frame)

    def path_callback(self, _path):
        """Ignore unsolicited paths; each service request supplies the active plan."""

    def goal_callback(self, _goal):
        """move_base handles goals; do not replace its plan with a straight line."""

    def obstacle_callback(self, message):
        """Cache input; transform one complete snapshot in the service thread."""
        with self.obstacle_lock:
            self.obstacle_message = message
            self.obstacle_received_wall = time.monotonic()

    def request_obstacles(self):
        """Reuse core conversion after a successful TF, never its identity fallback."""
        if self.max_obstacle_num == 0:
            return []
        with self.obstacle_lock:
            message = self.obstacle_message
            received = self.obstacle_received_wall
        if message is None or time.monotonic() - received > self.obstacle_timeout_sec:
            raise RuntimeError("RDA obstacle input is missing or stale")
        stamp = message.header.stamp.to_sec()
        if stamp > 0 and rospy.Time.now().to_sec() - stamp > self.obstacle_timeout_sec:
            raise RuntimeError("RDA obstacle input has a stale timestamp")
        message = copy.deepcopy(message)
        source_frame = message.header.frame_id.lstrip("/") or "odom"
        if source_frame != self.target_frame:
            translation, rotation = self.listener.lookupTransform(
                self.target_frame, source_frame, rospy.Time(0))
            yaw = self.quat_to_yaw_list(rotation)
            c, s = math.cos(yaw), math.sin(yaw)
            for obstacle in message.obstacles:
                for point in obstacle.polygon.points:
                    x, y = point.x, point.y
                    point.x = c * x - s * y + translation[0]
                    point.y = s * x + c * y + translation[1]
                velocity = obstacle.velocities.twist.linear
                x, y = velocity.x, velocity.y
                velocity.x, velocity.y = c * x - s * y, s * x + c * y
        message.header.frame_id = self.target_frame
        # Same-frame input prevents the core's TF-error -> identity fallback.
        # Empty arrays are valid observations and clear the previous obstacles.
        super().obstacle_callback(message)
        return list(self.obstacle_list)

    def update_reference(self, path, align_goal=True):
        """Keep local pruning/resampling, then adapt the result to MPC's contract."""
        if not path.poses:
            raise ValueError("RDA reference path is empty")
        goal_pose = path.poses[-1].pose
        goal = np.array([goal_pose.position.x, goal_pose.position.y,
                         self.quat_to_yaw(goal_pose.orientation)])
        # The local core crops nearest+5 and resamples 2*receding points. This
        # keeps MPC's short nearest-point search valid on every service call.
        super().path_callback(path)
        reference = [point[:3].copy() for point in self.ref_path_list]
        speed = self.ref_speed
        distance = np.linalg.norm(self.robot_state[:2, 0] - goal[:2])
        if align_goal and distance <= self.goal_xy_tolerance:
            # Hold XY and let the same obstacle-aware MPC align the final yaw.
            # Repeated points avoid MPC's index-only arrival shortcut.
            state = np.array([self.robot_state[0, 0], self.robot_state[1, 0], goal[2]])
            reference = [state.reshape(3, 1).copy()
                         for _ in range(max(2 * self.receding, 2))]
            speed = 0.0
        else:
            for point in reference:
                if np.linalg.norm(point[:2, 0] - goal[:2]) < 1e-6:
                    point[2, 0] = goal[2]
        if self.enable_reverse:
            # Navfn provides forward geometric paths, not gear-labelled paths.
            # Without this row, RDA treats yaw as a gear and splits every bend.
            reference = [np.vstack((point, [[1.0]])) for point in reference]
        if not reference or not all(np.isfinite(point).all() for point in reference):
            raise ValueError("RDA reference path contains nonfinite states")
        self.ref_path_list = reference
        # MPC modifies reference yaw in place. Keep visualization data separate.
        self.rda_opt.update_ref_path([point.copy() for point in reference])
        return speed

    def transform_pose(self, pose, fallback_frame):
        result = copy.deepcopy(pose)
        result.header.frame_id = result.header.frame_id or fallback_frame
        result.header.stamp = rospy.Time(0)
        if result.header.frame_id != self.target_frame:
            result = self.listener.transformPose(self.target_frame, result)
        return result

    def handle_request(self, request):
        """Prepare the reference, time MPC.control, then return its first command."""
        response = PsdfMpcResponse()
        response.cmd_vel.header.frame_id = self.base_frame
        if self.stopping.is_set():
            return response
        with self.solve_lock:
            if self.stopping.is_set():
                return response
            try:
                pose = self.transform_pose(request.current_pose, "odom")
                self.robot_state = np.array([
                    pose.pose.position.x, pose.pose.position.y,
                    self.quat_to_yaw(pose.pose.orientation),
                ]).reshape(3, 1)
                if not np.isfinite(self.robot_state).all():
                    raise ValueError("RDA current pose is nonfinite")
                path = Path()
                path.header.frame_id = self.target_frame
                path.poses = [self.transform_pose(p, request.reference_path.header.frame_id)
                              for p in request.reference_path.poses]
                obstacles = self.request_obstacles()
                ref_speed = self.update_reference(path)
                started = time.perf_counter()
                success = False
                try:
                    velocity, info = self.rda_opt.control(self.robot_state, ref_speed, obstacles)
                    # The local solver returns its previous finite command on
                    # infeasibility. Reject that fallback rather than driving it.
                    status = self.rda_opt.rda.prob_su.status
                    success = (np.shape(velocity) == (2, 1)
                               and bool(np.isfinite(velocity).all())
                               and status in ("optimal", "optimal_inaccurate"))
                finally:
                    duration = time.perf_counter() - started
                    self._ctrl_elapsed_sum += duration
                    self._ctrl_call_count += 1
                    publish_solver_timing(self.timing_pub, "rda", self.run_id,
                                         duration, success, "MPC.control")
                if success and not self.stopping.is_set():
                    response.cmd_vel.twist = self.convert_to_twist(velocity)
                    response.success = True
                    self.publish_visualization(info, obstacles)
                else:
                    rospy.logwarn_throttle(1.0, "RDA rejected MPC command (status=%s)", status)
            except Exception as exc:
                rospy.logerr_throttle(1.0, "RDA service failed: %s", exc)
            response.cmd_vel.header.stamp = rospy.Time.now()
        return response

    def publish_visualization(self, info, obstacles):
        """Keep the local RDA views without letting a display error affect control."""
        try:
            self.rda_path_pub.publish(self.convert_to_path(info.get("opt_state_list", [])))
            self.ref_path_pub.publish(self.convert_to_path(self.ref_path_list))
            self.ref_states_pub.publish(self.convert_to_path(info.get("ref_traj_list", [])))
            self.obs_pub.publish(self.convert_to_markers(obstacles))
        except Exception as exc:
            rospy.logwarn_throttle(1.0, "RDA visualization failed: %s", exc)

    def shutdown_optimizer(self):
        """Release the local RDA solver's worker pool when a trial is stopped."""
        if self.stopping.is_set():
            return
        self.stopping.set()
        module = sys.modules.get("RDA_planner.rda_solver")
        pool = getattr(module, "pool", None)
        if pool is not None:
            module.pool = None
            # Do not acquire solve_lock: shutdown can interrupt a blocked solve.
            try:
                forced = stop_worker_pool(pool)
                if forced:
                    rospy.logwarn("RDA shutdown killed unresponsive workers: %s", forced)
            except Exception as exc:
                # Let rospy continue unregistering services/topics even if a
                # pool management thread failed to finish within the budget.
                rospy.logerr("RDA worker shutdown: %s", exc)


if __name__ == "__main__":
    # Change only this service process's pool factory, leaving the external
    # RDA solver and its numerical/parallel configuration untouched.
    sys.modules["RDA_planner.rda_solver"].Pool = ros_worker_pool
    controller = RdaMpcService()
    rospy.spin()
