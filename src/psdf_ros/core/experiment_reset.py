"""Reset a stopped Scout to an exact named pose without perturbing /clock."""

import math
import threading
import time

import rospy
from gazebo_msgs.srv import (GetModelState, GetPhysicsProperties, SetModelState,
                             SetModelStateRequest)
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from std_srvs.srv import Empty
from tf.transformations import quaternion_from_euler

from psdf_ros.core.experiment import pose_close


def wall_service_call(proxy, name, timeout, *args, **kwargs):
    """Bound a single ROS call in wall time; never retry an uncertain mutation.

    rospy's service timeout covers discovery, not the response. A stalled call
    remains in a daemon thread; callers must abort the reset after a timeout,
    because the server may still complete the original request later.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise TimeoutError("No wall time remains for service " + name)
    completed = threading.Event()
    result = {}

    def invoke():
        try:
            result["reply"] = proxy(*args, **kwargs)
        except Exception as error:
            result["error"] = error
        finally:
            completed.set()

    threading.Thread(target=invoke, name="scout_service_" + name.rsplit("/", 1)[-1],
                     daemon=True).start()
    deadline = time.monotonic() + timeout
    while not completed.wait(min(0.05, max(0.0, deadline - time.monotonic()))):
        if rospy.is_shutdown() or time.monotonic() >= deadline:
            error = TimeoutError("Service %s did not complete within %.2fs wall time; "
                                 "the request may still complete. Reset aborted; no retry issued."
                                 % (name, timeout))
            error.service_name = name
            raise error
    if "error" in result:
        raise RuntimeError("Service %s failed: %s" % (name, result["error"])) from result["error"]
    return result["reply"]


def pose_matches(actual, target, position_tolerance=0.03, angle_tolerance=0.03):
    """Compare all three position axes and normalized quaternion orientation."""
    differences = [getattr(actual.position, axis) - getattr(target.position, axis)
                   for axis in ("x", "y", "z")]
    first = [getattr(actual.orientation, axis) for axis in ("x", "y", "z", "w")]
    second = [getattr(target.orientation, axis) for axis in ("x", "y", "z", "w")]
    if not all(math.isfinite(value) for value in differences + first + second):
        return False
    norm = math.sqrt(sum(value * value for value in first)
                     * sum(value * value for value in second))
    if norm <= 1e-12:
        return False
    dot = abs(sum(a * b for a, b in zip(first, second))) / norm
    return (sum(value * value for value in differences) <= position_tolerance ** 2
            and dot >= math.cos(angle_tolerance / 2.0))


class ExperimentReset:
    """Reset pose and velocity, then require fresh odometry and localization.

    Default resets retain Gazebo plugins and controllers. They never delete the
    model or reset simulation time. ``pose_snapshot`` returns (x/y/yaw, stamp,
    received_wall); optional ``odom_snapshot`` returns (x, y, stamp, received_wall,
    ...) as used by ExperimentRunner. Ground-truth mode skips AMCL publication.
    """

    def __init__(self, model_name, limits, pose_snapshot, velocity_pub,
                 odom_snapshot=None, use_amcl=True):
        self.model_name = model_name
        self.limits = limits
        self.pose_snapshot = pose_snapshot
        self.odom_snapshot = odom_snapshot
        self.use_amcl = use_amcl
        self.velocity_pub = velocity_pub
        self.initialpose_pub = (rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=10)
                                if use_amcl else None)
        self.pause = rospy.ServiceProxy("/gazebo/pause_physics", Empty)
        self.unpause = rospy.ServiceProxy("/gazebo/unpause_physics", Empty)
        self.set_model = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.get_model = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        self.get_physics = rospy.ServiceProxy("/gazebo/get_physics_properties", GetPhysicsProperties)

    def _call(self, proxy, name, deadline, *args):
        return wall_service_call(proxy, "/gazebo/" + name,
                                 deadline - time.monotonic(), *args)

    def reset(self, pose):
        """Apply exact pose/twist, resume physics, and confirm post-reset data."""
        if not all(math.isfinite(float(pose[axis])) for axis in ("x", "y", "z", "yaw")):
            raise ValueError("Reset coordinates must be finite")
        startup_timeout = self.limits["startup_timeout_sec"]
        deadline = time.monotonic() + startup_timeout
        for service in ("pause_physics", "unpause_physics", "set_model_state",
                        "get_model_state", "get_physics_properties"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Gazebo reset service discovery timed out")
            rospy.wait_for_service("/gazebo/" + service, timeout=remaining)
        while not self._call(self.get_model, "get_model_state", deadline,
                             self.model_name, "world").success:
            self._check_deadline(deadline, "Gazebo model did not appear: " + self.model_name)
            time.sleep(0.05)
        physics = self._call(self.get_physics, "get_physics_properties", deadline)
        if not physics.success:
            raise RuntimeError("Gazebo physics query failed: " + physics.status_message)
        if physics.pause:
            raise RuntimeError("Gazebo physics is paused; unpause it before starting autorun")
        while self.velocity_pub.get_num_connections() == 0:
            self._check_deadline(deadline, "Scout cmd_vel subscriber did not appear")
            time.sleep(0.05)
        for _ in range(5):
            self.velocity_pub.publish(Twist())
            time.sleep(0.05)
        request = SetModelStateRequest()
        request.model_state.model_name = self.model_name
        request.model_state.reference_frame = "world"
        request.model_state.twist = Twist()
        for axis in ("x", "y", "z"):
            setattr(request.model_state.pose.position, axis, pose[axis])
        q = quaternion_from_euler(0, 0, pose["yaw"])
        orientation = request.model_state.pose.orientation
        orientation.x, orientation.y, orientation.z, orientation.w = q
        paused = False
        pending_mutation = False
        reset_failed = False
        try:
            self._call(self.pause, "pause_physics", deadline)
            paused = True
            reply = self._call(self.set_model, "set_model_state", deadline, request)
            if not reply.success:
                raise RuntimeError("Gazebo pose reset failed: " + reply.status_message)
            state = self._call(self.get_model, "get_model_state", deadline, self.model_name, "world")
            if not state.success:
                raise RuntimeError("Gazebo pose verification failed: " + state.status_message)
            if not pose_matches(state.pose, request.model_state.pose):
                raise RuntimeError("Gazebo did not apply the requested start pose")
            reset_stamp = rospy.Time.now().to_sec()
            reset_wall = time.monotonic()
        except Exception as error:
            reset_failed = True
            pending_mutation = (isinstance(error, TimeoutError)
                                and getattr(error, "service_name", "").endswith(
                                    ("pause_physics", "set_model_state")))
            raise
        finally:
            if paused and not pending_mutation:
                try:
                    # Reserve a separate bounded cleanup call even if the reset
                    # deadline elapsed. Never reissue a pending mutation.
                    wall_service_call(self.unpause, "/gazebo/unpause_physics", startup_timeout)
                except Exception as error:
                    if not reset_failed:
                        raise
                    rospy.logerr("Also failed to restore Gazebo physics: %s", error)
            elif pending_mutation:
                rospy.logerr("Gazebo reset response timed out; inspect physics state before retrying")
        deadline = time.monotonic() + self.limits["localization_timeout_sec"]
        if self.use_amcl:
            while self.initialpose_pub.get_num_connections() == 0:
                self._check_deadline(deadline, "AMCL initialpose subscriber did not appear")
                self.velocity_pub.publish(Twist())
                time.sleep(0.05)
            message = PoseWithCovarianceStamped()
            message.header.frame_id = "map"
            message.pose.pose = request.model_state.pose
            message.pose.covariance = [0.0] * 36
            for _ in range(3):
                message.header.stamp = rospy.Time.now()
                self.initialpose_pub.publish(message)
                self.velocity_pub.publish(Twist())
                time.sleep(0.1)
        reason = "No fresh post-reset odometry/localization"
        while True:
            self._check_deadline(deadline, reason)
            self.velocity_pub.publish(Twist())
            now_ros, now_wall = rospy.Time.now().to_sec(), time.monotonic()
            if now_ros < reset_stamp:
                raise RuntimeError("Simulation clock rewound during Scout reset")
            odom_ready = True
            if self.odom_snapshot is not None:
                odom = self.odom_snapshot()
                odom_ready = (odom is not None and len(odom) >= 4
                              and all(math.isfinite(float(value)) for value in odom[:4])
                              and odom[2] > reset_stamp and odom[3] >= reset_wall
                              and now_wall - odom[3] <= 1.0)
            snapshot = self.pose_snapshot()
            if snapshot is not None:
                actual, stamp, received = snapshot
                fresh = (stamp >= reset_stamp and received >= reset_wall
                         and now_ros > reset_stamp)
                settled = now_wall - reset_wall >= self.limits["reset_settle_sec"]
                close = pose_close(actual, pose,
                                   self.limits["localization_position_tolerance"],
                                   self.limits["localization_yaw_tolerance"])
                if fresh and settled and close and odom_ready:
                    return
                reason = ("No fresh post-reset odometry; check /clock and the odom publisher"
                          if not odom_ready else "Localization did not settle at the requested start pose")
            time.sleep(0.05)

    @staticmethod
    def _check_deadline(deadline, description="Localization did not settle at the requested start pose"):
        if rospy.is_shutdown():
            raise RuntimeError("ROS shutdown during reset")
        if time.monotonic() >= deadline:
            raise RuntimeError(description)
