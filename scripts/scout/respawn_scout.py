#!/usr/bin/env python3
"""Reset Scout at navigation startup, with optional model replacement."""

import math
import sys
import time
import xml.etree.ElementTree as ET

import rospy
from controller_manager_msgs.srv import ListControllers, LoadController, SwitchController
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import (DeleteModel, GetModelState, GetPhysicsProperties,
                             GetWorldProperties, SetModelState, SpawnModel)
from geometry_msgs.msg import Pose, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from std_srvs.srv import Empty

from psdf_ros.core.experiment_reset import pose_matches, wall_service_call


class ScoutRespawner:
    """Reset a live model without unloading plugins, or explicitly replace it."""

    def __init__(self):
        self.model_name = rospy.get_param("~model_name", "scout")
        self.mode = rospy.get_param("~reset_mode", "reset")
        if self.mode not in ("reset", "respawn"):
            raise ValueError("reset_mode must be reset or respawn")
        self.robot_namespace = "/" + str(rospy.get_param("~robot_namespace", "/")).strip("/")
        prefix = self.robot_namespace.rstrip("/")
        self.cmd_vel_topic = rospy.get_param("~reset_cmd_vel_topic", prefix + "/cmd_vel")
        self.odom_topic = rospy.get_param("~odom_topic", prefix + "/odom")
        self.timeout = float(rospy.get_param("~timeout", 30.0))
        self.controllers = rospy.get_param("~controllers", [])
        self.reset_amcl = rospy.get_param("~reset_amcl", False)
        description_param = rospy.get_param("~robot_description_param", "/robot_description")
        # Validate all input before deleting the existing robot.
        self.description = rospy.get_param(description_param)
        if not self.description.strip() or ET.fromstring(self.description).tag != "robot":
            raise ValueError("%s must contain a URDF robot" % description_param)
        if not self.model_name or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("model_name must be nonempty and timeout must be positive")
        if (not isinstance(self.controllers, list)
                or any(not isinstance(name, str) or not name for name in self.controllers)
                or len(set(self.controllers)) != len(self.controllers)):
            raise ValueError("controllers must be a list of distinct controller names")
        coordinates = self.spawn_coordinates()
        self.pose = Pose()
        self.pose.position.x, self.pose.position.y, self.pose.position.z = coordinates[:3]
        self.pose.orientation.z = math.sin(coordinates[3] / 2.0)
        self.pose.orientation.w = math.cos(coordinates[3] / 2.0)
        self.odom = None
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=1)
        self.world = self.service("/gazebo/get_world_properties", GetWorldProperties)

    def spawn_coordinates(self):
        """Resolve a named experiment pose or retain explicit launch coordinates."""
        point = str(rospy.get_param("~spawn_point", "custom")).strip().upper()
        defaults = {"x": 0.0, "y": 0.0, "z": 0.01, "yaw": 0.0}
        if point == "CUSTOM":
            pose = {key: rospy.get_param("~" + key, value) for key, value in defaults.items()}
        elif point in ("A", "B", "C", "D"):
            poses = rospy.get_param("~spawn_config/poses", {})
            if not isinstance(poses, dict) or not isinstance(poses.get(point), dict):
                raise ValueError("spawn_points_file must define poses/%s" % point)
            pose = poses[point]
            if not all(key in pose for key in defaults):
                raise ValueError("Spawn point %s must define x, y, z, yaw" % point)
        else:
            raise ValueError("spawn_point must be A, B, C, D, or custom (got %r)" % point)
        coordinates = [float(pose[key]) for key in defaults]
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("Spawn coordinates must be finite")
        rospy.loginfo("Scout spawn_point=%s: x=%.4f y=%.4f z=%.4f yaw=%.4f",
                      point, *coordinates)
        return coordinates

    def odom_callback(self, message):
        self.odom = (message.header.stamp.to_sec(), time.monotonic())

    def service(self, name, service_type):
        """Bound service discovery using wall time, including paused simulations."""
        try:
            rospy.wait_for_service(name, timeout=self.timeout)
        except rospy.ROSException as error:
            raise RuntimeError("Waiting for %s failed: %s. Check the Gazebo terminal; "
                               "restart scout_gazebo.launch if gzserver exited." % (name, error)) from error
        proxy = rospy.ServiceProxy(name, service_type)

        def call(*args, **kwargs):
            try:
                return wall_service_call(proxy, name, self.timeout, *args, **kwargs)
            except TimeoutError:
                raise
            except RuntimeError as error:
                # Never blindly retry a mutation whose response was lost.
                raise RuntimeError("Service %s failed for model %s: %s. Check the "
                                   "Gazebo terminal; restart scout_gazebo.launch if "
                                   "gzserver exited." % (name, self.model_name, error)) from error

        return call

    def wait_until(self, predicate, description):
        """Wait for Gazebo state without depending on simulation clock ticks."""
        deadline = time.monotonic() + self.timeout
        while not rospy.is_shutdown():
            if predicate():
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for " + description)
            time.sleep(0.05)
        raise rospy.ROSInterruptException("Shutdown during Scout respawn")

    def stop_robot(self):
        """Flush the drive plugin's retained command before changing the model."""
        velocity = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
        self.wait_until(lambda: velocity.get_num_connections() > 0, "Scout cmd_vel subscriber")
        for _ in range(5):
            velocity.publish(Twist())
            time.sleep(0.05)
        return velocity

    def wait_ready(self, reset_stamp, reset_wall):
        """A model entry is insufficient: require a drive subscriber and new odom."""
        velocity = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)

        def ready():
            velocity.publish(Twist())
            if rospy.Time.now().to_sec() < reset_stamp:
                raise RuntimeError("Simulation clock rewound during Scout respawn")
            odom = self.odom
            return (velocity.get_num_connections() > 0 and odom is not None
                    and all(math.isfinite(value) for value in odom)
                    and odom[0] > reset_stamp and odom[1] >= reset_wall
                    and time.monotonic() - odom[1] <= 1.0)

        self.wait_until(ready, "fresh post-reset %s and cmd_vel subscriber; check /clock" % self.odom_topic)

    def model_exists(self):
        """Distinguish an absent model from a failed Gazebo query."""
        reply = self.world()
        if not reply.success:
            raise RuntimeError("Gazebo model query failed: " + reply.status_message)
        return self.model_name in reply.model_names

    def run(self):
        """Keep plugin instances alive by default to avoid model-unload crashes."""
        exists = self.model_exists()
        if self.mode == "reset" and exists:
            self.reset_pose()
        else:
            self.replace_model()
        if self.reset_amcl:
            self.publish_initial_pose()
        rospy.loginfo("Scout %s complete: %s at (%.3f, %.3f, %.3f)",
                      self.mode, self.model_name, self.pose.position.x,
                      self.pose.position.y, self.pose.position.z)

    def reset_pose(self):
        """Stop motion and reset pose/twist while preserving the world's pause state."""
        get_physics = self.service("/gazebo/get_physics_properties", GetPhysicsProperties)
        pause = self.service("/gazebo/pause_physics", Empty)
        unpause = self.service("/gazebo/unpause_physics", Empty)
        set_state = self.service("/gazebo/set_model_state", SetModelState)
        get_state = self.service("/gazebo/get_model_state", GetModelState)
        velocity = self.stop_robot()
        physics = get_physics()
        if not physics.success:
            raise RuntimeError("Gazebo physics query failed: " + physics.status_message)
        state = ModelState()
        state.model_name = self.model_name
        state.reference_frame = "world"
        state.pose = self.pose
        state.twist = Twist()
        changed_pause = False
        reset_failed = False
        pending_mutation = False
        try:
            if not physics.pause:
                pause()
                changed_pause = True
            rospy.loginfo("Resetting Gazebo model %s using set_model_state", self.model_name)
            reply = set_state(state)
            if not reply.success:
                raise RuntimeError("Gazebo pose reset failed: " + reply.status_message)
            actual = get_state(self.model_name, "world")
            if not actual.success:
                raise RuntimeError("Gazebo pose verification failed: " + actual.status_message)
            if not pose_matches(actual.pose, self.pose):
                raise RuntimeError("Gazebo did not apply the requested reset pose")
            reset_stamp, reset_wall = rospy.Time.now().to_sec(), time.monotonic()
        except Exception as error:
            reset_failed = True
            pending_mutation = (isinstance(error, TimeoutError)
                                and getattr(error, "service_name", "").endswith(
                                    ("pause_physics", "set_model_state")))
            raise
        finally:
            if changed_pause and not pending_mutation:
                try:
                    unpause()
                except Exception as error:
                    if not reset_failed:
                        raise
                    # Keep the original failed service visible if gzserver died.
                    rospy.logerr("Also failed to restore Gazebo pause state: %s", error)
            elif pending_mutation:
                rospy.logerr("Gazebo reset response timed out; inspect physics state before retrying")
        for _ in range(3):
            velocity.publish(Twist())
            time.sleep(0.05)
        if not physics.pause:
            self.wait_ready(reset_stamp, reset_wall)
        else:
            rospy.loginfo("Scout pose reset applied while paused; odometry readiness awaits unpause")

    def replace_model(self):
        """Explicit replacement may expose Gazebo plugin destructor bugs."""
        self.delete = self.service("/gazebo/delete_model", DeleteModel)
        self.spawn = self.service("/gazebo/spawn_urdf_model", SpawnModel)
        physics = self.service("/gazebo/get_physics_properties", GetPhysicsProperties)()
        if not physics.success:
            raise RuntimeError("Gazebo physics query failed: " + physics.status_message)
        if physics.pause:
            raise RuntimeError("Gazebo physics is paused; unpause it before replacing Scout")
        if self.model_exists():
            self.stop_robot()
            rospy.loginfo("Deleting Gazebo model %s", self.model_name)
            reply = self.delete(self.model_name)
            if not reply.success:
                raise RuntimeError("Gazebo deletion failed: " + reply.status_message)
            self.wait_until(lambda: not self.model_exists(), "model deletion")

        reset_stamp, reset_wall = rospy.Time.now().to_sec(), time.monotonic()
        reply = self.spawn(
            model_name=self.model_name,
            model_xml=self.description,
            robot_namespace=self.robot_namespace,
            initial_pose=self.pose,
            reference_frame="world",
        )
        if not reply.success:
            raise RuntimeError("Gazebo spawn failed: " + reply.status_message)
        self.wait_until(self.model_exists, "model spawn")
        self.restore_controllers()
        self.wait_ready(reset_stamp, reset_wall)

    def restore_controllers(self):
        """A new gazebo_ros_control plugin needs new controller instances."""
        if not self.controllers:
            return
        manager = self.robot_namespace.rstrip("/") + "/controller_manager/"
        list_controllers = self.service(manager + "list_controllers", ListControllers)
        load = self.service(manager + "load_controller", LoadController)
        switch = self.service(manager + "switch_controller", SwitchController)
        current = {item.name: item.state for item in list_controllers().controller}
        for name in self.controllers:
            if name not in current and not load(name).ok:
                raise RuntimeError("Failed to reload controller: " + name)
        pending = [name for name in self.controllers if current.get(name) != "running"]
        if pending:
            reply = switch(start_controllers=pending, stop_controllers=[],
                           strictness=2, start_asap=True,
                           timeout=rospy.Duration(self.timeout))
            if not reply.ok:
                raise RuntimeError("Failed to start Scout controllers")

        def running():
            current = {item.name: item.state for item in list_controllers().controller}
            return all(current.get(name) == "running" for name in self.controllers)

        self.wait_until(running, "Scout controllers to report running")

    def publish_initial_pose(self):
        """Correct AMCL if it consumed pre-respawn odometry during startup."""
        publisher = rospy.Publisher("/initialpose", PoseWithCovarianceStamped, queue_size=1)
        self.wait_until(lambda: publisher.get_num_connections() > 0, "AMCL initialpose subscriber")
        message = PoseWithCovarianceStamped()
        message.header.frame_id = "map"
        message.pose.pose = self.pose
        message.pose.covariance[0] = 0.25
        message.pose.covariance[7] = 0.25
        message.pose.covariance[35] = (math.pi / 12.0) ** 2
        for _ in range(3):
            message.header.stamp = rospy.Time.now()
            publisher.publish(message)
            time.sleep(0.1)


def main():
    """Keep a required launch node alive after success; fail the launch on error."""
    rospy.init_node("respawn_scout")
    try:
        ScoutRespawner().run()
    except rospy.ROSInterruptException:
        return 0
    except Exception as error:
        rospy.logfatal("Scout reset/respawn failed: %s", error)
        return 1
    # required=true shuts navigation down on failure, so do not exit on success.
    rospy.spin()
    return 0


if __name__ == "__main__":
    sys.exit(main())
