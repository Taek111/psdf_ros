#!/usr/bin/env python3
"""Broadcast odometry poses when the source publishes no matching TF.

Scout's Gazebo skid-steer plugin supplies the world pose on /odom with
broadcastTF disabled. Preserve its frame IDs and simulation timestamp.
Do not run this bridge alongside another odom-to-base TF broadcaster.
"""

import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry


class OdometryToTF:
    """Forward each odometry pose to TF without extrapolating stale data."""

    def __init__(self) -> None:
        self.broadcaster = tf2_ros.TransformBroadcaster()
        self.last_transform_key = None
        self.subscriber = rospy.Subscriber(
            "odom", Odometry, self.odom_callback, queue_size=1
        )

    def odom_callback(self, message: Odometry) -> None:
        """Keep the pose and timestamp in the odometry message's frames."""
        if not message.header.frame_id or not message.child_frame_id:
            rospy.logwarn_throttle(5.0, "Skipping odometry with empty TF frame IDs")
            return

        key = (
            message.header.frame_id,
            message.child_frame_id,
            message.header.stamp.to_nsec(),
        )
        # Gazebo can emit multiple poses during one /clock tick. TF accepts
        # only one sample per timestamp; allow earlier stamps after a reset.
        if key == self.last_transform_key:
            return

        transform = TransformStamped()
        transform.header = message.header
        transform.child_frame_id = message.child_frame_id
        transform.transform.translation.x = message.pose.pose.position.x
        transform.transform.translation.y = message.pose.pose.position.y
        transform.transform.translation.z = message.pose.pose.position.z
        transform.transform.rotation = message.pose.pose.orientation
        self.broadcaster.sendTransform(transform)
        self.last_transform_key = key


if __name__ == "__main__":
    rospy.init_node("odom_to_tf")
    node = OdometryToTF()
    rospy.spin()
