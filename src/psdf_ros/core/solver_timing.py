"""Publish solver-call wall duration independently of ROS simulation time."""

import rospy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue


def publish_solver_timing(publisher, planner, run_id, duration, success, scope):
    """Emit one timestamped record, including failed optimization calls."""
    if publisher is None:
        return
    message = DiagnosticArray()
    message.header.stamp = rospy.Time.now()
    status = DiagnosticStatus()
    status.name = planner
    status.hardware_id = run_id
    status.level = DiagnosticStatus.OK if success else DiagnosticStatus.ERROR
    status.message = scope
    status.values = [KeyValue(key="duration_sec", value=str(duration))]
    message.status = [status]
    publisher.publish(message)
