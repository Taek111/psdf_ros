"""Publish solver-call wall duration independently of ROS simulation time."""

import rospy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue


def publish_solver_timing(publisher, planner, run_id, duration, success, scope, active_clusters=None,
                          query_sec=None):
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
    if active_clusters is not None:
        status.values.append(KeyValue(key="active_clusters", value=str(active_clusters)))
    if query_sec is not None:
        status.values.append(KeyValue(key="query_sec", value=str(query_sec)))
    message.status = [status]
    publisher.publish(message)
