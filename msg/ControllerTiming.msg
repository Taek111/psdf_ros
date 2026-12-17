# The ROS stamp marks command completion for matching the active goal only.
std_msgs/Header header
string run_id
string planner
uint64 call_index
# Monotonic wall time spent inside the delegate's computeVelocityCommands().
duration wall_duration
# Return value of the nav_core interface, independent of solver success.
bool returned_ok
