# PSDF-ROS

ROS1 implementation of PSDF-MPC: a GPU-accelerated polygonal signed distance function (PSDF) embedded in a model predictive controller for real-time collision avoidance.

## Paper
- Title: GPU-Accelerated Polygonal Signed Distance Function for Real-Time Collision Avoidance
- Authors: Taekwon Ga, Jongeun Choi
- Affiliation: School of Mechanical Engineering, Yonsei University (Seoul, South Korea)

## Method (Short)
PSDF computes geometry-exact signed distances between a convex polygonal robot footprint and obstacle boundary edges, enabling differentiable, high-rate collision constraints. The core computation is a branch-free tensorized pipeline for batched GPU evaluation and automatic differentiation. These constraints are locally linearized inside an SQP-RTI MPC loop with a CPU/GPU split: GPU for PSDF values/gradients and CPU for sparse QP solves independent of obstacle feature count.

## Experiments
### Autonomous Parking (CARLA Simulator)
Ackermann vehicle parking in a cluttered lot. The maneuver is executed in two stages (approach and reverse-in), using PSDF inputs extracted from obstacle boundary edges.

![Autonomous parking in CARLA](assets/figures/autonomous_parking.png)

### Narrow Corridor Navigation (Gazebo Simulator)
Corridor navigation in a Gazebo benchmark with narrow passages and cluttered obstacles. PSDF-MPC is evaluated on representative trajectories in constrained environments.

![Narrow corridor navigation in Gazebo](assets/figures/narrow_corridor.png)

## Requirements
- ROS1 Melodic/Noetic with `nav_core`, `costmap_2d`, `laser_line_extraction`, `costmap_converter`, `ackermann_msgs`, `tf2`, `visualization_msgs`
- Python 3 with PyTorch, CasADi, ACADOS, `l4casadi` available to the ROS environment

## Build
```bash
cd ~/catkin_ws
rosdep install --from-paths src --ignore-src -r -y
catkin_make --pkg psdf_ros
source ~/catkin_ws/devel/setup.bash
```

## Run
Autonomous parking (CARLA):
```bash
roslaunch psdf_ros carla/carla_navigation.launch
```

Narrow corridor navigation (Gazebo):
```bash
roslaunch psdf_ros scout/scout_gazebo.launch
roslaunch psdf_ros scout/test_psdf.launch
```

TEB with Gazebo ground-truth localization (AMCL disabled by default):
```bash
roslaunch psdf_ros scout_gazebo.launch
roslaunch psdf_ros test_teb.launch use_amcl:=false
```
The Scout skid-steer plugin publishes the Gazebo world pose on `/odom` but
disables TF broadcasting. `test_teb.launch` bridges that pose to
`odom -> base_link` and publishes an identity `map -> odom` transform, so the
map must be aligned with the Gazebo world. The map YAML `origin` locates the
image in map coordinates; it is not an extra TF offset. Use `use_amcl:=true`
for scan-based localization instead. If another node already publishes
`odom -> base_link`, set `publish_odom_tf:=false` to avoid duplicate TF sources.
Stop the previous `test_teb.launch` before changing localization modes.
Verify the resulting chain with `rosrun tf tf_echo map base_link`.

RDA through the move_base service bridge, with Gazebo already running:
```bash
roslaunch psdf_ros test_rda.launch
```
Stop `test_teb.launch` and `rda_scout.launch` first. This launch uses the local
`rda_ros` core through `/rda_mpc`, sends move_base commands to `/cmd_vel`, and
starts `odom_to_tf.py`. Localization defaults to the same ground-truth setup
as the TEB test; `use_amcl:=true` enables AMCL. Use `publish_odom_tf:=false`
when an external odometry TF publisher is already running. Send a goal using
RViz's **2D Nav Goal**. `cmd_vel_topic:=/cmd_vel_fake` allows inspecting commands.

Repeated Scout experiments (PSDF / TEB / RDA, three segments × 100 trials each):
```bash
roslaunch psdf_ros experiment_autorun.launch use_rviz:=false
```
See [the experiment guide](docs/scout_experiments.md) for build requirements,
measurement definitions, configuration, and result files.

### Restarting manual Scout navigation

`test_psdf.launch`, `test_teb.launch`, and `test_rda.launch` now stop and
reset the Scout model's pose and velocity whenever they start. Keep `scout_gazebo.launch` running
in its own terminal and stop the previous navigation launch completely before
starting another. Wait for `Scout reset complete` before sending a new goal.
The default `reset_mode:=reset` keeps the existing model and plugins alive;
the robot returns to its initial pose without disappearing. This avoids the
model-unload path associated with the reported gzserver segmentation fault.
The world is briefly paused during the pose update, then its previous pause
state is restored; simulation time is never reset. Stopping navigation alone
leaves the robot in place; the next navigation launch resets it.

```bash
# Terminal 1: start Gazebo once and wait for the robot to appear.
roslaunch psdf_ros scout_gazebo.launch
# Terminal 2: Ctrl+C and repeat this command after getting stuck.
roslaunch psdf_ros test_psdf.launch x:=0.0 y:=0.0 z:=0.01 yaw:=0.0
# The same arguments work with test_teb.launch and test_rda.launch.
```

Select a named start pose with `spawn_point:=A`, `B`, `C`, or `D`:

```bash
roslaunch psdf_ros test_rda.launch spawn_point:=A
roslaunch psdf_ros test_psdf.launch spawn_point:=B
roslaunch psdf_ros test_teb.launch spawn_point:=C
# D works with all three launches as well.
```

Named poses come from `poses` in `config/scout/experiment_tasks.yaml` (meters,
yaw in radians). Override `spawn_points_file` to use another file with the same
structure. Named selection takes precedence over `x/y/z/yaw` and applies in
both `reset_mode:=reset` and `reset_mode:=respawn`; AMCL receives the selected
pose after the reset when enabled. Wait for completion before sending goals.

| Point | x | y | z | yaw |
| --- | ---: | ---: | ---: | ---: |
| A | 1.890 | -0.0459 | 0.01 | -0.2 |
| B | 9.2848 | -1.1449 | 0.01 | 0.0 |
| C | 14.8377 | -0.333 | 0.01 | 0.0 |
| D | 27.436 | -0.150 | 0.01 | 0.0 |

The default `spawn_point:=custom` preserves explicit `x/y/z/yaw` arguments,
defaulting to `(0, 0, 0.01)` with yaw `0` radians. Set
`respawn_robot:=false` to retain the existing robot and pose. The default
`gazebo_model_name:=scout` matches `scout_gazebo.launch`; if you started the
upstream Scout launcher directly, its model may be named `scout/`, in which
case pass `gazebo_model_name:=scout/`. For a custom robot namespace, also pass
`robot_namespace` and `robot_description_param` to match the running simulator.
The stop command is sent to the real simulator command topic, independently
of any planner `/cmd_vel_fake` remap; use `reset_cmd_vel_topic` if the simulator
listens elsewhere. AMCL receives the new pose when enabled. A reset failure
stops the navigation launch and reports the failed service.

`reset_mode:=respawn` explicitly selects the original delete/spawn behavior;
it reuses the URDF and reloads the five Scout controllers. The default mode
also spawns the robot if it is absent. Explicit deletion can still crash an
affected Gazebo plugin: the Python client cannot recover a crashed gzserver.
If the Gazebo terminal reports `Segmentation fault` / exit code `139`, stop
the old Gazebo launch, restart `scout_gazebo.launch`, then start navigation
with the default `reset_mode:=reset`. Retrying navigation alone cannot
restart the separate Gazebo server. A server backtrace is needed to identify
which plugin crashed; a ROS transport error alone does not establish this.

After rebuilding, manually verify each planner by moving the robot, stopping
its navigation launch, and relaunching at a different `x/y/yaw`. Confirm the
model returns to that pose, `/odom` and `/scan` resume, controllers are running
(`rosservice call /controller_manager/list_controllers`), and a new goal works.
Also check `respawn_robot:=false` leaves the model in place. TEB's existing
`/cmd_vel_fake` remap must be adjusted to `/cmd_vel` for an actual driving test.
