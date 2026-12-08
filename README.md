# Deep Drive APEX

ROS 2 autonomy for an RC car, from Gazebo simulation to physical driving.
Learned LiDAR–inertial odometry, SLAM, reconnaissance and map-guided control
share the same driving core across both environments.

## Simulation

![Recorded Gazebo driving demonstration](simulation/ros2_ws/src/apex_fusion_research/doc/images/race/gazebo_carrera.gif)

The car explores the track, builds its own map and uses that map for subsequent
laps. [Simulation demonstrations, results and setup](simulation/README.md).

## Real vehicle

![Real-vehicle SLAM, estimated trajectory and control results](real_vehicle/docs/paper/20261024_220316/figures/real_vehicle_execution.png)

The accepted physical run completed two laps without contact, with **no reverse
on the second lap**. Lap times were **29.644 / 10.875 s**; the second-lap selected
speed-reference MAE was **0.054 m/s against the onboard estimate**.

[Real-vehicle results, control figures, data and SSH instructions](real_vehicle/README.md)
· [Technical documentation](docs/00_index.md).

## Quick start (simulation)

Requires Ubuntu 24.04 with ROS 2 Jazzy and Gazebo; see the
[Linux installation guide](docs/03_installation_linux.md) or the
[Windows/WSL2 guide](docs/04_installation_windows.md).

```bash
git clone https://github.com/Santiago23florido/Deep-Drive-APEX.git
cd Deep-Drive-APEX/simulation/ros2_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -r -y
cd ../..

# Builds the workspace, starts Gazebo + RViz and arms the recognition tour
./simulation/tools/sim/apex_sim_up.sh --scenario baseline --rviz --arm
```

Add `--skip-build` on later runs. Other scenarios, direct `ros2 launch` usage and
the real-vehicle commands are in the [Quick Start guide](docs/05_quick_start.md).
