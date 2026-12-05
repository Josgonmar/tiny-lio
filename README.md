# tiny-lio
The tiniest and simplest implementation of a lidar-inertial odometry algorithm based on a IEKFoM. Coded in C++ and ros2 to learn about the method.

Minimal FAST-LIO2-style LiDAR-inertial odometry (IEKFoM) written from scratch
with Eigen + [manif](https://github.com/artivis/manif). ROS 2 Jazzy.

## Dependencies
- ROS 2 Jazzy, Eigen3
- manif, vendored as a submodule in `thirdparty/manif`:
  `git submodule update --init --recursive`

## Build & run
    colcon build --packages-up-to tiny_lio_ros
    source install/setup.bash
    ros2 launch tiny_lio_ros tiny_lio.launch.py
