# tiny-lio
The tiniest and simplest implementation of a lidar-inertial odometry algorithm based on a IEKFoM. Coded in C++ and ros2 to learn about the method.

Minimal FAST-LIO2-style LiDAR-inertial odometry (IEKFoM) written from scratch
with Eigen + [manif](https://github.com/artivis/manif). ROS 2 Jazzy.
Local mapping follows [PV-LIO](https://github.com/HViktorTsoi/PV-LIO)'s
[VoxelMap](https://github.com/hku-mars/VoxelMap), with a per-point covariance from the LiDAR ranging model.

## How it works
For every scan:

1. **Preprocess** the raw scan: blind/max range filter and 1-of-N decimation.
2. **Propagate** the state and covariance with the IMU up to the end of the scan.
3. **Deskew** every point to the end of the scan with the propagated trajectory.
4. **Downsample** the deskewed scan on a voxel grid, keeping the real point closest to each voxel's centroid.
5. **Update** the state with an iterated EKF on the manifold, using point-to-plane residuals against the voxel map.
6. **Insert** the scan in the map with the updated pose and its uncertainty.

The first scan initializes the filter from a static IMU window: gravity-aligned world, yaw 0, origin at the IMU.
**Keep the sensor still for the first ~0.5 s.**

## Packages
- `tiny_lio_core`: the filter, as a pure C++ library with no ROS dependencies (state, IMU, deskew, map, IEKF).
  Everything runs through `filter::LioPipeline`.
- `tiny_lio_ros`: the ROS 2 node. It converts messages and publishes the results.
  - The IMU and LiDAR callbacks run in parallel, each in its own callback group.
  - The LiDAR callback runs the filter.
  - The IMU callback publishes a high-rate prediction from the last update.

## Dependencies
- ROS 2 Jazzy, Eigen3
- manif, vendored as a submodule in `thirdparty/manif`:
  `git submodule update --init --recursive`

## Build & run
    colcon build --packages-up-to tiny_lio_ros
    source install/setup.bash
    ros2 launch tiny_lio_ros tiny_lio.launch.py

Launch arguments:

| Argument | Default | Meaning |
|---|---|---|
| `config` | `config/default.yaml` | parameter file |
| `use_sim_time` | `true` | use `/clock`: keep it `true` when playing a bag |
| `rviz` | `true` | start RViz |

With a bag:

    ros2 launch tiny_lio_ros tiny_lio.launch.py config:=/path/to/my_sensor.yaml
    ros2 bag play <bag> --clock

## Configuration
Every parameter, with its unit and its PV-LIO equivalent, is documented in
[`tiny_lio_ros/config/default.yaml`](tiny_lio_ros/config/default.yaml). The defaults are PV-LIO's Velodyne values.
For a new sensor, set at least these:

- `topics.imu`, `topics.lidar`, `frames.imu`
- `extrinsic.I_t_L`, `extrinsic.I_R_L`: the LiDAR pose in the IMU frame. This is the same convention as PV-LIO's `extrinsic_T` / `extrinsic_R`.
- `imu.accel_scale`: `9.81` if your IMU publishes acceleration in g.
- `noise.*`: these are noise densities. To convert a PV-LIO per-sample variance, divide it by the IMU rate in Hz.

## Supported LiDARs
The LiDAR type is detected from the fields of its `sensor_msgs/PointCloud2`. What matters is the per-point time
field:

| LiDAR | Time field | Meaning |
|---|---|---|
| Ouster | `t` | ns since the header stamp |
| Velodyne | `time` | s since the header stamp (negative offsets are fine) |
| Hesai, RoboSense | `timestamp` | absolute time (unit detected from its magnitude) |
| Livox (`PointCloud2` only, not `CustomMsg`) | `timestamp` or `offset_time` | absolute time, or ns since the stamp |

Driver layouts change between versions. If detection fails, the node logs the fields it found; compare them with
`ros2 topic echo --once <topic> --field fields`. A cloud without per-point times is refused, because it cannot be deskewed.

## Topics
| Topic | Type | Content |
|---|---|---|
| `odometry` | `nav_msgs/Odometry` | filter output at LiDAR rate, stamped at the end of each scan |
| `odometry/imu` | `nav_msgs/Odometry` | IMU-rate prediction from the last update |
| `cloud_registered` | `sensor_msgs/PointCloud2` | the deskewed scan in the `odom` frame (only when subscribed) |
| TF `odom` → `imu_link` | | from `odometry/imu`, or from `odometry` if `publish.tf_at_imu_rate: false` |

Both odometries describe the IMU:
- **Pose:** in `odom`, with its covariance ordered (x, y, z, rot_x, rot_y, rot_z) about the fixed `odom` axes.
- **Twist:** in the IMU frame.

## Tests
    colcon build --packages-up-to tiny_lio_ros
    ./build/tiny_lio_core/<test_name>      # or: cd build/tiny_lio_core && ctest
    cd build/tiny_lio_ros && ctest -R "test_cloud_conversion|test_msg_conversion"

The core is tested with GoogleTest. The Jacobians are checked with finite differences, and the full pipeline runs on
synthetic motion. The `tiny_lio_ros` tests cover message conversion and the odometry covariances.

## Status and limitations
- The map never shrinks: VoxelMap has no point removal.
- No loop closure: `odom` drifts slowly by design.
