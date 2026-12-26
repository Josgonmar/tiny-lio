# tiny-lio
Minimal FAST-LIO2-style LiDAR-inertial odometry (IEKFoM) written from scratch
with Eigen + [manif](https://github.com/artivis/manif) and ROS2 Jazzy. Local mapping follows [PV-LIO](https://github.com/HViktorTsoi/PV-LIO)'s [VoxelMap](https://github.com/hku-mars/VoxelMap), with a per-point covariance from the LiDAR ranging model.

> [!IMPORTANT]
> **Attention: this is a "for fun" learning project.**
>
> This is a "for fun" project to learn LiDAR-inertial odometry, using [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) and [PV-LIO](https://github.com/HViktorTsoi/PV-LIO) as the baseline. The name comes from the goal: to make it as simple as possible, very easy to read and follow.
>
> I used AI as a guiding tutor at every step of the development (see [CLAUDE.md](CLAUDE.md) if you are curious). I would state what I wanted to build, and the AI would break it into steps and sub-steps, describe each problem and ask me to derive the equations myself. It then checked my derivations, helped me implement them, and finally corrected the code and added comments.
> The main goal was a very clear implementation that I (or anyone else) can read and use as a reference for future work.
>
> Is it actually the simplest implementation possible? Probably not: the mapping part is more involved than a plain incremental k-d tree or octree, because I wanted the map to carry some notion of uncertainty. I found that idea interesting enough to justify the extra complexity.

## How it works
For every scan:

1. **Preprocess** the raw scan: blind/max range filter and 1-of-N decimation.
2. **Propagate** the state and covariance with the IMU up to the end of the scan (see [The filter](#the-filter)).
3. **Deskew** every point to the end of the scan with the propagated trajectory.
4. **Downsample** the deskewed scan on a voxel grid, keeping the real point closest to each voxel's centroid.
5. **Update** the state with an iterated EKF on the manifold, using point-to-plane residuals against the voxel map.
6. **Insert** the scan in the map with the updated pose and its uncertainty.

The first scan initializes the filter from a static IMU window: gravity-aligned world, yaw 0, origin at the IMU.
**Keep the sensor still for the first ~0.5 s.**

## The filter
The state has 18 degrees of freedom:

| Block | Lives on | Error |
|---|---|---|
| Position, rotation and velocity of the IMU in the world | SE_2(3), the "extended pose" | (δp, δθ, δv), all in the IMU frame |
| Gyro bias, accelerometer bias, gravity | R³ each | additive |

- **Error:** a right perturbation, `X_true = X̂ · Exp(ξ)` with `ξ = (δp, δθ, δv)`, which is manif's order for the SE_2(3) tangent.
- **Why SE_2(3):** the IMU noise and the errors it drives are all in the IMU frame. The noise Jacobian is then constant, and the orientation only enters the error dynamics through gravity.
- **IMU propagation:** exact when the angular rate and the specific force are constant in the IMU frame during a step, so it accounts for the body turning while it accelerates.
- **IMU readings:** taken as the values at their timestamps and as linear between two samples. Each step uses their average over the step.

The idea of propagating the pose jointly comes from [SE(3)-LIO](https://arxiv.org/abs/2603.16118), here with the velocity in the group too. Its uncertainty-aware motion compensation is not implemented.

## Packages
- `tiny_lio_core`: the filter, as a pure C++ library with no ROS dependencies (state, IMU, deskew, map, IEKF).
  Everything runs through `filter::LioPipeline`.
- `tiny_lio_ros`: the ROS 2 node. It converts messages and publishes the results.
  - The IMU and LiDAR callbacks run in parallel, each in its own callback group.
  - The LiDAR callback runs the filter.
  - The IMU callback publishes a high-rate prediction from the last update.
  - The accumulated map, if enabled, is built and published in a third callback group, so the filter does not wait for it.

## Dependencies
- ROS 2 Jazzy, Eigen3, oneTBB (`libtbb-dev`)
- [manif](https://github.com/artivis/manif) and [Bonxai](https://github.com/facontidavide/Bonxai) (voxel index of the accumulated map), vendored as submodules in `thirdparty/`:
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
| `dashboard` | `false` | live terminal view: sensor rates, filter state, timing, CPU and memory |

With a bag:

    ros2 launch tiny_lio_ros tiny_lio.launch.py config:=/path/to/my_sensor.yaml
    ros2 bag play <bag> --clock

## Configuration
Every parameter is documented in [`tiny_lio_ros/config/default.yaml`](tiny_lio_ros/config/default.yaml). There are default values, but for a new sensor, set at least these:

- `topics.imu`, `topics.lidar`, `frames.imu`
- `extrinsic.I_t_L`, `extrinsic.I_R_L`: the LiDAR pose in the IMU frame. `extrinsic_T` / `extrinsic_R`.
- `imu.accel_scale`: `9.81` if your IMU publishes acceleration in g.
- `noise.*`: these are noise densities.

## Supported LiDARs
The LiDAR type is detected from the fields of its `sensor_msgs/PointCloud2`. What matters is the per-point time
field:

| LiDAR | Time field | Meaning |
|---|---|---|
| Ouster | `t` | ns since the header stamp; s if `t` is a float (e.g. MVSim's simulated Ouster) |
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
| `map` | `sensor_msgs/PointCloud2` | the accumulated scans in the `odom` frame, for visualization (only with `publish.map: true`). Saved as a PCD file in `publish.map_save_dir` when the node stops (Ctrl+C) |
| TF `odom` → `imu_link` | | from `odometry/imu`, or from `odometry` if `publish.tf_at_imu_rate: false` |

Both odometries describe the IMU:
- **Pose:** in `odom`, with its covariance ordered (x, y, z, rot_x, rot_y, rot_z) about the fixed `odom` axes.
- **Twist:** in the IMU frame.

## Tests
    colcon build --packages-up-to tiny_lio_ros
    ./build/tiny_lio_core/<test_name>      # or: cd build/tiny_lio_core && ctest
    cd build/tiny_lio_ros && ctest -R "test_cloud_conversion|test_msg_conversion|test_display_map"

## Results

| Dataset | Sequence | Sensors | Duration / path | ATE RMSE | ATE max | Time per scan (p50 / p95) | Config |
|---|---|---|---|---|---|---|---|
| [MVSim](https://github.com/MRPT/mvsim) SLAM bench (simulated) | `office/walk` | Ouster OS1-32 (rolling shutter, 10 Hz) + IMU (200 Hz) | 232 s / 224 m | 0.006 m | 0.012 m | 4.6 / 9.6 ms | [`mvsim_office_walk.yaml`](tiny_lio_ros/config/mvsim_office_walk.yaml) |
| MVSim SLAM bench (simulated) | `stair_course/dog_course` (legged, 6 m climb) | same | 160 s / 108 m | 0.002 m | 0.005 m | 7.9 / 13.7 ms | [`mvsim_stair_dog_course.yaml`](tiny_lio_ros/config/mvsim_stair_dog_course.yaml) |
| MVSim SLAM bench (simulated) | `warehouse/aisles` | same | 218 s / 410 m | 0.013 m | 0.026 m | 10.3 / 18.2 ms | [`mvsim_warehouse_aisles.yaml`](tiny_lio_ros/config/mvsim_warehouse_aisles.yaml) |
| [NTU VIRAL](https://ntu-aris.github.io/ntu_viral_dataset/) (real, hexacopter) | `spms_01` | Ouster OS1-16 (horizontal one, 10 Hz) + VectorNav VN-100 (~389 Hz) | 418 s / 582 m | 0.059 m | 0.174 m | 12.7 / 26.3 ms | [`ntu_viral.yaml`](tiny_lio_ros/config/ntu_viral.yaml) |
| NTU VIRAL (real, hexacopter) | `spms_02` | same | 365 s / 749 m | 0.073 m | 0.210 m | 7.2 / 19.9 ms | [`ntu_viral.yaml`](tiny_lio_ros/config/ntu_viral.yaml) |
| NTU VIRAL (real, hexacopter) | `eee_03` | same | 180 s / 135 m | 0.026 m | 0.083 m | 19.2 / 36.0 ms | [`ntu_viral.yaml`](tiny_lio_ros/config/ntu_viral.yaml) |
| NTU VIRAL (real, hexacopter) | `nya_03` (indoor) | same | 409 s / 321 m | 0.025 m | 0.086 m | 11.3 / 19.2 ms | [`ntu_viral.yaml`](tiny_lio_ros/config/ntu_viral.yaml) |

How these numbers are obtained:
- **ATE** is the RMSE of the position error after an SE(3) alignment of the whole trajectory (Umeyama, no scale).
  The estimate (IMU poses from `odometry`) is moved to the ground-truth frame with the static extrinsic, and matched
  to the ground truth by timestamp.
- **NTU VIRAL**: the ground truth is the position of a prism tracked by a Leica station, so the estimate is moved to the
  prism (0.4 m from the IMU) and the ground truth is interpolated at each scan. The ground truth
  does not cover the whole recording (e.g. the station loses the prism at times): the ATE is computed on the scans that
  have it (`spms_01` 78 %, `spms_02` 72 %, `eee_03` 83 %, `nya_03` 96 %), and the path length is the one of the estimate.
  The noise was tuned on `spms_01`; the other sequences use the same file without changes.
- **Time per scan** is the wall time of one `LioPipeline::process_scan` call: preprocessing, propagation, deskew,
  IEKF update and map insertion. It was measured during a real-time (1×) bag replay, with up to four sequences running at
  once, on an AMD Ryzen 7 7745HX (Release build, `num_threads: 4`), with the power profile set to `performance`
  (`powerprofilesctl set performance`): with `balanced` the times are longer.
- Each MVSim sequence has its own config file, with the best configuration for each case. They do NOT hold the same values.
  All the NTU VIRAL sequences share one.

## Status and limitations
- The map never shrinks: VoxelMap has no point removal.
- No loop closure: `odom` drifts slowly by design.
- The published covariance is optimistic: do not take it at face value when fusing the odometry with other sensors.
  - Map planes count as independent of each other, although planes built from the same scans share their pose error.
  - It describes the pose relative to the map, so it does not include the accumulated drift.

## Citations

I'm using [Bonxai](https://github.com/facontidavide/Bonxai) for the visualization map. Thanks a lot to the author!

```bibtex
@misc{xu2021fastlio2fastdirectlidarinertial,
      title={FAST-LIO2: Fast Direct LiDAR-inertial Odometry}, 
      author={Wei Xu and Yixi Cai and Dongjiao He and Jiarong Lin and Fu Zhang},
      year={2021},
      eprint={2107.06829},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2107.06829}, 
}
```

```bibtex
@misc{yuan2022efficientprobabilisticadaptivevoxel,
      title={Efficient and Probabilistic Adaptive Voxel Mapping for Accurate Online LiDAR Odometry}, 
      author={Chongjian Yuan and Wei xu and Xiyuan Liu and Xiaoping Hong and Fu Zhang},
      year={2022},
      eprint={2109.07082},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2109.07082}, 
}
```

```bibtex
@misc{gomezespinosa2026mvsim,
  title         = {A Simulated {LiDAR}-Inertial Odometry Benchmark with Exact Trajectory and Map Ground Truth},
  author        = {G{\'o}mez-Espinosa, Ana and Torres-Moreno, Jos{\'e} Luis and Blanco-Claraco, Jos{\'e} Luis},
  year          = {2026},
  eprint        = {2611.35334},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```

```bibtex
@article{nguyen2022ntu,
  title = {NTU VIRAL: A Visual-Inertial-Ranging-Lidar Dataset, From an Aerial Vehicle Viewpoint},
  author = {Nguyen, Thien-Minh and Yuan, Shenghai and Cao, Muqing and Lyu, Yang and Nguyen, Thien Hoang and Xie, Lihua},
  journal = {The International Journal of Robotics Research},
  volume = {41},
  number = {3},
  pages = {270--280},
  year = {2022},
  doi = {10.1177/02783649211052312}
}
```

```bibtex
@misc{shin2026se3lio,
      title={SE(3)-LIO: Smooth IMU Propagation With Jointly Distributed Poses on SE(3) Manifold for Accurate and Robust LiDAR-Inertial Odometry}, 
      author={Gunhee Shin and Seungjae Lee and Jei Kong and Youngwoo Seo and Hyun Myung},
      year={2026},
      eprint={2603.16118},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2603.16118}, 
}
```
