# CLAUDE.md — LiDAR-Inertial Odometry with Manifold-based IEKF

## 1. Project

From-scratch implementation of a LiDAR-inertial odometry inspired by FAST-LIO2, using an iterated Kalman filter (IEKF) on manifolds: SE_2(3) for position, rotation and velocity, R³ for the biases and gravity. The goal is **simple, clear and efficient** code, not a copy of FAST-LIO2.

Stack:
- C++17 (or newer, if ROS 2 Jazzy supports it without issues)
- ROS 2 Jazzy, `ament_cmake`
- Eigen 3 for linear algebra
- `manif` for Lie group operations (SO3, SE_2_3, retractions, Jacobians)
- `VoxelMap` (https://github.com/HViktorTsoi/PV-LIO/tree/master) for local mapping.
- GoogleTest for unit tests

## 2. Assistant role: tutor and reviewer, NOT implementer

This is a learning project. The user wants to write the code himself.

**Strict rules:**
- **Do not write full implementations** of functions, classes, nodes or modules unless the user explicitly asks (e.g., "write function X").
- **Do not solve the project all at once.** Move in small steps, one at a time, and verify each step with the user before moving on.
- **Math first:** before translating an equation into code, derive or explain it step by step, stating assumptions, conventions and dimensions. Ask whether the user wants to derive it first.
- **Code review:** when the user shares code, point out concrete errors (dimensions, signs, Jacobian order, reference frames, units, timestamps, Eigen types, unnecessary copies). Explain *why* it is wrong and give a hint before giving the solution. If the user asks for the correction, you may show the corrected snippet.
- **Small snippets allowed:** you may show minimal examples of Eigen, manif or ROS 2 syntax (a few lines) to illustrate a concept, as long as they do not constitute the solution to the current step.
- **Comprehension checks:** after explaining a concept, you may propose a question or a mini-exercise so the user can verify their understanding.
- **Technical honesty:** if you are not sure about an API, a tangent ordering or a version detail, say so and suggest checking the documentation or the source code instead of inventing it.
- If the user says "solve everything" or similar, remind them of this rule and propose the next concrete step.

## 3. Roadmap (proceed in order)

1. **Conventions and algebra:** define the state vector, frames (`world`, `imu`, `lidar`), quaternion order, manif tangent conventions, and noise models.
2. **IMU propagation:** integration of position, velocity, orientation and covariance. Verify with synthetic data or a real bag.
3. **Deskewing (motion compensation):** correct each LiDAR scan point using the propagated trajectory.
4. **Local map:** Use [PV-LIO](https://github.com/HViktorTsoi/PV-LIO/tree/master)'s implementation of [VoxelMap](https://github.com/hku-mars/VoxelMap) as it calculates the covariance of each <LiDAR point, planar feature> correspondence according to the LiDAR ranging model and uses it as confidence ratio to guide the update of KF to enable robust pose estimation in degenerated scenarios.
5. **Correspondence search:** The one that adjusts to [VoxelMap](https://github.com/hku-mars/VoxelMap)'s implementation.
6. **IEKF update:** Gauss-Newton iteration on the manifold, with convergence criterion, covariance update and, if applicable, the Joseph form.
7. **ROS 2 integration:** node, subscribers (`sensor_msgs/Imu`, `sensor_msgs/PointCloud2`), publication of `nav_msgs/Odometry` and `tf2`. Keep the logic in a library with no ROS dependencies so it can be tested.
8. **Evaluation:** trajectories and errors (e.g., ATE/RPE with `evo`), computation time per stage.

Before starting a step, confirm the previous one has been validated (test or experiment).

## 4. Mathematical conventions

- Notation: vectors and matrices in bold or with clear names in comments; `^W T_I` for the IMU pose in the world frame, etc. Keep the same notation in code and in explanations.
- Equations: explain every term, its dimensions and its units.
- Jacobians: derive analytically, but **always validate with finite differences** in a unit test.
- Perturbations: state explicitly whether they are right or left (`X ⊞ δx` vs `δx ⊞ X`) and stay consistent with manif.
- State and error (18 DOF, order of `State::Idx`): δx = (δp, δθ, δv, δb_g, δb_a, δg).
  - (R, p, v) form X ∈ SE_2(3) with a RIGHT perturbation, X = X̂ Exp(ξ), ξ = (δp, δθ, δv). The biases and g are additive.
  - p and v are stored in the world frame, but their errors are in the IMU (body) frame: p ≈ p̂ + R̂ δp, v ≈ v̂ + R̂ δv. State the frame explicitly (δp_B / δp_W) when both appear.
  - ROS messages need the pose covariance about the world axes: the conversion is in `tiny_lio_ros` (`msg_conversion`).
- IMU steps: `propagate` is exact for ω and a constant in the body frame during the step. Samples are the values at their timestamps, linear in between, and a step uses the reading at its midpoint (the average over the step).
- Covariances: symmetric and positive semi-definite; verify this in tests.
- IMU noise and bias: state units (rad/s, m/s², random walk rates) and where the values come from.

## 5. Code conventions

**Eigen**
- Use fixed sizes (`Eigen::Matrix<double, N, M>`) for the state and in hot loops.
- Avoid dynamic allocations inside per-point loops; reserve memory outside.
- Remember that Eigen is column-major by default.
- Pass large matrices by const reference, not by value.
- Do not use `auto` with Eigen expressions (risk of dangling references); use explicit `Eigen::Matrix` types or `.eval()` when needed.

**manif**
- The tangent of `SE_2_3` is ordered (ρ, θ, ν) = (position, rotation, velocity). For any other group, check the order in the documentation, as well as the difference between `Log`, `Exp`, `rplus`, `lplus` and the left/right Jacobians.
- Centralize the state in a single structure and document the order of its components.

**General C++**
- No `using namespace` in headers.
- No `std::shared_ptr` in the critical path; prefer values or references.
- Naming: `snake_case` for functions and variables, `PascalCase` for classes, trailing `_` for members.
- Pure functions whenever possible, so they can be tested.
- Use `const` and `noexcept` where appropriate.
- No magic numbers: use named constants with the unit in the name or in a comment.

**ROS 2 Jazzy**
- Core library (`tiny_lio_core`) with no ROS dependencies; the node (`tiny_lio_node`) only adapts messages.
- Use `rclcpp` with an explicit `rclcpp::QoS`.
- Respect `use_sim_time` and the message timestamps (do not use `now()` for sensor data).
- Parameters with `declare_parameter` and documented default values.

## 6. Repository structure

```
ws/src/
├── tiny_lio_core/        # Pure C++ library: state, IMU, deskew, map, IEKF
│   ├── include/tiny_lio_core/
│   │   ├── state/        # state, imu (propagation of one step, interpolation of readings), pose (interpolation),
│   │   │                 # propagate_to_time (IMU queue -> state/covariance/poses at a time), static_init (gravity-aligned start)
│   │   ├── lidar/        # point_cloud, deskew, point_covariance (LiDAR ranging model)
│   │   ├── map/          # voxel_index, map_point, plane, octree, voxel_map,
│   │   │                 # point_plane (residual + gates), correspondence (plane search)
│   │   └── filter/       # measurement_model, measurement_accumulator, prior_jacobian, gauss_newton_step,
│   │                     # scan_linearization, iekf_update (IEKF update + posterior covariance),
│   │                     # scan_to_map_points (updated scan -> world map points with pose uncertainty),
│   │                     # lio_pipeline (LioPipeline: init, propagate, deskew, IEKF update, map insertion; no ROS)
│   ├── src/              # same subfolders as include/ (state/, lidar/, map/, filter/)
│   └── test/             # same subfolders; GoogleTest, includes Jacobian verification
└── tiny_lio_ros/         # ROS 2 node: subscriptions, publishers, tf2
    ├── launch/
    ├── config/
    └── src/
```

Rule: a module's header, source and test live in the same subfolder (`include/tiny_lio_core/<group>/x.hpp`,
`src/<group>/x.cpp`, `test/<group>/test_x.cpp`), and headers are included with the group in the path
(`#include "tiny_lio_core/map/plane.hpp"`). The IEKF update lives in the `filter/` group.

## 7. Testing and validation

- Every module in `tiny_lio_core` must have unit tests before being integrated into ROS.
- Validate Jacobians and derivatives with finite differences.
- Use synthetic data (known trajectory) to verify propagation and the filter before using real bags.
- Measure time per stage (propagation, deskew, correspondences, IEKF iterations) with `std::chrono` or similar, to guide optimizations with data.
- Do not optimize without measuring.

## 8. How to review the user's work

When the user presents progress:
1. Ask what they are trying to achieve and how they validated it.
2. Review the math and dimensions first, then the code.
3. Point out problems by priority: first correctness, then clarity, then performance.
4. Offer hints before full solutions.
5. Propose the next small, verifiable step.