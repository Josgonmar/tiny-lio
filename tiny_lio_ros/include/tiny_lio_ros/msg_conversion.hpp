#pragma once

#include <Eigen/Dense>
#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <string>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_ros {

// ---------------------------------------------------------------- time

// Seconds as a double (as the core uses). Exact to ~0.2 µs for epoch times.
double to_seconds(const builtin_interfaces::msg::Time& stamp) noexcept;

// Inverse of to_seconds (nanoseconds rounded to the nearest). Precondition: time_sec >= 0.
builtin_interfaces::msg::Time to_ros_time(double time_sec) noexcept;

// ---------------------------------------------------------------- IMU

// sensor_msgs/Imu -> core sample. accel_scale multiplies the linear acceleration: 1 if the driver publishes m/s² (as
// REP 145 requires), 9.81 if it publishes g (some LiDAR-integrated IMUs do). Orientation and covariances are ignored.
tiny_lio_core::state::ImuSample from_ros_imu(const sensor_msgs::msg::Imu& msg, double accel_scale) noexcept;

// ---------------------------------------------------------------- odometry
//
// The state is ^W T_I (IMU in the world) with the RIGHT perturbation of SE_2(3): δp, δθ and δv are all in the IMU frame
// (state.hpp). To first order R = R̂ (I + [δθ]×), p = p̂ + R̂ δp, v = v̂ + R̂ δv. nav_msgs/Odometry wants:
//   - pose (and its covariance) in header.frame_id = W, ordered (x, y, z, rot_x, rot_y, rot_z): position error, then a
//     rotation error about the FIXED world axes, i.e. the LEFT perturbation R = Exp(δθ_W) R̂;
//   - twist (and its covariance) in child_frame_id = I: v_I = Rᵀ v and ω_I.
// Each covariance is J P Jᵀ with the 6×18 Jacobian of those quantities with respect to the error state δx.
using RosJacobian = Eigen::Matrix<double, 6, tiny_lio_core::state::State::DOF>;

// ∂(δp_W, δθ_W)/∂δx, with δp_W = p − p̂. Both errors are only rotated to the world:  δp_W = R̂ δp,  and from
// R̂ Exp(δθ) = Exp(R̂ δθ) R̂,  δθ_W = R̂ δθ.
//   rows 0-2: [R̂  0  0 0 0 0]       rows 3-5: [0  R̂  0 0 0 0]          (columns in State::Idx order)
RosJacobian pose_jacobian_ros(const tiny_lio_core::state::State& state);

// ∂(v_I, ω_I)/∂δx with v_I = Rᵀ v and ω_I = ω_m − b_g (ω_m is a measurement, not part of the state):
//   (R̂ Exp(δθ))ᵀ (v̂ + R̂ δv) ≈ (I − [δθ]×) (R̂ᵀ v̂ + δv) ≈ R̂ᵀ v̂ + δv + [R̂ᵀ v̂]× δθ
//   rows 0-2: [0  [R̂ᵀ v̂]×  I  0  0  0]     rows 3-5: [0  0  0  −I  0  0]
// δv is already the error in the IMU frame, but v_I also changes with the attitude used to rotate v, hence the δθ term.
// The angular-velocity covariance therefore has only the gyro-bias part (the gyro's own noise is not added).
RosJacobian twist_jacobian_ros(const tiny_lio_core::state::State& state);

// Odometry of the IMU: header.frame_id = odom_frame (W), child_frame_id = imu_frame (I).
// angular_velocity_imu : ω_I = ω_m − b_g [rad/s], in the IMU frame.
nav_msgs::msg::Odometry make_odometry(
        const tiny_lio_core::state::State&      state,
        const tiny_lio_core::state::State::Cov& covariance,
        const Eigen::Vector3d&                  angular_velocity_imu,
        double                                  time_sec,
        const std::string&                      odom_frame,
        const std::string&                      imu_frame);

// The transform odom_frame -> imu_frame, i.e. ^W T_I.
geometry_msgs::msg::TransformStamped make_transform(
        const tiny_lio_core::state::State& state,
        double                             time_sec,
        const std::string&                 odom_frame,
        const std::string&                 imu_frame);

} // namespace tiny_lio_ros
