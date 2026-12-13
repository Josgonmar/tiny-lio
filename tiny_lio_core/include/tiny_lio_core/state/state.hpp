#pragma once

#include <manif/manif.h>

#include <Eigen/Dense>

namespace tiny_lio_core::state {

/**
 * Filter state x ∈ M = SO(3) × R^3 × R^3 × R^3 × R^3 × R^3   (nominal state)
 *
 * The state does NOT live in a vector space (R is a rotation), so we cannot add and subtract
 * states like vectors. Instead the filter works with a small "error state" δx ∈ R^18 that lives
 * in the tangent space at the current state, and uses two operators to move between both worlds:
 *   - x ⊞ δx : apply a small error to a state          (boxplus,  "retraction")
 *   - x ⊟ y  : small error that takes y to x           (boxminus, "local difference")
 *
 * Conventions (decide and keep them consistent everywhere!):
 *   - Frames: W = world (gravity-aligned, z up), I = IMU body.
 *   - R maps body(IMU) -> world:   p_world = R * p_imu + p      (R = ^W R_I, p = ^W p_I)
 *   - Right perturbation:          R_new = R * Exp(δθ)   (manif: R.rplus(δθ))
 *       -> δθ is expressed in the BODY frame (it is applied on the right of R).
 *   - Vector parts are plain additive: p_new = p + δp, etc. (δp, δv, ... are in the WORLD frame).
 *   - Units: p [m], v [m/s], bg [rad/s], ba [m/s²], g [m/s²], δθ [rad].
 */
struct State
{
    // Offsets of each block inside the 18-dim error state δx and the covariance P.
    // Always use these instead of raw numbers, e.g. dx.segment<3>(State::Idx::V).
    struct Idx
    {
        static constexpr int R  = 0;  // rotation        (3)
        static constexpr int P  = 3;  // position        (3)
        static constexpr int V  = 6;  // velocity        (3)
        static constexpr int BG = 9;  // gyro bias       (3)
        static constexpr int BA = 12; // accel bias      (3)
        static constexpr int G  = 15; // gravity         (3)
    };

    // Dimension of the error state: 3 (rotation) + 5 * 3 (vector blocks). Note that this is NOT
    // the size of the state itself (SO3 is stored as a quaternion, 4 numbers, but has 3 DOF).
    static constexpr int DOF = 18;

    using Tangent = Eigen::Matrix<double, DOF, 1>;   // error state δx
    using Cov     = Eigen::Matrix<double, DOF, DOF>; // covariance of δx

    manif::SO3d     R  = manif::SO3d::Identity();          // orientation of the IMU in the world
    Eigen::Vector3d p  = Eigen::Vector3d::Zero();          // position of the IMU in the world      [m]
    Eigen::Vector3d v  = Eigen::Vector3d::Zero();          // velocity of the IMU in the world      [m/s]
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();          // gyroscope bias (IMU frame)            [rad/s]
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();          // accelerometer bias (IMU frame)        [m/s²]
    Eigen::Vector3d g  = Eigen::Vector3d(0.0, 0.0, -9.81); // gravity in the world frame   [m/s²]

    // x ⊞ δx  (retraction): returns the state obtained by applying the error delta_x to this one.
    State boxplus(const Tangent& delta_x) const;

    // this ⊟ other  (local difference): the error that takes `other` to `this`.
    // It is the inverse of boxplus:  other ⊞ (this ⊟ other) == this
    Tangent boxminus(const State& other) const;
};

} // namespace tiny_lio_core::state
