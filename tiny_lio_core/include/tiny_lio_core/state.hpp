#pragma once

#include <manif/manif.h>

#include <Eigen/Dense>

namespace tiny_lio_core {

/**
 * Filter state x ∈ M = SO(3) × R^3 × R^3 × R^3 × R^3 × R^3   (nominal state)
 *
 * Error state δx lives in the tangent space R^18 (see Idx below).
 *
 * Conventions (decide and keep them consistent everywhere!):
 *   - R maps body(IMU) -> world:   p_world = R * p_imu + p
 *   - Right perturbation:          R_new = R * Exp(δθ)   (manif: R.plus(δθ))
 *   - Vector parts are plain additive: p_new = p + δp, etc.
 */
struct State
{
    // Offsets of each block inside the 18-dim error state / covariance.
    struct Idx
    {
        static constexpr int R  = 0;  // rotation        (3)
        static constexpr int P  = 3;  // position        (3)
        static constexpr int V  = 6;  // velocity        (3)
        static constexpr int BG = 9;  // gyro bias       (3)
        static constexpr int BA = 12; // accel bias      (3)
        static constexpr int G  = 15; // gravity         (3)
    };
    static constexpr int DOF = 18;

    using Tangent = Eigen::Matrix<double, DOF, 1>;
    using Cov     = Eigen::Matrix<double, DOF, DOF>;

    manif::SO3d     R  = manif::SO3d::Identity();
    Eigen::Vector3d p  = Eigen::Vector3d::Zero();
    Eigen::Vector3d v  = Eigen::Vector3d::Zero();
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    Eigen::Vector3d g  = Eigen::Vector3d(0.0, 0.0, -9.81);

    // x ⊞ δx  (retraction)
    State boxplus(const Tangent& dx) const;

    // this ⊟ other  (local difference, inverse of boxplus: other ⊞ (this ⊟ other) == this)
    Tangent boxminus(const State& other) const;
};

} // namespace tiny_lio_core
