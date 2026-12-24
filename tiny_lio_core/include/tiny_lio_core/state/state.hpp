#pragma once

#include <manif/manif.h>

#include <Eigen/Dense>

namespace tiny_lio_core::state {

/**
 * Filter state x ∈ M = SE_2(3) × R^3 × R^3 × R^3   (nominal state)
 *
 * X = (R, p, v) ∈ SE_2(3) is the "extended pose": rotation, position and velocity in one Lie group. As a matrix:
 *
 *       | R  p  v |        composition:  X1 X2 = (R1 R2, R1 p2 + p1, R1 v2 + v1)
 *   X = | 0  1  0 |        inverse:      X⁻¹   = (Rᵀ, −Rᵀ p, −Rᵀ v)
 *       | 0  0  1 |        exponential:  Exp(ρ, θ, ν) = (Exp(θ), J_l(θ) ρ, J_l(θ) ν)     J_l: left Jacobian of SO(3)
 *
 * The biases and gravity (bg, ba, g) are plain vectors.
 *
 * The state does NOT live in a vector space (X is a group element), so we cannot add and subtract
 * states like vectors. Instead the filter works with a small "error state" δx ∈ R^18 that lives
 * in the tangent space at the current state, and uses two operators to move between both worlds:
 *   - x ⊞ δx : apply a small error to a state          (boxplus,  "retraction")
 *   - x ⊟ y  : small error that takes y to x           (boxminus, "local difference")
 *
 * Conventions (decide and keep them consistent everywhere!):
 *   - Frames: W = world (gravity-aligned, z up), I = IMU body.
 *   - R maps body(IMU) -> world:   p_world = R * p_imu + p      (R = ^W R_I, p = ^W p_I)
 *   - Right perturbation:          X_new = X * Exp(ξ),   ξ = (δρ, δθ, δν)   (manif: X.rplus(ξ))
 *       -> R_new = R Exp(δθ)
 *          p_new = p + R J_l(δθ) δρ  ≈  p + R δρ
 *          v_new = v + R J_l(δθ) δν  ≈  v + R δν
 *       -> δρ, δθ and δν are all expressed in the BODY frame (they are applied on the right of X). The state itself
 *          is not: p and v are still in the WORLD frame. Only their errors are in the body frame.
 *   - bg, ba and g are plain additive: bg_new = bg + δbg, etc. (δbg, δba in the IMU frame, δg in the WORLD frame).
 *   - Units: p, δρ [m], v, δν [m/s], δθ [rad], bg [rad/s], ba [m/s²], g [m/s²].
 */
struct State
{
    // Offsets of each block inside the 18-dim error state δx and the covariance P.
    // Always use these instead of raw numbers, e.g. dx.segment<3>(State::Idx::V).
    // P, R, V follow the order of manif's SE_2(3) tangent (ρ, θ, ν), so dx.segment<9>(State::Idx::P) IS that tangent.
    struct Idx
    {
        static constexpr int P  = 0;  // position  δρ    (3)
        static constexpr int R  = 3;  // rotation  δθ    (3)
        static constexpr int V  = 6;  // velocity  δν    (3)
        static constexpr int BG = 9;  // gyro bias       (3)
        static constexpr int BA = 12; // accel bias      (3)
        static constexpr int G  = 15; // gravity         (3)
    };

    // Dimension of the error state: 9 (extended pose) + 3 * 3 (vector blocks). Note that this is NOT
    // the size of the state itself (the rotation is stored as a quaternion, 4 numbers, but has 3 DOF).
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
