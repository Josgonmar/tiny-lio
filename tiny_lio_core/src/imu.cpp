#include "tiny_lio_core/imu.hpp"

#include "tiny_lio_core/so3_utils.hpp"

namespace tiny_lio_core {

// Discrete mean propagation, with ω = ω_m − b_g and a_w = R_k (a_m − b_a) + g:
//   R_{k+1} = R_k · Exp(ω Δt)
//   v_{k+1} = v_k + a_w Δt
//   p_{k+1} = p_k + v_k Δt + ½ a_w Δt²
// R_k is held constant inside the step for the translational part (first-order approximation).

State propagate(const State& state, const ImuSample& imu_sample, double dt_secs)
{
    // Copy: biases and gravity are constant in the mean, and every other block is overwritten.
    State propagated_state = state;

    // Remove the biases from the raw measurements (both still in the IMU frame).
    Eigen::Vector3d omega_corrected = imu_sample.gyro - state.bg;  // true angular rate [rad/s]
    Eigen::Vector3d accel_corrected = imu_sample.accel - state.ba; // true specific force [m/s²]

    // Specific force -> world frame, then add gravity back: a_m has gravity removed (a_m = Rᵀ(a_w − g)).
    Eigen::Vector3d accel_world = state.R.act(accel_corrected) + state.g;

    // Rotation vector turned during the step [rad]. It is wrapped in a manif tangent object
    // because rplus only accepts those. The scaling by dt goes BEFORE Exp, not after.
    manif::SO3Tangentd delta_rotation = omega_corrected * dt_secs;

    // Everything below reads the OLD values from `state` and writes into the copy, so the
    // order of these lines does not matter (v_k is used by p, not v_{k+1}).
    propagated_state.R = state.R.rplus(delta_rotation);
    propagated_state.v = state.v + accel_world * dt_secs;
    propagated_state.p = state.p + state.v * dt_secs + 0.5 * accel_world * dt_secs * dt_secs;

    return propagated_state;
}

State::Cov error_state_transition(const State& state, const ImuSample& imu_sample, double dt_secs)
{
    // Same bias-corrected measurements (IMU frame) that `propagate` uses.
    const Eigen::Vector3d omega_corrected = imu_sample.gyro - state.bg;  // ω̂ [rad/s]
    const Eigen::Vector3d accel_corrected = imu_sample.accel - state.ba; // a  [m/s²]

    const Eigen::Matrix3d rotation_matrix = state.R.rotation(); // R̂ as a 3x3 matrix, computed once
    const Eigen::Matrix3d identity_3x3    = Eigen::Matrix3d::Identity();

    // Continuous-time error dynamics  δx_dot = F δx + G n  (noise handled elsewhere).
    // F starts as ZERO: the bias and gravity rows (and every diagonal block) have no continuous
    // term, because their derivative does not depend on the error state. Their "stay the same"
    // behaviour comes from the identity added in F_d below, NOT from F.
    State::Cov F = State::Cov::Zero();

    // δθ_dot = −[ω̂]× δθ − δb_g            (rotation error turns with the body; bias error drives it)
    F.block<3, 3>(State::Idx::R, State::Idx::R)  = -so3_utils::skew(omega_corrected);
    F.block<3, 3>(State::Idx::R, State::Idx::BG) = -identity_3x3;

    // δp_dot = δv
    F.block<3, 3>(State::Idx::P, State::Idx::V) = identity_3x3;

    // δv_dot = −R̂[a]× δθ − R̂ δb_a + δg   (a tilted measurement, accel bias error, gravity error)
    F.block<3, 3>(State::Idx::V, State::Idx::R)  = -rotation_matrix * so3_utils::skew(accel_corrected);
    F.block<3, 3>(State::Idx::V, State::Idx::BA) = -rotation_matrix;
    F.block<3, 3>(State::Idx::V, State::Idx::G)  = identity_3x3;

    // δb_g_dot = n_bg, δb_a_dot = n_ba, δg_dot = 0  ->  those rows of F stay zero.

    // First-order discretization of exp(F Δt): F_d = I + F Δt. The identity gives every block
    // "error at k+1 = error at k" on the diagonal; F·Δt adds the coupling accumulated in the step.
    // The ½ F² Δt² term (e.g. δθ -> δp) is dropped; the quadratic-convergence test checks this.
    const State::Cov F_d = State::Cov::Identity() + F * dt_secs;

    return F_d;
}

} // namespace tiny_lio_core
