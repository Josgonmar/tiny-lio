#include "tiny_lio_core/imu.hpp"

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

} // namespace tiny_lio_core
