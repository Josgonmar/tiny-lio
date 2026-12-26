#include "tiny_lio_core/state/imu.hpp"

namespace tiny_lio_core::state {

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

    const Eigen::Matrix3d identity_3x3        = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d omega_skewsymmetric = manif::skew(omega_corrected); // [ω̂]×, shared by the three pose blocks

    // Continuous-time error dynamics  δx_dot = F δx + G n  (noise handled elsewhere).
    // F starts as ZERO: the bias and gravity rows have no continuous term, because their derivative
    // does not depend on the error state. Their "stay the same" behaviour comes from the identity
    // added in F_d below, NOT from F.
    //
    // δp, δθ and δv are the SE_2(3) errors, all in the BODY frame (δp = R̂ᵀ (p − p̂), δv = R̂ᵀ (v − v̂), to first
    // order; ρ and ν in state.hpp). These axes turn with the IMU, so the components of the errors change even if the
    // errors do not: d/dt R̂ᵀ = −[ω̂]× R̂ᵀ puts the same −[ω̂]× in the three diagonal blocks.
    State::Cov F = State::Cov::Zero();

    // δθ_dot = −[ω̂]× δθ − δb_g            (rotation error turns with the body; bias error drives it)
    F.block<3, 3>(State::Idx::R, State::Idx::R)  = -omega_skewsymmetric;
    F.block<3, 3>(State::Idx::R, State::Idx::BG) = -identity_3x3;

    // δp_dot = −[ω̂]× δp + δv
    F.block<3, 3>(State::Idx::P, State::Idx::P) = -omega_skewsymmetric;
    F.block<3, 3>(State::Idx::P, State::Idx::V) = identity_3x3;

    // δv_dot = −[ω̂]× δv − [a]× δθ − δb_a + R̂ᵀ δg   (a tilted measurement, accel bias error, gravity error)
    // The measurement and its bias are already in the body frame, so they need no rotation. Gravity is the only
    // world-frame vector here: R̂ᵀ takes it to the body frame, and it is the only place where F depends on R̂.
    F.block<3, 3>(State::Idx::V, State::Idx::R)  = -manif::skew(accel_corrected);
    F.block<3, 3>(State::Idx::V, State::Idx::V)  = -omega_skewsymmetric;
    F.block<3, 3>(State::Idx::V, State::Idx::BA) = -identity_3x3;
    F.block<3, 3>(State::Idx::V, State::Idx::G)  = state.R.rotation().transpose();

    // δb_g_dot = n_bg, δb_a_dot = n_ba, δg_dot = 0  ->  those rows of F stay zero.

    // First-order discretization of exp(F Δt): F_d = I + F Δt. The identity gives every block
    // "error at k+1 = error at k" on the diagonal; F·Δt adds the coupling accumulated in the step.
    // The ½ F² Δt² term (e.g. δθ -> δp) is dropped; the quadratic-convergence test checks this.
    const State::Cov F_d = State::Cov::Identity() + F * dt_secs;

    return F_d;
}

NoiseJacobian noise_jacobian()
{
    // Zero everywhere except the four blocks below: position and gravity have no noise input,
    // and each noise drives exactly one row block.
    NoiseJacobian G = NoiseJacobian::Zero();

    const Eigen::Matrix3d identity_3x3 = Eigen::Matrix3d::Identity();

    // δθ_dot = … − n_g            (the true rate is ω_m − b_g − n_g, hence the minus sign)
    G.block<3, 3>(State::Idx::R, NoiseIdx::NG) = -identity_3x3;

    // δv_dot = … − n_a            (accel noise and δv are both in the IMU frame: no rotation. Minus sign as above)
    G.block<3, 3>(State::Idx::V, NoiseIdx::NA) = -identity_3x3;

    // δb_g_dot = n_bg,  δb_a_dot = n_ba     (bias random walks)
    G.block<3, 3>(State::Idx::BG, NoiseIdx::NBG) = identity_3x3;
    G.block<3, 3>(State::Idx::BA, NoiseIdx::NBA) = identity_3x3;

    return G;
}

State::Cov propagate_covariance(
        const State&      state,             // nominal state at the START of the step (not propagated yet)
        const ImuSample&  imu_sample,        // raw IMU measurement of this step, used to build F_d
        const State::Cov& covariance,        // P_k: covariance of the error state before the step (18x18)
        const NoiseCov&   noise_density_cov, // Q_c: continuous noise densities squared (12x12), no Δt in it
        double            dt_secs)           // step length Δt [s]
{
    // F_d: discrete error-state transition matrix of this step (18x18), F_d ≈ I + F Δt.
    const State::Cov F_d = error_state_transition(state, imu_sample, dt_secs);

    // G: noise Jacobian (18x12), maps the IMU noise vector n into the error-state rates. No Δt.
    const NoiseJacobian G = noise_jacobian();

    // P_{k+1} (18x18) = F_d P_k F_dᵀ                 <- existing uncertainty, transported
    //                 + G Q_c Gᵀ Δt                  <- new uncertainty injected during the step
    const State::Cov P = F_d * covariance * F_d.transpose() + G * noise_density_cov * G.transpose() * dt_secs;

    return P;
}

} // namespace tiny_lio_core::state
