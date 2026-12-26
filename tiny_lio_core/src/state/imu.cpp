#include "tiny_lio_core/state/imu.hpp"

#include <cmath>

namespace tiny_lio_core::state {

namespace {

// Rotation angle of a step below which gamma_2 uses its power series [rad]. The closed form of B subtracts nearly equal
// numbers and loses digits as θ -> 0 (it is 0/0 at θ = 0); at 0.03 rad its rounding error and the truncation error of
// the two-term series are about the same (~1e-9 relative). At 200 Hz this is 6 rad/s, so the series is the usual
// branch.
constexpr double kThetaThreshold = 0.03;

} // namespace

ImuSample interpolate(const ImuSample& before, const ImuSample& after, double time_sec)
{
    // Fraction of the way from `before` to `after`: 0 at the first sample, 1 at the second one.
    const double alpha = (time_sec - before.timestamp_sec) / (after.timestamp_sec - before.timestamp_sec);

    ImuSample sample;
    sample.gyro          = before.gyro + alpha * (after.gyro - before.gyro);
    sample.accel         = before.accel + alpha * (after.accel - before.accel);
    sample.timestamp_sec = time_sec;
    return sample;
}

// Discrete mean propagation: exact integral of  Ṙ = R [ω]×,  v̇ = R a + g,  ṗ = v  over the step, with ω = ω_m − b_g and
// a = a_m − b_a constant in the BODY frame. With φ = ω Δt, the rotation vector turned during the step:
//   R_{k+1} = R_k · Exp(φ)
//   v_{k+1} = v_k + g Δt + R_k J_l(φ) a Δt
//   p_{k+1} = p_k + v_k Δt + ½ g Δt² + R_k Γ₂(φ) a Δt²
// The body turns during the step, and so does the direction of a in the world. J_l(φ) and Γ₂(φ) account for it: they
// are Exp(ω τ) integrated once and twice over the step. Without rotation J_l = I and Γ₂ = I/2 (constant acceleration).
State propagate(const State& state, const ImuSample& imu_sample, double dt_secs)
{
    // Copy: biases and gravity are constant in the mean, and every other block is overwritten.
    State propagated_state = state;

    // Remove the biases from the raw measurements (both still in the IMU frame).
    const Eigen::Vector3d omega_corrected = imu_sample.gyro - state.bg;  // true angular rate [rad/s]
    const Eigen::Vector3d accel_corrected = imu_sample.accel - state.ba; // true specific force [m/s²]

    // Rotation vector turned during the step [rad]. rplus and ljac need it wrapped in a manif tangent object.
    // The scaling by dt goes BEFORE Exp, not after.
    const Eigen::Vector3d    phi            = omega_corrected * dt_secs;
    const manif::SO3Tangentd delta_rotation = phi;

    // Contribution of the specific force, in the world frame. Gravity is NOT in here: it is constant in the world
    // frame, so neither J_l nor Γ₂ applies to it.
    const Eigen::Vector3d force_delta_v = state.R.act(delta_rotation.ljac() * accel_corrected) * dt_secs;  // [m/s]
    const Eigen::Vector3d force_delta_p = state.R.act(gamma_2(phi) * accel_corrected) * dt_secs * dt_secs; // [m]

    // Everything below reads the OLD values from `state` and writes into the copy, so the
    // order of these lines does not matter (v_k is used by p, not v_{k+1}).
    propagated_state.R = state.R.rplus(delta_rotation);
    propagated_state.v = state.v + state.g * dt_secs + force_delta_v;
    propagated_state.p = state.p + state.v * dt_secs + 0.5 * state.g * dt_secs * dt_secs + force_delta_p;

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

Eigen::Matrix3d gamma_2(const Eigen::Vector3d& phi)
{
    const double          theta             = phi.norm();
    const Eigen::Matrix3d phi_skewsymmetric = manif::skew(phi);

    // The powers of [φ]× repeat ([φ]×³ = −θ² [φ]×), so the series Σ [φ]×ⁿ/(n+2)! has only two coefficients.
    double A = 0.0;
    double B = 0.0;

    if (theta >= kThetaThreshold) {
        A = (theta - std::sin(theta)) / (theta * theta * theta);
        B = (std::cos(theta) - 1.0 + 0.5 * theta * theta) / (theta * theta * theta * theta);

    } else {
        A = 1.0 / 6.0 - (theta * theta) / 120.0;
        B = 1.0 / 24.0 - (theta * theta) / 720.0;
    }

    return Eigen::Matrix3d::Identity() * 0.5 + A * phi_skewsymmetric + B * phi_skewsymmetric * phi_skewsymmetric;
}

} // namespace tiny_lio_core::state
