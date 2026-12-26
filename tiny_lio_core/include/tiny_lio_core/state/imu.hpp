#pragma once

#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::state {

// IMU noise vector n = (n_g, n_a, n_bg, n_ba): gyro noise, accel noise, gyro-bias random walk,
// accel-bias random walk. Each one is a 3-vector, so n has 12 components.
inline constexpr int NOISE_DIM = 12;

// Offsets of each block inside the noise vector n (and the rows/cols of Q, the columns of G).
struct NoiseIdx
{
    static constexpr int NG  = 0; // gyro noise        (3)
    static constexpr int NA  = 3; // accel noise       (3)
    static constexpr int NBG = 6; // gyro bias noise   (3)
    static constexpr int NBA = 9; // accel bias noise  (3)
};

using NoiseCov      = Eigen::Matrix<double, NOISE_DIM, NOISE_DIM>;  // Q: covariance of n
using NoiseJacobian = Eigen::Matrix<double, State::DOF, NOISE_DIM>; // G: ∂δx_dot/∂n (18x12)

// One raw IMU measurement. Both vectors are expressed in the IMU frame I and are NOT
// bias-corrected (the biases are part of the filter state).
struct ImuSample
{
    Eigen::Vector3d accel         = Eigen::Vector3d::Zero(); // specific force a_m       [m/s²]
    Eigen::Vector3d gyro          = Eigen::Vector3d::Zero(); // angular rate ω_m         [rad/s]
    double          timestamp_sec = 0.0;                     // measurement time         [s]
};

// IMU reading at time_sec, linear between two consecutive samples (before.timestamp_sec < after.timestamp_sec). It takes
// each sample as the value of ω and a AT its timestamp. time_sec is expected between the two (not checked: outside it
// extrapolates).
//
// It gives the constant measurement that `propagate` needs for a step [t_a, t_b] inside the interval of the two samples:
// the average of a linear function over [t_a, t_b] is its value at the midpoint, interpolate(before, after, (t_a + t_b)/2).
// For a whole interval this is the mean of the two samples.
ImuSample interpolate(const ImuSample& before, const ImuSample& after, double time_sec);

// Propagates the MEAN of the state over one IMU step of length dt_secs [s] (noise-free model).
// The measurement is assumed constant during the step, in the IMU frame, and the integration is exact under that
// assumption, so cutting a step in two does not change the result. Biases and gravity are unchanged.
// The covariance is not propagated here (that comes with the error-state Jacobians).
State propagate(const State& state, const ImuSample& imu_sample, double dt_secs);

// Discrete error-state transition matrix F_d (18x18) of one IMU step of length dt_secs [s]:
//
//   δx_{k+1} = F_d δx_k  (+ noise),     F_d ≈ I + F Δt   (first order in Δt)
//
// `state` is the nominal state at the START of the step. The error state uses the ordering of
// State::Idx and the right perturbation convention of State. F_d is the Jacobian of `propagate`
// with respect to the error state, and is validated against finite differences in
// test/state/test_jacobians.cpp.
State::Cov error_state_transition(const State& state, const ImuSample& imu_sample, double dt_secs);

// Noise Jacobian G (18x12) of the CONTINUOUS error dynamics  δx_dot = F δx + G n,
// with n ordered as in NoiseIdx. It does NOT contain Δt: the step length is applied once, in the
// covariance update  P_{k+1} = F_d P F_dᵀ + G Q_c Gᵀ Δt,  where Q_c holds the noise densities.
// It is CONSTANT: the IMU noise and the errors it drives (δθ, δv) are all in the body frame, so no rotation is
// involved.
NoiseJacobian noise_jacobian();

// Propagates the covariance of the error state over one IMU step of length dt_secs [s]:
//
//   P_{k+1} = F_d P_k F_dᵀ + G Q_c Gᵀ Δt
//
// The first term transports the uncertainty we already have; the second one adds the new
// uncertainty injected by the IMU noise during the step. Returns P_{k+1} (18x18).
State::Cov propagate_covariance(
        // Nominal state at the START of the step (before `propagate`): the one used to build
        // F_d, which depends on R̂ and on the bias-corrected measurements.
        const State&      state,
        // The raw IMU measurement of this step (gyro [rad/s], accel [m/s²]), used to build F_d.
        const ImuSample&  imu_sample,
        // P_k: covariance of the error state δx before the step. 18x18, symmetric, PSD, ordered as
        // State::Idx. Units per block: m², rad², (m/s)², (rad/s)², (m/s²)², (m/s²)² on the diagonal.
        const State::Cov& covariance,
        // Q_c: covariance of the noise vector n = (n_g, n_a, n_bg, n_ba), ordered as NoiseIdx.
        // 12x12, diagonal: the CONTINUOUS noise densities squared (σ_g², σ_a², σ_bg², σ_ba²),
        // so it does not contain Δt (Δt is applied once, inside this function).
        const NoiseCov&   noise_density_cov,
        // Length of the step [s].
        double            dt_secs);

// Γ₂(φ) = I/2 + A [φ]× + B [φ]×²,   A = (θ − sin θ)/θ³,   B = (cos θ − 1 + θ²/2)/θ⁴,   θ = ‖φ‖   (dimensionless)
//
// φ [rad] is the rotation vector turned during a step. Γ₂ replaces the ½ of ½ a Δt² when the body turns while it
// accelerates: R Γ₂(φ) a Δt² is the displacement due to a specific force a that is constant in the body frame.
Eigen::Matrix3d gamma_2(const Eigen::Vector3d& phi);

} // namespace tiny_lio_core::state
