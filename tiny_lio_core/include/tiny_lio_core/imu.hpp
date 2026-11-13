#pragma once

#include "tiny_lio_core/state.hpp"

namespace tiny_lio_core {

// One raw IMU measurement. Both vectors are expressed in the IMU frame I and are NOT
// bias-corrected (the biases are part of the filter state).
struct ImuSample
{
    Eigen::Vector3d accel         = Eigen::Vector3d::Zero(); // specific force a_m       [m/s²]
    Eigen::Vector3d gyro          = Eigen::Vector3d::Zero(); // angular rate ω_m         [rad/s]
    double          timestamp_sec = 0.0;                     // measurement time         [s]
};

// Propagates the MEAN of the state over one IMU step of length dt_secs [s] (noise-free model).
// The measurement is assumed constant during the step. Biases and gravity are unchanged.
// The covariance is not propagated here (that comes with the error-state Jacobians).
State propagate(const State& state, const ImuSample& imu_sample, double dt_secs);

// Discrete error-state transition matrix F_d (18x18) of one IMU step of length dt_secs [s]:
//
//   δx_{k+1} = F_d δx_k  (+ noise),     F_d ≈ I + F Δt   (first order in Δt)
//
// `state` is the nominal state at the START of the step. The error state uses the ordering of
// State::Idx and the right perturbation convention of State. F_d is the Jacobian of `propagate`
// with respect to the error state, and is validated against finite differences in
// test/test_jacobians.cpp.
State::Cov error_state_transition(const State& state, const ImuSample& imu_sample, double dt_secs);

} // namespace tiny_lio_core
