#pragma once

#include <Eigen/Dense>

namespace tiny_lio_core::lidar {

// Standard deviations of the LiDAR ranging model (one return = a range and a beam direction).
struct SensorSigmas
{
    double range_m     = 0.0; // σ_r: noise of the measured range, ALONG the beam [m]
    double bearing_rad = 0.0; // σ_θ: noise of the beam direction, per axis perpendicular to the beam [rad]
};

// Covariance of ONE LiDAR point caused by the sensor noise only, expressed in the world frame.
//
// Model: p_L = r · u, with r = |p_L| the range and u = p_L / r the unit beam direction. To first
// order, with independent zero-mean noises δr ~ (0, σ_r²) and δu ⊥ u of variance σ_θ² per axis:
//
//   δp_L = u δr + r δu     =>   Σ_L = σ_r² u uᵀ + r² σ_θ² (I − u uᵀ)
//
// i.e. an ellipsoid with variance σ_r² along the beam and (r σ_θ)² across it (it grows with the
// distance). Rotating to the world frame, Σ_W = W_R_L Σ_L W_R_Lᵀ, which has the same form with
// u_W = W_R_L u.
//
// p_L     : the point in the LiDAR frame [m]. PRECONDITION: |p_L| > 0 (a point at the sensor has no
//           direction). Filter by minimum range BEFORE calling this; checked only by assert.
// sigmas  : noise of the sensor, see SensorSigmas
// W_R_L   : rotation LiDAR -> world [-]. Only the rotation is needed (a translation does not
//           change a covariance); the translation and the pose uncertainty are NOT included here:
//           they couple the point with the filter state and belong to the IEKF update (step 6).
//
// Returns the 3×3 symmetric positive semi-definite covariance [m²], in the world frame.
Eigen::Matrix3d point_covariance(const Eigen::Vector3d& p_L, const SensorSigmas& sigmas, const Eigen::Matrix3d& W_R_L);

} // namespace tiny_lio_core::lidar
