#pragma once

#include <Eigen/Dense>

namespace tiny_lio_core::filter {

// Accumulates the measurement part of the IEKF normal equations over all the point-plane matches of a scan,
// WITHOUT building the dense N×18 Jacobian H.
//
// Per match j (see measurement_model.hpp):   y_j = 0 = h_j(x) + v_j,   h_j = r_j(x),   v_j ~ N(0, σ_j²)
//   innovation   z_j = y_j − h_j(x̂) = −r_j                          [m]
//   Jacobian     H_j = [ h_j | 0 ]  (1×18), h_j = point_plane_jacobian (1×6, columns (δθ, δp))
//   noise        R = diag(σ_j²)                                       [m²]
//
// Stacking the N matches, the filter only needs (information form of the Kalman gain):
//
//   HᵀR⁻¹H = Σ_j  H_jᵀ H_j / σ_j²   (18×18)        HᵀR⁻¹z = Σ_j  H_jᵀ z_j / σ_j²   (18×1)
//
// Because H_j is zero outside the first six columns (r does not depend on v, b_g, b_a, g), every term is zero
// outside the top-left 6×6 block / the first six entries. State::Idx::R = 0 and State::Idx::P = 3 are
// consecutive, so this 6×6 block is exactly the (δθ, δp) block of the 18×18 matrix. This class stores only
// that block; the caller expands it to 18×18 (topLeftCorner<6, 6>()) when it builds the normal equations.
//
//   information = Σ_j h_jᵀ h_j / σ_j²   (6×6)   units: θθ [1/rad²], θp [1/(rad·m)], pp [1/m²]
//   gradient    = Σ_j h_jᵀ z_j / σ_j²   (6×1)   units: θ [1/rad],   p [1/m]
//
// `information` is symmetric and positive semi-definite for any sequence of valid `add` calls (a sum of
// rank-1 terms a aᵀ / σ², σ² > 0). It is rank-deficient when the matched planes do not constrain every
// direction (e.g. only a floor: x, y and yaw are unobservable).
//
// No heap allocation: the object is a fixed-size 6×6 + 6×1, so it can be used inside the per-match loop.
struct MeasurementAccumulator
{
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> gradient    = Eigen::Matrix<double, 6, 1>::Zero();
    int                         count       = 0; // number of matches added since the last reset()

    // Adds one match.
    //   jacobian    : h_j = point_plane_jacobian(...), 1×6, columns (δθ, δp) [m/rad, m/m]
    //   residual_m  : r_j [m], as returned by the correspondence search (the innovation z_j = −r_j is formed
    //                 here, so that the sign lives in one tested place)
    //   variance_m2 : σ_j² [m²], must be > 0 (passes_gates already rejects σ² <= 0, so it never reaches here)
    void add(const Eigen::Matrix<double, 1, 6>& jacobian, double residual_m, double variance_m2) noexcept;

    // Back to the empty state (zero sums, count = 0). Call it once per scan, and before every IEKF iteration,
    // because the matches (and so H, z) are recomputed at each iterate.
    // Adds the sums of `other`: the result is that of having called add() here for its matches too. Used to combine the
    // partial sums of several threads.
    void merge(const MeasurementAccumulator& other) noexcept;

    void reset() noexcept;
};

} // namespace tiny_lio_core::filter
