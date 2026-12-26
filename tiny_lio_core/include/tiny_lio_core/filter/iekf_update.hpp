#pragma once

#include <Eigen/Dense>

#include "tiny_lio_core/filter/scan_linearization.hpp"
#include "tiny_lio_core/lidar/point_cloud.hpp"
#include "tiny_lio_core/map/voxel_map.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::filter {

// Parameters of the iterated update.
struct IekfParams
{
    LinearizationParams linearization;              // sensor model, gates, minimum range (see scan_linearization.hpp)
    int                 max_iterations         = 4; // Gauss-Newton steps at most (PV-LIO: 4)
    double              rotation_tolerance_rad = 1e-3; // converged when ‖s_θ‖ < this [rad] ...
    double              position_tolerance_m   = 1e-3; // ... and ‖s_p‖ < this [m]  (PV-LIO: 1e-3 per component)
};

// Result of the iterated update.
struct IekfResult
{
    state::State      state; // x after the update (the last iterate, converged or not)
    state::State::Cov covariance
            = state::State::Cov::Zero(); // posterior covariance of `state` (18×18), in the
                                         // tangent space at `state` (right perturbation, see state.hpp):
                                         // T A⁻¹ Tᵀ, symmetric positive definite. If no update was done
                                         // (ok == false, or iterations == 0) it is the input P unchanged.
    state::State::Cov information = state::State::Cov::Zero(); // A = Jᵀ P⁻¹ J + HᵀR⁻¹H of the last iterate, in the
                                                               // tangent space of the iterate that was linearized (for
                                                               // diagnostics: `covariance` is derived from it)
    int               iterations  = 0;                         // Gauss-Newton steps taken
    int               matches     = 0;     // point-plane matches of the LAST linearization: few matches means
                                           // the update is mostly the prior (lost tracking)
    bool              converged   = false; // the last step was below both tolerances. false if max_iterations
                                           // was reached: the state is still the best iterate, but the caller
                                           // should know
    bool              ok          = false; // false if P is not positive definite or a step failed
                                           // (A not positive definite): `state` is then the last good iterate
};

// Iterated EKF update of the state with one deskewed LiDAR scan (the "measurement update" of FAST-LIO / PV-LIO), as
// Gauss-Newton on the manifold:
//
//   x_0 = x_prior
//   for k = 0, 1, …, max_iterations − 1:
//     1. accumulate_scan_matches(x_k, …)   matches, H_j, z_j = −r_j, σ_j² at x_k             (scan_linearization.hpp)
//     2. s = gauss_newton_step(x_prior, P⁻¹, x_k, matches)    A s = b, A = JᵀP⁻¹J + HᵀR⁻¹H   (gauss_newton_step.hpp)
//     3. x_{k+1} = x_k ⊞ s
//     4. stop if ‖s_θ‖ < rotation_tolerance_rad and ‖s_p‖ < position_tolerance_m (the converged step is applied)
//
// s_θ and s_p are the rotation block (rad) and position block (m) of s (State::Idx::R, State::Idx::P). The other blocks
// (v, b_g, b_a, g) take part in the step but not in the convergence test: the LiDAR measures pose, and a small pose
// step means the linearization has stopped changing.
//
// x_prior    : propagated state (the linearization point of the prior)
// P          : its covariance in the tangent space at x_prior (18×18). Must be symmetric positive definite (every
//              component with a strictly positive variance): it is inverted ONCE here, and `ok` is false otherwise.
// I_T_L      : LiDAR -> IMU extrinsics (see measurement_model.hpp)
// scan       : deskewed cloud, points in the LiDAR frame at one common reference time. It is NOT re-deskewed with each
//              iterate (first-order approximation, as in FAST-LIO / PV-LIO)
// map        : local VoxelMap (read only)
//
// Posterior covariance. The cost C(s) of gauss_newton_step is the negative log-posterior of the step, a Gaussian whose
// precision is its Hessian A = JᵀP⁻¹J + HᵀR⁻¹H, so the true state is x_{k} ⊞ u with u ~ N(s, A⁻¹), where x_k is the
// LAST linearized iterate and s its step. The filter needs the error e in the tangent space of the RETURNED state,
// x = (x_k ⊞ s) ⊞ e. For the biases and gravity e = u − s. For the extended pose, with u = s + d and d small,
//
//   e = Log( (X_k Exp(s))⁻¹ X_k Exp(u) ) = Log( Exp(s)⁻¹ Exp(s + d) ) ≈ Log( Exp(s)⁻¹ Exp(s) Exp(J_r(s) d) ) = J_r(s) d
//
// so, with s_X = (s_p, s_θ, s_v) the first 9 entries of s,
//
//   T = blkdiag( J_r(s_X), I₉ ),     covariance = T A⁻¹ Tᵀ     (symmetrized: (C + Cᵀ)/2)
//
// It is J_r and not J_r⁻¹ as in prior_jacobian because the direction is the opposite one: there a step applied on the
// group is expressed as a change of the tangent vector; here a change of the tangent vector (d) is expressed as a
// step (e).
//
// T is within ~½‖s_X‖ of the identity: negligible once converged (‖s_θ‖, ‖s_p‖ < 1e-3), noticeable if the loop stops at
// max_iterations. The Joseph form is not needed: A⁻¹ is the inverse of a SUM of positive semi-definite matrices, so it
// is symmetric positive definite by construction (there is no subtraction (I − KH)P that could lose it).
//
// With no matches the measurement terms are zero, the step returns to the prior, and the result is x_prior.
//
// Does not allocate in the loop: fixed-size Eigen only (the accumulator, A and b are 6×6 / 18×18 / 18×1).
//
// Validated in test/filter/test_iekf_update.cpp on a synthetic scene with a known pose.
IekfResult iekf_update(
        const state::State&      x_prior,
        const state::State::Cov& P,
        const Eigen::Isometry3d& I_T_L,
        const lidar::PointCloud& scan,
        const map::VoxelMap&     map,
        const IekfParams&        params) noexcept;

} // namespace tiny_lio_core::filter
