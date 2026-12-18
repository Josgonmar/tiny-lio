#pragma once

#include "tiny_lio_core/filter/measurement_accumulator.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::filter {

// Result of one Gauss-Newton step of the IEKF.
struct GaussNewtonStep
{
    state::State::Tangent step;        // s: correction in the tangent space at x_k, x_{k+1} = x_k ⊞ s   (18×1)
    state::State::Cov     information; // A = Jᵀ P⁻¹ J + HᵀR⁻¹H, see below. At convergence A⁻¹ is the posterior
                                       // covariance in the tangent space at the final state.
    bool                  ok;          // false if A is not positive definite: `step` must not be used
};

// One Gauss-Newton step on the manifold of the MAP problem
//
//   C(s) = ½ (δ_k + J s)ᵀ P⁻¹ (δ_k + J s)  +  ½ Σ_j (z_j − H_j s)² / σ_j²
//
// where (see prior_jacobian.hpp and measurement_accumulator.hpp):
//   δ_k = x_k ⊟ x_prior                  18×1   how far the iterate is from the prior
//   J   = prior_jacobian(δ_k)            18×18  transports the prior from the tangent space at x_prior to x_k
//   P   : covariance of the prior in the tangent space at x_prior (18×18); here only P⁻¹ is needed
//   H_j, z_j = −r_j, σ_j²               one point-plane match, evaluated at x_k (summed by the accumulator)
//
// Setting ∂C/∂s = 0 gives the normal equations
//
//   A s = b,    A = Jᵀ P⁻¹ J + HᵀR⁻¹H          (18×18, symmetric positive definite)
//               b = HᵀR⁻¹z − Jᵀ P⁻¹ δ_k        (18×1)
//
// HᵀR⁻¹H and HᵀR⁻¹z come from `measurements`, which stores only the (δθ, δp) block: they are expanded to 18×18 /
// 18×1 by putting them at State::Idx::R (top-left 6×6 / first 6 entries) and ZEROS everywhere else (the
// measurements say nothing about v, b_g, b_a, g).
//
// For x_k = x_prior (δ_k = 0, J = I) this is the information form of the standard Kalman update,
// (P⁻¹ + HᵀR⁻¹H) s = HᵀR⁻¹z.
//
// x_prior      : propagated state (the linearization point of the prior).
// P_inverse    : P⁻¹ (18×18). The prior does not change during the iterations, so the caller inverts P ONCE per scan.
//                P must be positive definite (every component with a strictly positive variance).
// x_k          : current iterate.
// measurements : accumulated matches, computed at x_k (call reset() and recompute at every iterate).
//
// The system is solved with an LDLT factorization (no explicit inverse). If A is not positive definite
// (`ok == false`), `step` is zero.
//
// Validated in test/filter/test_gauss_newton_step.cpp against the dense textbook Kalman update on a linear
// problem, from the prior and from other iterates.
GaussNewtonStep gauss_newton_step(
        const state::State&           x_prior,
        const state::State::Cov&      P_inverse,
        const state::State&           x_k,
        const MeasurementAccumulator& measurements) noexcept;

} // namespace tiny_lio_core::filter
