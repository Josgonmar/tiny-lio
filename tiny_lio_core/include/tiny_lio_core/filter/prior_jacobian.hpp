#pragma once

#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::filter {

// Manifold Jacobian J of the prior residual with respect to the IEKF step, 18×18.
//
// The prior P (18×18) is defined in the tangent space at the propagated state x_prior: the true state is
// x = x_prior ⊞ δ, δ ~ N(0, P). The IEKF iterates x_k = x_prior ⊞ δ_k and looks for a step s in the tangent
// space at x_k, x_{k+1} = x_k ⊞ s. The prior residual as a function of that step is
//
//   δ(s) = (x_k ⊞ s) ⊟ x_prior  ≈  δ_k + J s,      δ_k = x_k ⊟ x_prior,      J = ∂δ/∂s |_{s=0}
//
// and J transports the prior information from the tangent space of x_prior to the one of x_k (it enters the
// normal equations as Jᵀ P⁻¹ J and Jᵀ P⁻¹ δ_k).
//
// Blocks (State::Idx), with the right perturbation of state.hpp (R ⊞ δθ = R Exp(δθ)):
//
//   rotation       : R_k = R_prior Exp(θ_k), θ_k = δ_k.segment<3>(Idx::R). By BCH for small s_θ,
//                    Log(Exp(θ_k) Exp(s_θ)) ≈ θ_k + J_r(θ_k)⁻¹ s_θ   ⇒   J_R = J_r(θ_k)⁻¹  (3×3, right Jacobian)
//   p, v, bg, ba, g: additive, so the block is the identity.
//
//   J = blkdiag( J_r(θ_k)⁻¹ , I₁₅ )
//
// Properties: J = I when x_k = x_prior (δ_k = 0); for a small θ_k, J_r(θ_k)⁻¹ ≈ I + ½ [θ_k]×.
//
// delta_k: x_k ⊟ x_prior, 18×1 (the rotation block is a rotation vector [rad], the others are in their own
//          units). Only its rotation block is used. Passing δ_k (and not the two states) avoids a second
//          boxminus, since the solver already needs δ_k.
//
// Validated against finite differences of (x_k ⊞ s) ⊟ x_prior in test/filter/test_prior_jacobian.cpp.
state::State::Cov prior_jacobian(const state::State::Tangent& delta_k) noexcept;

} // namespace tiny_lio_core::filter
