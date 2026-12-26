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
// Blocks (State::Idx), with the right perturbation of state.hpp (X ⊞ s = X Exp(s)):
//
//   extended pose : X_k = X_prior Exp(ξ_k), with ξ_k = (δp, δθ, δv) = δ_k.segment<9>(Idx::P). The first 9 entries
//                   of δ(s) are Log(X_prior⁻¹ X_k Exp(s)) = Log(Exp(ξ_k) Exp(s)), and by BCH for small s
//                   Log(Exp(ξ_k) Exp(s)) ≈ ξ_k + J_r(ξ_k)⁻¹ s   ⇒   J_X = J_r(ξ_k)⁻¹  (9×9, right Jacobian of SE_2(3))
//   bg, ba, g     : additive, so the block is the identity.
//
//   J = blkdiag( J_r(ξ_k)⁻¹ , I₉ )
//
// Structure of J_r(ξ_k)⁻¹, by 3×3 blocks in the order (δp, δθ, δv), with J_θ = J_r(θ_k)⁻¹ the one of SO(3):
//
//   | J_θ  Q_p   0  |      Q_p depends on (ρ_k, θ_k) and Q_v on (ν_k, θ_k). They say that a step that only
//   |  0   J_θ   0  |      rotates also changes δp and δv: δp = J_l(δθ)⁻¹ R_priorᵀ (p − p_prior) depends on δθ
//   |  0   Q_v  J_θ |      even if p does not move (see State::boxminus).
//
// Properties: J = I when x_k = x_prior (δ_k = 0); for a small ξ_k, J_r(ξ_k)⁻¹ ≈ I + ½ ad(ξ_k), with
//   ad(ξ) = [ [θ]× [ρ]× 0 ; 0 [θ]× 0 ; 0 [ν]× [θ]× ].
//
// delta_k: x_k ⊟ x_prior, 18×1 (the rotation block is a rotation vector [rad], the others are in their own
//          units). Only its extended-pose block (the first 9 entries) is used. Passing δ_k (and not the two
//          states) avoids a second boxminus, since the solver already needs δ_k.
//
// Validated against finite differences of (x_k ⊞ s) ⊟ x_prior in test/filter/test_prior_jacobian.cpp.
state::State::Cov prior_jacobian(const state::State::Tangent& delta_k) noexcept;

} // namespace tiny_lio_core::filter
