#include "tiny_lio_core/filter/prior_jacobian.hpp"

namespace tiny_lio_core::filter {

state::State::Cov prior_jacobian(const state::State::Tangent& delta_k) noexcept
{
    // J = blkdiag(J_r(θ_k)⁻¹, I₁₅). Start from the identity: the vector blocks (p, v, b_g, b_a, g) are additive,
    // so (x_k ⊞ s) ⊟ x_prior changes one-to-one with s there. Only the rotation block is overwritten below.
    // (Named P, not J, only in this file: not to be confused with the covariance P of the filter.)
    state::State::Cov P = state::State::Cov::Identity();

    // θ_k: rotation vector [rad] of R_priorᵀ R_k, i.e. the rotation block of δ_k = x_k ⊟ x_prior. Wrapped in a
    // manif tangent object because only that type provides the SO(3) Jacobians (same as State::boxplus does).
    manif::SO3Tangentd rotation = delta_k.segment<3>(state::State::Idx::R);

    // Right Jacobian inverse J_r(θ_k)⁻¹ (3×3), from BCH: Log(Exp(θ_k) Exp(s_θ)) ≈ θ_k + J_r(θ_k)⁻¹ s_θ.
    // Right (not left) because the perturbation is R ⊞ δθ = R Exp(δθ). It is ≈ I + ½ [θ_k]× for small θ_k.
    P.block<3, 3>(0, 0)         = rotation.rjacinv();

    return P;
}

} // namespace tiny_lio_core::filter