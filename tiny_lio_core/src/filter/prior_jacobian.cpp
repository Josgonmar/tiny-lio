#include "tiny_lio_core/filter/prior_jacobian.hpp"

namespace tiny_lio_core::filter {

state::State::Cov prior_jacobian(const state::State::Tangent& delta_k) noexcept
{
    // J = blkdiag(J_r(ξ_k)⁻¹, I₉). Start from the identity: the biases and gravity are additive, so (x_k ⊞ s) ⊟ x_prior
    // changes one-to-one with s there. Only the 9×9 extended-pose block is overwritten below.
    state::State::Cov J = state::State::Cov::Identity();

    // ξ_k = (δp, δθ, δv): the SE_2(3) part of δ_k = x_k ⊟ x_prior, i.e. Log(X_prior⁻¹ X_k). Wrapped in a manif tangent
    // object because only that type provides the Jacobians (same as State::boxplus does).
    const manif::SE_2_3Tangentd xi = delta_k.segment<9>(state::State::Idx::P);

    // Right Jacobian inverse J_r(ξ_k)⁻¹ (9×9), from BCH: Log(Exp(ξ_k) Exp(s)) ≈ ξ_k + J_r(ξ_k)⁻¹ s.
    // Right (not left) because the perturbation is X ⊞ s = X Exp(s). The block starts at Idx::P, the first of the
    // three.
    J.block<9, 9>(state::State::Idx::P, state::State::Idx::P) = xi.rjacinv();

    return J;
}

} // namespace tiny_lio_core::filter
