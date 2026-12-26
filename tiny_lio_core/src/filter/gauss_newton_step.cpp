#include "tiny_lio_core/filter/gauss_newton_step.hpp"

#include "tiny_lio_core/filter/prior_jacobian.hpp"

namespace tiny_lio_core::filter {

namespace {

// Size of the (δp, δθ) block: the only part of the state the point-plane measurements depend on.
constexpr int kPoseDof = 6;

} // namespace

GaussNewtonStep gauss_newton_step(
        const state::State&           x_prior,
        const state::State::Cov&      P_inverse,
        const state::State&           x_k,
        const MeasurementAccumulator& measurements) noexcept
{
    using State = state::State;

    // How far the iterate is from the prior, and the manifold Jacobian of the prior residual.
    const State::Tangent delta_k = x_k.boxminus(x_prior);
    const State::Cov     J       = prior_jacobian(delta_k);

    // Measurement part: HᵀR⁻¹H (18×18) and HᵀR⁻¹z (18×1). The accumulator stores only the (δp, δθ) block, which
    // starts at State::Idx::P, so expand it to the full state. Everything else is ZERO: the matches say nothing about
    // v, b_g, b_a, g.
    State::Cov     measurement_information = State::Cov::Zero();
    State::Tangent measurement_gradient    = State::Tangent::Zero();

    measurement_information.block<kPoseDof, kPoseDof>(State::Idx::P, State::Idx::P) = measurements.information;
    measurement_gradient.segment<kPoseDof>(State::Idx::P)                           = measurements.gradient;

    // Prior part, transported from the tangent space at x_prior to the one at x_k: Jᵀ P⁻¹ J and Jᵀ P⁻¹ δ_k.
    const State::Cov     prior_information = J.transpose() * P_inverse * J;
    const State::Tangent prior_gradient    = J.transpose() * P_inverse * delta_k;

    // Normal equations A s = b.
    GaussNewtonStep result;
    result.information     = prior_information + measurement_information;
    const State::Tangent b = measurement_gradient - prior_gradient;

    const Eigen::LDLT<State::Cov> factorization(result.information);
    result.ok = factorization.info() == Eigen::Success && factorization.isPositive();
    if (result.ok) {
        result.step = factorization.solve(b);
    } else {
        result.step = State::Tangent::Zero();
    }

    return result;
}

} // namespace tiny_lio_core::filter
