#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::state {

// boxplus and boxminus exchange the first 9 entries of δx with manif as one tangent vector, so our layout must be
// manif's: (ρ, θ, ν).
static_assert(State::Idx::P == 0 && State::Idx::R == 3 && State::Idx::V == 6, "State::Idx must follow manif's SE_2(3)");

State State::boxplus(const State::Tangent& delta_x) const
{
    // Start from a copy of this state, then overwrite every block with its updated value.
    State plus_state = *this;

    // 1. Extended pose (p, R, v): right perturbation on the group, X_new = X * Exp(ξ), with ξ = (δρ, δθ, δν).
    //    manif only accepts its own types: the group element is built from (p, R, v), and the 9-vector is wrapped in a
    //    tangent object. Written block by block, rplus computes:
    //      R_new = R Exp(δθ),   p_new = p + R J_l(δθ) δρ,   v_new = v + R J_l(δθ) δν
    const manif::SE_2_3d        X(p, R, v);
    const manif::SE_2_3Tangentd xi    = delta_x.segment<9>(Idx::P);
    const manif::SE_2_3d        X_new = X.rplus(xi);

    plus_state.p = X_new.translation();
    plus_state.R = manif::SO3d(X_new.quat());
    plus_state.v = X_new.linearVelocity();

    // 2. Biases and gravity: plain addition.
    plus_state.bg = this->bg + delta_x.segment<3>(Idx::BG);
    plus_state.ba = this->ba + delta_x.segment<3>(Idx::BA);
    plus_state.g  = this->g + delta_x.segment<3>(Idx::G);

    return plus_state;
}

State::Tangent State::boxminus(const State& other) const
{
    State::Tangent delta_x;

    // 1. Extended pose (p, R, v): the tangent ξ = (δρ, δθ, δν) that takes `other` to `this`, X_other * Exp(ξ) = X (the
    //    inverse of the right perturbation used in boxplus). The order matters: A.rminus(B) = Log(B⁻¹ A), so `other` is
    //    the argument. Written block by block, with R̂, p̂, v̂ those of `other`:
    //    δθ = Log(R̂ᵀ R),   δρ = J_l(δθ)⁻¹ R̂ᵀ (p − p̂),   δν = J_l(δθ)⁻¹ R̂ᵀ (v − v̂)
    const manif::SE_2_3d        X(p, R, v);
    const manif::SE_2_3d        X_other(other.p, other.R, other.v);
    const manif::SE_2_3Tangentd xi = X.rminus(X_other);

    // .coeffs() extracts the plain 9-vector, already in the order of State::Idx (see the static_assert above).
    delta_x.segment<9>(Idx::P) = xi.coeffs();

    // 2. Biases and gravity: plain subtraction.
    delta_x.segment<3>(Idx::BG) = this->bg - other.bg;
    delta_x.segment<3>(Idx::BA) = this->ba - other.ba;
    delta_x.segment<3>(Idx::G)  = this->g - other.g;

    return delta_x;
}

} // namespace tiny_lio_core::state
