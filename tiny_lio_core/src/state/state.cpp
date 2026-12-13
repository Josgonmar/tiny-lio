#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::state {

State State::boxplus(const State::Tangent& delta_x) const
{
    // Start from a copy of this state, then overwrite every block with its updated value.
    State plus_state = *this;

    // 1. Split the 18-vector into its blocks (see State::Idx for the layout).
    //    The rotation block is wrapped in a manif tangent object, because manif::rplus only
    //    accepts tangent objects, not raw Eigen vectors.
    manif::SO3Tangentd delta_theta = delta_x.segment<3>(Idx::R);
    Eigen::Vector3d    delta_p     = delta_x.segment<3>(Idx::P);
    Eigen::Vector3d    delta_v     = delta_x.segment<3>(Idx::V);
    Eigen::Vector3d    delta_bg    = delta_x.segment<3>(Idx::BG);
    Eigen::Vector3d    delta_ba    = delta_x.segment<3>(Idx::BA);
    Eigen::Vector3d    delta_g     = delta_x.segment<3>(Idx::G);

    // 2. Rotation: right perturbation, R_new = R * Exp(δθ). This is the only non-additive block.
    plus_state.R = this->R.rplus(delta_theta);

    // 3. Vector blocks: plain addition.
    plus_state.p  = this->p + delta_p;
    plus_state.v  = this->v + delta_v;
    plus_state.bg = this->bg + delta_bg;
    plus_state.ba = this->ba + delta_ba;
    plus_state.g  = this->g + delta_g;

    return plus_state;
}

State::Tangent State::boxminus(const State& other) const
{
    State::Tangent delta_x;

    // Rotation: Log(other.R⁻¹ * this->R), the rotation vector δθ such that
    // other.R * Exp(δθ) == this->R (the inverse of the right perturbation used in boxplus).
    // manif returns a tangent object; .coeffs() extracts the plain 3-vector from it.
    delta_x.segment<3>(Idx::R) = this->R.minus(other.R).coeffs();

    // Vector blocks: plain subtraction.
    delta_x.segment<3>(Idx::P)  = this->p - other.p;
    delta_x.segment<3>(Idx::V)  = this->v - other.v;
    delta_x.segment<3>(Idx::BG) = this->bg - other.bg;
    delta_x.segment<3>(Idx::BA) = this->ba - other.ba;
    delta_x.segment<3>(Idx::G)  = this->g - other.g;

    return delta_x;
}

} // namespace tiny_lio_core::state
