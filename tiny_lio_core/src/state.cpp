#include "tiny_lio_core/state.hpp"

namespace tiny_lio_core {

State State::boxplus(const State::Tangent& dx) const
{
    State              result = *this;
    manif::SO3Tangentd dtheta = dx.segment<3>(Idx::R);
    Eigen::Vector3d    dp     = dx.segment<3>(Idx::P);
    Eigen::Vector3d    dv     = dx.segment<3>(Idx::V);
    Eigen::Vector3d    dbg    = dx.segment<3>(Idx::BG);
    Eigen::Vector3d    dba    = dx.segment<3>(Idx::BA);
    Eigen::Vector3d    dg     = dx.segment<3>(Idx::G);

    result.R  = this->R.rplus(dtheta);
    result.p  = this->p + dp;
    result.v  = this->v + dv;
    result.bg = this->bg + dbg;
    result.ba = this->ba + dba;
    result.g  = this->g + dg;

    return result;
}

State::Tangent State::boxminus(const State& other) const
{
    State::Tangent result;

    result.segment<3>(Idx::R)  = this->R.minus(other.R).coeffs();
    result.segment<3>(Idx::P)  = this->p - other.p;
    result.segment<3>(Idx::V)  = this->v - other.v;
    result.segment<3>(Idx::BG) = this->bg - other.bg;
    result.segment<3>(Idx::BA) = this->ba - other.ba;
    result.segment<3>(Idx::G)  = this->g - other.g;

    return result;
}

} // namespace tiny_lio_core
