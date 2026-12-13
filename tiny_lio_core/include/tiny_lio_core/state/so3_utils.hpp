#pragma once

#include <Eigen/Eigen>

namespace tiny_lio_core::state {
namespace so3_utils {

/**
 * Skew-symmetric (cross-product) matrix [v]× of a 3-vector, defined by
 *
 *     [v]× * w == v × w      for every 3-vector w.
 *
 * Layout (rows):
 *     [  0   -v_z   v_y ]
 *     [ v_z    0   -v_x ]
 *     [-v_y   v_x    0  ]
 *
 * It appears all over the filter: Ṙ = R [ω]×, the Jacobians −[ω̂]× and −R̂ [a]×, and the
 * first-order approximation Exp(δθ) ≈ I + [δθ]×.
 *
 * Alternative: manif already provides this as manif::skew(v) (see manif/impl/eigen.h). We keep
 * our own 3-line version to avoid depending on it for a basic building block.
 *
 * Declared inline because it is defined in a header (otherwise: multiple-definition link errors).
 */
inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) noexcept
{
    // clang-format off
    return (Eigen::Matrix3d() <<    0.0, -v.z(),  v.y(),
                                  v.z(),    0.0, -v.x(),
                                 -v.y(),  v.x(),    0.0).finished();
    // clang-format on
}

} // namespace so3_utils
} // namespace tiny_lio_core::state