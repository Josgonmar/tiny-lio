#include "tiny_lio_core/lidar/point_covariance.hpp"

#include <cassert>

namespace tiny_lio_core::lidar {

Eigen::Matrix3d point_covariance(const Eigen::Vector3d& p_L, const SensorSigmas& sigmas, const Eigen::Matrix3d& W_R_L)
{
    const double range = p_L.norm();
    assert(range > 0.0 && "point_covariance: a point at the sensor origin has no beam direction");

    // Beam direction in the world frame. Rotating first and then building u uᵀ is the same as
    // W_R_L (u uᵀ) W_R_Lᵀ, but cheaper (a matrix-vector product instead of two matrix products).
    const Eigen::Vector3d u_W = W_R_L * (p_L / range);

    const double range_variance_m2   = sigmas.range_m * sigmas.range_m;
    const double bearing_variance_m2 = range * range * sigmas.bearing_rad * sigmas.bearing_rad; // (r σ_θ)²

    const Eigen::Matrix3d along_beam = u_W * u_W.transpose(); // projector onto the beam direction
    return range_variance_m2 * along_beam + bearing_variance_m2 * (Eigen::Matrix3d::Identity() - along_beam);
}

} // namespace tiny_lio_core::lidar
