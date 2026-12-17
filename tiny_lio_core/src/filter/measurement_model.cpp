#include "tiny_lio_core/filter/measurement_model.hpp"

#include "tiny_lio_core/state/so3_utils.hpp"

namespace tiny_lio_core::filter {

Eigen::Vector3d lidar_point_to_world(
        const state::State&      state,
        const Eigen::Isometry3d& I_T_L,
        const Eigen::Vector3d&   lidar_point)
{
    return state.R.rotation() * (I_T_L * lidar_point) + state.p;
}

Eigen::Matrix<double, 1, 6> point_plane_jacobian(
        const state::State&      state,
        const Eigen::Isometry3d& I_T_L,
        const Eigen::Vector3d&   lidar_point,
        const Eigen::Vector3d&   plane_normal)
{
    Eigen::Matrix<double, 1, 6> jacobian;

    const Eigen::Vector3d u = I_T_L * lidar_point; // the point in the IMU frame [m]
    const Eigen::Matrix3d R = state.R.rotation();  // IMU -> world

    // (δθ, δp) block order, see the header. nᵀ is a ROW: transpose the normal.
    jacobian.block<1, 3>(0, 0) = -plane_normal.transpose() * R * state::so3_utils::skew(u); // [m/rad]
    jacobian.block<1, 3>(0, 3) = plane_normal.transpose();                                  // [m/m]

    return jacobian;
}

} // namespace tiny_lio_core::filter
