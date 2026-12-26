#include "tiny_lio_core/filter/scan_to_map_points.hpp"

#include "tiny_lio_core/filter/measurement_model.hpp"
#include "tiny_lio_core/lidar/point_covariance.hpp"

namespace tiny_lio_core::filter {

void scan_to_map_points(
        const state::State&                state,
        const Eigen::Matrix<double, 6, 6>& pose_covariance,
        const Eigen::Isometry3d&           I_T_L,
        const lidar::PointCloud&           scan,
        const LinearizationParams&         params,
        std::vector<map::MapPoint>&        out)
{
    out.clear();
    out.reserve(scan.points.size());

    const Eigen::Matrix3d R     = state.R.rotation(); // IMU -> world
    const Eigen::Matrix3d W_R_L = R * I_T_L.linear(); // LiDAR -> world, the same for every point

    // The scan is deskewed to one instant, so all its points are taken as seen from the same place.
    const Eigen::Vector3d sensor_position = lidar_point_to_world(state, I_T_L, Eigen::Vector3d::Zero());

    for (const auto& point : scan.points) {
        // The SAME skip rule as accumulate_scan_matches: the map must not hold points the filter never used.
        if (!point.xyz.allFinite() || point.xyz.norm() < params.min_range_m) {
            continue;
        }

        const Eigen::Vector3d u = I_T_L * point.xyz; // p_I: the point in the IMU frame [m]

        // G = ∂p_W/∂(δp, δθ) = [ R | −R [u]× ]  (3×6), evaluated at the UPDATED state. The columns must follow the
        // order of pose_covariance (State::Idx: position first).
        Eigen::Matrix<double, 3, 6> G;
        G.leftCols<3>()  = R;
        G.rightCols<3>() = -R * manif::skew(u);

        // Σ_W = sensor noise (rotated to the world) + the pose uncertainty seen through G.
        const Eigen::Matrix3d sensor_cov = lidar::point_covariance(point.xyz, params.sigmas, W_R_L);
        const Eigen::Matrix3d pose_cov   = G * pose_covariance * G.transpose();
        const Eigen::Matrix3d sum        = sensor_cov + pose_cov;

        map::MapPoint map_pt;
        map_pt.position = lidar_point_to_world(state, I_T_L, point.xyz);
        map_pt.covariance = 0.5 * (sum + sum.transpose()); // exact symmetry: rounding makes G P Gᵀ asymmetric by ~1e-16
        map_pt.sensor_position = sensor_position;
        out.push_back(map_pt);
    }
}

} // namespace tiny_lio_core::filter
