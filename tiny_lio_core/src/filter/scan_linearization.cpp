#include "tiny_lio_core/filter/scan_linearization.hpp"

#include "tiny_lio_core/filter/measurement_model.hpp"
#include "tiny_lio_core/lidar/point_covariance.hpp"
#include "tiny_lio_core/map/correspondence.hpp"

namespace tiny_lio_core::filter {

void accumulate_scan_matches(
        const state::State&        x_k,
        const Eigen::Isometry3d&   I_T_L,
        const lidar::PointCloud&   scan,
        const map::VoxelMap&       map,
        const LinearizationParams& params,
        MeasurementAccumulator&    accumulator) noexcept
{
    accumulator.reset();

    // W_R_L = R_k R_IL: rotation LiDAR -> world at this iterate. The same for every point, so computed once here.
    const Eigen::Matrix3d W_R_L = x_k.R.rotation() * I_T_L.linear();

    for (const auto& point : scan.points) {
        // A NaN / inf return (invalid point) would fail every comparison and flow into the covariance and the map
        // search, so it must be rejected explicitly. Points too close to the sensor have no usable beam direction.
        if (!point.xyz.allFinite() || point.xyz.norm() < params.min_range_m) {
            continue;
        }

        const Eigen::Vector3d p_W    = lidar_point_to_world(x_k, I_T_L, point.xyz);
        const Eigen::Matrix3d pt_cov = lidar::point_covariance(point.xyz, params.sigmas, W_R_L);

        map::MapPoint map_pt;
        map_pt.position   = p_W;
        map_pt.covariance = pt_cov;

        const std::optional<map::Correspondence> match = map::find_correspondence(map, map_pt, params.gates);
        if (!match) {
            continue;
        }

        // The Jacobian takes the LiDAR-frame point p_L (it builds u = I_T_L p_L itself) and the SAME normal that
        // gave the residual r.
        const Eigen::Matrix<double, 1, 6> h = point_plane_jacobian(x_k, I_T_L, point.xyz, match->plane_normal);

        accumulator.add(h, match->residual.value_m, match->residual.variance_m2);
    }
}

} // namespace tiny_lio_core::filter