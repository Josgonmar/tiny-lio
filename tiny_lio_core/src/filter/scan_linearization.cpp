#include "tiny_lio_core/filter/scan_linearization.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include <cstddef>
#include <optional>

#include "tiny_lio_core/filter/measurement_model.hpp"
#include "tiny_lio_core/lidar/point_covariance.hpp"
#include "tiny_lio_core/map/correspondence.hpp"

namespace tiny_lio_core::filter {

namespace {

// Most points in one parallel task: ~0.1 ms of work, far more than the cost of scheduling it.
constexpr std::size_t kPointsPerTask = 64;

} // namespace

void accumulate_scan_matches(
        const state::State&        x_k,
        const Eigen::Isometry3d&   I_T_L,
        const lidar::PointCloud&   scan,
        const map::VoxelMap&       map,
        const LinearizationParams& params,
        MeasurementAccumulator&    accumulator) noexcept
{
    // W_R_L = R_k R_IL: rotation LiDAR -> world at this iterate. The same for every point, so computed once here.
    const Eigen::Matrix3d W_R_L = x_k.R.rotation() * I_T_L.linear();

    // Origin of the LiDAR in the world at this iterate: tells which side of a wall the points were seen from.
    const Eigen::Vector3d sensor_position = lidar_point_to_world(x_k, I_T_L, Eigen::Vector3d::Zero());

    // Adds the matches of the points [range.begin(), range.end()) to `partial`.
    const auto accumulate_range = [&](const tbb::blocked_range<std::size_t>& range, MeasurementAccumulator partial) {
        for (std::size_t i = range.begin(); i != range.end(); ++i) {
            const Eigen::Vector3d& p_L = scan.points[i].xyz;

            // A NaN / inf return (invalid point) would fail every comparison and flow into the covariance and the map
            // search, so it must be rejected explicitly. Points too close to the sensor have no usable beam direction.
            if (!p_L.allFinite() || p_L.norm() < params.min_range_m) {
                continue;
            }

            map::MapPoint map_pt;
            map_pt.position        = lidar_point_to_world(x_k, I_T_L, p_L);
            map_pt.covariance      = lidar::point_covariance(p_L, params.sigmas, W_R_L);
            map_pt.sensor_position = sensor_position;

            const std::optional<map::Correspondence> match = map::find_correspondence(map, map_pt, params.gates);
            if (!match) {
                continue;
            }

            // The Jacobian takes the LiDAR-frame point p_L (it builds u = I_T_L p_L itself) and the SAME normal that
            // gave the residual r.
            const Eigen::Matrix<double, 1, 6> h = point_plane_jacobian(x_k, I_T_L, p_L, match->plane_normal);

            partial.add(h, match->residual.value_m, match->residual.variance_m2);
        }
        return partial;
    };

    const auto merge = [](MeasurementAccumulator a, const MeasurementAccumulator& b) {
        a.merge(b);
        return a;
    };

    // Deterministic: the points are always split in the same ranges and the partial sums merged in the same order, so
    // the rounding (and the trajectory) does not depend on the number of threads or on their timing.
    accumulator = tbb::parallel_deterministic_reduce(
            tbb::blocked_range<std::size_t>(0, scan.points.size(), kPointsPerTask), MeasurementAccumulator{},
            accumulate_range, merge);
}

} // namespace tiny_lio_core::filter