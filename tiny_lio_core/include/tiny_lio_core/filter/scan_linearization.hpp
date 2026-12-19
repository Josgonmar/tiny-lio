#pragma once

#include <Eigen/Dense>

#include "tiny_lio_core/filter/measurement_accumulator.hpp"
#include "tiny_lio_core/lidar/point_cloud.hpp"
#include "tiny_lio_core/lidar/point_covariance.hpp"
#include "tiny_lio_core/map/point_plane.hpp"
#include "tiny_lio_core/map/voxel_map.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::filter {

// Parameters of the per-iterate linearization.
struct LinearizationParams {
    lidar::SensorSigmas sigmas;                // ranging model of the sensor, see point_covariance.hpp
    map::GateParams     gates;                 // distance and patch gates of the point-plane matches
    double              min_range_m = 0.1;     // points closer than this [m] are skipped: point_covariance needs
                                               // |p_L| > 0. Real filtering belongs to the preprocessing.
};

// Linearizes the measurement model at the iterate x_k: for every point of the deskewed scan, finds its plane in the
// map and adds its contribution (H_j, r_j, σ_j²) to the accumulator. The accumulator is RESET first (a leftover
// from the previous iterate would mix matches computed at two different states), so on return it holds exactly
// this iterate's matches. Everything below depends on x_k:
//
//   p_W = lidar_point_to_world(x_k, I_T_L, p_L)                      the point in the world frame        (6a)
//   Σ_W = point_covariance(p_L, sigmas, W_R_L),  W_R_L = R_k R_IL    its covariance, rotated with R_k
//   match = find_correspondence(map, {p_W, Σ_W}, gates)              plane, n, r, σ² (none: the point is skipped)
//   h   = point_plane_jacobian(x_k, I_T_L, p_L, n)                   1×6 Jacobian at x_k                  (6a)
//   accumulator.add(h, r, σ²)                                        (6b)
//
// What does NOT change between iterates: the points p_L (deskewed once with the prior trajectory, a first-order
// approximation as in FAST-LIO / PV-LIO), the extrinsics and the map.
//
// x_k      : current iterate
// I_T_L    : LiDAR -> IMU extrinsics (the convention of measurement_model.hpp, NOT deskew's L_T_I)
// scan     : deskewed cloud: points in the LiDAR frame at one common reference time
// map      : local VoxelMap (read only; the leaf pointers are not kept)
// params   : see LinearizationParams
// accumulator : receives one add() per matched point; accumulator.count is the number of matches afterwards
//
// Allocation-free (fixed-size Eigen only); points are independent, so a later version can split the loop over
// threads (each with its own accumulator, summed at the end) once we have measured that it is needed.
void accumulate_scan_matches(
        const state::State&         x_k,
        const Eigen::Isometry3d&    I_T_L,
        const lidar::PointCloud&    scan,
        const map::VoxelMap&        map,
        const LinearizationParams&  params,
        MeasurementAccumulator&     accumulator) noexcept;

} // namespace tiny_lio_core::filter
