#pragma once

#include <cstddef>
#include <deque>

#include "tiny_lio_core/lidar/point_cloud.hpp"
#include "tiny_lio_core/state/pose.hpp"

namespace tiny_lio_core::lidar {

// Moves ONE point from the LiDAR frame at the instant it was measured (t_i) to the LiDAR frame at
// the reference time (t_ref):
//
//   p_L,ref = L_ref_T_L_i · p_L,i
//   L_ref_T_L_i = L_T_I · I_ref_T_W · W_T_I(t_i) · I_T_L        with I_T_L = (L_T_I)⁻¹
//
// deskew_transform gives L_ref_T_L_i, which is the same for all the points measured at t_i.
//
// skewed_point : p_L,i, the point in the LiDAR frame at t_i [m]
// pose_t_i     : IMU pose in the world at t_i (interpolated from the buffer), i.e. W_T_I(t_i)
// I_ref_T_W    : INVERSE of the IMU pose at t_ref, computed once per scan by the caller
// L_T_I        : IMU -> LiDAR extrinsics (inverse of the LiDAR mounting pose I_T_L), constant
Eigen::Isometry3d deskew_transform(
        const state::Pose&       pose_t_i,
        const Eigen::Isometry3d& I_ref_T_W,
        const Eigen::Isometry3d& L_T_I);

Eigen::Vector3d deskew_point(
        const Eigen::Vector3d&   skewed_point,
        const state::Pose&       pose_t_i,
        const Eigen::Isometry3d& I_ref_T_W,
        const Eigen::Isometry3d& L_T_I);

struct DeskewResult
{
    bool        success              = false; // false: the buffer was unusable and output is a plain copy of the input
    std::size_t num_clamped_points   = 0;     // points whose time was outside the buffer: the nearest pose was used
    std::size_t num_untouched_points = 0;     // points copied unchanged because no pose could be computed
};

// Deskews a whole scan to the LiDAR frame at t_ref = the latest point time of the scan
// (input.start_time_sec + max offset_time_sec). The points may come in any time order,
// but it is much faster when points with the same time are consecutive (a spinning LiDAR that sends its points column by
// column): the pose is interpolated only when the time changes.
//
// pose_buffer must have strictly increasing timestamps and should cover the whole scan. A time
// outside the buffer is clamped to the nearest end (and counted in the result), so the error is
// bounded by the motion between that time and the nearest pose.
//
// output (must be a different object from input) is resized to the input size; reuse it between
// scans to avoid allocations. On success its start_time_sec is the time of the reference pose
// actually used and all offsets are 0 (every point is now at that single instant).
DeskewResult deskew_pointcloud(
        const PointCloud&              input,
        const std::deque<state::Pose>& pose_buffer,
        const Eigen::Isometry3d&       L_T_I,
        PointCloud&                    output);

} // namespace tiny_lio_core::lidar
