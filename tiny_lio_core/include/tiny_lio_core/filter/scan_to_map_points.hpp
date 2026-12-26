#pragma once

#include <Eigen/Dense>
#include <vector>

#include "tiny_lio_core/filter/scan_linearization.hpp"
#include "tiny_lio_core/lidar/point_cloud.hpp"
#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::filter {

// Turns the deskewed scan into the points that will be inserted in the map, once the filter has produced the
// UPDATED state of this scan. Each map point carries its world position AND its world covariance, and that
// covariance includes the uncertainty of the pose it was placed with (option B of the design):
//
//   u   = R_IL p_L + p_IL                       the point in the IMU frame [m]
//   p_W = R u + p                               world position, with the updated state (R, p)   (lidar_point_to_world)
//   Σ_W = W_R_L Σ_L W_R_Lᵀ  +  G P_pose Gᵀ      [m²]
//
//   W_R_L Σ_L W_R_Lᵀ = point_covariance(p_L, sigmas, W_R_L),  W_R_L = R R_IL    sensor noise (ranging model)
//   G = ∂p_W/∂(δp, δθ) = [ R | −R [u]× ]        (3×6) first order, right perturbation of SE_2(3) (see state.hpp):
//                                                δp and δθ are in the BODY frame, so R takes both to the world
//                                                (nᵀ G is point_plane_jacobian)
//
// It also carries the origin of the LiDAR in the world, R p_IL + p, the same for every point of the scan.
//
// Σ_W is symmetric PSD: both terms are (A P Aᵀ with P PSD is PSD).
//
// Why the pose term is here and NOT in the match variance of the filter (step 5a): inside the update the pose
// uncertainty is already in the filter's P, and adding it to σ_j² would count it twice. A map point, in
// contrast, is used later against OTHER scans, where nothing else accounts for the error with which this point
// was placed. Unlike PV-LIO we use the full 6×6 block, including the θ–p cross-covariance.
//
// state           : the state AFTER iekf_update (IekfResult::state). It must be the same one the covariance
//                   below refers to.
// pose_covariance : P_pose, 6×6, order (δp, δθ): the top-left 6×6 block of IekfResult::covariance
//                   (State::Idx::P = 0 and State::Idx::R = 3 are consecutive). Symmetric PSD.
// I_T_L           : LiDAR -> IMU extrinsics (the convention of measurement_model.hpp, NOT deskew's L_T_I)
// scan            : the same deskewed cloud the filter used (points in the LiDAR frame, common reference time)
// params          : only `sigmas` and `min_range_m` are used (the gates belong to the matching, not to the
//                   insertion). Points that the linearization skips (non-finite, or closer than min_range_m)
//                   are skipped here too: the map must not contain points the filter never saw.
// out             : receives one MapPoint per accepted point, in the order of the scan. It is CLEARED first and
//                   reserved once (capacity >= scan.points.size()), so repeated calls with the same vector
//                   do not allocate after the first one.
//
// Not noexcept: reserve() can throw. Nothing inside the per-point loop allocates.
void scan_to_map_points(
        const state::State&                state,
        const Eigen::Matrix<double, 6, 6>& pose_covariance,
        const Eigen::Isometry3d&           I_T_L,
        const lidar::PointCloud&           scan,
        const LinearizationParams&         params,
        std::vector<map::MapPoint>&        out);

} // namespace tiny_lio_core::filter
