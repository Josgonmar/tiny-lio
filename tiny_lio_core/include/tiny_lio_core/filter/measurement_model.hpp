#pragma once

#include <Eigen/Dense>

#include "tiny_lio_core/state/state.hpp"

namespace tiny_lio_core::filter {

// Measurement model of ONE LiDAR point matched to a map plane: how the residual r = nᵀ (p_W − c) depends on
// the state. The match itself (n, c, r, σ²) comes from map::find_correspondence; here is only the part that
// needs the filter state.
//
// Frames: L = LiDAR (where the deskewed point is), I = IMU (the body of the state), W = world (the map).
//   I_T_L = (R_IL, p_IL) : LiDAR -> IMU, constant (extrinsics, NOT part of the state, so no Jacobian for them)
//   (R, p) = state.R, state.p : IMU -> world,  p_W = R p_I + p
//
//   p_I = R_IL p_L + p_IL                 the point in the IMU frame [m]     (called u below)
//   p_W = R p_I + p                       the point in the world frame [m]
//
// Convention of the error state: right perturbation, R ⊞ δθ = R Exp(δθ) (δθ in the BODY frame), p ⊞ δp = p + δp
// (see state.hpp).

// p_W(x) = R (R_IL p_L + p_IL) + p: the LiDAR point `lidar_point` [m] (frame L, deskewed to the scan reference
// time) in the world frame, with the state `state`. Used at every iteration of the filter to query the map.
Eigen::Vector3d lidar_point_to_world(
        const state::State&      state,
        const Eigen::Isometry3d& I_T_L,
        const Eigen::Vector3d&   lidar_point);

// Jacobian of the residual r(x) = nᵀ (p_W(x) − c) with respect to the error state, for fixed n, c and p_L:
//
//   H_j = ∂r/∂δx   (1×18),   but only the rotation and position blocks are non-zero: r does not depend on
//                            v, b_g, b_a, g (they act on the pose only through the propagation). So this
//                            function returns the 1×6 block for (δθ, δp), in that order, and the caller
//                            places it at State::Idx::R and State::Idx::P of the 18 columns.
//
// First order, with R ⊞ δθ = R Exp(δθ) ≈ R (I + [δθ]×) and u = R_IL p_L + p_IL:
//
//   δr = nᵀ ( R [δθ]× u + δp )  =  −nᵀ R [u]× δθ  +  nᵀ δp
//
//   H_j = [ −nᵀ R [u]× ,  nᵀ ]      units: [ m/rad , m/m ]
//
// (Equivalently −nᵀ [R u]× R, using R [u]× Rᵀ = [R u]×.)
//
// lidar_point : p_L [m], the SAME point that was matched.
// plane_normal: n, unit, in the world frame. Its sign must be the one used for the residual r the match
//               reports (n and −n give r and −r, and H_j and −H_j).
//
// Validated against finite differences of r(x ⊞ δx) in test/filter/test_measurement_model.cpp.
Eigen::Matrix<double, 1, 6> point_plane_jacobian(
        const state::State&      state,
        const Eigen::Isometry3d& I_T_L,
        const Eigen::Vector3d&   lidar_point,
        const Eigen::Vector3d&   plane_normal);

} // namespace tiny_lio_core::filter
