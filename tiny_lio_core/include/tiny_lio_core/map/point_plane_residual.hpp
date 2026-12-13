#pragma once

#include <Eigen/Dense>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"

namespace tiny_lio_core::map {

// Signed point-to-plane distance of one LiDAR point and its variance.
struct PointPlaneResidual
{
    double value_m      = 0.0; // r = nᵀ (p_W − c) [m]; the sign follows the sign of n (arbitrary, see Plane)
    double variance_m2  = 0.0; // σ² = Var(r) [m²], ≥ 0; the measurement noise of this correspondence
};

// Residual of the point `point` (world frame) with respect to `plane` (world frame), and its variance
// from the noise of BOTH: the plane that was fitted to the map points and the point itself.
//
//   r   = nᵀ (p_W − c)                                  [m]
//
// First order, with δn, δc (plane) and δp (point) zero-mean:
//
//   δr  = δnᵀ (p_W − c) + nᵀ (δp − δc)  =  J [δn; δc] + nᵀ δp,     J = [ (p_W − c)ᵀ , −nᵀ ]   (1×6)
//
// The plane noise and the point noise are INDEPENDENT (the point is a new scan point, it did not help to
// build the plane), so their cross term vanishes and
//
//   σ²  = J Σ_plane Jᵀ + nᵀ Σ_p n                       [m²]
//
// The sign of n cancels in σ²: flipping n flips r and the cross block Σ_nc of Σ_plane, never σ².
//
// plane            : n = plane.eigenvectors.col(0) (unit) and c = plane.center. The caller decides whether it
//                    is usable (plane.is_plane); this function does not check it.
// plane_cov        : Σ_plane, 6×6, in the order (n, c) and for the SAME sign of n as `plane`: the output of
//                    plane_covariance() for that plane, see plane.hpp.
// point            : p_W [m] and Σ_p [m²], both in the world frame (Σ_p from point_covariance()).
//
// Preconditions, asserted (debug builds only):
//   - n is a unit vector;
//   - Σ_nn n ≈ 0 (relative to ‖Σ_nn‖): the noise of a unit vector is perpendicular to it. It holds for the
//     covariance of THIS plane, so it catches a plane_cov of another plane or one not from plane_covariance().
// NOT caught: plane_cov computed for n but a plane that now holds −n (or the reverse). Σ_nn n = 0 holds for
// both signs and Σ_nc cannot be checked without the points. Keep the plane and its covariance together
// (e.g. as stored in OctoNode) and never flip one without the other: the sign of Σ_nc would be wrong and
// σ² silently off.
//
// Not included: the uncertainty of the pose that placed the point in the world frame. It correlates all
// the points of the scan and belongs to the IEKF update (step 6); here the pose is treated as exact.
PointPlaneResidual point_plane_residual(
        const Plane&                       plane,
        const Eigen::Matrix<double, 6, 6>& plane_cov,
        const MapPoint&                    point) noexcept;

} // namespace tiny_lio_core::map
