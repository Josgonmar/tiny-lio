#pragma once

#include <Eigen/Dense>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"

namespace tiny_lio_core::map {

// Signed point-to-plane distance of one LiDAR point and its variance.
struct PointPlaneResidual
{
    double value_m     = 0.0; // r = nᵀ (p_W − c) [m]; the sign follows the sign of n (arbitrary, see Plane)
    double variance_m2 = 0.0; // σ² = Var(r) [m²], ≥ 0; the measurement noise of this correspondence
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
// the points of the scan and belongs to the IEKF update; here the pose is treated as exact.
PointPlaneResidual point_plane_residual(
        const Plane&                       plane,
        const Eigen::Matrix<double, 6, 6>& plane_cov,
        const MapPoint&                    point) noexcept;

// Confidence needed to say that a sensor is behind a plane, in standard deviations (see sensor_is_behind).
constexpr double kSensorSideSigmas = 3.0;

// Is the sensor at `sensor_position` behind the plane, that is, on the side its normal does NOT point to? Then its beams
// cannot have hit this face of the surface.
//
// The sign of d = nᵀ (s − c) alone is not enough. d is the residual of the point s, so its variance comes from the same
// formula, with no noise in s:
//
//   σ_d² = J Σ_plane Jᵀ,     J = [ (s − c)ᵀ , −nᵀ ]        [m²]
//
// Through (s − c) the error of the normal is multiplied by the distance to the sensor: with 0.5° of error, a sensor 30 m
// away moves 26 cm with respect to the plane. A LiDAR close to the ground, or in line with a wall, is nearer to the plane
// than that and the sign of d is a coin toss. So the answer is yes only if d < −kSensorSideSigmas σ_d. In doubt, no.
//
// plane, plane_cov : as in point_plane_residual.
bool sensor_is_behind(
        const Plane&                       plane,
        const Eigen::Matrix<double, 6, 6>& plane_cov,
        const Eigen::Vector3d&             sensor_position) noexcept;

// Thresholds of the two gates of passes_gates, both in standard deviations (dimensionless). They are not
// derived from anything: they trade rejected good matches against accepted bad ones, so they are meant to be
// tuned with data (step 8). 3 covers about 99.7 % of a Gaussian along one axis. PV-LIO uses 3 for both.
struct GateParams
{
    double distance_gate_sigmas = 3.0; // k_r: accept if |r| < k_r σ
    double patch_gate_sigmas    = 3.0; // k_d: accept if  d  ≤ k_d √λ_max
};

// Decides whether the match (point, plane) is trustworthy enough to become a residual of the IEKF. Two
// independent tests, both must pass:
//
//   1. Distance gate (PERPENDICULAR to the plane): is the point consistent with the plane, given the noise?
//
//        r² < k_r² σ²                         r, σ² from `residual`
//
//   2. Patch gate (PARALLEL to the plane): is the point inside the region where the plane was observed?
//      r is the distance to the INFINITE plane, so it says nothing about where along the plane the point is:
//      a plane fitted to a small patch also passes the distance gate far away from it, where nothing was
//      ever measured (and σ², which grows with that distance through the δn block of J, gets looser there).
//      With q = p_W − c split into a part along n (length |r|) and one in the plane (length d), which are
//      orthogonal:
//
//        ‖q‖² = r² + d²    ⇒    d² = ‖q‖² − r²
//
//      and the patch is as wide as the largest in-plane standard deviation √λ_max (λ_max = eigenvalues(2)):
//
//        d² ≤ k_d² λ_max
//
// Both tests compare SQUARES: no sqrt in the per-point loop and no NaN when rounding makes d² slightly
// negative (a point almost on the normal axis through c); that case passes, which is correct.
//
// plane    : world frame. The caller checks plane.is_plane; this function does not.
// point    : p_W [m], the same point that `residual` was computed from.
// residual : point_plane_residual(plane, plane_cov, point) for this very plane and point.
//
// Pure geometry: it never modifies anything and does not know about the octree or the filter.
//
// The two gates are also available on their own: the patch gate needs only r, not σ², so a search over many planes can
// reject most of them with it before paying for the variance (a 6×6 quadratic form).
bool passes_patch_gate(
        const Plane&      plane,
        const MapPoint&   point,
        double            signed_distance_m, // r = signed_distance_to_plane(plane, point.position)
        const GateParams& params) noexcept;

bool passes_distance_gate(const PointPlaneResidual& residual, const GateParams& params) noexcept;

// Both gates.
bool passes_gates(
        const Plane&              plane,
        const MapPoint&           point,
        const PointPlaneResidual& residual,
        const GateParams&         params) noexcept;

} // namespace tiny_lio_core::map
