#pragma once

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/map/point_plane_residual.hpp"

namespace tiny_lio_core::map {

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
bool passes_gates(
        const Plane&               plane,
        const MapPoint&            point,
        const PointPlaneResidual&  residual,
        const GateParams&          params) noexcept;

} // namespace tiny_lio_core::map
