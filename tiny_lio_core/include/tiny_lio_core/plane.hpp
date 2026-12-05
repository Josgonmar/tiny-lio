#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <optional>
#include <vector>

namespace tiny_lio_core {

// Fewer points than this cannot say anything about planarity: 3 non-collinear points always lie
// on a plane exactly (lambda_min = 0), whatever the real surface is. Same order as PV-LIO's
// layer_point_size (5).
constexpr std::size_t kMinPointsForPlaneFit = 5;

// Best-fit (least squares) plane of a set of points, expressed in the frame of the points (the
// world frame for the map). A point p is on the plane when  nᵀ (p − c) = 0.
struct Plane
{
    Eigen::Vector3d center = Eigen::Vector3d::Zero(); // c: mean of the points [m]
    Eigen::Vector3d normal = Eigen::Vector3d::Zero(); // n: unit normal. Its SIGN is arbitrary (n and −n are the same plane)

    // Eigenvalues of the point covariance S = 1/N Σ (p_i − c)(p_i − c)ᵀ, in INCREASING order [m²]:
    //   (0): variance along the normal  = mean squared distance of the points to the plane
    //   (1), (2): variances along the two in-plane directions (spread of the patch)
    Eigen::Vector3d eigenvalues = Eigen::Vector3d::Zero();

    bool is_plane = false; // see PlaneFitParams
};

// When do the fitted points count as a plane. Both conditions must hold:
//   eigenvalues(0) <  max_normal_variance_m2     thin enough along the normal
//   eigenvalues(1) >= min_in_plane_variance_m2   wide enough in BOTH in-plane directions
//
// The second condition rejects points on a line: there lambda_mid ≈ lambda_min ≈ 0, so the first
// condition alone holds, but the "normal" is any direction perpendicular to the line (meaningless).
// It is a separate parameter, not the same threshold: a small octree leaf (e.g. 12 cm) has an
// in-plane variance of only L²/12 ≈ 1e-3 m², far below the usual normal-variance threshold (~1e-2).
struct PlaneFitParams
{
    double max_normal_variance_m2;   // for a wall scanned with noise sigma [m], eigenvalues(0) ≈ sigma²
    double min_in_plane_variance_m2; // for a uniform square patch of side L [m], eigenvalues(1) ≈ L²/12
};

// Fits a plane to `points` (any order, expressed in one common frame):
//   c = mean,  n = eigenvector of S with the smallest eigenvalue.
//
// Returns std::nullopt when nothing can be said: fewer than kMinPointsForPlaneFit points, or the
// eigen decomposition failed. Returns a Plane with is_plane = false when the points were fitted
// but are not a plane (the decomposition is still valid, e.g. to decide to split a voxel).
std::optional<Plane> fit_plane(const std::vector<Eigen::Vector3d>& points, const PlaneFitParams& params);

// Signed distance from `point` to the plane [m]: nᵀ (p − c). Positive on the side n points to.
// Equivalent to nᵀp + d with d = −nᵀc, but without storing d.
inline double signed_distance_to_plane(const Plane& plane, const Eigen::Vector3d& point)
{
    return plane.normal.dot(point - plane.center);
}

} // namespace tiny_lio_core
