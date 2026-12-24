#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <optional>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"

namespace tiny_lio_core::map {

// Fewer points than this cannot say anything about planarity: 3 non-collinear points always lie
// on a plane exactly (lambda_min = 0), whatever the real surface is. Same order as PV-LIO's
// layer_point_size (5).
constexpr std::size_t kMinPointsForPlaneFit = 5;

// Floor [m²] of the eigenvalue gap λ_m − λ_0 (m = 1, 2) used by plane_covariance. The covariance of the
// normal has 1/(λ_m − λ_0) in it: if the points are as thin along an in-plane direction as along the
// normal (e.g. points on a line, λ_0 ≈ λ_1 ≈ 0) the normal is ill-defined and that term explodes. With
// the floor the result stays finite, but large, so the plane gets a low weight downstream.
// 1e-4 m² (= (1 cm)²). fit_plane also requires λ_1 − λ_0 ≥ this value for is_plane, so the floor never
// changes the covariance of an accepted plane; it only keeps plane_covariance finite when it is called
// on a fit that is not a plane. PV-LIO has no floor at all.
constexpr double kMinEigenGapM2 = 1e-4;

// Best-fit (least squares) plane of a set of points, expressed in the frame of the points (the
// world frame for the map). A point p is on the plane when  nᵀ (p − c) = 0.
struct Plane
{
    Eigen::Vector3d center = Eigen::Vector3d::Zero(); // c: mean of the points [m]

    // Eigenvectors of the point covariance S = 1/N Σ (p_i − c)(p_i − c)ᵀ, one per COLUMN, orthonormal
    // (so it is a rotation matrix up to a possible reflection) and in the same order as `eigenvalues`:
    // column k pairs with eigenvalues(k).
    //   col(0): the plane NORMAL n (unit): direction of least variance. The normal is not stored
    //           separately, so it can never disagree with the decomposition.
    //   col(1), col(2): the two in-plane directions (unit, ⟂ n and ⟂ each other).
    // The SIGN of each column is arbitrary (n and −n are the same plane): compare normals with |n·n'|. The normals
    // of the map are oriented towards the sensor by orient_towards.
    // The identity is only a valid placeholder for a default-constructed Plane (unit, orthonormal
    // columns); fit_plane always overwrites it.
    Eigen::Matrix3d eigenvectors = Eigen::Matrix3d::Identity();

    // Eigenvalues of the same S, in INCREASING order [m²]:
    //   (0): variance along the normal  = mean squared distance of the points to the plane
    //   (1), (2): variances along the two in-plane directions (spread of the patch)
    Eigen::Vector3d eigenvalues = Eigen::Vector3d::Zero();

    bool is_plane = false; // see PlaneFitParams
};

// When do the fitted points count as a plane. All conditions must hold:
//   eigenvalues(0) <  max_normal_variance_m2     thin enough along the normal
//   eigenvalues(1) >= min_in_plane_variance_m2   wide enough in BOTH in-plane directions
//   eigenvalues(1) − eigenvalues(0) >= kMinEigenGapM2   the normal is well separated from the in-plane
//                                                       directions (not a parameter: it is the floor that
//                                                       plane_covariance divides by)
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

// Fits a plane to `points` (any order, all in one common frame, the world frame for the map):
//   c = mean,  n = eigenvector of S with the smallest eigenvalue (= Plane::eigenvectors.col(0)).
// Only MapPoint::position is used; the covariances are ignored here (see plane_covariance).
//
// Returns std::nullopt when nothing can be said: fewer than kMinPointsForPlaneFit points, or the
// eigen decomposition failed. Returns a Plane with is_plane = false when the points were fitted
// but are not a plane (the decomposition is still valid, e.g. to decide to split a voxel).
std::optional<Plane> fit_plane(const std::vector<MapPoint>& points, const PlaneFitParams& params);

// Chooses the sign of the normal so that it points to the side `sensor_position` (same frame as the plane) is on:
//
//   nᵀ (s − c) ≥ 0
//
// Only n = eigenvectors.col(0) can change (n -> −n); it is the same plane. Without this the sign is whatever the eigen
// solver returned, and it can change from one fit to the next. A sensor exactly on the plane changes nothing.
//
// Call it BEFORE plane_covariance: Σ_nc follows the sign of n, so flipping afterwards would leave it wrong.
void orient_towards(Plane& plane, const Eigen::Vector3d& sensor_position);

// Signed distance from `point` to the plane [m]: nᵀ (p − c), with n = eigenvectors.col(0).
// Positive on the side n points to (the sign of n is arbitrary: use std::abs if only the size matters).
// Equivalent to nᵀp + d with d = −nᵀc, but without storing d.
inline double signed_distance_to_plane(const Plane& plane, const Eigen::Vector3d& point)
{
    return plane.eigenvectors.col(0).dot(point - plane.center);
}

// How many times wider than the range noise a plane must be (see is_wider_than_range_noise). Chosen, not derived: real
// surfaces in small leaves are lost if it is larger, and planes made of noise are accepted if it is smaller.
constexpr double kRangeNoiseSigmas = 3.0;

// Is the plane wider than what the range noise alone can produce, in BOTH in-plane directions?
//
// Far away, one LiDAR ring leaves a line of points in a voxel. The range noise σ_r spreads them along the beam and
// turns the line into a thin strip that fit_plane accepts. Its normal is perpendicular to the ring and to the beam,
// whatever the real surface is: a ring on a vertical wall gives a horizontal plane. With u_i the unit vector of the beam
// of point i, the noise adds σ_r² mean_i( (u_iᵀ v_m)² ) to the variance λ_m along v_m, so the plane is only believed if
//
//   λ_m ≥ (kRangeNoiseSigmas σ_r)² v_mᵀ U v_m,   U = 1/N Σ u_i u_iᵀ        for m = 1 and m = 2        [m²]
//
// Seen from the front u_i ⟂ v_m, so nothing is required. Both directions matter: in a leaf smaller than the noise, the
// widest direction (m = 2) is the one along the beam.
//
// All the beams count, not only one: a patch seen first at a shallow angle and then from the front is believed once
// enough of its points come from the front.
//
// plane               : result of fit_plane. The sign of its normal does not matter.
// mean_beam_projector : U, over the points of the plane and in its frame [-]. The sign of the u_i does not matter.
// range_sigma_m       : σ_r, noise of the LiDAR along the beam [m]. With 0 the answer is always yes.
bool is_wider_than_range_noise(
        const Plane&           plane,
        const Eigen::Matrix3d& mean_beam_projector,
        double                 range_sigma_m) noexcept;

// Do the beams of the points hit the plane at an angle of at least `min_beam_angle_rad`?
//
// Far away, a voxel is only crossed by one LiDAR ring. The points of a ring always lie on the flat fan that the laser
// sweeps, so if they have some depth (leaves of a tree, an oblique wall) fit_plane fits the fan, not a surface. It is
// wider than the range noise, so is_wider_than_range_noise accepts it. But a fan contains its own beams, and a real
// surface seen edge-on returns nothing. With α_i the angle between the beam u_i and the plane, nᵀ u_i = ± sin α_i, so
//
//   nᵀ U n = mean_i( sin² α_i ) ≥ sin²(min_beam_angle_rad),        U = 1/N Σ u_i u_iᵀ        [-]
//
// The price: flat ground is rejected beyond h / sin(min_beam_angle_rad) from a sensor at height h (29 h for 2°). The more
// rings the LiDAR has, the fewer fans there are and the more good ground is lost, so a dense LiDAR may want less.
//
// plane, mean_beam_projector : as in is_wider_than_range_noise.
// min_beam_angle_rad         : in [0, π/2]. With 0 the answer is always yes.
bool is_crossed_by_its_beams(
        const Plane&           plane,
        const Eigen::Matrix3d& mean_beam_projector,
        double                 min_beam_angle_rad) noexcept;

// Covariance of the plane parameters (n, c) caused by the noise of the points that fitted it.
//
// First-order error propagation, with the point errors independent of each other:
//
//   Σ_plane = sum_i( J_i Σ_p,i J_iᵀ ),     J_i = [ ∂n/∂p_i ]  (6×3)
//                                                [ ∂c/∂p_i ]
//
//   ∂c/∂p_i = I / N
//   ∂n/∂p_i = sum_{m=1,2}( v_m [ (q_iᵀ n) v_mᵀ + (v_mᵀ q_i) nᵀ ] / ( N (λ_0 − λ_m) ) ),   q_i = p_i − c
//
// with n = eigenvectors.col(0), v_m = eigenvectors.col(m) and λ_k = eigenvalues(k). The second line
// comes from the perturbation of the eigenvector n of S when one point moves (δS = 1/N (δp qᵀ + q δpᵀ)).
//
// The denominator is the eigenvalue GAP λ_m − λ_0 ≥ 0: when the points are not clearly thinner along
// n than along v_m, the normal is ill-defined and the covariance explodes. The gap is floored at
// kMinEigenGapM2 so the result stays finite (and PSD: J Σ Jᵀ is PSD for any J).
//
// plane  : MUST be the result of fit_plane on exactly these `points` (same points, same frame);
//          otherwise c, n, v_m and λ do not belong to the points and the result is wrong with no error.
//          It does not need is_plane = true (the math holds for any fit), but the result is only
//          meaningful for a plane the caller considers reliable.
// points : the N points, in the frame of the plane (the world frame for the map). Each one carries its
//          position p_i [m] and its covariance Σ_p,i [m²] (e.g. from point_covariance()), so the two can
//          never be out of order. PRECONDITION: N ≥ kMinPointsForPlaneFit, as for the fit (assert).
//
// Returns the 6×6 covariance of (n, c), in this order:
//
//   [ Σ_nn  Σ_nc ]     Σ_nn: 3×3, dimensionless (n is a unit vector)
//   [ Σ_cn  Σ_cc ]     Σ_nc: 3×3, [m]            Σ_cc: 3×3, [m²]
//
// Symmetric and positive semi-definite. Σ_nn has rank 2, not 3 (n cannot change its length: δn ⟂ n),
// so it is singular by construction. The sign of Σ_nc follows the sign of n = eigenvectors.col(0): if you
// flip n you must flip Σ_nc too.
//
// The uncertainty of the pose that placed the points in the world is included, through each Σ_p,i (see
// scan_to_map_points). Not included: its CORRELATION. All the points of one scan share the same pose error,
// but here they count as independent, so its contribution to Σ_cc shrinks as 1/N. A shared error does not
// average out in reality: the result is optimistic.
Eigen::Matrix<double, 6, 6> plane_covariance(const Plane& plane, const std::vector<MapPoint>& points);

} // namespace tiny_lio_core::map
