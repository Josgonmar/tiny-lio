#pragma once

#include <Eigen/Dense>
#include <optional>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"

namespace tiny_lio_core::map {

// A symmetric 3×3 matrix packed as its 6 distinct elements, ALWAYS in this order: (00, 11, 22, 01, 02, 12).
using PackedSym3 = Eigen::Matrix<double, 6, 1>;

PackedSym3      pack_symmetric(const Eigen::Matrix3d& matrix); // reads the upper triangle only
Eigen::Matrix3d unpack_symmetric(const PackedSym3& packed);

// Running sums over the points of one octree leaf: everything the plane fit and the plane covariance need to know about
// the points, in a fixed size. Adding a point is O(1), and so is a refit from the sums (no loop over the points).
//
// Notation: p_i and C_i are the position and the covariance of point i, and r_i = p_i − o its offset from a
// fixed origin o. The origin must be NEAR the points (the center of the node): with the world origin, removing the mean
// would subtract two huge numbers (see fit_plane).
//
// The origin is not stored: every r_i given to add() must be measured from the SAME one, or the sums are wrong with no
// error.
struct PlaneMoments
{
    double          num_points = 0.0;                     // N (double: it is only used in divisions)
    Eigen::Vector3d sum_r      = Eigen::Vector3d::Zero(); // Σ r_i          [m]
    PackedSym3      sum_rr     = PackedSym3::Zero();      // Σ r_i r_iᵀ     [m²]
    PackedSym3      sum_cov    = PackedSym3::Zero();      // M0 = Σ C_i     [m²]

    // M1 = Σ r_x C_i [m³]. Row x (0..2) is the packed matrix of axis x.
    Eigen::Matrix<double, 3, 6> sum_r_cov = Eigen::Matrix<double, 3, 6>::Zero();

    // M2 = Σ r_x r_y C_i [m⁴]. ROWS: the pair (x, y), in the packed order. COLUMNS: the element of C_i, in the packed
    // order. Not symmetric.
    Eigen::Matrix<double, 6, 6> sum_rr_cov = Eigen::Matrix<double, 6, 6>::Zero();

    // Adds one point. r: its offset from the origin o [m]. cov: its covariance C_i [m²], packed.
    void add(const Eigen::Vector3d& r, const PackedSym3& cov);

    // Adds one point of a node. Its offset is already r, with the center of the node as the origin.
    void add(const StoredPoint& point);
};

// The same sums about the MEAN of the points: q_i = p_i − c instead of r_i. (Σ q_i = 0 by definition.)
struct CenteredMoments
{
    Eigen::Vector3d mean_offset = Eigen::Vector3d::Zero(); // d = c − o [m]: the mean, measured from the origin
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero(); // S = 1/N Σ q_i q_iᵀ [m²], the matrix that fit_plane decomposes

    Eigen::Matrix<double, 3, 6> sum_q_cov  = Eigen::Matrix<double, 3, 6>::Zero(); // Σ q_x C_i     [m³], layout of M1
    Eigen::Matrix<double, 6, 6> sum_qq_cov = Eigen::Matrix<double, 6, 6>::Zero(); // Σ q_x q_y C_i [m⁴], layout of M2
};

// Moves the sums from the origin to the mean. With q_i = r_i − d and d = Σ r_i / N:
//
//   S             = Σ r rᵀ / N − d dᵀ
//   Σ q_x C_i     = M1_x − d_x M0
//   Σ q_x q_y C_i = M2_xy − d_x M1_y − d_y M1_x + d_x d_y M0
//
// PRECONDITION: at least one point (assert).
CenteredMoments center_moments(const PlaneMoments& moments);

// Best-fit plane from the running sums: the same result as fit_plane(points, params) in plane.hpp (up to rounding, and
// up to the arbitrary sign of the eigenvectors), but without a loop over the points. With d and S from center_moments:
//
//   center = origin + d
//   S = V diag(λ) Vᵀ      eigenvalues λ in increasing order, eigenvectors in the columns of V
//   is_plane              the same three conditions as the point version, see PlaneFitParams
//
// origin : o [m], world frame: the SAME one that every r_i was measured from (the sums do not store it).
//
// Returns std::nullopt in the same cases: fewer than kMinPointsForPlaneFit points (including none), or the eigen
// decomposition failed.
std::optional<Plane> fit_plane(
        const PlaneMoments&    moments,
        const Eigen::Vector3d& origin,
        const PlaneFitParams&  params);

// Covariance of the plane parameters (n, c) from the running sums: the same 6×6 matrix, in the same order, as
// plane_covariance(plane, points) in plane.hpp (up to rounding), but without a loop over the points.
//
// With n = eigenvectors.col(0), v_k = eigenvectors.col(k) and λ = eigenvalues (k, l = 1, 2):
//
//   s_k      = −1 / (N max(λ_k − λ_0, kMinEigenGapM2))              the same floor as the point version
//   U(a)     = Σ_i (a·q_i) C_i                                      3×3, from sum_q_cov
//   T(a,b;c,d) = Σ_i (a·q_i)(b·q_i) (cᵀ C_i d)                      scalar, from sum_qq_cov
//
//   Σ_cc = M0 / N²
//   Σ_nc = 1/N Σ_k s_k v_k [ v_kᵀ U(n) + nᵀ U(v_k) ]                Σ_cn = Σ_ncᵀ
//   Σ_nn = Σ_k Σ_l s_k s_l g_kl v_k v_lᵀ
//          g_kl = T(n,n; v_k,v_l) + T(n,v_l; v_k,n) + T(v_k,n; n,v_l) + T(v_k,v_l; n,n)
//
// plane   : MUST be the fit of exactly the points in `moments` (same points, same frame), as in the point version.
// moments : the sums about their origin, NOT centered: this function calls center_moments itself.
//           PRECONDITION: num_points >= kMinPointsForPlaneFit (assert).
Eigen::Matrix<double, 6, 6> plane_covariance(const Plane& plane, const PlaneMoments& moments);

// Compact version of `map_point`, to be kept in the node centered at `node_center` [m] (world frame).
//
// node_center MUST be the center of the node that will hold the point: StoredPoint does not remember it, so with another
// one the point ends up in the wrong place with no error.
StoredPoint to_stored_point(const MapPoint& map_point, const Eigen::Vector3d& node_center);

} // namespace tiny_lio_core::map
