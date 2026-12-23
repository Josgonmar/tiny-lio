#include "tiny_lio_core/map/plane_moments.hpp"

#include <algorithm>
#include <cassert>
#include <optional>

namespace tiny_lio_core::map {

namespace {

constexpr int kPackedSize = 6;

// (row, column) of each packed element: 00, 11, 22, 01, 02, 12.
constexpr int kPackedRow[kPackedSize] = {0, 1, 2, 0, 0, 1};
constexpr int kPackedCol[kPackedSize] = {0, 1, 2, 1, 2, 2};

// U(a) = Σ_i (a·q_i) C_i  (3×3, symmetric). The product is (6×3)(3×1): a PACKED matrix.
Eigen::Matrix3d covariance_sum_along(const CenteredMoments& centered, const Eigen::Vector3d& a)
{
    return unpack_symmetric(centered.sum_q_cov.transpose() * a);
}

// s(a, b), the 6-vector such that aᵀ M b = s(a, b) · pack_symmetric(M) for any symmetric M. An off-diagonal element is
// packed once but appears twice in M, so its entry has two terms (this is NOT pack_symmetric(a bᵀ)).
PackedSym3 bilinear_weights(const Eigen::Vector3d& a, const Eigen::Vector3d& b)
{
    PackedSym3 weights;
    for (int k = 0; k < kPackedSize; ++k) {
        const int x = kPackedRow[k];
        const int y = kPackedCol[k];
        weights(k)  = (x == y) ? a(x) * b(x) : a(x) * b(y) + a(y) * b(x);
    }
    return weights;
}

// T(a,b; c,d) = Σ_i (a·q_i)(b·q_i) (cᵀ C_i d). The pair on q goes on the left (rows), the pair on C_i on the right.
double fourth_order_sum(
        const CenteredMoments& centered,
        const Eigen::Vector3d& a,
        const Eigen::Vector3d& b,
        const Eigen::Vector3d& c,
        const Eigen::Vector3d& d)
{
    return bilinear_weights(a, b).dot(centered.sum_qq_cov * bilinear_weights(c, d));
}

} // namespace

PackedSym3 pack_symmetric(const Eigen::Matrix3d& matrix)
{
    PackedSym3 packed;
    for (int k = 0; k < kPackedSize; ++k) packed(k) = matrix(kPackedRow[k], kPackedCol[k]);
    return packed;
}

Eigen::Matrix3d unpack_symmetric(const PackedSym3& packed)
{
    Eigen::Matrix3d matrix;
    for (int k = 0; k < kPackedSize; ++k) {
        matrix(kPackedRow[k], kPackedCol[k]) = packed(k);
        matrix(kPackedCol[k], kPackedRow[k]) = packed(k);
    }
    return matrix;
}

void PlaneMoments::add(const Eigen::Vector3d& r, const PackedSym3& cov)
{
    const PackedSym3 rr = pack_symmetric(r * r.transpose());

    num_points += 1.0;
    sum_r += r;
    sum_rr += rr;
    sum_cov += cov;
    sum_r_cov += r * cov.transpose();   // (3×1)(1×6)
    sum_rr_cov += rr * cov.transpose(); // (6×1)(1×6)
}

void PlaneMoments::add(const StoredPoint& point)
{
    // Only the storage is in float: the sums are accumulated in double.
    add(point.offset_center.cast<double>(), point.packed_cov.cast<double>());
}

CenteredMoments center_moments(const PlaneMoments& moments)
{
    assert(moments.num_points > 0.0 && "center_moments: the mean of zero points does not exist");

    const Eigen::Vector3d d = moments.sum_r / moments.num_points;

    CenteredMoments centered;
    centered.mean_offset = d;
    centered.scatter     = unpack_symmetric(moments.sum_rr) / moments.num_points - d * d.transpose();
    centered.sum_q_cov   = moments.sum_r_cov - d * moments.sum_cov.transpose();

    for (int k = 0; k < kPackedSize; ++k) {
        const int x = kPackedRow[k];
        const int y = kPackedCol[k];

        centered.sum_qq_cov.row(k) = moments.sum_rr_cov.row(k) - d(x) * moments.sum_r_cov.row(y)
                                   - d(y) * moments.sum_r_cov.row(x) + d(x) * d(y) * moments.sum_cov.transpose();
    }
    return centered;
}

std::optional<Plane> fit_plane(const PlaneMoments& moments, const Eigen::Vector3d& origin, const PlaneFitParams& params)
{
    if (moments.num_points < kMinPointsForPlaneFit)
        return std::nullopt;

    const CenteredMoments centered = center_moments(moments);

    // S is symmetric: real eigenvalues in INCREASING order, orthonormal eigenvectors as columns.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(centered.scatter);
    if (solver.info() != Eigen::Success)
        return std::nullopt;

    Plane plane;
    plane.center        = origin + centered.mean_offset; // d = c − o, so c = o + d (world frame)
    plane.eigenvalues   = solver.eigenvalues();
    plane.eigenvectors  = solver.eigenvectors();
    // (eigenvalues(0) may be −1e-20 from rounding: still fine for these comparisons)
    // The gap condition guarantees that the floor in plane_covariance never has to act on a plane.
    const double gap_m2 = plane.eigenvalues(1) - plane.eigenvalues(0);
    plane.is_plane      = plane.eigenvalues(0) < params.max_normal_variance_m2
                       && plane.eigenvalues(1) >= params.min_in_plane_variance_m2 && gap_m2 >= kMinEigenGapM2;

    return plane;
}

Eigen::Matrix<double, 6, 6> plane_covariance(const Plane& plane, const PlaneMoments& moments)
{
    assert(moments.num_points >= static_cast<double>(kMinPointsForPlaneFit)
           && "plane_covariance: the plane needs a valid fit");

    const double          num_points = moments.num_points;
    const CenteredMoments centered   = center_moments(moments);
    const Eigen::Vector3d normal     = plane.eigenvectors.col(0);

    // The two in-plane directions v_m (m = 1, 2) and, for each, the constant 1 / (N (λ_0 − λ_m)).
    // The gap λ_m − λ_0 is ≥ 0 (ascending eigenvalues), so the constant is negative (s_k in the header).
    constexpr int   kNumInPlaneDirections = 2;
    Eigen::Vector3d in_plane_dir[kNumInPlaneDirections];
    double          inv_scale[kNumInPlaneDirections];
    for (int k = 0; k < kNumInPlaneDirections; ++k) {
        const int    m   = k + 1;
        const double gap = std::max(plane.eigenvalues(m) - plane.eigenvalues(0), kMinEigenGapM2);
        in_plane_dir[k]  = plane.eigenvectors.col(m);
        inv_scale[k]     = -1.0 / (num_points * gap);
    }

    // Σ_cc = M0 / N²
    const Eigen::Matrix3d center_cov = unpack_symmetric(moments.sum_cov) / (num_points * num_points);

    // Σ_nc = 1/N Σ_k s_k v_k [ v_kᵀ U(n) + nᵀ U(v_k) ]
    const Eigen::Matrix3d U_n       = covariance_sum_along(centered, normal);
    Eigen::Matrix3d       cross_cov = Eigen::Matrix3d::Zero();
    for (int k = 0; k < kNumInPlaneDirections; ++k) {
        const Eigen::Vector3d&   v_k = in_plane_dir[k];
        const Eigen::Matrix3d    U_v = covariance_sum_along(centered, v_k);
        const Eigen::RowVector3d row = v_k.transpose() * U_n + normal.transpose() * U_v;
        cross_cov += inv_scale[k] / num_points * v_k * row;
    }

    // Σ_nn = Σ_k Σ_l s_k s_l g_kl v_k v_lᵀ, with g_kl = Σ_i w_k(q_i)ᵀ C_i w_l(q_i) and w_k(q) = (n·q) v_k + (v_k·q) n.
    // The four terms are the product of the two terms of w_k with the two of w_l.
    Eigen::Matrix3d normal_cov = Eigen::Matrix3d::Zero();
    for (int k = 0; k < kNumInPlaneDirections; ++k) {
        for (int l = 0; l < kNumInPlaneDirections; ++l) {
            const Eigen::Vector3d& v_k = in_plane_dir[k];
            const Eigen::Vector3d& v_l = in_plane_dir[l];

            const double g_kl = fourth_order_sum(centered, normal, normal, v_k, v_l)
                              + fourth_order_sum(centered, normal, v_l, v_k, normal)
                              + fourth_order_sum(centered, v_k, normal, normal, v_l)
                              + fourth_order_sum(centered, v_k, v_l, normal, normal);
            normal_cov += inv_scale[k] * inv_scale[l] * g_kl * v_k * v_l.transpose();
        }
    }

    Eigen::Matrix<double, 6, 6> plane_cov;
    plane_cov.topLeftCorner<3, 3>()     = normal_cov;
    plane_cov.topRightCorner<3, 3>()    = cross_cov;
    plane_cov.bottomLeftCorner<3, 3>()  = cross_cov.transpose();
    plane_cov.bottomRightCorner<3, 3>() = center_cov;
    return plane_cov;
}

StoredPoint to_stored_point(const MapPoint& map_point, const Eigen::Vector3d& node_center)
{
    StoredPoint stored_point;
    // Subtract in double and THEN cast: far from the world origin a float cannot hold a position.
    stored_point.offset_center   = (map_point.position - node_center).cast<float>();
    stored_point.sensor_position = map_point.sensor_position.cast<float>();
    stored_point.packed_cov      = pack_symmetric(map_point.covariance).cast<float>();

    return stored_point;
}

} // namespace tiny_lio_core::map
