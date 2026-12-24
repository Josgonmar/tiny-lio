#include "tiny_lio_core/map/plane.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

#include "tiny_lio_core/map/map_point.hpp"

namespace tiny_lio_core::map {

std::optional<Plane> fit_plane(const std::vector<MapPoint>& points, const PlaneFitParams& params)
{
    if (points.size() < kMinPointsForPlaneFit)
        return std::nullopt;

    const double num_points = static_cast<double>(points.size());

    // Pass 1: center c = mean. ( ∂J/∂c = 0  =>  c = 1/N Σ p_i )
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const MapPoint& point : points) center += point.position;
    center /= num_points;

    // Pass 2: covariance S = 1/N Σ q_i q_iᵀ with q_i = p_i − c. Subtracting the mean BEFORE
    // squaring matters: world points can be hundreds of metres from the origin, and E[ppᵀ] − c cᵀ
    // would subtract two huge numbers to get a variance of ~1e-4 m², losing all its precision.
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const MapPoint& point : points) {
        const Eigen::Vector3d q = point.position - center;
        covariance += q * q.transpose();
    }
    covariance /= num_points;

    // S is symmetric: real eigenvalues in INCREASING order, orthonormal eigenvectors as columns.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    if (solver.info() != Eigen::Success)
        return std::nullopt;

    Plane plane;
    plane.center        = center;
    plane.eigenvalues   = solver.eigenvalues();
    plane.eigenvectors  = solver.eigenvectors();
    // (eigenvalues(0) may be −1e-20 from rounding: still fine for these comparisons)
    // The gap condition guarantees that the floor in plane_covariance never has to act on a plane.
    const double gap_m2 = plane.eigenvalues(1) - plane.eigenvalues(0);
    plane.is_plane      = plane.eigenvalues(0) < params.max_normal_variance_m2
                       && plane.eigenvalues(1) >= params.min_in_plane_variance_m2 && gap_m2 >= kMinEigenGapM2;
    return plane;
}

void orient_towards(Plane& plane, const Eigen::Vector3d& sensor_position)
{
    if (signed_distance_to_plane(plane, sensor_position) < 0.0)
        plane.eigenvectors.col(0) = -plane.eigenvectors.col(0);
}

bool is_wider_than_range_noise(
        const Plane&           plane,
        const Eigen::Matrix3d& mean_beam_projector,
        double                 range_sigma_m) noexcept
{
    const double min_width_m  = kRangeNoiseSigmas * range_sigma_m;
    const double min_width_m2 = min_width_m * min_width_m;

    for (int m = 1; m <= 2; ++m) {
        const Eigen::Vector3d v          = plane.eigenvectors.col(m);
        const double          along_beam = v.dot(mean_beam_projector * v); // mean of (u_iᵀ v)², in [0, 1]
        if (plane.eigenvalues(m) < min_width_m2 * along_beam)
            return false;
    }
    return true;
}

bool is_crossed_by_its_beams(
        const Plane&           plane,
        const Eigen::Matrix3d& mean_beam_projector,
        double                 min_beam_angle_rad) noexcept
{
    const Eigen::Vector3d normal      = plane.eigenvectors.col(0);
    const double          mean_sin_sq = normal.dot(mean_beam_projector * normal); // mean of sin² α_i, in [0, 1]
    const double          min_sin     = std::sin(min_beam_angle_rad);
    return mean_sin_sq >= min_sin * min_sin;
}

Eigen::Matrix<double, 6, 6> plane_covariance(const Plane& plane, const std::vector<MapPoint>& points)
{
    assert(points.size() >= kMinPointsForPlaneFit && "plane_covariance: the plane needs a valid fit");

    const double          num_points = static_cast<double>(points.size());
    const Eigen::Vector3d normal     = plane.eigenvectors.col(0);

    // The two in-plane directions v_m (m = 1, 2) and, for each, the constant 1 / (N (λ_0 − λ_m)).
    // The gap λ_m − λ_0 is ≥ 0 (ascending eigenvalues), so the constant is negative. It does not depend
    // on the point, so it is computed once here, outside the loop.
    constexpr int   kNumInPlaneDirections = 2;
    Eigen::Vector3d in_plane_dir[kNumInPlaneDirections];
    double          inv_scale[kNumInPlaneDirections];
    for (int k = 0; k < kNumInPlaneDirections; ++k) {
        const int    m   = k + 1;
        const double gap = std::max(plane.eigenvalues(m) - plane.eigenvalues(0), kMinEigenGapM2);
        in_plane_dir[k]  = plane.eigenvectors.col(m);
        inv_scale[k]     = -1.0 / (num_points * gap);
    }

    // J_i = [∂n/∂p_i ; ∂c/∂p_i] (6×3). The lower block (I/N) is the same for every point.
    Eigen::Matrix<double, 6, 3> jacobian = Eigen::Matrix<double, 6, 3>::Zero();
    jacobian.bottomRows<3>()             = Eigen::Matrix3d::Identity() / num_points;

    Eigen::Matrix<double, 6, 6> plane_cov = Eigen::Matrix<double, 6, 6>::Zero();
    for (std::size_t i = 0; i < points.size(); ++i) {
        const Eigen::Vector3d q           = points[i].position - plane.center; // q_i = p_i − c
        const double          signed_dist = normal.dot(q);                     // q_iᵀ n [m]

        // ∂n/∂p_i = sum_m( v_m [ (q_iᵀ n) v_mᵀ + (v_mᵀ q_i) nᵀ ] / (N (λ_0 − λ_m)) )
        Eigen::Matrix3d dn_dp = Eigen::Matrix3d::Zero();
        for (int k = 0; k < kNumInPlaneDirections; ++k) {
            const Eigen::Vector3d&   v   = in_plane_dir[k];
            const Eigen::RowVector3d row = signed_dist * v.transpose() + v.dot(q) * normal.transpose();
            dn_dp += inv_scale[k] * v * row;
        }
        jacobian.topRows<3>() = dn_dp;

        plane_cov += jacobian * points[i].covariance * jacobian.transpose();
    }
    return plane_cov;
}

} // namespace tiny_lio_core::map
