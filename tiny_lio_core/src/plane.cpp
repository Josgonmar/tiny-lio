#include "tiny_lio_core/plane.hpp"

namespace tiny_lio_core {

std::optional<Plane> fit_plane(const std::vector<Eigen::Vector3d>& points, const PlaneFitParams& params)
{
    if (points.size() < kMinPointsForPlaneFit)
        return std::nullopt;

    const double num_points = static_cast<double>(points.size());

    // Pass 1: center c = mean. ( ∂J/∂c = 0  =>  c = 1/N Σ p_i )
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& point : points)
        center += point;
    center /= num_points;

    // Pass 2: covariance S = 1/N Σ q_i q_iᵀ with q_i = p_i − c. Subtracting the mean BEFORE
    // squaring matters: world points can be hundreds of metres from the origin, and E[ppᵀ] − c cᵀ
    // would subtract two huge numbers to get a variance of ~1e-4 m², losing all its precision.
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (const Eigen::Vector3d& point : points) {
        const Eigen::Vector3d q = point - center;
        covariance += q * q.transpose();
    }
    covariance /= num_points;

    // S is symmetric: real eigenvalues in INCREASING order, orthonormal eigenvectors as columns.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    if (solver.info() != Eigen::Success)
        return std::nullopt;

    Plane plane;
    plane.center      = center;
    plane.eigenvalues = solver.eigenvalues();
    plane.normal      = solver.eigenvectors().col(0); // smallest eigenvalue: least squares minimizer
    // (eigenvalues(0) may be −1e-20 from rounding: still fine for these comparisons)
    plane.is_plane = plane.eigenvalues(0) < params.max_normal_variance_m2
                  && plane.eigenvalues(1) >= params.min_in_plane_variance_m2;
    return plane;
}

} // namespace tiny_lio_core
