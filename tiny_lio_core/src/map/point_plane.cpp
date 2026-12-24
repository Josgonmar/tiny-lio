#include "tiny_lio_core/map/point_plane.hpp"

#include <cassert>
#include <cmath>

namespace tiny_lio_core::map {

namespace {

// Tolerances of the asserts below. Dimensionless unless stated: the rounding of plane_covariance() and
// of the eigen decomposition is ~1e-16, so these leave 7 orders of magnitude of margin.
[[maybe_unused]] constexpr double kUnitNormTol       = 1e-9;  // | ‖n‖ − 1 |
[[maybe_unused]] constexpr double kNormalNoiseTol    = 1e-9;  // ‖Σ_nn n‖ / ‖Σ_nn‖
[[maybe_unused]] constexpr double kVarianceRoundingM2 = 1e-12; // σ² may be this much below 0 by rounding [m²]

// Is `plane_cov` plausible as the covariance of a plane whose normal is `normal`? (asserts only)
//   - n is a unit vector;
//   - Σ_nn n = 0: the noise of a unit vector is perpendicular to it. Written as ‖Σ_nn n‖ ≤ tol ‖Σ_nn‖
//     (not a division), so a zero Σ_nn passes.
[[maybe_unused]] bool normal_noise_is_consistent(
        const Eigen::Vector3d& normal, const Eigen::Matrix<double, 6, 6>& plane_cov)
{
    const Eigen::Matrix3d normal_cov = plane_cov.topLeftCorner<3, 3>(); // Σ_nn
    return std::abs(normal.norm() - 1.0) <= kUnitNormTol
        && (normal_cov * normal).norm() <= kNormalNoiseTol * normal_cov.norm();
}

} // namespace

PointPlaneResidual point_plane_residual(
        const Plane&                       plane,
        const Eigen::Matrix<double, 6, 6>& plane_cov,
        const MapPoint&                    point) noexcept
{
    PointPlaneResidual point_residual;

    const Eigen::Vector3d plane_normal = plane.eigenvectors.col(0);           // n (unit)
    const Eigen::Vector3d diff         = point.position - plane.center;       // q = p_W − c [m]
    assert(normal_noise_is_consistent(plane_normal, plane_cov));

    // J = ∂r/∂(n, c), 1×6, in the same order as plane_cov: [ qᵀ , −nᵀ ]
    Eigen::Matrix<double, 1, 6> J;
    J.leftCols<3>()  = diff.transpose();
    J.rightCols<3>() = -plane_normal.transpose();

    // r = nᵀ q                                    [m]
    point_residual.value_m = plane_normal.dot(diff);

    // σ² = J Σ_plane Jᵀ + nᵀ Σ_p n                [m²]   (.value(): a 1×1 matrix, as a double)
    point_residual.variance_m2
            = (J * plane_cov * J.transpose()).value() + plane_normal.dot(point.covariance * plane_normal);
    assert(point_residual.variance_m2 >= -kVarianceRoundingM2);

    return point_residual;
}

bool sensor_is_behind(
        const Plane&                       plane,
        const Eigen::Matrix<double, 6, 6>& plane_cov,
        const Eigen::Vector3d&             sensor_position) noexcept
{
    // The usual case, and the cheap one: in front, whatever the variance.
    if (signed_distance_to_plane(plane, sensor_position) >= 0.0)
        return false;

    MapPoint sensor; // zero covariance: the position of the sensor is taken as exact
    sensor.position = sensor_position;

    const PointPlaneResidual distance = point_plane_residual(plane, plane_cov, sensor);
    return distance.value_m * distance.value_m > kSensorSideSigmas * kSensorSideSigmas * distance.variance_m2;
}

bool passes_patch_gate(
        const Plane&      plane,
        const MapPoint&   point,
        double            signed_distance_m,
        const GateParams& params) noexcept
{
    const double squared_q = (point.position - plane.center).squaredNorm(); // ‖q‖² [m²]

    // d² [m²]: squared distance from the point to the plane's center, measured IN the plane. Can be
    // slightly negative by rounding (point on the normal axis); that is fine, only squares are compared.
    const double squared_in_plane_dist = squared_q - signed_distance_m * signed_distance_m;

    // λ_max = eigenvalues(2): the largest of the three, in increasing order.
    const double limit_m2 = params.patch_gate_sigmas * params.patch_gate_sigmas * plane.eigenvalues(2);
    return squared_in_plane_dist <= limit_m2;
}

bool passes_distance_gate(const PointPlaneResidual& residual, const GateParams& params) noexcept
{
    const double limit_m2 = params.distance_gate_sigmas * params.distance_gate_sigmas * residual.variance_m2;
    return residual.value_m * residual.value_m < limit_m2;
}

bool passes_gates(
        const Plane&              plane,
        const MapPoint&           point,
        const PointPlaneResidual& residual,
        const GateParams&         params) noexcept
{
    return passes_distance_gate(residual, params) && passes_patch_gate(plane, point, residual.value_m, params);
}

} // namespace tiny_lio_core::map
