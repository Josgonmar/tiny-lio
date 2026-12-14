#include "tiny_lio_core/map/point_plane_gates.hpp"

namespace tiny_lio_core::map {

bool passes_gates(
        const Plane&              plane,
        const MapPoint&           point,
        const PointPlaneResidual& residual,
        const GateParams&         params) noexcept
{
    const double squared_q        = (point.position - plane.center).squaredNorm(); // ‖q‖² [m²]
    const double squared_residual = residual.value_m * residual.value_m;           // r² [m²]

    // d² [m²]: squared distance from the point to the plane's center, measured IN the plane. Can be
    // slightly negative by rounding (point on the normal axis); that is fine, only squares are compared.
    const double squared_in_plane_dist = squared_q - squared_residual;

    // Squared thresholds [m²]. λ_max = eigenvalues(2): the largest of the three, in increasing order.
    const double distance_gate_limit_m2 =
            params.distance_gate_sigmas * params.distance_gate_sigmas * residual.variance_m2;
    const double patch_gate_limit_m2 =
            params.patch_gate_sigmas * params.patch_gate_sigmas * plane.eigenvalues(2);

    return squared_residual < distance_gate_limit_m2 && squared_in_plane_dist <= patch_gate_limit_m2;
}

} // namespace tiny_lio_core::map
