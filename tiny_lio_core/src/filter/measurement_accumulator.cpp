#include "tiny_lio_core/filter/measurement_accumulator.hpp"

namespace tiny_lio_core::filter {

void MeasurementAccumulator::add(
        const Eigen::Matrix<double, 1, 6>& jacobian,
        double                             residual_m,
        double                             variance_m2) noexcept
{
    // 1/σ_j² [1/m²]: the weight of this match (R is diagonal, so R⁻¹ is just a scalar per match, no matrix inverse).
    // σ_j² > 0 is guaranteed by passes_gates.
    const double inverse_variance_m2 = 1.0 / variance_m2;

    // HᵀR⁻¹H += h_jᵀ h_j / σ_j²: (6×1)(1×6) = 6×6, symmetric, rank 1, positive semi-definite.
    information += jacobian.transpose() * jacobian * inverse_variance_m2;

    // HᵀR⁻¹z += h_jᵀ z_j / σ_j² with the innovation z_j = y_j − h_j(x̂) = 0 − r_j = −r_j [m]. The minus sign is
    // what makes a point on the +n side of its plane (r_j > 0) pull the pose back towards the plane.
    gradient += jacobian.transpose() * (-residual_m) * inverse_variance_m2;

    count++;
}

void MeasurementAccumulator::merge(const MeasurementAccumulator& other) noexcept
{
    information += other.information;
    gradient += other.gradient;
    count += other.count;
}

void MeasurementAccumulator::reset() noexcept
{
    // Back to the neutral element of the sums. Do not skip any of the three: a leftover from the previous iterate
    // would silently mix matches computed at two different states.
    information = Eigen::Matrix<double, 6, 6>::Zero();
    gradient    = Eigen::Matrix<double, 6, 1>::Zero();
    count       = 0;
}

} // namespace tiny_lio_core::filter