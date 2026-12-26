#include "tiny_lio_core/filter/iekf_update.hpp"

#include "tiny_lio_core/filter/gauss_newton_step.hpp"
#include "tiny_lio_core/filter/measurement_accumulator.hpp"
#include "tiny_lio_core/filter/scan_linearization.hpp"

namespace tiny_lio_core::filter {

namespace {

// P is accepted as positive definite when its smallest pivot is above this fraction of the largest one. Relative, not
// absolute: the variances in P span many orders of magnitude (a gyro bias can be 1e-10 rad²/s², a position 1 m²).
constexpr double kMinRelativePivot = 1e-12;

} // namespace

IekfResult iekf_update(
        const state::State&      x_prior,
        const state::State::Cov& P,
        const Eigen::Isometry3d& I_T_L,
        const lidar::PointCloud& scan,
        const map::VoxelMap&     map,
        const IekfParams&        params) noexcept
{
    IekfResult result;           // all fields have defaults, ok = false
    result.state      = x_prior; // so an early return still hands back something sensible
    result.covariance = P;       // ... and no information added: the prior covariance, unchanged

    // P⁻¹, ONCE: the prior does not change during the iterations. The pivots D of P = L D Lᵀ are all positive exactly
    // when P is positive definite (isNegative() / isPositive() would also accept a singular P, with zero pivots).
    const Eigen::LDLT<state::State::Cov> factorization(P);
    if (factorization.info() != Eigen::Success) {
        return result;
    }
    const double smallest_pivot = factorization.vectorD().minCoeff();
    const double largest_pivot  = factorization.vectorD().maxCoeff();
    if (!(smallest_pivot > kMinRelativePivot * largest_pivot)) { // also false for NaN
        return result;
    }
    const state::State::Cov P_inv = factorization.solve(state::State::Cov::Identity());

    // From here on `ok` stays true unless a Gauss-Newton step fails.
    result.ok = true;

    state::State           x_k = x_prior; // current iterate, starts at the prior (δ_0 = 0)
    MeasurementAccumulator meas_acc;      // reused every iteration: accumulate_scan_matches resets it
    state::State::Tangent  last_step = state::State::Tangent::Zero(); // s of the last APPLIED step (for the covariance)

    for (int iteration = 0; iteration < params.max_iterations; iteration++) {
        // Matches, H and z at the current iterate, then one Gauss-Newton step from there.
        accumulate_scan_matches(x_k, I_T_L, scan, map, params.linearization, meas_acc);
        result.matches = meas_acc.count;

        const GaussNewtonStep gn_step = gauss_newton_step(x_prior, P_inv, x_k, meas_acc);
        if (!gn_step.ok) {
            // A is not positive definite: do not use the step, keep the last good iterate.
            result.ok = false;
            break;
        }

        x_k                = x_k.boxplus(gn_step.step); // boxplus RETURNS the new state, it does not modify x_k
        last_step          = gn_step.step;
        result.information = gn_step.information;
        result.iterations++;

        // Converged when the pose step is tiny in BOTH blocks: rotation in rad, position in m.
        const double rotation_step_rad = gn_step.step.segment<3>(state::State::Idx::R).norm();
        const double position_step_m   = gn_step.step.segment<3>(state::State::Idx::P).norm();
        if (rotation_step_rad < params.rotation_tolerance_rad && position_step_m < params.position_tolerance_m) {
            result.converged = true;
            break;
        }
    }

    result.state = x_k; // the last iterate, converged or not

    // Posterior covariance, only if the state really was updated (otherwise it stays the prior P).
    if (result.ok && result.iterations > 0) {
        // A⁻¹ = Cov of the error u in the tangent space at the LAST LINEARIZED iterate (the one before the last step).
        // A is positive definite (it contains JᵀP⁻¹J with P positive definite), so this should never fail.
        const Eigen::LDLT<state::State::Cov> information_factorization(result.information);
        if (information_factorization.info() != Eigen::Success || !information_factorization.isPositive()) {
            result.ok = false;
            return result;
        }
        const state::State::Cov A_inv = information_factorization.solve(state::State::Cov::Identity());

        // The returned state is x_k ⊞ s, so the error has to be expressed in ITS tangent space: e = T (u − s), with
        // T = blkdiag(J_r(s_X), I₉), s_X = the SE_2(3) part of s (BCH on the extended pose, additive on the rest). T is
        // the RIGHT Jacobian (rjac), not its inverse like in prior_jacobian: see iekf_update.hpp.
        const manif::SE_2_3Tangentd step_xi                       = last_step.segment<9>(state::State::Idx::P);
        state::State::Cov           T                             = state::State::Cov::Identity();
        T.block<9, 9>(state::State::Idx::P, state::State::Idx::P) = step_xi.rjac();

        // T A⁻¹ Tᵀ is symmetric positive definite up to rounding: symmetrize so that later factorizations see an
        // exactly symmetric matrix.
        const state::State::Cov transported = T * A_inv * T.transpose();
        result.covariance                   = 0.5 * (transported + transported.transpose());
    }

    return result;
}

} // namespace tiny_lio_core::filter
