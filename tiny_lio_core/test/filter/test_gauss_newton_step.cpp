#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "tiny_lio_core/filter/gauss_newton_step.hpp"
#include "tiny_lio_core/filter/measurement_accumulator.hpp"
#include "tiny_lio_core/filter/prior_jacobian.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::gauss_newton_step;
using tiny_lio_core::filter::GaussNewtonStep;
using tiny_lio_core::filter::MeasurementAccumulator;
using tiny_lio_core::filter::prior_jacobian;
using tiny_lio_core::state::State;

namespace {

using Idx = State::Idx;
using Row6 = Eigen::Matrix<double, 1, 6>;

constexpr unsigned kSeed = 47; // fixed: the tests are deterministic

constexpr int    kManyMatches   = 40;
constexpr double kMinVarianceM2 = 1e-4; // (1 cm)²
constexpr double kMaxVarianceM2 = 1e-2; // (10 cm)²
constexpr double kRelTol        = 1e-9; // dense reference vs information form: both are exact, differ by rounding

State random_state(std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    State                                  state;
    state.R  = manif::SO3d(Eigen::Quaterniond::UnitRandom());
    state.p  = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 10.0;
    state.v  = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng));
    state.bg = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 0.01;
    state.ba = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 0.1;
    state.g  = Eigen::Vector3d(0.0, 0.0, -9.81) + Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 0.01;
    return state;
}

// Random symmetric positive definite covariance (18×18) with entries of very different size, like a real prior.
State::Cov random_covariance(std::mt19937& rng)
{
    std::normal_distribution<double> normal(0.0, 1.0);
    State::Cov                       M;
    for (int i = 0; i < State::DOF; ++i) {
        for (int j = 0; j < State::DOF; ++j) {
            M(i, j) = normal(rng);
        }
    }
    constexpr double kCovarianceScale = 1e-2;
    constexpr double kRegularization  = 1e-3; // keeps it well conditioned
    return kCovarianceScale * (M * M.transpose() + kRegularization * State::Cov::Identity());
}

// A linear measurement model in the vector part of the state: planes (n_j, c_j) and the residual of the point
// p_L = 0 placed at the IMU origin, r_j(x) = n_jᵀ (p − c_j). Its Jacobian is h_j = [n_jᵀ R | 0₃] (δp is in the
// body frame), and p ⊞ δp = p + R δp is exactly linear in δp as long as there is no rotation error.
struct PositionPlane {
    Eigen::Vector3d normal;
    Eigen::Vector3d center;
    double          variance_m2;

    Row6 jacobian(const State& x) const
    {
        Row6 h = Row6::Zero();
        h.head<3>() = normal.transpose() * x.R.rotation();
        return h;
    }
    double residual_m(const State& x) const { return normal.dot(x.p - center); }
};

std::vector<PositionPlane> random_position_planes(int count, std::mt19937& rng)
{
    std::normal_distribution<double>       normal(0.0, 1.0);
    std::uniform_real_distribution<double> variance(kMinVarianceM2, kMaxVarianceM2);
    std::uniform_real_distribution<double> uniform(-5.0, 5.0);

    std::vector<PositionPlane> planes;
    for (int i = 0; i < count; ++i) {
        PositionPlane plane;
        plane.normal      = Eigen::Vector3d(normal(rng), normal(rng), normal(rng)).normalized();
        plane.center      = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng));
        plane.variance_m2 = variance(rng);
        planes.push_back(plane);
    }
    return planes;
}

MeasurementAccumulator accumulate_at(const std::vector<PositionPlane>& planes, const State& x)
{
    MeasurementAccumulator acc;
    for (const PositionPlane& plane : planes) {
        acc.add(plane.jacobian(x), plane.residual_m(x), plane.variance_m2);
    }
    return acc;
}

// Textbook dense Kalman correction for the same stacked problem at x_prior: s = K z, K = P Hᵀ (H P Hᵀ + R)⁻¹,
// with the dense N×18 H = [n_jᵀ R | 0], z_j = −r_j(x_prior) and R = diag(σ²). Needs an N×N inverse: only for tests.
State::Tangent dense_kalman_correction(
        const std::vector<PositionPlane>& planes, const State& x_prior, const State::Cov& P)
{
    const int       n = static_cast<int>(planes.size());
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, State::DOF);
    Eigen::VectorXd z(n);
    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(n, n);
    for (int j = 0; j < n; ++j) {
        const PositionPlane& plane = planes[static_cast<std::size_t>(j)];
        H.block(j, Idx::P, 1, 3)   = plane.normal.transpose() * x_prior.R.rotation();
        z(j)                       = -plane.residual_m(x_prior);
        R(j, j)                    = plane.variance_m2;
    }
    const Eigen::MatrixXd S = H * P * H.transpose() + R;
    const Eigen::MatrixXd K = P * H.transpose() * S.inverse();
    return K * z;
}

} // namespace

// Starting at the prior (δ_k = 0, J = I) the step is exactly the textbook Kalman correction s = K z:
// the information form (P⁻¹ + HᵀR⁻¹H) s = HᵀR⁻¹z is the same estimator.
TEST(GaussNewtonStepTest, FromThePriorItIsTheDenseKalmanUpdate)
{
    std::mt19937     rng(kSeed);
    const State      x_prior = random_state(rng);
    const State::Cov P       = random_covariance(rng);
    const auto       planes  = random_position_planes(kManyMatches, rng);

    const GaussNewtonStep result =
            gauss_newton_step(x_prior, P.inverse(), x_prior, accumulate_at(planes, x_prior));
    const State::Tangent expected = dense_kalman_correction(planes, x_prior, P);

    ASSERT_TRUE(result.ok);
    EXPECT_LT((result.step - expected).cwiseAbs().maxCoeff(), kRelTol * expected.cwiseAbs().maxCoeff());
}

// The posterior must not depend on where the iterations start: from ANY x_k, repeating the step (z and H recomputed at each
// iterate) converges to the same state, the minimum of the cost. This is what the term Jᵀ P⁻¹ δ_k is for: without it the
// prior would be forgotten and each start would land somewhere else.
//
// (With the additive position error of SO(3) × R³ this problem was exactly linear and ONE step was enough. In SE_2(3) δp and
// δθ are coupled, p_new = p + R J_l(δθ) δp, so it takes a few iterations.)
TEST(GaussNewtonStepTest, TheConvergedPosteriorDoesNotDependOnTheStartingIterate)
{
    constexpr int    kIterations    = 20;
    constexpr double kConvergedStep = 1e-10;
    constexpr double kPriorSigma    = 0.1;  // of every component of the prior, in its own unit
    constexpr double kPlaneNoiseM   = 0.02; // distance from the true position to the planes

    std::mt19937                     rng(kSeed);
    std::normal_distribution<double> normal(0.0, 1.0);
    const State                      x_prior = random_state(rng);

    // Dense prior with σ ≈ kPriorSigma: all the blocks are correlated, so the position measured also corrects the rest.
    State::Cov P = random_covariance(rng);
    P *= kPriorSigma * kPriorSigma / P.diagonal().mean();
    const State::Cov P_inverse = P.inverse();

    // Planes that pass close to a true position ~10 cm away from the prior (a consistent problem, like a real scan).
    const Eigen::Vector3d p_true =
            x_prior.p + kPriorSigma * Eigen::Vector3d(normal(rng), normal(rng), normal(rng));
    std::vector<PositionPlane> planes = random_position_planes(kManyMatches, rng);
    for (PositionPlane& plane : planes) {
        plane.center = p_true + kPlaneNoiseM * normal(rng) * plane.normal;
    }

    const auto converge_from = [&](State x_k) {
        double last_step = 0.0;
        for (int k = 0; k < kIterations; ++k) {
            const GaussNewtonStep result = gauss_newton_step(x_prior, P_inverse, x_k, accumulate_at(planes, x_k));
            EXPECT_TRUE(result.ok);
            x_k       = x_k.boxplus(result.step);
            last_step = result.step.cwiseAbs().maxCoeff();
        }
        EXPECT_LT(last_step, kConvergedStep); // premise: it did converge
        return x_k;
    };

    const State posterior = converge_from(x_prior);
    EXPECT_GT(posterior.boxminus(x_prior).cwiseAbs().maxCoeff(), 1e-2); // premise: the measurements moved the state

    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (int trial = 0; trial < 10; ++trial) {
        State::Tangent displacement;
        for (int i = 0; i < State::DOF; ++i) {
            displacement(i) = 0.3 * uniform(rng); // every block, rotation included
        }
        const State other = converge_from(x_prior.boxplus(displacement));
        EXPECT_LT(other.boxminus(posterior).cwiseAbs().maxCoeff(), 1e-8) << "trial " << trial;
    }
}

// Without measurements the step must go back to the prior: δ_k + J s = 0, i.e. s = −J⁻¹ δ_k, including a rotation
// error (this uses prior_jacobian, validated in 6c-i). Checks the sign of the prior term and the transport J.
TEST(GaussNewtonStepTest, WithoutMeasurementsTheStepReturnsToThePrior)
{
    std::mt19937     rng(kSeed);
    const State::Cov P = random_covariance(rng);

    const double rotation_errors_rad[] = {0.0, 0.05, 0.8, 2.0};
    for (const double angle_rad : rotation_errors_rad) {
        const State    x_prior = random_state(rng);
        State::Tangent displacement = State::Tangent::Zero();
        displacement.segment<3>(Idx::R) = Eigen::Vector3d(0.3, -0.5, 0.8).normalized() * angle_rad;
        displacement.segment<3>(Idx::P) = Eigen::Vector3d(0.5, -0.2, 0.1);
        displacement.segment<3>(Idx::V) = Eigen::Vector3d(0.1, 0.2, -0.3);
        const State x_k = x_prior.boxplus(displacement);

        const GaussNewtonStep result = gauss_newton_step(x_prior, P.inverse(), x_k, MeasurementAccumulator{});
        ASSERT_TRUE(result.ok);

        // Exact for the linearized residual ...
        const State::Tangent delta_k  = x_k.boxminus(x_prior);
        const State::Tangent residual = delta_k + prior_jacobian(delta_k) * result.step;
        EXPECT_LT(residual.cwiseAbs().maxCoeff(), 1e-9) << "angle = " << angle_rad;
        // ... and the step is not zero (premise: the iterate really was away from the prior).
        EXPECT_GT(result.step.norm(), 1e-3);
    }
}

// With a rotation error and measurements, J changes the answer. (A prior-only test cannot see J: J_r⁻¹(ξ) ξ = ξ, so
// δ_k + J s = 0 holds for s = −δ_k whatever J is.) Reference that does not use prior_jacobian: the step must solve
//
//   A s = HᵀR⁻¹z − g_prior,     g_prior = ∂/∂s [ ½ δ(s)ᵀ P⁻¹ δ(s) ]_{s=0},   δ(s) = (x_k ⊞ s) ⊟ x_prior,
//
// with g_prior obtained by central finite differences through the real boxplus / boxminus (the true nonlinear prior
// residual). The system matrix is only checked through this equation (A s), so a wrong J in A or in b shows up.
TEST(GaussNewtonStepTest, StepSolvesTheNormalEquationsOfTheTrueNonlinearPrior)
{
    constexpr double kFiniteDiffStep = 1e-6;
    constexpr double kRelativeTol    = 1e-6; // finite-difference gradient of a quadratic: rounding / step

    std::mt19937     rng(kSeed);
    const State::Cov P         = random_covariance(rng);
    const State::Cov P_inverse = P.inverse();
    const auto       planes    = random_position_planes(kManyMatches, rng);

    const double rotation_errors_rad[] = {0.05, 0.5, 1.5};
    for (const double angle_rad : rotation_errors_rad) {
        const State    x_prior = random_state(rng);
        State::Tangent displacement = State::Tangent::Zero();
        displacement.segment<3>(Idx::R) = Eigen::Vector3d(0.3, -0.5, 0.8).normalized() * angle_rad;
        displacement.segment<3>(Idx::P) = Eigen::Vector3d(0.2, -0.1, 0.1);
        const State x_k = x_prior.boxplus(displacement);

        const MeasurementAccumulator measurements = accumulate_at(planes, x_k);
        const GaussNewtonStep        result       = gauss_newton_step(x_prior, P_inverse, x_k, measurements);
        ASSERT_TRUE(result.ok);

        // g_prior by central differences of the true prior cost.
        const auto prior_cost = [&](const State::Tangent& s) {
            const State::Tangent delta = x_k.boxplus(s).boxminus(x_prior);
            return 0.5 * delta.dot(P_inverse * delta);
        };
        State::Tangent g_prior;
        for (int i = 0; i < State::DOF; ++i) {
            State::Tangent step = State::Tangent::Zero();
            step(i)             = kFiniteDiffStep;
            g_prior(i)          = (prior_cost(step) - prior_cost(-step)) / (2.0 * kFiniteDiffStep);
        }

        State::Tangent measurement_gradient = State::Tangent::Zero();
        measurement_gradient.head<6>()      = measurements.gradient;

        const State::Tangent lhs = result.information * result.step;
        const State::Tangent rhs = measurement_gradient - g_prior;
        EXPECT_LT((lhs - rhs).cwiseAbs().maxCoeff(), kRelativeTol * rhs.cwiseAbs().maxCoeff())
            << "angle = " << angle_rad;
    }
}

// The measurements only add information in the (δp, δθ) block: everything else of A is the prior's (with J = I here).
TEST(GaussNewtonStepTest, MeasurementsOnlyChangeTheTopLeftBlockOfTheInformation)
{
    std::mt19937     rng(kSeed);
    const State      x_prior   = random_state(rng);
    const State::Cov P_inverse = random_covariance(rng).inverse();
    const auto       planes    = random_position_planes(kManyMatches, rng);

    const GaussNewtonStep with_matches =
            gauss_newton_step(x_prior, P_inverse, x_prior, accumulate_at(planes, x_prior));
    const GaussNewtonStep without_matches =
            gauss_newton_step(x_prior, P_inverse, x_prior, MeasurementAccumulator{});

    // No measurements and x_k = x_prior: A = P⁻¹.
    EXPECT_TRUE(without_matches.information.isApprox(P_inverse, 1e-12));

    const State::Cov difference = with_matches.information - without_matches.information;
    const Eigen::MatrixXd outside_top_left_rows = difference.bottomRows(State::DOF - 6);
    const Eigen::MatrixXd outside_top_left_cols = difference.rightCols(State::DOF - 6);
    EXPECT_TRUE(outside_top_left_rows.isZero(0.0));
    EXPECT_TRUE(outside_top_left_cols.isZero(0.0));
    EXPECT_GT(difference.topLeftCorner(6, 6).cwiseAbs().maxCoeff(), 0.0); // premise: the block really changed
}

// A is symmetric and positive definite for a positive definite prior.
TEST(GaussNewtonStepTest, InformationIsSymmetricAndPositiveDefinite)
{
    std::mt19937     rng(kSeed);
    const State      x_prior = random_state(rng);
    const State::Cov P       = random_covariance(rng);
    const auto       planes  = random_position_planes(kManyMatches, rng);

    const GaussNewtonStep result = gauss_newton_step(x_prior, P.inverse(), x_prior, accumulate_at(planes, x_prior));

    EXPECT_TRUE(result.information.isApprox(result.information.transpose(), 1e-12));
    const Eigen::SelfAdjointEigenSolver<State::Cov> solver(result.information);
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
}

// A prior that is not positive definite is reported, not silently used: ok == false and a zero step.
TEST(GaussNewtonStepTest, NotPositiveDefiniteSystemReportsFailure)
{
    std::mt19937 rng(kSeed);
    const State  x_prior = random_state(rng);
    const auto   planes  = random_position_planes(kManyMatches, rng);

    // A strongly negative "prior information" (−10⁶ I): the measurements (≤ ~10⁶ per direction here) cannot make A
    // positive definite again.
    const State::Cov bad_prior_information = -1e6 * State::Cov::Identity();

    const GaussNewtonStep result =
            gauss_newton_step(x_prior, bad_prior_information, x_prior, accumulate_at(planes, x_prior));

    EXPECT_FALSE(result.ok);
    EXPECT_TRUE(result.step.isZero(0.0));
}

// The success case sets every member (no uninitialized fields).
TEST(GaussNewtonStepTest, SuccessfulStepIsNotZeroWhenThereIsSomethingToCorrect)
{
    std::mt19937     rng(kSeed);
    const State      x_prior = random_state(rng);
    const State::Cov P       = random_covariance(rng);
    const auto       planes  = random_position_planes(kManyMatches, rng);

    const GaussNewtonStep result = gauss_newton_step(x_prior, P.inverse(), x_prior, accumulate_at(planes, x_prior));

    EXPECT_TRUE(result.ok);
    EXPECT_GT(result.step.norm(), 0.0);
    EXPECT_TRUE(result.step.allFinite());
    EXPECT_TRUE(result.information.allFinite());
}
