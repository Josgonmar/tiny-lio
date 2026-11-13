#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <string>

#include "tiny_lio_core/imu.hpp"
#include "tiny_lio_core/state.hpp"

using tiny_lio_core::error_state_transition;
using tiny_lio_core::ImuSample;
using tiny_lio_core::propagate;
using tiny_lio_core::State;

namespace {

constexpr double kFiniteDiffStep = 1e-6; // perturbation size of the numerical derivative
constexpr double kStepSecs       = 1e-3; // IMU step used for the accuracy test (1 kHz)
constexpr double kBlockTol       = 1e-4; // see the comment of the accuracy test
constexpr double kRoughSensorScale = 10.0; // makes accel ~ [-10, 10] m/s², gyro ~ [-1, 1] rad/s

// Random but reproducible (the fixture seeds std::rand).
State random_state()
{
    State s;
    s.R  = manif::SO3d::Random();
    s.p  = Eigen::Vector3d::Random();
    s.v  = Eigen::Vector3d::Random();
    s.bg = 0.1 * Eigen::Vector3d::Random();
    s.ba = 0.1 * Eigen::Vector3d::Random();
    return s;
}

ImuSample random_imu_sample()
{
    ImuSample imu_sample;
    imu_sample.gyro  = Eigen::Vector3d::Random();
    imu_sample.accel = kRoughSensorScale * Eigen::Vector3d::Random();
    return imu_sample;
}

// Numerical Jacobian of the error-state map  δx_k  ->  δx_{k+1}  at δx_k = 0:
//
//   g(δx) = propagate(x ⊞ δx) ⊟ propagate(x)
//
// "x ⊞ δx" plays the role of the true state, "x" of the nominal one. Both are propagated with
// the SAME (noise-free) IMU sample, and the difference after the step is the new error.
// Central differences: column j = (g(+ε e_j) − g(−ε e_j)) / 2ε.
State::Cov numerical_error_state_transition(const State& state, const ImuSample& imu_sample, double dt_secs)
{
    const State propagated_nominal = propagate(state, imu_sample, dt_secs);

    State::Cov jacobian;
    for (int j = 0; j < State::DOF; ++j) {
        State::Tangent delta_x = State::Tangent::Zero();
        delta_x(j)             = kFiniteDiffStep;

        const State::Tangent plus  = propagate(state.boxplus(delta_x), imu_sample, dt_secs).boxminus(propagated_nominal);
        const State::Tangent minus = propagate(state.boxplus(-delta_x), imu_sample, dt_secs).boxminus(propagated_nominal);

        jacobian.col(j) = (plus - minus) / (2.0 * kFiniteDiffStep);
    }
    return jacobian;
}

// Largest absolute entry of the difference between the analytic and the numerical Jacobian.
double max_abs_error(const State& state, const ImuSample& imu_sample, double dt_secs)
{
    const State::Cov analytic  = error_state_transition(state, imu_sample, dt_secs);
    const State::Cov numerical = numerical_error_state_transition(state, imu_sample, dt_secs);
    return (analytic - numerical).cwiseAbs().maxCoeff();
}

} // namespace

class JacobianTest : public ::testing::Test
{
  protected:
    void SetUp() override { std::srand(42); }
};

// Block-by-block comparison, so a failure says WHICH block of F_d is wrong.
//
// Tolerance: F_d = I + F·Δt is a first-order approximation, so it differs from the exact Jacobian
// of `propagate` by terms of order Δt² (e.g. the ½ F² Δt² coupling δθ -> δp, ~5e-6 here).
// kBlockTol is above that, and far below the error of a wrong block (sign error, missing Δt,
// missing identity: >= ~1e-3). A wrong or missing block therefore cannot hide.
TEST_F(JacobianTest, ErrorStateTransitionMatchesFiniteDifferences)
{
    const std::array<std::string, 6> block_names = {"R", "P", "V", "BG", "BA", "G"};

    for (int trial = 0; trial < 20; ++trial) {
        const State      state      = random_state();
        const ImuSample  imu_sample = random_imu_sample();
        const State::Cov analytic   = error_state_transition(state, imu_sample, kStepSecs);
        const State::Cov numerical  = numerical_error_state_transition(state, imu_sample, kStepSecs);

        for (int row_block = 0; row_block < 6; ++row_block) {
            for (int col_block = 0; col_block < 6; ++col_block) {
                const double block_error = (analytic.block<3, 3>(3 * row_block, 3 * col_block)
                                            - numerical.block<3, 3>(3 * row_block, 3 * col_block))
                                                   .cwiseAbs()
                                                   .maxCoeff();
                SCOPED_TRACE("trial " + std::to_string(trial) + ", block (" + block_names[row_block] + ", "
                             + block_names[col_block] + ")");
                EXPECT_LT(block_error, kBlockTol);
            }
        }
    }
}

// The analytic F_d is only first order in Δt, so its error must shrink like Δt²: halving Δt
// divides the error by ~4. A wrong block shows up here too: its error is O(Δt), so it only
// halves (or stays constant, for a missing identity).
TEST_F(JacobianTest, ErrorShrinksQuadraticallyWithStepSize)
{
    const State     state      = random_state();
    const ImuSample imu_sample = random_imu_sample();

    const double error_full = max_abs_error(state, imu_sample, 2.0 * kStepSecs);
    const double error_half = max_abs_error(state, imu_sample, kStepSecs);

    EXPECT_LT(error_half, error_full / 3.0); // expected ratio ~ 1/4
}
