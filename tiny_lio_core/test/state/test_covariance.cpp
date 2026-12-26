#include <gtest/gtest.h>

#include <cstdlib>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::NoiseCov;
using tiny_lio_core::state::NoiseIdx;
using tiny_lio_core::state::propagate;
using tiny_lio_core::state::propagate_covariance;
using tiny_lio_core::state::State;

namespace {

constexpr double kStepSecs      = 5e-3; // 200 Hz IMU
constexpr int    kManySteps     = 1000; // 5 s of integration
constexpr double kTol           = 1e-12;
constexpr double kPsdRelativeTol = 1e-9;

// Noise densities with a different value per noise, so mixing two of them up is detected.
constexpr double kSigmaGyro      = 0.01;  // σ_g  [rad/s/√Hz]
constexpr double kSigmaAccel     = 0.1;   // σ_a  [m/s²/√Hz]
constexpr double kSigmaGyroBias  = 0.001; // σ_bg [rad/s²/√Hz]
constexpr double kSigmaAccelBias = 0.002; // σ_ba [m/s³/√Hz]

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
    imu_sample.accel = 10.0 * Eigen::Vector3d::Random();
    return imu_sample;
}

// Q_c = diag(σ_g² I, σ_a² I, σ_bg² I, σ_ba² I)
NoiseCov noise_density_cov()
{
    NoiseCov q = NoiseCov::Zero();
    q.block<3, 3>(NoiseIdx::NG, NoiseIdx::NG)   = kSigmaGyro * kSigmaGyro * Eigen::Matrix3d::Identity();
    q.block<3, 3>(NoiseIdx::NA, NoiseIdx::NA)   = kSigmaAccel * kSigmaAccel * Eigen::Matrix3d::Identity();
    q.block<3, 3>(NoiseIdx::NBG, NoiseIdx::NBG) = kSigmaGyroBias * kSigmaGyroBias * Eigen::Matrix3d::Identity();
    q.block<3, 3>(NoiseIdx::NBA, NoiseIdx::NBA) = kSigmaAccelBias * kSigmaAccelBias * Eigen::Matrix3d::Identity();
    return q;
}

// A covariance must be symmetric and positive semi-definite.
void expect_valid_covariance(const State::Cov& covariance)
{
    // Symmetric (relative to the size of the matrix: floating point can leave tiny asymmetries).
    EXPECT_LT((covariance - covariance.transpose()).norm(), kTol * covariance.norm());

    // PSD: the smallest eigenvalue of the symmetric part must not be negative beyond rounding error.
    const State::Cov                                         symmetric_part = 0.5 * (covariance + covariance.transpose());
    const Eigen::SelfAdjointEigenSolver<State::Cov>          eigen_solver(symmetric_part);
    const double                                             min_eigenvalue = eigen_solver.eigenvalues().minCoeff();
    const double                                             max_eigenvalue = eigen_solver.eigenvalues().maxCoeff();
    EXPECT_GT(min_eigenvalue, -kPsdRelativeTol * max_eigenvalue);
}

} // namespace

class CovarianceTest : public ::testing::Test
{
  protected:
    void SetUp() override { std::srand(42); }
};

// P must stay a valid covariance, after one step and after many steps in which both the nominal
// state and P are propagated (R changes, so F_d and G change at every step).
TEST_F(CovarianceTest, StaysSymmetricAndPositiveSemiDefinite)
{
    State            state      = random_state();
    const ImuSample  imu_sample = random_imu_sample();
    State::Cov       covariance = 0.01 * State::Cov::Identity();
    const NoiseCov   q_c        = noise_density_cov();

    covariance = propagate_covariance(state, imu_sample, covariance, q_c, kStepSecs);
    expect_valid_covariance(covariance);

    for (int step = 0; step < kManySteps; ++step) {
        covariance = propagate_covariance(state, imu_sample, covariance, q_c, kStepSecs);
        state      = propagate(state, imu_sample, kStepSecs); // state AFTER the step, for the next one
    }
    expect_valid_covariance(covariance);
}

// Hand-computed, noise only: with P_0 = 0 the first term vanishes, so P_1 = G Q_c Gᵀ Δt.
//   rotation block: (−I) σ_g² (−I)ᵀ Δt        = σ_g² Δt I
//   velocity block: (−I) σ_a² (−I)ᵀ Δt        = σ_a² Δt I
//   bias blocks   : σ_bg² Δt I, σ_ba² Δt I
//   everything else (position, gravity, cross terms) is exactly 0.
TEST_F(CovarianceTest, NoiseOnlyStepMatchesHandComputation)
{
    const State      state      = random_state();
    const ImuSample  imu_sample = random_imu_sample();

    const State::Cov covariance = propagate_covariance(state, imu_sample, State::Cov::Zero(), noise_density_cov(), kStepSecs);

    State::Cov expected = State::Cov::Zero();
    expected.block<3, 3>(State::Idx::R, State::Idx::R)   = kSigmaGyro * kSigmaGyro * kStepSecs * Eigen::Matrix3d::Identity();
    expected.block<3, 3>(State::Idx::V, State::Idx::V)   = kSigmaAccel * kSigmaAccel * kStepSecs * Eigen::Matrix3d::Identity();
    expected.block<3, 3>(State::Idx::BG, State::Idx::BG) = kSigmaGyroBias * kSigmaGyroBias * kStepSecs * Eigen::Matrix3d::Identity();
    expected.block<3, 3>(State::Idx::BA, State::Idx::BA) = kSigmaAccelBias * kSigmaAccelBias * kStepSecs * Eigen::Matrix3d::Identity();

    EXPECT_LT((covariance - expected).norm(), kTol);
}

// Hand-computed, transport only: Q_c = 0 and P_0 = s·I on the velocity block, zero elsewhere.
// Only the velocity column of F_d matters: Δt I in the position row and A = I − [ω̂]× Δt in the velocity row (the body
// axes of δv turn during the step). With [ω̂]×ᵀ = −[ω̂]×, P_1 = F_d P_0 F_dᵀ is
//   P_pp = s Δt² I
//   P_pv = s Δt Aᵀ = s Δt (I + [ω̂]× Δt),   P_vp = P_pvᵀ = s Δt (I − [ω̂]× Δt)
//   P_vv = s A Aᵀ  = s (I − [ω̂]×² Δt²)
//   rest 0.
// This checks the transposition (F_dᵀ) and that velocity uncertainty leaks into position.
TEST_F(CovarianceTest, TransportOnlyStepMatchesHandComputation)
{
    constexpr double kVelocityVariance = 0.04; // s [(m/s)²]

    const State     state      = random_state();
    const ImuSample imu_sample = random_imu_sample();

    State::Cov covariance_before = State::Cov::Zero();
    covariance_before.block<3, 3>(State::Idx::V, State::Idx::V) = kVelocityVariance * Eigen::Matrix3d::Identity();

    const State::Cov covariance
            = propagate_covariance(state, imu_sample, covariance_before, NoiseCov::Zero(), kStepSecs);

    const Eigen::Matrix3d identity_3x3 = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d omega_step   = manif::skew(imu_sample.gyro - state.bg) * kStepSecs; // [ω̂]× Δt [rad]
    State::Cov            expected     = State::Cov::Zero();
    expected.block<3, 3>(State::Idx::P, State::Idx::P) = kVelocityVariance * kStepSecs * kStepSecs * identity_3x3;
    expected.block<3, 3>(State::Idx::P, State::Idx::V) = kVelocityVariance * kStepSecs * (identity_3x3 + omega_step);
    expected.block<3, 3>(State::Idx::V, State::Idx::P) = kVelocityVariance * kStepSecs * (identity_3x3 - omega_step);
    expected.block<3, 3>(State::Idx::V, State::Idx::V) = kVelocityVariance * (identity_3x3 - omega_step * omega_step);

    EXPECT_LT((covariance - expected).norm(), kTol);
}
