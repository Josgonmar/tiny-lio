// End-to-end validation of IMU propagation (roadmap step 2) on a SYNTHETIC trajectory.
//
// Ground truth: constant angular rate in the body frame and constant acceleration in the world
// frame, so position, velocity and rotation have closed-form expressions at any time t:
//
//   R(t) = R_0 · Exp(ω t)        v(t) = v_0 + a t        p(t) = p_0 + v_0 t + ½ a t²
//
// The IMU readings that such a motion would produce are
//
//   gyro  = ω + b_g + n_g                 accel = R(t)ᵀ (a − g) + b_a + n_a
//
// 1. Noise-free: propagate() must reproduce the closed-form trajectory.
// 2. Monte Carlo: add noise, run many times, and compare the real spread of the error with the
//    covariance P predicted by propagate_covariance().

#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <random>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::NoiseCov;
using tiny_lio_core::state::NoiseIdx;
using tiny_lio_core::state::propagate;
using tiny_lio_core::state::propagate_covariance;
using tiny_lio_core::state::State;

namespace {

constexpr double kStepSecs  = 5e-3; // 200 Hz IMU
constexpr int    kNumSteps  = 400;  // 2 s of motion
constexpr double kTotalSecs = kStepSecs * kNumSteps;
constexpr int    kNumRuns   = 1000; // Monte Carlo runs

// Noise densities (continuous), one different value each so a mix-up would be visible.
constexpr double kSigmaGyro      = 0.01;  // σ_g  [rad/s/√Hz]
constexpr double kSigmaAccel     = 0.1;   // σ_a  [m/s²/√Hz]
constexpr double kSigmaGyroBias  = 0.001; // σ_bg [rad/s²/√Hz]
constexpr double kSigmaAccelBias = 0.002; // σ_ba [m/s³/√Hz]

// The gravity block of the error is always exactly zero (g is constant), so it is excluded from
// the statistics: the remaining blocks are R, P, V, BG, BA = State::Idx::G components.
constexpr int kNoGravityDim = State::Idx::G;

// Tolerances of the statistical test, from the sampling error with kNumRuns = 1000:
//  - variance of a block (3 axes x 1000 runs): relative std ~ sqrt(2/3000) ~ 2.6%  -> 15% is ~5.7σ
//  - mean NEES (expected value = 15):          std = sqrt(2·15/1000) ~ 0.17         -> 1.0 is ~5.8σ
// They are wide enough not to fail by chance, and narrow enough that a wrong Δt power, a missing
// factor or a wrong block (errors of 2x or more) cannot pass.
constexpr double kVarianceRelativeTol = 0.15;
constexpr double kNeesTol             = 1.0;

constexpr double kClosedFormTol = 1e-9;

// Position and velocity of the noise-free test [m, m/s]. The force f (~10 m/s²) is constant in the WORLD frame, but
// `propagate` holds the measurement constant in the BODY frame, which turns at ω (0.62 rad/s) during the step h. With the
// measurement taken at mid-step, what is left is second order in h. The largest term is in the position, because the held
// force turns around its mid-step direction: h³/12 ‖ω × f‖ per step -> T h²/12 ‖ω × f‖ ~ 2.6e-5 m in the T = 2 s.
// With the measurement at the start of the step the error would be first order: ~3e-2.
constexpr double kMidStepTol = 5e-5;

struct Trajectory
{
    State           initial;     // R_0, p_0, v_0 and the initial (true) biases
    Eigen::Vector3d body_rate;   // ω, constant, in the IMU frame [rad/s]
    Eigen::Vector3d world_accel; // a, constant, in the world frame [m/s²]

    manif::SO3d rotation_at(double t) const
    {
        manif::SO3Tangentd turned = body_rate * t;
        return initial.R.rplus(turned);
    }
    Eigen::Vector3d velocity_at(double t) const { return initial.v + world_accel * t; }
    Eigen::Vector3d position_at(double t) const
    {
        return initial.p + initial.v * t + 0.5 * world_accel * t * t;
    }
    // What an ideal accelerometer measures: the specific force a_m = R(t)ᵀ (a − g), in the IMU frame.
    Eigen::Vector3d specific_force_at(double t) const
    {
        return rotation_at(t).rotation().transpose() * (world_accel - initial.g);
    }
};

Trajectory make_trajectory()
{
    Trajectory trajectory;
    trajectory.initial.R  = manif::SO3d(Eigen::Quaterniond(Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, -1).normalized())));
    trajectory.initial.p  = Eigen::Vector3d(1.0, -2.0, 0.5);
    trajectory.initial.v  = Eigen::Vector3d(0.4, 0.1, -0.2);
    trajectory.initial.bg = Eigen::Vector3d(0.01, -0.02, 0.015);
    trajectory.initial.ba = Eigen::Vector3d(0.05, -0.03, 0.08);
    trajectory.body_rate   = Eigen::Vector3d(0.3, -0.2, 0.5);
    trajectory.world_accel = Eigen::Vector3d(0.5, -0.3, 0.2);
    return trajectory;
}

NoiseCov noise_density_cov()
{
    NoiseCov q_c = NoiseCov::Zero();
    q_c.block<3, 3>(NoiseIdx::NG, NoiseIdx::NG)   = kSigmaGyro * kSigmaGyro * Eigen::Matrix3d::Identity();
    q_c.block<3, 3>(NoiseIdx::NA, NoiseIdx::NA)   = kSigmaAccel * kSigmaAccel * Eigen::Matrix3d::Identity();
    q_c.block<3, 3>(NoiseIdx::NBG, NoiseIdx::NBG) = kSigmaGyroBias * kSigmaGyroBias * Eigen::Matrix3d::Identity();
    q_c.block<3, 3>(NoiseIdx::NBA, NoiseIdx::NBA) = kSigmaAccelBias * kSigmaAccelBias * Eigen::Matrix3d::Identity();
    return q_c;
}

// Time at which the IMU of step k is read: the MIDDLE of the step. `propagate` holds the measurement constant in the body
// frame while the body turns, and the reading at mid-step is the one that represents the whole step (see kMidStepTol).
double measurement_time(int step)
{
    return (step + 0.5) * kStepSecs;
}

// IMU reading of step k with NO noise, using the initial biases.
ImuSample ideal_imu_sample(const Trajectory& trajectory, int step)
{
    ImuSample imu_sample;
    imu_sample.gyro  = trajectory.body_rate + trajectory.initial.bg;
    imu_sample.accel = trajectory.specific_force_at(measurement_time(step)) + trajectory.initial.ba;
    return imu_sample;
}

// Propagation of state and covariance along the ideal (noise-free) measurements. This is what the
// filter would predict if it knew nothing about the actual noise realisation: the covariance it
// reports is the one we compare with the real spread of the error.
struct IdealRun
{
    State      final_state;
    State::Cov final_covariance;
};

IdealRun run_ideal(const Trajectory& trajectory)
{
    IdealRun    run;
    run.final_state      = trajectory.initial;
    run.final_covariance = State::Cov::Zero(); // initial state known exactly: all uncertainty comes from the noise

    for (int step = 0; step < kNumSteps; ++step) {
        const ImuSample imu_sample = ideal_imu_sample(trajectory, step);
        run.final_covariance = propagate_covariance(run.final_state, imu_sample, run.final_covariance, noise_density_cov(), kStepSecs);
        run.final_state      = propagate(run.final_state, imu_sample, kStepSecs);
    }
    return run;
}

Eigen::Vector3d gaussian_vector(std::mt19937& rng)
{
    std::normal_distribution<double> unit_normal(0.0, 1.0);
    return Eigen::Vector3d(unit_normal(rng), unit_normal(rng), unit_normal(rng));
}

} // namespace

// 1. Noise-free: with a perfect IMU, the numerical propagation reproduces the closed-form trajectory. The rotation is exact
//    (constant ω); velocity and position are exact up to the second-order terms explained in kMidStepTol. The cases where
//    `propagate` is exact (force constant in the body frame) are in test_imu.cpp.
TEST(ImuSimulationTest, NoiseFreePropagationMatchesClosedForm)
{
    const Trajectory trajectory = make_trajectory();
    const IdealRun   run        = run_ideal(trajectory);

    // Reference rotation computed independently with Eigen's AngleAxis.
    const Eigen::Matrix3d expected_rotation
            = trajectory.initial.R.rotation()
              * Eigen::AngleAxisd(trajectory.body_rate.norm() * kTotalSecs, trajectory.body_rate.normalized())
                        .toRotationMatrix();

    EXPECT_TRUE(run.final_state.R.rotation().isApprox(expected_rotation, kClosedFormTol));
    EXPECT_LT((run.final_state.v - trajectory.velocity_at(kTotalSecs)).norm(), kMidStepTol);
    EXPECT_LT((run.final_state.p - trajectory.position_at(kTotalSecs)).norm(), kMidStepTol);
    EXPECT_EQ(run.final_state.bg, trajectory.initial.bg); // the mean of a random walk does not move
    EXPECT_EQ(run.final_state.ba, trajectory.initial.ba);
}

// 2. Monte Carlo consistency. Each run simulates a noisy IMU:
//      gyro  = ω + b_g(t) + n_g          accel = R(t)ᵀ (a − g) + b_a(t) + n_a
//    with white noise of variance σ²/Δt per sample and biases doing a random walk (increments
//    of variance σ² Δt). The "filter" integrates the noisy readings with propagate(), assuming
//    constant biases, so its state drifts away from the truth. The error at the end,
//    δx = x_true ⊟ x̂, is collected over many runs.
//
// If F_d, G, Q_c and the Δt factors are right, then
//   (a) the variance of each block of δx matches the corresponding diagonal block of P;
//   (b) the mean NEES  δxᵀ P⁻¹ δx  equals the number of components (15): this also checks the
//       cross-correlations between blocks, which the variances alone do not see.
TEST(ImuSimulationTest, PredictedCovarianceMatchesMonteCarloErrorSpread)
{
    const Trajectory trajectory = make_trajectory();
    const IdealRun   ideal      = run_ideal(trajectory);

    const State::Cov                                       predicted_covariance = ideal.final_covariance;
    const Eigen::Matrix<double, kNoGravityDim, kNoGravityDim> predicted_covariance_no_gravity
            = predicted_covariance.topLeftCorner<kNoGravityDim, kNoGravityDim>();
    const Eigen::LDLT<Eigen::Matrix<double, kNoGravityDim, kNoGravityDim>> covariance_solver(predicted_covariance_no_gravity);

    std::mt19937 rng(42);

    Eigen::Matrix<double, State::DOF, 1> sum_squared_error = Eigen::Matrix<double, State::DOF, 1>::Zero();
    double                               sum_nees          = 0.0;
    double                               max_gravity_error = 0.0;

    for (int run = 0; run < kNumRuns; ++run) {
        State           estimate = trajectory.initial; // the filter starts at the truth, biases included
        Eigen::Vector3d true_bg  = trajectory.initial.bg;
        Eigen::Vector3d true_ba  = trajectory.initial.ba;

        for (int step = 0; step < kNumSteps; ++step) {
            ImuSample imu_sample;
            imu_sample.gyro  = trajectory.body_rate + true_bg + kSigmaGyro / std::sqrt(kStepSecs) * gaussian_vector(rng);
            imu_sample.accel = trajectory.specific_force_at(measurement_time(step)) + true_ba
                               + kSigmaAccel / std::sqrt(kStepSecs) * gaussian_vector(rng);

            estimate = propagate(estimate, imu_sample, kStepSecs);

            true_bg += kSigmaGyroBias * std::sqrt(kStepSecs) * gaussian_vector(rng);
            true_ba += kSigmaAccelBias * std::sqrt(kStepSecs) * gaussian_vector(rng);
        }

        State true_final = trajectory.initial;
        true_final.R     = trajectory.rotation_at(kTotalSecs);
        true_final.p     = trajectory.position_at(kTotalSecs);
        true_final.v     = trajectory.velocity_at(kTotalSecs);
        true_final.bg    = true_bg;
        true_final.ba    = true_ba;

        const State::Tangent error = true_final.boxminus(estimate);

        sum_squared_error += error.cwiseAbs2();
        max_gravity_error = std::max(max_gravity_error, std::abs(error.segment<3>(State::Idx::G).maxCoeff()));

        const Eigen::Matrix<double, kNoGravityDim, 1> error_no_gravity = error.head<kNoGravityDim>();
        sum_nees += error_no_gravity.dot(covariance_solver.solve(error_no_gravity));
    }

    // Gravity is constant: its error is exactly zero in every run.
    EXPECT_EQ(max_gravity_error, 0.0);

    // (a) Variance per block: average over the 3 axes and over the runs, vs the trace of the P block / 3.
    const char* block_names[] = {"rotation", "position", "velocity", "gyro bias", "accel bias"};
    const int   block_offsets[] = {State::Idx::R, State::Idx::P, State::Idx::V, State::Idx::BG, State::Idx::BA};
    for (int b = 0; b < 5; ++b) {
        const double empirical_variance = sum_squared_error.segment<3>(block_offsets[b]).sum() / (3.0 * kNumRuns);
        const double predicted_variance
                = predicted_covariance.block<3, 3>(block_offsets[b], block_offsets[b]).trace() / 3.0;

        std::cout << "[ info ] " << block_names[b] << ": empirical variance " << empirical_variance
                  << ", predicted " << predicted_variance << ", ratio " << empirical_variance / predicted_variance
                  << std::endl;
        EXPECT_NEAR(empirical_variance / predicted_variance, 1.0, kVarianceRelativeTol) << block_names[b];
    }

    // (b) Mean NEES.
    const double mean_nees = sum_nees / kNumRuns;
    std::cout << "[ info ] mean NEES " << mean_nees << " (expected " << kNoGravityDim << ")" << std::endl;
    EXPECT_NEAR(mean_nees, static_cast<double>(kNoGravityDim), kNeesTol);
}
