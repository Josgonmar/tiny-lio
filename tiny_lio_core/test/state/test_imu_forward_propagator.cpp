#include <gtest/gtest.h>

#include <cmath>
#include <deque>

#include "tiny_lio_core/state/imu_forward_propagator.hpp"
#include "tiny_lio_core/state/propagate_to_time.hpp"

using tiny_lio_core::state::ImuForwardPropagator;
using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::NoiseCov;
using tiny_lio_core::state::Pose;
using tiny_lio_core::state::propagate_to_time;
using tiny_lio_core::state::PropagationResult;
using tiny_lio_core::state::State;

namespace {

constexpr double kStartSec      = 50.0;  // [s], not 0
constexpr double kImuPeriodSecs = 0.005; // 200 Hz
constexpr double kHistorySecs   = 1.0;   // [s]
constexpr double kTol           = 1e-12;

double sample_time(int k)
{
    return kStartSec + k * kImuPeriodSecs;
}

// Smooth measurements, different at every k.
ImuSample make_sample(int k)
{
    ImuSample sample;
    sample.timestamp_sec = sample_time(k);
    sample.gyro  = Eigen::Vector3d(0.3 * std::sin(0.11 * k), 0.2 * std::cos(0.07 * k), -0.1 + 0.05 * std::sin(0.13 * k));
    sample.accel = Eigen::Vector3d(0.5 + 0.3 * std::sin(0.05 * k), -0.2 + 0.2 * std::cos(0.09 * k), 9.8);
    return sample;
}

NoiseCov test_noise()
{
    NoiseCov q = NoiseCov::Zero();
    q.diagonal() << 1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4, 1e-10, 1e-10, 1e-10, 1e-8, 1e-8, 1e-8;
    return q;
}

State test_state()
{
    State x;
    x.R  = manif::SO3d(0.1, -0.2, 0.3);
    x.p  = Eigen::Vector3d(1.0, 2.0, 3.0);
    x.v  = Eigen::Vector3d(0.5, -0.1, 0.0);
    x.bg = Eigen::Vector3d(0.01, -0.02, 0.005);
    x.ba = Eigen::Vector3d(0.05, 0.0, -0.03);
    return x;
}

State::Cov test_covariance()
{
    State::Cov P = State::Cov::Identity() * 1e-4;
    P(0, 3)      = 2e-5;
    P(3, 0)      = 2e-5;
    return P;
}

// Reference: the pipeline's own propagation from (x0, P0, t0) to t_end over the same samples.
PropagationResult reference(const State& x0, const State::Cov& P0, double t0, const std::deque<ImuSample>& samples, double t_end)
{
    std::deque<Pose> poses;
    return propagate_to_time(x0, P0, t0, samples, t_end, test_noise(), poses);
}

void expect_same(const ImuForwardPropagator& propagator, const PropagationResult& expected)
{
    ASSERT_TRUE(expected.ok);
    EXPECT_LT(propagator.state().boxminus(expected.state).norm(), kTol);
    EXPECT_LT((propagator.covariance() - expected.covariance).norm(), kTol * expected.covariance.norm());
}

} // namespace

TEST(ImuForwardPropagatorTest, NothingHappensBeforeTheFirstPosterior)
{
    ImuForwardPropagator propagator(test_noise(), kHistorySecs);
    EXPECT_TRUE(propagator.add(make_sample(1)));
    EXPECT_FALSE(propagator.initialized());
    EXPECT_FALSE(propagator.advanced());
}

TEST(ImuForwardPropagatorTest, MatchesPropagateToTimeSampleBySample)
{
    // Posterior at a time BETWEEN two samples: the first step must start there and use the straddling sample.
    const double t0 = sample_time(3) + 0.3 * kImuPeriodSecs;

    ImuForwardPropagator  propagator(test_noise(), kHistorySecs);
    std::deque<ImuSample> samples;
    for (int k = 1; k <= 3; ++k) {
        samples.push_back(make_sample(k));
        ASSERT_TRUE(propagator.add(samples.back()));
    }
    propagator.reset(test_state(), test_covariance(), t0);

    for (int k = 4; k <= 40; ++k) {
        samples.push_back(make_sample(k));
        ASSERT_TRUE(propagator.add(samples.back()));
        ASSERT_TRUE(propagator.advanced());
        EXPECT_DOUBLE_EQ(propagator.time_sec(), sample_time(k));
        expect_same(propagator, reference(test_state(), test_covariance(), t0, samples, sample_time(k)));
    }
}

TEST(ImuForwardPropagatorTest, ResetReplaysTheSamplesAfterThePosterior)
{
    // The IMU runs ahead of the LiDAR: samples up to k = 60 have been used with the OLD posterior when the new one, at a
    // time between k = 20 and 21, arrives. After the reset the state must be the one obtained from the NEW posterior.
    ImuForwardPropagator  propagator(test_noise(), kHistorySecs);
    std::deque<ImuSample> samples;
    propagator.reset(State{}, State::Cov::Identity(), kStartSec);
    for (int k = 1; k <= 60; ++k) {
        samples.push_back(make_sample(k));
        ASSERT_TRUE(propagator.add(samples.back()));
    }

    const double t_k = sample_time(20) + 0.5 * kImuPeriodSecs;
    propagator.reset(test_state(), test_covariance(), t_k);
    EXPECT_DOUBLE_EQ(propagator.time_sec(), sample_time(60));
    expect_same(propagator, reference(test_state(), test_covariance(), t_k, samples, sample_time(60)));

    // And it keeps going from there.
    samples.push_back(make_sample(61));
    ASSERT_TRUE(propagator.add(samples.back()));
    expect_same(propagator, reference(test_state(), test_covariance(), t_k, samples, sample_time(61)));
}

TEST(ImuForwardPropagatorTest, APosteriorNewerThanEverySampleWaitsForTheNextOne)
{
    ImuForwardPropagator propagator(test_noise(), kHistorySecs);
    ASSERT_TRUE(propagator.add(make_sample(1)));
    const double t0 = sample_time(1) + 0.4 * kImuPeriodSecs;
    propagator.reset(test_state(), test_covariance(), t0);
    EXPECT_DOUBLE_EQ(propagator.time_sec(), t0); // nothing to replay

    std::deque<ImuSample> samples{make_sample(1), make_sample(2)};
    ASSERT_TRUE(propagator.add(samples.back()));
    expect_same(propagator, reference(test_state(), test_covariance(), t0, samples, sample_time(2)));
}

TEST(ImuForwardPropagatorTest, OutOfOrderAndNonFiniteSamplesAreRejected)
{
    ImuForwardPropagator propagator(test_noise(), kHistorySecs);
    propagator.reset(test_state(), test_covariance(), kStartSec);
    ASSERT_TRUE(propagator.add(make_sample(5)));
    const State before = propagator.state();

    EXPECT_FALSE(propagator.add(make_sample(5))); // same time
    EXPECT_FALSE(propagator.add(make_sample(4))); // older
    ImuSample bad = make_sample(6);
    bad.accel.x() = std::nan("");
    EXPECT_FALSE(propagator.add(bad));

    EXPECT_EQ(propagator.state().boxminus(before).norm(), 0.0);
}

TEST(ImuForwardPropagatorTest, AngularVelocityIsTheLastGyroMinusTheBias)
{
    ImuForwardPropagator propagator(test_noise(), kHistorySecs);
    propagator.reset(test_state(), test_covariance(), kStartSec);
    const ImuSample sample = make_sample(1);
    ASSERT_TRUE(propagator.add(sample));
    EXPECT_LT((propagator.angular_velocity() - (sample.gyro - propagator.state().bg)).norm(), 1e-15);
}

TEST(ImuForwardPropagatorTest, CovarianceStaysSymmetric)
{
    ImuForwardPropagator propagator(test_noise(), kHistorySecs);
    propagator.reset(test_state(), test_covariance(), kStartSec);
    for (int k = 1; k <= 200; ++k) {
        ASSERT_TRUE(propagator.add(make_sample(k)));
    }
    const State::Cov& P = propagator.covariance();
    EXPECT_LT((P - P.transpose()).norm(), 1e-12 * P.norm());
    EXPECT_GT(Eigen::SelfAdjointEigenSolver<State::Cov>(P).eigenvalues().minCoeff(), 0.0);
}
