#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <random>
#include <vector>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/pose.hpp"
#include "tiny_lio_core/state/propagate_to_time.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::NoiseCov;
using tiny_lio_core::state::NoiseIdx;
using tiny_lio_core::state::Pose;
using tiny_lio_core::state::propagate;
using tiny_lio_core::state::propagate_covariance;
using tiny_lio_core::state::propagate_to_time;
using tiny_lio_core::state::PropagationResult;
using tiny_lio_core::state::State;

namespace {

constexpr unsigned kSeed = 83;           // fixed: the tests are deterministic
constexpr double   kTol  = 1e-12;        // relative tolerance of "the same computation in another way"

constexpr double kStartSec     = 100.0;  // t0 of the regular sample streams [s] (not 0: absolute times must not matter)
constexpr double kImuPeriodSecs = 0.005; // 200 Hz

// Noise densities Q_c [(rad/s)²·s, (m/s²)²·s, ...] of the test filter.
constexpr double kGyroNoiseDensity     = 1e-6;
constexpr double kAccelNoiseDensity    = 1e-4;
constexpr double kGyroBiasNoiseDensity = 1e-10;
constexpr double kAccelBiasNoiseDensity = 1e-8;

// Scales of the blocks of the initial covariance (σ of rot [rad], pos [m], vel [m/s], bg [rad/s], ba [m/s²], g [m/s²]).
constexpr double kSigmaRot = 1e-3;
constexpr double kSigmaPos = 1e-2;
constexpr double kSigmaVel = 1e-1;
constexpr double kSigmaBg  = 1e-3;
constexpr double kSigmaBa  = 1e-2;
constexpr double kSigmaG   = 1e-3;

// Time of regular sample k: the SAME expression everywhere, so that "a sample time" is one exact double.
double sample_time(int k)
{
    return kStartSec + k * kImuPeriodSecs;
}

// A smooth, deterministic measurement, different at every index k (so that using the wrong sample changes the result).
ImuSample make_sample(double timestamp_sec, int k)
{
    ImuSample sample;
    sample.timestamp_sec = timestamp_sec;
    sample.gyro  = Eigen::Vector3d(0.30 * std::sin(0.11 * k), 0.20 * std::cos(0.07 * k), -0.10 + 0.05 * std::sin(0.13 * k));
    sample.accel = Eigen::Vector3d(0.5 + 0.3 * std::sin(0.05 * k), -0.2 + 0.2 * std::cos(0.09 * k), 9.8 + 0.1 * std::sin(0.17 * k));
    return sample;
}

// Regular samples k = 1..count, stamped sample_time(k).
std::deque<ImuSample> regular_samples(int count)
{
    std::deque<ImuSample> samples;
    for (int k = 1; k <= count; ++k) {
        samples.push_back(make_sample(sample_time(k), k));
    }
    return samples;
}

// (1 − alpha) a + alpha b, written here and not with the library's `interpolate`: the measurement of a step whose midpoint
// is at the fraction alpha of the interval between the samples a and b.
ImuSample blend(const ImuSample& a, const ImuSample& b, double alpha)
{
    ImuSample sample;
    sample.gyro  = (1.0 - alpha) * a.gyro + alpha * b.gyro;
    sample.accel = (1.0 - alpha) * a.accel + alpha * b.accel;
    return sample;
}

// Same stream, but with the gyro equal to the bias of `state`: ω = 0, so R stays constant and the world acceleration
// changes only with the accelerometer. With that, the mean propagation has a closed form.
void remove_rotation(std::deque<ImuSample>& samples, const State& state)
{
    for (ImuSample& sample : samples) {
        sample.gyro = state.bg;
    }
}

double state_distance(const State& a, const State& b)
{
    return a.boxminus(b).norm();
}

double matrix_distance(const State::Cov& a, const State::Cov& b)
{
    return (a - b).cwiseAbs().maxCoeff();
}

struct Step
{
    ImuSample sample;
    double    dt_secs;
};

struct Reference
{
    State              state;
    State::Cov         covariance;
    std::vector<State> after_each_step;
};

// The expected result, built only from the library primitives: for each step, covariance first (at the state at the
// start of the step), then the mean.
Reference apply_steps(const State& state0, const State::Cov& covariance0, const NoiseCov& q_c, const std::vector<Step>& steps)
{
    Reference reference;
    reference.state      = state0;
    reference.covariance = covariance0;
    for (const Step& step : steps) {
        reference.covariance = propagate_covariance(reference.state, step.sample, reference.covariance, q_c, step.dt_secs);
        reference.state      = propagate(reference.state, step.sample, step.dt_secs);
        reference.after_each_step.push_back(reference.state);
    }
    return reference;
}

class PropagateToTimeTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        x0_.R  = manif::SO3d(Eigen::Quaterniond(Eigen::AngleAxisd(0.5, Eigen::Vector3d(1.0, 2.0, 3.0).normalized())));
        x0_.p  = Eigen::Vector3d(1.0, -2.0, 0.5);
        x0_.v  = Eigen::Vector3d(0.3, -0.1, 0.2);
        x0_.bg = Eigen::Vector3d(0.01, -0.02, 0.005);
        x0_.ba = Eigen::Vector3d(0.05, 0.02, -0.03);

        q_c_ = NoiseCov::Zero();
        q_c_.block<3, 3>(NoiseIdx::NG, NoiseIdx::NG).diagonal().setConstant(kGyroNoiseDensity);
        q_c_.block<3, 3>(NoiseIdx::NA, NoiseIdx::NA).diagonal().setConstant(kAccelNoiseDensity);
        q_c_.block<3, 3>(NoiseIdx::NBG, NoiseIdx::NBG).diagonal().setConstant(kGyroBiasNoiseDensity);
        q_c_.block<3, 3>(NoiseIdx::NBA, NoiseIdx::NBA).diagonal().setConstant(kAccelBiasNoiseDensity);

        // P_0 = D (B Bᵀ/18 + 0.1 I) D: dense, symmetric, positive definite, with every cross-covariance non-zero.
        std::mt19937                           rng(kSeed);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        State::Cov                             B;
        for (int r = 0; r < State::DOF; ++r) {
            for (int c = 0; c < State::DOF; ++c) {
                B(r, c) = unit(rng);
            }
        }
        State::Tangent scale;
        scale << Eigen::Vector3d::Constant(kSigmaRot), Eigen::Vector3d::Constant(kSigmaPos), Eigen::Vector3d::Constant(kSigmaVel),
                Eigen::Vector3d::Constant(kSigmaBg), Eigen::Vector3d::Constant(kSigmaBa), Eigen::Vector3d::Constant(kSigmaG);
        const State::Cov correlation = B * B.transpose() / State::DOF + 0.1 * State::Cov::Identity();
        P0_                          = scale.asDiagonal() * correlation * scale.asDiagonal();
    }

    PropagationResult run(double t0, const std::deque<ImuSample>& samples, double t_end)
    {
        return propagate_to_time(x0_, P0_, t0, samples, t_end, q_c_, buffer_);
    }

    State             x0_;
    State::Cov        P0_;
    NoiseCov          q_c_;
    std::deque<Pose>  buffer_;
};

} // namespace

// The convention, on a case small enough to follow by hand. t0 = 1.00, samples stamped 1.02 / 1.04 / 1.06, t_end = 1.05:
//
//   step 1: [1.00, 1.02] with the sample stamped 1.02                   (there is no earlier one: it is held)
//   step 2: [1.02, 1.04] with the mean of the samples 1.02 and 1.04      (midpoint 1.03: half of the way)
//   step 3: [1.04, 1.05] with the readings at 1.045, a quarter of the way from 1.04 to 1.06   (CUT at t_end)
//
// The expected result chains the library's own propagate / propagate_covariance over these steps. The three samples are
// all different, so using one sample alone, the reading at t_end, or the full 0.02 s of the last step, changes the result.
TEST_F(PropagateToTimeTest, EachStepUsesTheReadingAtItsMidpoint)
{
    const ImuSample s1 = make_sample(1.02, 1);
    const ImuSample s2 = make_sample(1.04, 2);
    const ImuSample s3 = make_sample(1.06, 3);
    const std::deque<ImuSample> samples = {s1, s2, s3};

    const PropagationResult result = run(1.00, samples, 1.05);

    const Reference expected = apply_steps(x0_, P0_, q_c_, 
            {{s1, 1.02 - 1.00}, {blend(s1, s2, 0.5), 1.04 - 1.02}, {blend(s2, s3, 0.25), 1.05 - 1.04}});

    ASSERT_TRUE(result.ok);
    EXPECT_LT(state_distance(result.state, expected.state), kTol);
    EXPECT_LT(matrix_distance(result.covariance, expected.covariance), kTol * expected.covariance.cwiseAbs().maxCoeff());
    EXPECT_EQ(result.first_needed, 1u);  // the next call interpolates between the samples 1.04 and 1.06

    // The pose buffer: the pose at t0, then the pose after each step, stamped at the END of the step.
    ASSERT_EQ(buffer_.size(), 4u);
    EXPECT_EQ(buffer_[0].time_sec, 1.00);
    EXPECT_EQ(buffer_[1].time_sec, 1.02);
    EXPECT_EQ(buffer_[2].time_sec, 1.04);
    EXPECT_EQ(buffer_[3].time_sec, 1.05);
    const State state_at[4] = {x0_, expected.after_each_step[0], expected.after_each_step[1], expected.after_each_step[2]};
    for (std::size_t i = 0; i < buffer_.size(); ++i) {
        EXPECT_LT((buffer_[i].p - state_at[i].p).norm(), kTol) << "pose " << i;
        EXPECT_LT(buffer_[i].R.rminus(state_at[i].R).coeffs().norm(), kTol) << "pose " << i;
    }
}

// t0 is NOT a sample time: the first step starts at t0, not at the previous sample, and samples that end at or before
// t0 (older, or exactly at t0) give no step. The last one of them is still used: the first step interpolates from it.
//   samples at 0.98 and 1.00: no step (they end before t0 = 1.01)
//   step 1: [1.01, 1.02] with the readings at 1.015, 3/4 of the way from 1.00 to 1.02
//   step 2: [1.02, 1.03] with the readings at 1.025, 1/4 of the way from 1.02 to 1.04 (cut)
TEST_F(PropagateToTimeTest, TheFirstStepStartsAtT0AndSamplesThatEndBeforeItAreSkipped)
{
    const ImuSample stale    = make_sample(0.98, 10);
    const ImuSample previous = make_sample(1.00, 11);
    const ImuSample s1       = make_sample(1.02, 1);
    const ImuSample s2       = make_sample(1.04, 2);
    const std::deque<ImuSample> samples = {stale, previous, s1, s2};

    const PropagationResult result = run(1.01, samples, 1.03);

    const Reference expected = apply_steps(x0_, P0_, q_c_, 
            {{blend(previous, s1, 0.75), 1.02 - 1.01}, {blend(s1, s2, 0.25), 1.03 - 1.02}});

    ASSERT_TRUE(result.ok);
    EXPECT_LT(state_distance(result.state, expected.state), kTol);
    EXPECT_LT(matrix_distance(result.covariance, expected.covariance), kTol * expected.covariance.cwiseAbs().maxCoeff());
    EXPECT_EQ(result.first_needed, 2u);
    ASSERT_EQ(buffer_.size(), 3u);  // t0, 1.02, 1.03: nothing for the skipped samples
    EXPECT_EQ(buffer_[0].time_sec, 1.01);
    EXPECT_EQ(buffer_[1].time_sec, 1.02);
    EXPECT_EQ(buffer_[2].time_sec, 1.03);
}

// Independent check of the mean, with no rotation (ω = 0) and a t_end that is NOT a sample time. Then R is constant, the
// world acceleration is constant in every sample, and the whole propagation is
//   v = v0 + Σ a_i dt_i,   p = p0 + v0 T + Σ ... : with the accelerations all equal (constant stream) it is exactly
//   v = v0 + a T,   p = p0 + v0 T + ½ a T²,   R = R0,   a = R0 (a_m − b_a) + g,   T = t_end − t0.
TEST_F(PropagateToTimeTest, ConstantAccelerationFollowsTheClosedForm)
{
    const Eigen::Vector3d accel_measured(0.4, -0.7, 9.5);
    constexpr double      kSpanSecs = 0.0371;  // between samples, not a multiple of the period

    std::deque<ImuSample> samples = regular_samples(20);
    for (ImuSample& sample : samples) {
        sample.accel = accel_measured;
    }
    remove_rotation(samples, x0_);

    const PropagationResult result = run(kStartSec, samples, kStartSec + kSpanSecs);

    const double          span     = (kStartSec + kSpanSecs) - kStartSec;  // what the function sees (rounding of 100.0 + 0.0371)
    const Eigen::Vector3d accel_w  = x0_.R.rotation() * (accel_measured - x0_.ba) + x0_.g;
    const Eigen::Vector3d v_expect = x0_.v + accel_w * span;
    const Eigen::Vector3d p_expect = x0_.p + x0_.v * span + 0.5 * accel_w * span * span;

    ASSERT_TRUE(result.ok);
    EXPECT_LT((result.state.v - v_expect).norm(), kTol);
    EXPECT_LT((result.state.p - p_expect).norm(), kTol);
    EXPECT_LT(result.state.R.rminus(x0_.R).coeffs().norm(), kTol);
    EXPECT_EQ(result.state.bg, x0_.bg);
    EXPECT_EQ(result.state.ba, x0_.ba);
    EXPECT_EQ(result.state.g, x0_.g);
}

// The last pose of the buffer is the returned state, stamped exactly t_end, even when t_end falls inside a sample.
TEST_F(PropagateToTimeTest, TheLastPoseIsTheReturnedStateAtTEnd)
{
    const std::deque<ImuSample> samples = regular_samples(30);
    const double                t_end   = kStartSec + 0.0537;

    const PropagationResult result = run(kStartSec, samples, t_end);

    ASSERT_TRUE(result.ok);
    ASSERT_FALSE(buffer_.empty());
    EXPECT_EQ(buffer_.back().time_sec, t_end);
    EXPECT_LT((buffer_.back().p - result.state.p).norm(), kTol);
    EXPECT_LT(buffer_.back().R.rminus(result.state.R).coeffs().norm(), kTol);
}

// The pose buffer is replaced (not appended to), starts with the pose at t0, and its timestamps are strictly
// increasing, as deskew_pointcloud requires (even with samples that end before t0 or exactly at t0 in the queue).
TEST_F(PropagateToTimeTest, ThePoseBufferIsClearedAndStrictlyIncreasing)
{
    std::deque<ImuSample> samples = regular_samples(30);
    samples.push_front(make_sample(kStartSec - 0.004, 99));  // ends before t0
    samples.push_front(make_sample(kStartSec - 0.009, 98));
    // Junk from a previous scan, with later timestamps than anything this call produces.
    for (int i = 0; i < 7; ++i) {
        Pose junk;
        junk.time_sec = 1.0e6 + i;
        buffer_.push_back(junk);
    }

    const double            t_end  = kStartSec + 0.0537;
    const PropagationResult result = run(kStartSec, samples, t_end);

    ASSERT_TRUE(result.ok);
    ASSERT_GE(buffer_.size(), 2u);
    EXPECT_EQ(buffer_.front().time_sec, kStartSec);
    EXPECT_EQ(buffer_.back().time_sec, t_end);
    for (std::size_t i = 1; i < buffer_.size(); ++i) {
        EXPECT_GT(buffer_[i].time_sec, buffer_[i - 1].time_sec) << "pose " << i;
    }
    EXPECT_EQ(buffer_.size(), 1u + 11u);  // t0 + the steps ending at samples 1..10 (0.005 .. 0.050) + the cut at 0.0537
}

// Chaining two calls at a SAMPLE time is the same computation as one call: the steps are identical, so state AND
// covariance agree to rounding. Rotating data, so R changes along the way; t_end is inside a sample (cut).
TEST_F(PropagateToTimeTest, SplittingAtASampleTimeGivesTheSameStateAndCovariance)
{
    const std::deque<ImuSample> samples = regular_samples(60);
    const double                t_mid   = sample_time(20);
    const double                t_end   = kStartSec + 0.1337;

    const PropagationResult direct = run(kStartSec, samples, t_end);

    std::deque<Pose>        buffer_first;
    const PropagationResult first = propagate_to_time(x0_, P0_, kStartSec, samples, t_mid, q_c_, buffer_first);
    ASSERT_TRUE(first.ok);
    const PropagationResult second = propagate_to_time(first.state, first.covariance, t_mid, samples, t_end, q_c_, buffer_first);

    ASSERT_TRUE(direct.ok);
    ASSERT_TRUE(second.ok);
    EXPECT_LT(state_distance(second.state, direct.state), kTol);
    EXPECT_LT(matrix_distance(second.covariance, direct.covariance), kTol * direct.covariance.cwiseAbs().maxCoeff());
}

// Chaining two calls at a time INSIDE a sample interval, dropping the samples that `first_needed` says are no longer
// needed. Without rotation the velocity is the integral of linear readings, so splitting an interval does not change it.
// (The position does change by ~1e-8 m: two steps follow the slope of the acceleration better than one.) It only works
// because both samples around the split are kept: without the one before it, the second call cannot interpolate its first
// step; without the one after it, it interpolates over the wrong interval.
TEST_F(PropagateToTimeTest, BothSamplesAroundTheSplitMustBeKept)
{
    constexpr double kSplitPositionTolM  = 1e-7; // ~ slope · Δt³ (3 m/s³, 5 ms), with margin
    constexpr double kDroppedVelocityMps = 1e-6; // a dropped sample changes the velocity by more than this

    std::deque<ImuSample> samples = regular_samples(60);
    remove_rotation(samples, x0_);
    const double t_mid = kStartSec + 0.0123;  // between sample_time(2) = 100.010 and sample_time(3) = 100.015
    const double t_end = kStartSec + 0.1337;

    const PropagationResult direct = run(kStartSec, samples, t_end);

    std::deque<Pose>        scratch;
    const PropagationResult first = propagate_to_time(x0_, P0_, kStartSec, samples, t_mid, q_c_, scratch);
    ASSERT_TRUE(first.ok);
    ASSERT_LT(first.first_needed + 1, samples.size());
    EXPECT_LT(samples[first.first_needed].timestamp_sec, t_mid);      // the last one before t_mid
    EXPECT_GT(samples[first.first_needed + 1].timestamp_sec, t_mid);  // and the next one is after it

    // The second call, after dropping the first `num_dropped` samples.
    const auto continue_without = [&](std::size_t num_dropped) {
        const std::deque<ImuSample> kept(samples.begin() + static_cast<std::ptrdiff_t>(num_dropped), samples.end());
        return propagate_to_time(first.state, first.covariance, t_mid, kept, t_end, q_c_, scratch);
    };
    const PropagationResult second         = continue_without(first.first_needed);
    const PropagationResult without_before = continue_without(first.first_needed + 1);
    const PropagationResult without_both   = continue_without(first.first_needed + 2);

    ASSERT_TRUE(direct.ok);
    ASSERT_TRUE(second.ok);
    EXPECT_LT((second.state.v - direct.state.v).norm(), kTol);
    EXPECT_LT((second.state.p - direct.state.p).norm(), kSplitPositionTolM);
    EXPECT_GT((without_before.state.v - direct.state.v).norm(), kDroppedVelocityMps);
    EXPECT_GT((without_both.state.v - direct.state.v).norm(), kDroppedVelocityMps);
}

// Why the readings are averaged: with a smooth motion, the error of the whole propagation is SECOND order in the IMU
// period, so halving the period divides it by 4. Holding one sample per step (at either end) is first order: by 2.
// The reference is the same motion with a period 64 times shorter. t_end is inside an interval, so the cut counts too.
TEST_F(PropagateToTimeTest, TheErrorIsSecondOrderInTheImuPeriod)
{
    constexpr double kSpanSecs = 0.4987;
    constexpr double kMinRatio = 3.5;
    constexpr double kMaxRatio = 4.5;

    // Readings of a smooth motion as functions of time (~1 rad/s, ~10 m/s²), sampled with the given period from t0 on.
    const auto propagated = [&](double period_secs) {
        std::deque<ImuSample> samples;
        for (int k = 0; samples.empty() || samples.back().timestamp_sec < kStartSec + kSpanSecs; ++k) {
            const double tau = k * period_secs;
            ImuSample    sample;
            sample.timestamp_sec = kStartSec + tau;
            sample.gyro          = Eigen::Vector3d(std::sin(7.0 * tau), 0.8 * std::cos(5.0 * tau), 0.5 * std::sin(9.0 * tau + 1.0));
            sample.accel = Eigen::Vector3d(2.0 * std::sin(8.0 * tau), -1.5 * std::cos(6.0 * tau), 9.8 + std::sin(10.0 * tau));
            samples.push_back(sample);
        }
        const PropagationResult result = run(kStartSec, samples, kStartSec + kSpanSecs);
        EXPECT_TRUE(result.ok);
        return result.state;
    };

    const State reference = propagated(kImuPeriodSecs / 64.0);
    const State coarse    = propagated(kImuPeriodSecs);
    const State fine      = propagated(kImuPeriodSecs / 2.0);

    const auto expect_second_order = [&](const Eigen::Vector3d& coarse_error, const Eigen::Vector3d& fine_error, const char* name) {
        const double ratio = coarse_error.norm() / fine_error.norm();
        EXPECT_GT(ratio, kMinRatio) << name;
        EXPECT_LT(ratio, kMaxRatio) << name;
    };
    expect_second_order(coarse.R.rminus(reference.R).coeffs(), fine.R.rminus(reference.R).coeffs(), "rotation");
    expect_second_order(coarse.v - reference.v, fine.v - reference.v, "velocity");
    expect_second_order(coarse.p - reference.p, fine.p - reference.p, "position");
}

// first_needed is the index of the last sample stamped at or before t_end: strictly inside, exactly at a sample time,
// exactly at the last sample (the largest t_end that is still covered), and before the first sample (none: 0).
TEST_F(PropagateToTimeTest, FirstNeededIsTheLastSampleBeforeTEnd)
{
    const std::deque<ImuSample> samples = regular_samples(10);  // stamped sample_time(1) .. sample_time(10)

    // Inside: between sample 4 (index 3) and sample 5 (index 4). The next call interpolates from sample 4.
    PropagationResult result = run(kStartSec, samples, sample_time(4) + 0.5 * kImuPeriodSecs);
    ASSERT_TRUE(result.ok);
    EXPECT_EQ(result.first_needed, 3u);

    // Exactly at a sample time: that sample (index 3) ends the last step, and the next one starts from it.
    result = run(kStartSec, samples, sample_time(4));
    ASSERT_TRUE(result.ok);
    EXPECT_EQ(result.first_needed, 3u);

    // Exactly at the last sample: still covered.
    result = run(kStartSec, samples, sample_time(10));
    ASSERT_TRUE(result.ok);
    EXPECT_EQ(result.first_needed, 9u);

    // Before the first sample: there is no earlier one to keep.
    result = run(kStartSec, samples, kStartSec + 0.5 * kImuPeriodSecs);
    ASSERT_TRUE(result.ok);
    EXPECT_EQ(result.first_needed, 0u);
}

// Failure: the samples stop before t_end (the caller must wait for more IMU data). The inputs come back unchanged, the
// buffer holds only the pose at t0, and nothing may be dropped.
TEST_F(PropagateToTimeTest, SamplesThatStopBeforeTEndFailAndReturnTheInputs)
{
    const std::deque<ImuSample> samples = regular_samples(10);  // last stamp: sample_time(10)

    const PropagationResult result = run(kStartSec, samples, sample_time(10) + 1e-6);

    EXPECT_FALSE(result.ok);
    EXPECT_EQ(state_distance(result.state, x0_), 0.0);
    EXPECT_EQ(matrix_distance(result.covariance, P0_), 0.0);
    EXPECT_EQ(result.first_needed, 0u);
    ASSERT_EQ(buffer_.size(), 1u);
    EXPECT_EQ(buffer_[0].time_sec, kStartSec);
}

TEST_F(PropagateToTimeTest, AnEmptyQueueFails)
{
    const std::deque<ImuSample> samples;

    const PropagationResult result = run(kStartSec, samples, kStartSec + 0.01);

    EXPECT_FALSE(result.ok);
    EXPECT_EQ(state_distance(result.state, x0_), 0.0);
    EXPECT_EQ(result.first_needed, 0u);
    EXPECT_EQ(buffer_.size(), 1u);
}

TEST_F(PropagateToTimeTest, ATimeBeforeT0FailsAndReturnsTheInputs)
{
    const std::deque<ImuSample> samples = regular_samples(10);

    const PropagationResult result = run(kStartSec, samples, kStartSec - 0.01);

    EXPECT_FALSE(result.ok);
    EXPECT_EQ(state_distance(result.state, x0_), 0.0);
    EXPECT_EQ(matrix_distance(result.covariance, P0_), 0.0);
    EXPECT_EQ(result.first_needed, 0u);
    EXPECT_EQ(buffer_.size(), 1u);
}

// t_end = t0 is a valid, empty interval: success, nothing changes, the buffer is just the pose at t0.
TEST_F(PropagateToTimeTest, AnEmptyIntervalSucceedsWithoutChangingAnything)
{
    const std::deque<ImuSample> samples = regular_samples(10);

    const PropagationResult result = run(kStartSec, samples, kStartSec);

    EXPECT_TRUE(result.ok);
    EXPECT_EQ(state_distance(result.state, x0_), 0.0);
    EXPECT_EQ(matrix_distance(result.covariance, P0_), 0.0);
    EXPECT_EQ(result.first_needed, 0u);  // the first sample (stamped t0 + 0.005) is the first one at or after t_end
    ASSERT_EQ(buffer_.size(), 1u);
    EXPECT_EQ(buffer_[0].time_sec, kStartSec);
}

// After many steps the covariance is still a covariance (symmetric, positive definite), and it did change (premise: the
// noise of the IMU really was injected, so the check is not on an untouched P_0).
TEST_F(PropagateToTimeTest, TheCovarianceStaysSymmetricAndPositiveDefinite)
{
    const std::deque<ImuSample> samples = regular_samples(200);  // one second of data

    const PropagationResult result = run(kStartSec, samples, kStartSec + 0.9);

    ASSERT_TRUE(result.ok);
    const double scale = result.covariance.cwiseAbs().maxCoeff();
    EXPECT_GT(matrix_distance(result.covariance, P0_), 1e-3 * scale);
    EXPECT_LT(matrix_distance(result.covariance, result.covariance.transpose()), kTol * scale);

    const Eigen::SelfAdjointEigenSolver<State::Cov> solver(0.5 * (result.covariance + result.covariance.transpose()));
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
}
