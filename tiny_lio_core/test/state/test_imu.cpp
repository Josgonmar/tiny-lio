#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cstdlib>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::propagate;
using tiny_lio_core::state::State;

namespace {

constexpr double kTol          = 1e-9;
constexpr double kStepSecs     = 0.005; // 200 Hz IMU
constexpr int    kNumSteps     = 200;   // -> 1 s of integration
constexpr double kTotalSecs    = kStepSecs * kNumSteps;

// Applies the same IMU sample kNumSteps times.
State propagate_many(State state, const ImuSample& imu_sample)
{
    for (int i = 0; i < kNumSteps; ++i) {
        state = propagate(state, imu_sample, kStepSecs);
    }
    return state;
}

// Accelerometer reading of an IMU that is NOT accelerating (p̈ = 0) with orientation R:
//   a_m = Rᵀ (p̈ − g) = −Rᵀ g.
Eigen::Vector3d accel_at_rest(const State& state)
{
    return -(state.R.rotation().transpose() * state.g);
}

} // namespace

class ImuPropagationTest : public ::testing::Test
{
  protected:
    void SetUp() override { std::srand(42); }
};

// 1. Level IMU at rest, no bias: it measures only the reaction to gravity (0, 0, +9.81) and
//    must not move. Catches sign errors in the gravity term.
TEST_F(ImuPropagationTest, AtRestStaysStill)
{
    const State initial; // identity rotation, zero everything, g = (0, 0, -9.81)

    ImuSample imu_sample;
    imu_sample.accel = accel_at_rest(initial);

    const State final_state = propagate_many(initial, imu_sample);

    EXPECT_LT(final_state.p.norm(), kTol);
    EXPECT_LT(final_state.v.norm(), kTol);
    EXPECT_TRUE(final_state.R.rotation().isApprox(Eigen::Matrix3d::Identity(), kTol));
}

// 2. Constant angular rate: R_N = R_0 · Exp(ω · T), compared with an independent AngleAxis
//    reference. Catches a missing/duplicated dt and the left/right multiplication order
//    (a random initial R makes the two orders give different answers).
TEST_F(ImuPropagationTest, ConstantGyroRotatesByOmegaTimesT)
{
    State initial;
    initial.R = manif::SO3d::Random();

    const Eigen::Vector3d omega(0.3, -0.5, 0.8); // [rad/s], |ω|·T = 1 rad < π

    ImuSample imu_sample;
    imu_sample.gyro  = omega;
    imu_sample.accel = accel_at_rest(initial); // irrelevant for R, only keeps p, v tame

    const State final_state = propagate_many(initial, imu_sample);

    const Eigen::Matrix3d expected_rotation
            = initial.R.rotation()
              * Eigen::AngleAxisd(omega.norm() * kTotalSecs, omega.normalized()).toRotationMatrix();

    EXPECT_TRUE(final_state.R.rotation().isApprox(expected_rotation, kTol));
}

// 3. Constant world-frame acceleration with R = I: closed-form kinematics
//      v = v0 + a T,   p = p0 + v0 T + ½ a T²
//    The integration is exact in this case, so the match must be tight. Catches a wrong
//    ½ factor, using v_{k+1} instead of v_k in p, and a wrong gravity sign.
TEST_F(ImuPropagationTest, ConstantWorldAccelerationMatchesKinematics)
{
    State initial;
    initial.p = Eigen::Vector3d(1.0, -2.0, 0.5);
    initial.v = Eigen::Vector3d(0.2, 0.0, -0.1);

    const Eigen::Vector3d accel_world(1.0, 0.5, -0.25); // desired p̈ [m/s²]

    // Inverse of a_w = R (a_m) + g with R = I.
    ImuSample imu_sample;
    imu_sample.accel = accel_world - initial.g;

    const State final_state = propagate_many(initial, imu_sample);

    const Eigen::Vector3d expected_v = initial.v + accel_world * kTotalSecs;
    const Eigen::Vector3d expected_p
            = initial.p + initial.v * kTotalSecs + 0.5 * accel_world * kTotalSecs * kTotalSecs;

    EXPECT_LT((final_state.v - expected_v).norm(), kTol);
    EXPECT_LT((final_state.p - expected_p).norm(), kTol);
}

// 4. Bias handling. An IMU with biases that measures (truth + bias) must give the same result
//    as a bias-free IMU that measures the truth. Also checks that the biases and gravity pass
//    through unchanged (the mean of a random walk does not move).
TEST_F(ImuPropagationTest, BiasesAreSubtractedAndPassThrough)
{
    State no_bias_state;
    no_bias_state.R = manif::SO3d::Random();
    no_bias_state.v = Eigen::Vector3d(0.5, -0.3, 0.1);

    State biased_state = no_bias_state;
    biased_state.bg    = Eigen::Vector3d(0.01, -0.02, 0.03); // [rad/s]
    biased_state.ba    = Eigen::Vector3d(0.1, 0.2, -0.3);    // [m/s²]

    ImuSample true_sample;
    true_sample.gyro  = Eigen::Vector3d(0.4, 0.1, -0.6);
    true_sample.accel = Eigen::Vector3d(1.0, -0.5, 9.0);

    ImuSample biased_sample = true_sample;
    biased_sample.gyro += biased_state.bg;
    biased_sample.accel += biased_state.ba;

    const State expected = propagate_many(no_bias_state, true_sample);
    const State actual   = propagate_many(biased_state, biased_sample);

    EXPECT_TRUE(actual.R.rotation().isApprox(expected.R.rotation(), kTol));
    EXPECT_LT((actual.p - expected.p).norm(), kTol);
    EXPECT_LT((actual.v - expected.v).norm(), kTol);

    EXPECT_EQ(actual.bg, biased_state.bg);
    EXPECT_EQ(actual.ba, biased_state.ba);
    EXPECT_EQ(actual.g, biased_state.g);
}
