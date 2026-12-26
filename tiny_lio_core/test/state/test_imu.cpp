#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cstdlib>
#include <vector>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::state::gamma_2;
using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::interpolate;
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

// ---------------------------------------------------------------------------------------------
// gamma_2: Γ₂(φ), the matrix that multiplies a Δt² in the position when the IMU turns by φ during the step.
// ---------------------------------------------------------------------------------------------

namespace {

// Tolerance on the entries of Γ₂ (dimensionless, of order 1/2). The largest error is the truncation of the
// two-term series at the 0.03 rad threshold: θ⁵/5040 ≈ 5e-12.
constexpr double kGammaTol = 1e-11;

// A generic unit axis: no zero component, so every entry of [φ]× and [φ]×² is tested.
Eigen::Vector3d test_axis()
{
    return Eigen::Vector3d(0.6, -0.3, 0.8).normalized();
}

} // namespace

// 5. Without rotation, Γ₂ is the ½ of the constant-acceleration formula ½ a Δt². The closed form is 0/0 here, so
//    this also checks that the small-angle branch is used.
TEST(Gamma2Test, WithoutRotationIsHalfTheIdentity)
{
    const Eigen::Matrix3d expected = 0.5 * Eigen::Matrix3d::Identity();

    EXPECT_LT((gamma_2(Eigen::Vector3d::Zero()) - expected).norm(), kGammaTol);
}

// 6. Γ₂ against its full series  Σ [φ]×ⁿ / (n+2)!, summed term by term. The angles cover both branches, both sides
//    of the threshold (0.03 rad) and very small angles, where the closed form alone would lose all its digits.
TEST(Gamma2Test, MatchesThePowerSeriesInBothBranches)
{
    constexpr int             kNumTerms = 40; // enough for θ = 3 rad: 3⁴⁰/42! ~ 1e-32
    const std::vector<double> angles_rad{1e-8, 1e-5, 1e-3, 0.005, 0.02, 0.0299999, 0.0300001, 0.05, 0.3, 1.0, 3.0};

    for (const double angle_rad : angles_rad) {
        const Eigen::Vector3d phi     = angle_rad * test_axis();
        const Eigen::Matrix3d phi_hat = manif::skew(phi);

        Eigen::Matrix3d term     = 0.5 * Eigen::Matrix3d::Identity(); // n = 0: I/2!
        Eigen::Matrix3d expected = term;
        for (int n = 1; n < kNumTerms; ++n) {
            term = (term * phi_hat / (n + 2.0)).eval(); // [φ]×ⁿ/(n+2)! from the previous term
            expected += term;
        }

        EXPECT_LT((gamma_2(phi) - expected).norm(), kGammaTol) << "angle = " << angle_rad << " rad";
    }
}

// 7. Γ₂ against what it means, without using any formula of the derivation. The acceleration measured at the
//    fraction s of the step still acts on the position during the remaining (1 − s), so
//      Γ₂(φ) = ∫₀¹ (1 − s) Exp(s φ) ds
//    The integral is computed numerically (Simpson's rule).
TEST(Gamma2Test, MatchesTheNumericalIntegralOfTheRotation)
{
    constexpr int kNumIntervals = 2000; // even, as Simpson's rule needs

    for (const double angle_rad : {0.005, 0.1, 1.0, 3.0}) {
        const Eigen::Vector3d phi = angle_rad * test_axis();

        Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
        for (int i = 0; i <= kNumIntervals; ++i) {
            const double          s        = static_cast<double>(i) / kNumIntervals;
            const double          weight   = (i == 0 || i == kNumIntervals) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0);
            const Eigen::Matrix3d rotation = Eigen::AngleAxisd(s * angle_rad, test_axis()).toRotationMatrix();
            expected += weight * (1.0 - s) * rotation;
        }
        expected /= 3.0 * kNumIntervals;

        EXPECT_LT((gamma_2(phi) - expected).norm(), kGammaTol) << "angle = " << angle_rad << " rad";
    }
}

// ---------------------------------------------------------------------------------------------
// propagate when the body turns and accelerates at the same time.
// ---------------------------------------------------------------------------------------------

namespace {

// A generic moving state and a sample with rotation and specific force, with biases. The rate after removing the bias is
// ~2.3 rad/s: 0.012 rad in a 5 ms step (series branch of gamma_2) and 0.23 rad in a 0.1 s step (closed form).
State moving_state()
{
    State state;
    state.R  = manif::SO3d(Eigen::Quaterniond(Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, -1).normalized())));
    state.p  = Eigen::Vector3d(1.0, -2.0, 0.5);
    state.v  = Eigen::Vector3d(0.4, 0.1, -0.2);
    state.bg = Eigen::Vector3d(0.01, -0.02, 0.015);
    state.ba = Eigen::Vector3d(0.05, -0.03, 0.08);
    return state;
}

ImuSample turning_sample()
{
    ImuSample imu_sample;
    imu_sample.gyro  = Eigen::Vector3d(1.5, -0.8, 1.6);
    imu_sample.accel = Eigen::Vector3d(2.0, -1.0, 9.0);
    return imu_sample;
}

} // namespace

// 8. One step against the direct numerical integration of  v̇ = R(t) a + g,  ṗ = v  with thousands of tiny steps (midpoint
//    rule), which uses neither J_l nor Γ₂. The old formula (R frozen during the step) fails by ~6e-2 m/s in the long step.
TEST_F(ImuPropagationTest, OneStepMatchesTheIntegrationWithTinySteps)
{
    constexpr int    kNumTinySteps = 20000;
    constexpr double kTinyStepsTol = 1e-9; // midpoint rule: ~(ω h)²/24 · ‖a‖ T ~ 1e-11

    const State           initial     = moving_state();
    const ImuSample       imu_sample  = turning_sample();
    const Eigen::Vector3d omega       = imu_sample.gyro - initial.bg;
    const Eigen::Vector3d accel       = imu_sample.accel - initial.ba;
    const Eigen::Matrix3d R_initial   = initial.R.rotation();

    for (const double step_secs : {0.005, 0.1}) {
        const double h = step_secs / kNumTinySteps;

        Eigen::Vector3d v = initial.v;
        Eigen::Vector3d p = initial.p;
        for (int i = 0; i < kNumTinySteps; ++i) {
            const double          t_mid   = (i + 0.5) * h;
            const Eigen::Matrix3d R_mid   = R_initial * Eigen::AngleAxisd(omega.norm() * t_mid, omega.normalized());
            const Eigen::Vector3d accel_w = R_mid * accel + initial.g;
            p += v * h + 0.5 * accel_w * h * h; // v is still the one at the start of the tiny step
            v += accel_w * h;
        }

        const State actual = propagate(initial, imu_sample, step_secs);

        EXPECT_LT((actual.v - v).norm(), kTinyStepsTol) << "step = " << step_secs << " s";
        EXPECT_LT((actual.p - p).norm(), kTinyStepsTol) << "step = " << step_secs << " s";
    }
}

// 9. Cutting a step in two must not change the result: propagate_to_time does it with the sample that spans the end of
//    each scan. It is only true if the integration is exact for a constant measurement.
TEST_F(ImuPropagationTest, CuttingAStepInTwoDoesNotChangeTheResult)
{
    constexpr double kCutTol = 1e-12;

    const State     initial    = moving_state();
    const ImuSample imu_sample = turning_sample();

    const State whole = propagate(initial, imu_sample, kStepSecs);
    const State cut   = propagate(propagate(initial, imu_sample, 0.3 * kStepSecs), imu_sample, 0.7 * kStepSecs);

    EXPECT_TRUE(cut.R.rotation().isApprox(whole.R.rotation(), kCutTol));
    EXPECT_LT((cut.v - whole.v).norm(), kCutTol);
    EXPECT_LT((cut.p - whole.p).norm(), kCutTol);
}

// 10. The reading between two samples: the samples themselves at both ends, and a quarter of the way at a quarter of the
//     interval (by hand). The timestamp is the requested one.
TEST(InterpolateTest, IsLinearBetweenTheTwoSamples)
{
    ImuSample before;
    before.timestamp_sec = 100.0;
    before.gyro          = Eigen::Vector3d(1.0, 2.0, 3.0);
    before.accel         = Eigen::Vector3d(0.0, -4.0, 9.0);
    ImuSample after;
    after.timestamp_sec = 100.5;
    after.gyro          = Eigen::Vector3d(5.0, 2.0, -1.0);
    after.accel         = Eigen::Vector3d(8.0, 4.0, 10.0);

    const ImuSample quarter = interpolate(before, after, 100.125);
    EXPECT_LT((quarter.gyro - Eigen::Vector3d(2.0, 2.0, 2.0)).norm(), kTol);
    EXPECT_LT((quarter.accel - Eigen::Vector3d(2.0, -2.0, 9.25)).norm(), kTol);
    EXPECT_EQ(quarter.timestamp_sec, 100.125);

    EXPECT_LT((interpolate(before, after, 100.0).gyro - before.gyro).norm(), kTol);
    EXPECT_LT((interpolate(before, after, 100.0).accel - before.accel).norm(), kTol);
    EXPECT_LT((interpolate(before, after, 100.5).gyro - after.gyro).norm(), kTol);
    EXPECT_LT((interpolate(before, after, 100.5).accel - after.accel).norm(), kTol);
}
