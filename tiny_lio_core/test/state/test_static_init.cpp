#include <gtest/gtest.h>

#include <cmath>
#include <deque>
#include <limits>
#include <random>

#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"
#include "tiny_lio_core/state/static_init.hpp"

using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::initialize_from_static_imu;
using tiny_lio_core::state::propagate;
using tiny_lio_core::state::State;
using tiny_lio_core::state::StaticInitParams;
using tiny_lio_core::state::StaticInitResult;
using tiny_lio_core::state::StaticInitStatus;

namespace {

constexpr unsigned kSeed = 97;       // fixed: the tests are deterministic
constexpr double   kTol  = 1e-12;

// 128 Hz: every sample time k / 128 is an exact double, so "a sample exactly at the border of the window" is exact.
constexpr double kPeriodSecs = 1.0 / 128.0;
constexpr int    kSamplesPerSecond = 128;
constexpr double kNominalGravity   = 9.81;  // [m/s²]

double time_of(int k)
{
    return k * kPeriodSecs;
}

ImuSample make_sample(int k, const Eigen::Vector3d& accel, const Eigen::Vector3d& gyro)
{
    ImuSample sample;
    sample.timestamp_sec = time_of(k);
    sample.accel         = accel;
    sample.gyro          = gyro;
    return sample;
}

// Samples k = first..last (inclusive), all with the same measurement.
std::deque<ImuSample> constant_stream(int first, int last, const Eigen::Vector3d& accel, const Eigen::Vector3d& gyro)
{
    std::deque<ImuSample> samples;
    for (int k = first; k <= last; ++k) {
        samples.push_back(make_sample(k, accel, gyro));
    }
    return samples;
}

// R = Ry(pitch) Rx(roll): the orientation of the IMU in a gravity-aligned world, with yaw = 0.
Eigen::Matrix3d orientation(double roll_rad, double pitch_rad)
{
    return (Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(roll_rad, Eigen::Vector3d::UnitX()))
            .toRotationMatrix();
}

// What an accelerometer reads at rest in the orientation R (body -> world): a_m = Rᵀ(a_w − g) with a_w = 0 and
// g = (0, 0, −|g|), i.e. the reaction to gravity, Rᵀ (0, 0, +|g|).
Eigen::Vector3d static_accelerometer(const Eigen::Matrix3d& R, double gravity_m_s2)
{
    return R.transpose() * Eigen::Vector3d(0.0, 0.0, gravity_m_s2);
}

constexpr double kEndSecs = 1.0;  // window [0.5, 1.0] s = samples k = 64 .. 128

StaticInitResult init(const std::deque<ImuSample>& samples, const StaticInitParams& params = StaticInitParams())
{
    return initialize_from_static_imu(samples, kEndSecs, params);
}

} // namespace

// A level IMU: z up, so ā = (0, 0, 9.81) and nothing has to be rotated. The rest of the state: at rest, so p = v = 0,
// the gyro reads its bias, and the accelerometer bias is not separable from gravity (0).
TEST(StaticInitTest, ALevelImuGivesTheIdentityAndTheBiasesOfTheMeasurements)
{
    const Eigen::Vector3d gyro(0.01, -0.02, 0.005);
    const StaticInitResult result =
            init(constant_stream(0, kSamplesPerSecond, Eigen::Vector3d(0.0, 0.0, kNominalGravity), gyro));

    ASSERT_EQ(result.status, StaticInitStatus::Ok);
    EXPECT_LT((result.state.R.rotation() - Eigen::Matrix3d::Identity()).norm(), kTol);
    EXPECT_EQ(result.state.p, Eigen::Vector3d::Zero());
    EXPECT_EQ(result.state.v, Eigen::Vector3d::Zero());
    EXPECT_EQ(result.state.ba, Eigen::Vector3d::Zero());
    EXPECT_LT((result.state.bg - gyro).norm(), kTol);
    EXPECT_LT((result.state.g - Eigen::Vector3d(0.0, 0.0, -kNominalGravity)).norm(), kTol);
}

// Independent of the formula: the data of an IMU whose true orientation is Ry(pitch) Rx(roll) are built from the
// physics (a_m = Rᵀ (0, 0, g)); the initialization must give that orientation back. This pins the signs of roll and
// pitch, the order of the two rotations and the yaw = 0 convention (a "minimal rotation" would be off for a
// combined roll and pitch). Roll covers the whole circle (an upside-down IMU: |roll| > π/2); pitch stays inside ±π/2.
TEST(StaticInitTest, RecoversTheOrientationOfTheImuFromTheDirectionOfGravity)
{
    for (const double roll : {-3.0, -1.2, 0.0, 0.4, 2.5}) {
        for (const double pitch : {-1.3, -0.5, 0.0, 0.7, 1.4}) {
            const Eigen::Matrix3d R_true = orientation(roll, pitch);
            const StaticInitResult result =
                    init(constant_stream(0, kSamplesPerSecond, static_accelerometer(R_true, kNominalGravity), Eigen::Vector3d::Zero()));

            ASSERT_EQ(result.status, StaticInitStatus::Ok) << "roll " << roll << " pitch " << pitch;
            EXPECT_LT((result.state.R.rotation() - R_true).norm(), kTol) << "roll " << roll << " pitch " << pitch;
        }
    }
}

// The property that defines R₀, for any direction of ā including the ones where an Euler or a cross-product
// construction is delicate (ā along ±x, ±y, ±z): R₀ ā = (0, 0, +|ā|), the specific force points UP in the world.
TEST(StaticInitTest, TheSpecificForceEndsUpPointingUpForAnyDirection)
{
    std::vector<Eigen::Vector3d> directions = {Eigen::Vector3d::UnitX(),  -Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(),
                                               -Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ(),  -Eigen::Vector3d::UnitZ()};
    std::mt19937                            rng(kSeed);
    std::normal_distribution<double>        normal(0.0, 1.0);
    for (int i = 0; i < 200; ++i) {
        directions.push_back(Eigen::Vector3d(normal(rng), normal(rng), normal(rng)).normalized());
    }
    std::uniform_real_distribution<double> magnitude(kNominalGravity - 0.9, kNominalGravity + 0.9);  // inside the tolerance

    for (std::size_t i = 0; i < directions.size(); ++i) {
        const double          norm   = (i < 6) ? kNominalGravity : magnitude(rng);
        const Eigen::Vector3d accel  = norm * directions[i];
        const StaticInitResult result = init(constant_stream(0, kSamplesPerSecond, accel, Eigen::Vector3d::Zero()));

        ASSERT_EQ(result.status, StaticInitStatus::Ok) << "direction " << i;
        const Eigen::Vector3d up = result.state.R.rotation() * accel;
        EXPECT_LT((up - Eigen::Vector3d(0.0, 0.0, norm)).norm(), kTol * norm) << "direction " << i;
    }
}

// Yaw = 0 stated on its own: with roll and pitch both non-zero, the heading of the IMU x axis is the world x axis (its
// projection on the horizontal plane has no y component), and it points forward.
TEST(StaticInitTest, TheYawIsZero)
{
    const Eigen::Matrix3d R_true = orientation(0.5, -0.4);
    const StaticInitResult result =
            init(constant_stream(0, kSamplesPerSecond, static_accelerometer(R_true, kNominalGravity), Eigen::Vector3d::Zero()));

    ASSERT_EQ(result.status, StaticInitStatus::Ok);
    const Eigen::Vector3d x_axis_in_world = result.state.R.rotation() * Eigen::Vector3d::UnitX();
    EXPECT_LT(std::abs(x_axis_in_world.y()), kTol);
    EXPECT_GT(x_axis_in_world.x(), 0.0);
}

// The means are taken over the window [t_end − 0.5, t_end] = samples 64..128 (both ends included, 65 samples), and
// nothing else: the samples before the window (the robot might have been moving) and after t_end (they belong to the next
// scan) have wild values that would change every mean. The expected means are computed here with an independent loop.
TEST(StaticInitTest, TheMeansUseOnlyTheSamplesOfTheWindowBothEndsIncluded)
{
    constexpr int kFirstInWindow = 64;
    constexpr int kLastInWindow  = 128;
    const Eigen::Vector3d wild_accel(50.0, -40.0, 30.0);
    const Eigen::Vector3d wild_gyro(5.0, 5.0, 5.0);

    std::deque<ImuSample> samples;
    Eigen::Vector3d       expected_accel = Eigen::Vector3d::Zero();
    Eigen::Vector3d       expected_gyro  = Eigen::Vector3d::Zero();
    for (int k = 0; k <= kLastInWindow + 12; ++k) {
        const bool            inside = (k >= kFirstInWindow && k <= kLastInWindow);
        const Eigen::Vector3d accel  = inside ? Eigen::Vector3d(0.3 * std::sin(0.2 * k), 0.2 * std::cos(0.3 * k), 9.8 + 0.05 * std::sin(0.5 * k))
                                              : wild_accel;
        const Eigen::Vector3d gyro   = inside ? Eigen::Vector3d(0.01 * std::sin(0.4 * k), -0.02 + 0.005 * std::cos(0.1 * k), 0.003) : wild_gyro;
        samples.push_back(make_sample(k, accel, gyro));
        if (inside) {
            expected_accel += accel;
            expected_gyro  += gyro;
        }
    }
    const int num_inside = kLastInWindow - kFirstInWindow + 1;
    expected_accel /= num_inside;
    expected_gyro  /= num_inside;

    const StaticInitResult result = init(samples);

    ASSERT_EQ(result.status, StaticInitStatus::Ok);
    EXPECT_EQ(result.num_samples, num_inside);
    EXPECT_LT((result.state.bg - expected_gyro).norm(), kTol);
    EXPECT_LT((result.state.R.rotation() * expected_accel - Eigen::Vector3d(0.0, 0.0, expected_accel.norm())).norm(), kTol);
    EXPECT_LT((result.state.g - Eigen::Vector3d(0.0, 0.0, -expected_accel.norm())).norm(), kTol);
}

// g takes the MEASURED magnitude, not the nominal one: then the accelerometer reading at rest is exactly what the model
// predicts and the initial state is stationary under the library's own propagate (zero acceleration, no rotation).
// Tilted IMU, a magnitude different from 9.81, and a non-zero gyro bias, so a wrong sign, frame or magnitude moves it.
TEST(StaticInitTest, TheInitialStateStaysAtRestUnderPropagation)
{
    constexpr double kMeasuredGravity = 9.85;
    const Eigen::Vector3d gyro(0.01, -0.02, 0.005);
    const Eigen::Vector3d accel = static_accelerometer(orientation(0.3, -0.2), kMeasuredGravity);

    const StaticInitResult result = init(constant_stream(0, kSamplesPerSecond, accel, gyro));
    ASSERT_EQ(result.status, StaticInitStatus::Ok);
    EXPECT_LT((result.state.g - Eigen::Vector3d(0.0, 0.0, -kMeasuredGravity)).norm(), kTol);

    ImuSample sample;
    sample.accel = accel;
    sample.gyro  = gyro;
    const State after = propagate(result.state, sample, 1.0);  // one full second

    EXPECT_LT(after.v.norm(), kTol);
    EXPECT_LT(after.p.norm(), kTol);
    EXPECT_LT((after.R.rotation() - result.state.R.rotation()).norm(), kTol);
}

// A queue that starts exactly at the beginning of the window is enough (the border is included).
TEST(StaticInitTest, AQueueThatStartsExactlyAtTheStartOfTheWindowIsEnough)
{
    const StaticInitResult result =
            init(constant_stream(64, 128, Eigen::Vector3d(0.0, 0.0, kNominalGravity), Eigen::Vector3d::Zero()));

    EXPECT_EQ(result.status, StaticInitStatus::Ok);
    EXPECT_EQ(result.num_samples, 65);
}

// Not enough data, in four ways. Each one has samples and a plausible gravity, so only the data check can reject it.
TEST(StaticInitTest, NotEnoughDataIsReported)
{
    const Eigen::Vector3d up(0.0, 0.0, kNominalGravity);

    // Nothing at all.
    EXPECT_EQ(init(std::deque<ImuSample>()).status, StaticInitStatus::NotEnoughData);

    // The queue starts too late: 52 samples (0.4 s) inside the window, more than min_samples, but it does not reach back
    // 0.5 s before t_end.
    StaticInitResult result = init(constant_stream(77, 128, up, Eigen::Vector3d::Zero()));
    EXPECT_EQ(result.status, StaticInitStatus::NotEnoughData);

    // The queue reaches back but ends before the window: no sample inside it.
    result = init(constant_stream(0, 40, up, Eigen::Vector3d::Zero()));
    EXPECT_EQ(result.status, StaticInitStatus::NotEnoughData);
    EXPECT_EQ(result.num_samples, 0);

    // Reaches back, but only 5 samples fall inside the window (a sparse stream): fewer than min_samples ...
    std::deque<ImuSample> sparse;
    for (const int k : {0, 64, 80, 100, 128}) {
        sparse.push_back(make_sample(k, up, Eigen::Vector3d::Zero()));
    }
    result = init(sparse);
    EXPECT_EQ(result.status, StaticInitStatus::NotEnoughData);
    EXPECT_EQ(result.num_samples, 4);  // 64, 80, 100, 128 (the one at k = 0 is before the window)

    // ... and the threshold is the parameter of the caller.
    StaticInitParams params;
    params.min_samples = 4;
    EXPECT_EQ(init(sparse, params).status, StaticInitStatus::Ok);
}

// The window length is the parameter of the caller.
TEST(StaticInitTest, TheWindowLengthOfTheCallerIsUsed)
{
    const std::deque<ImuSample> samples = constant_stream(77, 128, Eigen::Vector3d(0.0, 0.0, kNominalGravity), Eigen::Vector3d::Zero());

    StaticInitParams params;
    params.window_secs = 0.3;  // 0.3 s ≈ 38 samples, the queue reaches back 0.4 s
    const StaticInitResult result = init(samples, params);

    EXPECT_EQ(result.status, StaticInitStatus::Ok);
    EXPECT_EQ(result.num_samples, 39);  // k = 90 .. 128: t_start = 0.7 s = 89.6 samples, so 90 is the first
}

// A window where something is clearly wrong: |ā| far from 9.81 (moving, or the IMU is in g units: |ā| ≈ 1), with a margin
// on both sides of the tolerance (1 m/s²). A NaN in the data fails too.
TEST(StaticInitTest, ImplausibleGravityIsRejected)
{
    const auto status_for = [](double accel_z) {
        return init(constant_stream(0, kSamplesPerSecond, Eigen::Vector3d(0.0, 0.0, accel_z), Eigen::Vector3d::Zero())).status;
    };

    EXPECT_EQ(status_for(12.0), StaticInitStatus::GravityMismatch);
    EXPECT_EQ(status_for(1.0), StaticInitStatus::GravityMismatch);  // an IMU that reports in g
    EXPECT_EQ(status_for(kNominalGravity + 1.01), StaticInitStatus::GravityMismatch);
    EXPECT_EQ(status_for(kNominalGravity - 1.01), StaticInitStatus::GravityMismatch);
    EXPECT_EQ(status_for(kNominalGravity + 0.99), StaticInitStatus::Ok);
    EXPECT_EQ(status_for(kNominalGravity - 0.99), StaticInitStatus::Ok);
    EXPECT_EQ(status_for(std::numeric_limits<double>::quiet_NaN()), StaticInitStatus::GravityMismatch);

    // The tolerance and the nominal value are parameters of the caller (another planet, or a looser check).
    const std::deque<ImuSample> twelve = constant_stream(0, kSamplesPerSecond, Eigen::Vector3d(0.0, 0.0, 12.0), Eigen::Vector3d::Zero());
    StaticInitParams            params;
    params.gravity_tolerance_m_s2 = 3.0;
    EXPECT_EQ(init(twelve, params).status, StaticInitStatus::Ok);

    params                        = StaticInitParams();
    params.nominal_gravity_m_s2   = 12.0;
    EXPECT_EQ(init(twelve, params).status, StaticInitStatus::Ok);
}
