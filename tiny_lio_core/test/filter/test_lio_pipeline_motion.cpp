#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "tiny_lio_core/filter/lio_pipeline.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::default_lio_params;
using tiny_lio_core::filter::LioParams;
using tiny_lio_core::filter::LioPipeline;
using tiny_lio_core::filter::ScanResult;
using tiny_lio_core::filter::ScanStatus;
using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::NoiseIdx;
using tiny_lio_core::state::State;

// End-to-end test of LioPipeline on a MOVING robot with a known trajectory.
//
// Truth: an analytic smooth trajectory of the IMU (position, velocity, orientation), at rest until the end of the first scan
// (so that the static initialization applies) and then moving, with yaw, roll and pitch. The world frame is the IMU frame
// at rest, gravity-aligned (the IMU starts level), so the pipeline's world IS the true world and the estimate can be
// compared with the truth directly.
//
// IMU: generated from the trajectory in the form the integrator consumes (see imu_sample), so that dead reckoning is exact
// up to rounding of the discretization. The only thing that can pull the estimate away from the truth is the LiDAR path
// (deskew, extrinsics, matching, update, insertion).
//
// LiDAR: every point is generated at its OWN time, from the true pose at that instant, on three fixed planes (floor and two
// walls): the scans are skewed exactly like those of a real spinning sensor, and a pipeline that does not undo the skew
// is pulled off the truth by the distance the robot moves in a scan period (about 9 cm here).

namespace {

constexpr unsigned kSeed = 211;  // fixed: the tests are deterministic

// Time layout. IMU sample k is stamped k / 128 s. Scan n starts at 0.5 + 0.1 n s and lasts 0.1 s: its end is NOT a multiple of the
// IMU period, so the last IMU sample of every scan STRADDLES t_end (it covers the end of this scan and the start of the next one),
// which is what happens with a real sensor and what exercises the cut step of propagate_to_time and the queue trimming.
constexpr double kImuRateHz          = 128.0;
constexpr double kImuPeriodSecs      = 1.0 / kImuRateHz;
constexpr double kScanDurationSecs   = 0.1;
constexpr double kFirstScanStartSecs = 0.5;
constexpr int    kMotionStartIndex   = 77;                          // the robot is at rest until IMU sample 77 (0.6016 s) ...
constexpr double kMotionStartSecs    = kMotionStartIndex / kImuRateHz;  // ... which is after the end of the first scan (0.6 s)

constexpr double kGravity = 9.81;  // [m/s²]

// The scene (the world is the gravity-aligned IMU frame at rest). Each plane is at the middle of a 1 m voxel.
constexpr double kFloorZ      = -1.5;  // [m]
constexpr double kWallX       = 6.5;   // [m]
constexpr double kWallY       = 6.5;   // [m]
constexpr double kWallTopZ    = 2.5;   // [m]
constexpr double kPatchRadius = 4.0;   // points are generated within ± this of the robot, along the plane [m]

constexpr int kFirstScanPointsPerPlane = 4000;
constexpr int kScanPointsPerPlane      = 600;

// True gyro bias [rad/s]: the filter has to find it from the static window (the gyro reads it at rest).
const Eigen::Vector3d kTrueGyroBias(0.01, -0.02, 0.015);

struct Motion
{
    Eigen::Matrix3d R;  // IMU -> world
    Eigen::Vector3d p;  // [m]
    Eigen::Vector3d v;  // [m/s]
};

// The trajectory, a function of τ = max(0, t − t_motion_start): smooth, with p(0) = 0, v(0) = 0, R(0) = I.
Motion true_motion(double t_sec)
{
    const double tau   = std::max(0.0, t_sec - kMotionStartSecs);
    const double yaw   = 0.3 * (1.0 - std::cos(1.1 * tau));  // [rad]
    const double pitch = -0.08 * std::sin(1.3 * tau);
    const double roll  = 0.1 * std::sin(1.7 * tau);

    Motion motion;
    motion.R = (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
                       .toRotationMatrix();
    // A slow motion plus a small fast vibration in z (2 cm at 12 rad/s): the acceleration changes by ~0.3 m/s² from one IMU sample
    // to the next, so using the wrong sample for a step shows in the velocity.
    motion.p = Eigen::Vector3d(0.5 * (1.0 - std::cos(1.5 * tau)), 0.3 * (1.0 - std::cos(1.1 * tau)),
                               0.1 * (1.0 - std::cos(2.0 * tau)) + 0.02 * (1.0 - std::cos(12.0 * tau)));
    motion.v = Eigen::Vector3d(0.75 * std::sin(1.5 * tau), 0.33 * std::sin(1.1 * tau), 0.2 * std::sin(2.0 * tau) + 0.24 * std::sin(12.0 * tau));
    return motion;
}

double imu_time(int k) { return k / kImuRateHz; }

// End time of scan n and the index of the first IMU sample stamped at or after it (the one that straddles it, or lands on it).
double scan_end_time(int scan) { return kFirstScanStartSecs + kScanDurationSecs * scan + kScanDurationSecs; }
int    covering_index(int scan) { return static_cast<int>(std::ceil(scan_end_time(scan) * kImuRateHz - 1e-9)); }

// IMU sample k: what an ideal IMU reads AT its timestamp (the integrator interpolates between the samples):
//   ω_m = ω(t_k) + b_g             ω from Log(R(t_k − h)ᵀ R(t_k + h)) / 2h
//   a_m = R(t_k)ᵀ (v̇(t_k) − g)     v̇ from (v(t_k + h) − v(t_k − h)) / 2h
// Central differences with a tiny h: exact to ~1e-8. At the start of the motion the acceleration jumps, and this gives the
// mean of both sides.
ImuSample imu_sample(int k)
{
    constexpr double kHalfStepSecs = 1e-5;

    const Motion before = true_motion(imu_time(k) - kHalfStepSecs);
    const Motion at     = true_motion(imu_time(k));
    const Motion after  = true_motion(imu_time(k) + kHalfStepSecs);

    const Eigen::Vector3d   accel_world = (after.v - before.v) / (2.0 * kHalfStepSecs);
    const Eigen::AngleAxisd relative(before.R.transpose() * after.R);

    ImuSample sample;
    sample.timestamp_sec = imu_time(k);
    sample.accel         = at.R.transpose() * (accel_world - Eigen::Vector3d(0.0, 0.0, -kGravity));
    sample.gyro          = relative.axis() * relative.angle() / (2.0 * kHalfStepSecs) + kTrueGyroBias;
    return sample;
}

void feed_imu(LioPipeline& lio, int first, int last)
{
    for (int k = first; k <= last; ++k) {
        ASSERT_TRUE(lio.add_imu(imu_sample(k))) << "sample " << k;
    }
}

// Noise of the LiDAR points, in the ranging model of the sensor (zero: no noise).
struct SensorNoise
{
    double range_sigma_m     = 0.0;
    double bearing_sigma_rad = 0.0;
};

// One scan of the moving robot. Each point has its own time t in the scan, a position on one of the planes near the robot AT
// THAT TIME, and is expressed in the LiDAR frame of the TRUE pose at that time: p_L = I_T_L⁻¹ R(t)ᵀ (p_W − p(t)).
PointCloud make_scan(std::mt19937& rng, int scan_index, int per_plane, const Eigen::Isometry3d& I_T_L, const SensorNoise& noise = SensorNoise())
{
    std::uniform_real_distribution<double> in_time(0.0, kScanDurationSecs);
    std::uniform_real_distribution<double> around(-kPatchRadius, kPatchRadius);
    std::uniform_real_distribution<double> in_height(kFloorZ, kWallTopZ);
    std::normal_distribution<double>       normal(0.0, 1.0);

    PointCloud scan;
    scan.start_time_sec = kFirstScanStartSecs + kScanDurationSecs * scan_index;

    const auto add = [&](double offset_sec, int plane) {
        const double  t = scan.start_time_sec + offset_sec;
        const Motion  m = true_motion(t);
        Eigen::Vector3d p_W;
        if (plane == 0) {
            p_W = Eigen::Vector3d(m.p.x() + around(rng), m.p.y() + around(rng), kFloorZ);
        } else if (plane == 1) {
            p_W = Eigen::Vector3d(kWallX, m.p.y() + around(rng), in_height(rng));
        } else {
            p_W = Eigen::Vector3d(m.p.x() + around(rng), kWallY, in_height(rng));
        }
        Eigen::Vector3d p_L = I_T_L.inverse() * (m.R.transpose() * (p_W - m.p));

        if (noise.range_sigma_m > 0.0 || noise.bearing_sigma_rad > 0.0) {
            const double          range     = p_L.norm();
            const Eigen::Vector3d direction = p_L / range;
            // Two unit vectors orthogonal to the beam, for the bearing noise.
            const Eigen::Vector3d seed = (std::abs(direction.x()) < 0.9) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
            const Eigen::Vector3d e1   = direction.cross(seed).normalized();
            const Eigen::Vector3d e2   = direction.cross(e1);
            const Eigen::Vector3d noisy_direction =
                    (direction + noise.bearing_sigma_rad * (normal(rng) * e1 + normal(rng) * e2)).normalized();
            p_L = (range + noise.range_sigma_m * normal(rng)) * noisy_direction;
        }

        Point3D point;
        point.xyz             = p_L;
        point.offset_time_sec = offset_sec;
        scan.points.push_back(point);
    };

    add(kScanDurationSecs, 0);  // the scan ends EXACTLY at t_end(n)
    for (int i = 1; i < 3 * per_plane; ++i) {
        add(in_time(rng), i % 3);
    }
    return scan;
}

Eigen::Isometry3d nontrivial_extrinsics()
{
    Eigen::Isometry3d I_T_L = Eigen::Isometry3d::Identity();
    I_T_L.linear()          = Eigen::AngleAxisd(0.4, Eigen::Vector3d(0.0, 1.0, 1.0).normalized()).toRotationMatrix();
    I_T_L.translation()     = Eigen::Vector3d(0.1, -0.05, 0.2);
    return I_T_L;
}

struct PoseError
{
    double position_m;
    double rotation_rad;
};

PoseError pose_error(const State& estimate, double t_sec)
{
    const Motion truth = true_motion(t_sec);
    PoseError    error;
    error.position_m   = (estimate.p - truth.p).norm();
    error.rotation_rad = Eigen::AngleAxisd(truth.R.transpose() * estimate.R.rotation()).angle();
    return error;
}

} // namespace

// The test data themselves: v is the derivative of p, and R(t) turns at the rate the gyro is built from (checked by finite
// differences, so a wrong formula in the trajectory cannot hide behind the pipeline).
TEST(MotionTestData, TheTrajectoryIsConsistent)
{
    constexpr double kStepSecs = 1e-6;
    for (const double t : {0.7, 1.0, 1.4, 2.0}) {
        const Motion minus = true_motion(t - kStepSecs);
        const Motion plus  = true_motion(t + kStepSecs);
        const Motion at    = true_motion(t);
        EXPECT_LT(((plus.p - minus.p) / (2.0 * kStepSecs) - at.v).norm(), 1e-8) << "t " << t;
    }
    // At rest until the motion starts, then moving.
    EXPECT_EQ(true_motion(kMotionStartSecs).v, Eigen::Vector3d::Zero());
    EXPECT_LT((true_motion(0.3).R - Eigen::Matrix3d::Identity()).norm(), 1e-15);
    EXPECT_GT(true_motion(1.5).v.norm(), 0.3);

    // The IMU data of the rest period are those of a level IMU with the true gyro bias, up to the sample before the start.
    for (int k : {0, 10, kMotionStartIndex - 1}) {
        EXPECT_LT((imu_sample(k).accel - Eigen::Vector3d(0.0, 0.0, kGravity)).norm(), 1e-12) << "k " << k;
        EXPECT_LT((imu_sample(k).gyro - kTrueGyroBias).norm(), 1e-12) << "k " << k;
    }
}

namespace {

// IMU noise of the Monte Carlo runs: white noise added to every sample [rad/s, m/s²], per axis.
constexpr double kGyroNoiseStd  = 2e-3;
constexpr double kAccelNoiseStd = 2e-2;
// Random walk of the biases that the filter assumes (the true biases are constant): small, not zero, so Q_c stays positive definite.
constexpr double kGyroBiasWalkStd  = 1e-5;
constexpr double kAccelBiasWalkStd = 1e-4;

ImuSample noisy_imu_sample(int k, std::mt19937& rng)
{
    std::normal_distribution<double> normal(0.0, 1.0);
    ImuSample sample = imu_sample(k);
    for (int axis = 0; axis < 3; ++axis) {
        sample.gyro(axis)  += kGyroNoiseStd * normal(rng);
        sample.accel(axis) += kAccelNoiseStd * normal(rng);
    }
    return sample;
}

// Q_c for those noises: a per-sample variance σ² is a density σ² Δt (see default_lio_params).
tiny_lio_core::state::NoiseCov consistent_noise_density()
{
    tiny_lio_core::state::NoiseCov q_c = tiny_lio_core::state::NoiseCov::Zero();
    q_c.block<3, 3>(NoiseIdx::NG, NoiseIdx::NG).diagonal().setConstant(kGyroNoiseStd * kGyroNoiseStd * kImuPeriodSecs);
    q_c.block<3, 3>(NoiseIdx::NA, NoiseIdx::NA).diagonal().setConstant(kAccelNoiseStd * kAccelNoiseStd * kImuPeriodSecs);
    q_c.block<3, 3>(NoiseIdx::NBG, NoiseIdx::NBG).diagonal().setConstant(kGyroBiasWalkStd * kGyroBiasWalkStd * kImuPeriodSecs);
    q_c.block<3, 3>(NoiseIdx::NBA, NoiseIdx::NBA).diagonal().setConstant(kAccelBiasWalkStd * kAccelBiasWalkStd * kImuPeriodSecs);
    return q_c;
}

// NEES of the pose: e = (δp, δθ) with x_true = x_est ⊞ e (p_true ≈ p_est + R_est δp, R_true = R_est Exp(δθ)), the convention of
// the filter's covariance (both errors in the body frame, J_l(δθ) ≈ I for these small angles), and NEES = eᵀ P_pose⁻¹ e. For a consistent filter it is χ² with 6 degrees of freedom: mean 6.
double pose_nees(const LioPipeline& lio, double t_sec)
{
    const Motion          truth = true_motion(t_sec);
    const Eigen::Matrix3d   R_est_transposed = lio.state().R.rotation().transpose(); // world -> body
    const Eigen::AngleAxisd relative(R_est_transposed * truth.R);
    Eigen::Matrix<double, 6, 1> error;
    error.segment<3>(State::Idx::P) = R_est_transposed * (truth.p - lio.state().p);
    error.segment<3>(State::Idx::R) = relative.axis() * relative.angle();
    const Eigen::Matrix<double, 6, 6> P = lio.covariance().topLeftCorner<6, 6>();
    return error.dot(P.ldlt().solve(error));
}

} // namespace

// The pipeline on the moving robot, with exact IMU data and noise-free scans, 12 scans (1.2 s of motion after the first scan).
// Everything the estimate depends on is exercised: the extrinsics (non-trivial), the deskew of scans that are skewed by ~9 cm
// of translation and ~0.04 rad of rotation, the matching, the update, the insertion of the deskewed scan, and the IMU queue.
class LioPipelineMotionTest : public ::testing::Test
{
  protected:
    static constexpr int kNumScans = 12;

    void SetUp() override
    {
        I_T_L_  = nontrivial_extrinsics();
        params_ = default_lio_params(I_T_L_, kImuPeriodSecs);
        params_.scan_filter             = {};  // no preprocessing: the tests count points
        params_.downsample_voxel_size_m = 0.0;
        // The robot is at rest and known to be at rest during the initialization: its velocity is known to ~1 cm/s, not to the 1 m/s
        // of PV-LIO's P_0. (With 1 m/s the prior says nothing about the position after a scan and the LiDAR dominates alone.)
        params_.initial_covariance.block<3, 3>(State::Idx::V, State::Idx::V).diagonal().setConstant(1e-4);
        rng_.seed(kSeed);
    }

    // Runs scans 0 .. count-1 and records the result of each one.
    void run(LioPipeline& lio, int count)
    {
        for (int n = 0; n < count; ++n) {
            feed_imu(lio, n == 0 ? 0 : covering_index(n - 1) + 1, covering_index(n));
            const PointCloud scan = make_scan(rng_, n, n == 0 ? kFirstScanPointsPerPlane : kScanPointsPerPlane, I_T_L_);
            results_.push_back(lio.process_scan(scan));
            points_per_scan_.push_back(scan.points.size());
        }
    }

    Eigen::Isometry3d       I_T_L_;
    LioParams               params_;
    std::mt19937            rng_;
    std::vector<ScanResult> results_;
    std::vector<std::size_t> points_per_scan_;
};

// The estimate follows the truth at every scan. With exact data the error left is the discretization of the integrator and of
// the first-order deskew: tens of micrometres, a thousand times below what a wrong deskew, a wrong extrinsic convention or a
// raw (skewed) insertion produce (centimetres, checked by mutation, see the comments of the thresholds). The velocity and the
// gyro bias are checked too: they are determined by the IMU and the filter, not directly by the LiDAR.
TEST_F(LioPipelineMotionTest, TheEstimateFollowsTheTrueTrajectoryOfAMovingRobot)
{
    constexpr double kMaxPositionErrorM    = 1e-3;   // measured ≤ 3e-4; wrong deskew / extrinsics / insertion: 2e-2 .. 7e-2
    constexpr double kMaxRotationErrorRad  = 2e-4;   // measured ≤ 1.4e-5; the same mutants: 4e-3 .. 1.5e-2
    constexpr double kMaxVelocityErrorMps  = 5e-3;   // measured ≤ 3.5e-3 (first scan: the acceleration jumps when the motion starts); mutants: 3e-2 .. 3
    constexpr double kMaxGyroBiasErrorRadS = 1e-4;   // measured ≈ 6e-5 (the rate jumps too, and the first scan splits that interval)
    // Measured ≥ 0.978, at the last scan. The narrow patches at the edge of the scene, seen at a shallow angle, are not wide
    // enough for the range noise of the filter (is_wider_than_range_noise); without that check it is ≥ 0.99.
    constexpr double kMinMatchFraction     = 0.97;

    LioPipeline lio(params_);
    run(lio, kNumScans);

    ASSERT_EQ(results_.size(), static_cast<std::size_t>(kNumScans));
    EXPECT_EQ(results_[0].status, ScanStatus::Initialized);
    for (int n = 1; n < kNumScans; ++n) {
        const ScanResult& result = results_[n];
        ASSERT_EQ(result.status, ScanStatus::Updated) << "scan " << n;
        EXPECT_TRUE(result.update_ok) << "scan " << n;
        EXPECT_TRUE(result.converged) << "scan " << n;
        EXPECT_TRUE(result.deskew_ok) << "scan " << n;
        EXPECT_EQ(result.clamped_points, 0u) << "scan " << n;
        EXPECT_GE(result.matches, static_cast<int>(kMinMatchFraction * static_cast<double>(points_per_scan_[n]))) << "scan " << n;

        const Motion truth = true_motion(result.time_sec);
        const PoseError error = pose_error(result.state, result.time_sec);
        EXPECT_LT(error.position_m, kMaxPositionErrorM) << "scan " << n;
        EXPECT_LT(error.rotation_rad, kMaxRotationErrorRad) << "scan " << n;
        EXPECT_LT((result.state.v - truth.v).norm(), kMaxVelocityErrorMps) << "scan " << n;
        EXPECT_LT((result.state.bg - kTrueGyroBias).norm(), kMaxGyroBiasErrorRadS) << "scan " << n;
    }
    // The robot really moved (the test is not a robot at rest): about 0.7 m in 1.2 s.
    EXPECT_GT(lio.state().p.norm(), 0.5);
    EXPECT_NEAR(lio.state_time_sec(), scan_end_time(kNumScans - 1), 1e-12);
}

// The map built while moving is the scene: the planes the leaves fitted from the inserted (deskewed, world-frame) points lie
// where the true planes are. Points of the true planes, in the region the robot explored, are within a millimetre of the plane
// of their leaf. A map built from the skewed scans (raw points placed with the pose at the END of the scan) is blurred by
// centimetres along the direction of motion.
TEST_F(LioPipelineMotionTest, TheMapBuiltWhileMovingLiesOnThePlanesOfTheScene)
{
    constexpr double kMaxDistanceToPlaneM = 1e-3;
    constexpr int    kNumProbes           = 600;

    LioPipeline lio(params_);
    run(lio, kNumScans);
    ASSERT_EQ(results_.back().status, ScanStatus::Updated);

    std::uniform_real_distribution<double> in_x(-1.0, 1.5);   // inside the region covered by the scans (the robot moved ~0.7 m)
    std::uniform_real_distribution<double> in_y(-1.0, 1.0);
    std::uniform_real_distribution<double> in_z(kFloorZ + 0.2, kWallTopZ - 0.2);
    int    probed = 0;
    int    with_plane = 0;
    double worst_m = 0.0;
    for (int i = 0; i < kNumProbes; ++i) {
        Eigen::Vector3d p_W;
        switch (i % 3) {
            case 0: p_W = Eigen::Vector3d(in_x(rng_), in_y(rng_), kFloorZ); break;
            case 1: p_W = Eigen::Vector3d(kWallX, in_y(rng_), in_z(rng_)); break;
            default: p_W = Eigen::Vector3d(in_x(rng_), kWallY, in_z(rng_)); break;
        }
        const tiny_lio_core::map::OctoNode* leaf = lio.map().find_leaf(p_W);
        ++probed;
        if (leaf == nullptr || !leaf->face.has_plane()) {
            continue;
        }
        ++with_plane;
        worst_m = std::max(worst_m, std::abs(tiny_lio_core::map::signed_distance_to_plane(leaf->face.fit->plane, p_W)));
    }
    EXPECT_GE(with_plane, static_cast<int>(0.9 * probed));  // premise: the region is mapped
    EXPECT_LT(worst_m, kMaxDistanceToPlaneM);
}

// The two IMU samples around the end of a scan serve BOTH scans: the readings are interpolated between them before t_end for
// the first scan, and after t_end for the next. Dead reckoning checked exactly: the scans see unexplored space (no match), so
// the committed state is the propagated prior, and it is compared with the solution for an acceleration that is linear between
// samples. Dropping either sample when the queue is trimmed (after the initialization or after an update) gives a different
// velocity.
TEST(LioPipelineMotionStandalone, TheImuSamplesAroundTheEndOfAScanServeBothScans)
{
    constexpr double kFirstEndSecs = kFirstScanStartSecs + kScanDurationSecs;  // end of the first scan (initialization)
    LioParams params = default_lio_params(Eigen::Isometry3d::Identity(), kImuPeriodSecs);
    params.scan_filter             = {};  // no preprocessing: the scans are beyond the default max range
    params.downsample_voxel_size_m = 0.0;

    // Level, no rotation (gyro = its bias = 0), and a forward acceleration that is different in every sample after the
    // first scan: ax_k = 0.5 + 0.1 (k mod 7) [m/s²]. The last sample before the end of that scan reads 0.
    const auto sample = [](int k) {
        ImuSample s;
        s.timestamp_sec = imu_time(k);
        s.accel         = Eigen::Vector3d((imu_time(k) >= kFirstEndSecs) ? 0.5 + 0.1 * (k % 7) : 0.0, 0.0, kGravity);
        s.gyro          = Eigen::Vector3d::Zero();
        return s;
    };

    // Scans in a region the map has never seen (no matches), 600 points each, each in its own region (30 + 20 n m along x).
    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> around(-2.0, 2.0);
    std::uniform_real_distribution<double> in_time(0.0, kScanDurationSecs);
    const auto                             far_scan = [&](int n) {
        PointCloud scan;
        scan.start_time_sec = kFirstScanStartSecs + kScanDurationSecs * n;
        for (int i = 0; i < 600; ++i) {
            Point3D point;
            point.xyz             = Eigen::Vector3d(30.0 + 20.0 * n + around(rng), around(rng), kFloorZ);  // a different region for every scan
            point.offset_time_sec = (i == 0) ? kScanDurationSecs : in_time(rng);
            scan.points.push_back(point);
        }
        return scan;
    };

    LioPipeline lio(params);
    for (int k = 0; k <= covering_index(0); ++k) {
        ASSERT_TRUE(lio.add_imu(sample(k)));
    }
    ASSERT_EQ(lio.process_scan(far_scan(0)).status, ScanStatus::Initialized);
    ASSERT_EQ(lio.state_time_sec(), scan_end_time(0));

    // Dead reckoning of the x axis: the acceleration is linear on [t_{k-1}, t_k], so its average over a part [lo, hi] of the
    // interval is the mean of its values at lo and hi.
    double t = kFirstEndSecs;
    double v = 0.0;
    double p = 0.0;
    for (int n = 1; n <= 3; ++n) {
        for (int k = covering_index(n - 1) + 1; k <= covering_index(n); ++k) {
            ASSERT_TRUE(lio.add_imu(sample(k)));
        }
        const double t_end = scan_end_time(n);
        for (int k = 1; k <= covering_index(n); ++k) {      // all the samples: the ones outside (t, t_end] have no overlap
            const double a0 = sample(k - 1).accel.x();
            const double a1 = sample(k).accel.x();
            const auto   accel_at = [&](double time_sec) { return a0 + (a1 - a0) * (time_sec - imu_time(k - 1)) * kImuRateHz; };
            const double lo = std::max(t, imu_time(k - 1));
            const double hi = std::min(t_end, imu_time(k));
            if (hi > lo) {
                const double a = 0.5 * (accel_at(lo) + accel_at(hi));
                p += v * (hi - lo) + 0.5 * a * (hi - lo) * (hi - lo);
                v += a * (hi - lo);
            }
        }
        t = t_end;

        const ScanResult result = lio.process_scan(far_scan(n));
        ASSERT_EQ(result.status, ScanStatus::Updated) << "scan " << n;
        ASSERT_EQ(result.matches, 0) << "scan " << n;
        EXPECT_NEAR(lio.state().v.x(), v, 1e-9) << "scan " << n;
        EXPECT_NEAR(lio.state().p.x(), p, 1e-9) << "scan " << n;
        EXPECT_LT(std::abs(lio.state().v.y()) + std::abs(lio.state().v.z()), 1e-9) << "scan " << n;
    }
    EXPECT_GT(v, 0.1);  // premise: the robot accelerated
}

// Monte Carlo: noisy IMU and noisy LiDAR (the sensor model of the filter is the true one, Q_c is the one of the IMU noise), 60
// runs of the same trajectory. For a consistent filter the NEES of the pose, e P⁻¹ e with e the error and P the reported
// covariance, is χ² with 6 degrees of freedom: mean 6, standard error of the mean sqrt(12 / 60) = 0.45.
//
//   - After the FIRST update (scan 1) the assumptions of the filter hold (a map from one scan, a prior from the IMU) and the
//     covariance must be consistent: measured 6.2.
//   - Later the filter becomes overconfident: measured 7.7 at scan 2 and 11-14 from scan 4 on (a perfect IMU gives the same
//     trend, 4 → 10, so it does not come from the IMU). It is a known limitation of this kind of filter (PV-LIO, FAST-LIO): the
//     errors of the map points are correlated (all the points of one scan share the pose error, and each plane error is shared
//     by all the points matched to it, in this scan and in every later one), and neither correlation is modelled. The
//     pose uncertainty put in the map points (option B) reduces it: with a P_0 pose block of 1e-12 instead of 1e-6 the NEES
//     reaches 16.6 instead of 14.3. This test records the behaviour and guards against it getting worse; whether to inflate the
//     covariance is a question for step 8, with real data.
TEST_F(LioPipelineMotionTest, ThePoseCovarianceIsConsistentAtTheFirstUpdateAndKeepsBoundedErrorsAfterwards)
{
#ifdef NDEBUG
    constexpr int    kRuns                    = 60;
#else
    constexpr int    kRuns                    = 3;      // Debug is ~250x slower (8 min for 60 runs): only the error bound is checked
#endif
    [[maybe_unused]] constexpr double kFirstUpdateNeesLow      = 3.5;    // the mean is 6 ± 0.45 (1σ): ±5σ around the measured 6.2
    [[maybe_unused]] constexpr double kFirstUpdateNeesHigh     = 9.0;
    [[maybe_unused]] constexpr double kLongRunNeesHigh         = 20.0;   // measured 11.2 over all the scans: the known overconfidence, not worse
    constexpr double kMaxPositionErrorM       = 3e-2;   // measured 5e-3 over all runs and scans
    constexpr double kSensorBearingSigmaRad   = 0.1 * M_PI / 180.0;

    LioParams params = params_;
    params.noise_density_cov = consistent_noise_density();
    // The filter's sensor model is the true one.
    ASSERT_DOUBLE_EQ(params.iekf.linearization.sigmas.bearing_rad, kSensorBearingSigmaRad);

    std::vector<double> nees_sum(kNumScans, 0.0);
    int                 updates      = 0;
    double              max_position = 0.0;
    for (int run = 0; run < kRuns; ++run) {
        std::mt19937 rng(kSeed + run);
        LioPipeline  lio(params);
        for (int n = 0; n < kNumScans; ++n) {
            for (int k = (n == 0 ? 0 : covering_index(n - 1) + 1); k <= covering_index(n); ++k) {
                ASSERT_TRUE(lio.add_imu(noisy_imu_sample(k, rng)));
            }
            const PointCloud scan = make_scan(rng, n, n == 0 ? kFirstScanPointsPerPlane : kScanPointsPerPlane, I_T_L_,
                                              SensorNoise{params.iekf.linearization.sigmas.range_m, kSensorBearingSigmaRad});
            const ScanResult result = lio.process_scan(scan);
            if (n == 0) {
                ASSERT_EQ(result.status, ScanStatus::Initialized) << "run " << run;
                continue;
            }
            ASSERT_EQ(result.status, ScanStatus::Updated) << "run " << run << " scan " << n;
            ASSERT_TRUE(result.update_ok) << "run " << run << " scan " << n;
            nees_sum[n] += pose_nees(lio, result.time_sec);
            max_position = std::max(max_position, pose_error(lio.state(), result.time_sec).position_m);
            ++updates;
        }
    }

    const double first_update_nees = nees_sum[1] / kRuns;
    double       long_run_sum      = 0.0;
    for (int n = 1; n < kNumScans; ++n) {
        long_run_sum += nees_sum[n];
    }
    const double long_run_nees = long_run_sum / updates;

#ifdef NDEBUG  // the bands are statistics of 60 runs
    EXPECT_GT(first_update_nees, kFirstUpdateNeesLow);
    EXPECT_LT(first_update_nees, kFirstUpdateNeesHigh);
    EXPECT_LT(long_run_nees, kLongRunNeesHigh);
#else
    EXPECT_TRUE(std::isfinite(first_update_nees) && std::isfinite(long_run_nees));
#endif
    EXPECT_LT(max_position, kMaxPositionErrorM);
}
