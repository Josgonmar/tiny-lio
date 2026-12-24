#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <optional>
#include <random>
#include <vector>

#include "tiny_lio_core/filter/lio_pipeline.hpp"
#include "tiny_lio_core/filter/scan_to_map_points.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/propagate_to_time.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::default_lio_params;
using tiny_lio_core::filter::LioParams;
using tiny_lio_core::filter::LioPipeline;
using tiny_lio_core::filter::ScanResult;
using tiny_lio_core::filter::ScanStatus;
using tiny_lio_core::filter::scan_to_map_points;
using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::OctoNode;
using tiny_lio_core::map::StoredPoint;
using tiny_lio_core::map::unpack_symmetric;
using tiny_lio_core::map::VoxelMap;
using tiny_lio_core::state::ImuSample;
using tiny_lio_core::state::State;

namespace {

constexpr unsigned kSeed = 101;  // fixed: the tests are deterministic

// Time layout. Every time is a multiple of 1/128 s (an exact double), so "the IMU reaches t_end exactly" is exact.
//   IMU sample k is stamped k / 128 s.
//   Scan n starts at 0.5 + 0.125 n and its last point is at offset 0.125, so it ends at t_end(n) = (80 + 16 n) / 128 s:
//   the IMU must reach sample index 80 + 16 n to cover scan n. Scans are contiguous (each starts where the last one ended).
constexpr double kImuRateHz          = 128.0;
constexpr double kScanDurationSecs   = 0.125;
constexpr double kFirstScanStartSecs = 0.5;
constexpr int    kImuSamplesPerScan  = 16;   // 0.125 s · 128 Hz
constexpr int    kFirstScanEndIndex  = 80;   // 0.625 s · 128 Hz

constexpr double kGravity = 9.81;  // [m/s²]

constexpr int kFirstScanPointsPerPlane = 3000;  // enough to fit planes in the 27 voxels of the scene
constexpr int kScanPointsPerPlane      = 300;

constexpr double kPoseVarianceOfTheWiringTests = 1e-4;  // [rad², m²]: a big P_0 pose block, so the pose term is not negligible

constexpr double kTol = 1e-12;

int end_index(int scan) { return kFirstScanEndIndex + kImuSamplesPerScan * scan; }
double imu_time(int k) { return k / kImuRateHz; }

// A scene seen from the LiDAR (which coincides with the IMU: identity extrinsics): the floor z = −0.5, and the walls
// x = 3.5 and y = 3.5, all at the middle of a 1 m voxel. `x_shift` moves the whole scene along x (a region the map has
// never seen). Exactly planar points, so the matches are exact in a robot at rest.
PointCloud make_scan(std::mt19937& rng, int scan_index, int per_plane, double x_shift = 0.0)
{
    std::uniform_real_distribution<double> in_patch(0.2, 2.8);
    std::uniform_real_distribution<double> in_height(-0.8, 1.8);
    std::uniform_real_distribution<double> in_time(0.0, kScanDurationSecs);

    PointCloud scan;
    scan.start_time_sec = kFirstScanStartSecs + kScanDurationSecs * scan_index;
    const auto add = [&](double x, double y, double z) {
        Point3D point;
        point.xyz             = Eigen::Vector3d(x_shift + x, y, z);
        point.offset_time_sec = in_time(rng);
        scan.points.push_back(point);
    };
    for (int i = 0; i < per_plane; ++i) {
        add(in_patch(rng), in_patch(rng), -0.5);
        add(3.5, in_patch(rng), in_height(rng));
        add(in_patch(rng), 3.5, in_height(rng));
    }
    scan.points.front().offset_time_sec = kScanDurationSecs;  // the scan ends EXACTLY at t_end(n)
    return scan;
}

// IMU samples first..last (inclusive), all the same measurement.
void feed_imu(LioPipeline& lio, int first, int last, const Eigen::Vector3d& accel, const Eigen::Vector3d& gyro = Eigen::Vector3d::Zero())
{
    for (int k = first; k <= last; ++k) {
        ImuSample sample;
        sample.timestamp_sec = imu_time(k);
        sample.accel         = accel;
        sample.gyro          = gyro;
        ASSERT_TRUE(lio.add_imu(sample)) << "sample " << k;
    }
}

const Eigen::Vector3d kLevelAccel(0.0, 0.0, kGravity);  // a level IMU at rest reads the reaction to gravity

constexpr double kStoredTolM = 1e-7;  // the map keeps the offsets of its points as floats (< 3e-8 m per coordinate)

// The stored copy of the map point at `position` (the leaf of that position holds the points inserted in it),
// back in the world frame, or nullopt.
std::optional<MapPoint> find_stored_point(const VoxelMap& map, const Eigen::Vector3d& position, double tolerance_m)
{
    const OctoNode* leaf = map.find_leaf(position);
    if (leaf == nullptr) {
        return std::nullopt;
    }
    for (const StoredPoint& stored : leaf->face.points) {
        MapPoint point;
        point.position        = leaf->center_W + stored.offset_center.cast<double>();
        point.covariance      = unpack_symmetric(stored.packed_cov.cast<double>());
        point.sensor_position = stored.sensor_position.cast<double>();
        if ((point.position - position).norm() < tolerance_m) {
            return point;
        }
    }
    return std::nullopt;
}

class LioPipelineTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        params_ = default_lio_params(Eigen::Isometry3d::Identity(), 1.0 / kImuRateHz);
        params_.scan_filter             = {};  // no preprocessing: the tests count points, those that need it set it
        params_.downsample_voxel_size_m = 0.0;
        rng_.seed(kSeed);
    }

    // P_0 with a pose block big enough for the pose term of the map covariances to dominate.
    void use_large_pose_variance()
    {
        params_.initial_covariance.topLeftCorner<6, 6>().diagonal().setConstant(kPoseVarianceOfTheWiringTests);
    }

    // A pipeline that has processed scan 0 (initialized) with a level IMU.
    LioPipeline initialized_pipeline()
    {
        LioPipeline lio(params_);
        feed_imu(lio, 0, kFirstScanEndIndex, kLevelAccel);
        const ScanResult result = lio.process_scan(make_scan(rng_, 0, kFirstScanPointsPerPlane));
        EXPECT_EQ(result.status, ScanStatus::Initialized);
        return lio;
    }

    LioParams    params_;
    std::mt19937 rng_;
};

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// The parameters

// The defaults are PV-LIO's, in our conventions (and our range limits), with a P_0 that the filter accepts.
TEST(LioParamsTest, TheDefaultsAreThePvLioValuesInOurConventions)
{
    constexpr double kImuPeriodSecs = 0.005;
    const LioParams  params         = default_lio_params(Eigen::Isometry3d::Identity(), kImuPeriodSecs);

    EXPECT_DOUBLE_EQ(params.scan_filter.min_range_m, 1.5);
    EXPECT_DOUBLE_EQ(params.scan_filter.max_range_m, 60.0);
    EXPECT_EQ(params.scan_filter.keep_every_n, 1);
    EXPECT_DOUBLE_EQ(params.downsample_voxel_size_m, 0.4);

    EXPECT_DOUBLE_EQ(params.iekf.linearization.sigmas.range_m, 0.04);
    EXPECT_NEAR(params.iekf.linearization.sigmas.bearing_rad, 0.1 * M_PI / 180.0, 1e-15);  // 0.1° in rad

    EXPECT_NEAR(params.map.min_beam_angle_rad, 2.0 * M_PI / 180.0, 1e-15);  // ours, 2° in rad

    // Q_c = Q_PV · Δt on the diagonal, and nothing off it.
    using tiny_lio_core::state::NoiseIdx;
    EXPECT_DOUBLE_EQ(params.noise_density_cov(NoiseIdx::NG, NoiseIdx::NG), 0.05 * kImuPeriodSecs);
    EXPECT_DOUBLE_EQ(params.noise_density_cov(NoiseIdx::NA + 1, NoiseIdx::NA + 1), 0.2 * kImuPeriodSecs);
    EXPECT_DOUBLE_EQ(params.noise_density_cov(NoiseIdx::NBG + 2, NoiseIdx::NBG + 2), 2.66e-4 * kImuPeriodSecs);
    EXPECT_DOUBLE_EQ(params.noise_density_cov(NoiseIdx::NBA, NoiseIdx::NBA), 4.3e-3 * kImuPeriodSecs);
    const tiny_lio_core::state::NoiseCov q_c      = params.noise_density_cov;
    const tiny_lio_core::state::NoiseCov diagonal = q_c.diagonal().asDiagonal();
    EXPECT_EQ(q_c, diagonal);

    // P_0: the PV-LIO blocks, with our small pose block; symmetric positive definite, as iekf_update requires.
    using Idx = State::Idx;
    const State::Cov& P0 = params.initial_covariance;
    EXPECT_DOUBLE_EQ(P0(Idx::R, Idx::R), 1e-6);
    EXPECT_DOUBLE_EQ(P0(Idx::P + 1, Idx::P + 1), 1e-6);
    EXPECT_DOUBLE_EQ(P0(Idx::V, Idx::V), 1.0);
    EXPECT_DOUBLE_EQ(P0(Idx::BG, Idx::BG), 1e-4);
    EXPECT_DOUBLE_EQ(P0(Idx::BA, Idx::BA), 1e-3);
    EXPECT_DOUBLE_EQ(P0(Idx::G + 2, Idx::G + 2), 1e-5);
    EXPECT_EQ(P0, P0.transpose());
    const Eigen::SelfAdjointEigenSolver<State::Cov> solver(P0);
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
}

// ---------------------------------------------------------------------------------------------------------------------
// Initialization (the first scan)

// The first scan, with the IMU covering its static window: the state comes from the IMU (level, so R = I and
// g = (0, 0, −9.81)), the covariance is exactly P_0, the state time is the end of the scan, and the scan seeds the map.
// There is no update, so the diagnostics of the update stay at zero.
TEST_F(LioPipelineTest, TheFirstScanInitializesTheStateAndSeedsTheMap)
{
    LioPipeline lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex, kLevelAccel);
    const PointCloud scan = make_scan(rng_, 0, kFirstScanPointsPerPlane);

    ASSERT_FALSE(lio.initialized());
    const ScanResult result = lio.process_scan(scan);

    EXPECT_EQ(result.status, ScanStatus::Initialized);
    EXPECT_EQ(result.time_sec, imu_time(kFirstScanEndIndex));
    EXPECT_TRUE(lio.initialized());
    EXPECT_EQ(lio.state_time_sec(), imu_time(kFirstScanEndIndex));
    EXPECT_LT((lio.state().R.rotation() - Eigen::Matrix3d::Identity()).norm(), kTol);
    EXPECT_EQ(lio.state().p, Eigen::Vector3d::Zero());
    EXPECT_EQ(lio.state().v, Eigen::Vector3d::Zero());
    EXPECT_LT((lio.state().g - Eigen::Vector3d(0.0, 0.0, -kGravity)).norm(), kTol);
    EXPECT_EQ(lio.covariance(), params_.initial_covariance);

    EXPECT_EQ(result.points_inserted, scan.points.size());
    EXPECT_GT(lio.map().num_voxels(), 0u);
    EXPECT_LT((result.state.R.rotation() - lio.state().R.rotation()).norm(), kTol);
    EXPECT_EQ(result.iterations, 0);
    EXPECT_EQ(result.matches, 0);
    EXPECT_FALSE(result.converged);
    EXPECT_FALSE(result.update_ok);
}

// The map rejects the planes made of range noise with the σ_r of the sensor model, whatever its own parameters say: two
// values could disagree.
TEST_F(LioPipelineTest, TheMapUsesTheRangeNoiseOfTheSensorModel)
{
    params_.iekf.linearization.sigmas.range_m = 0.07;
    params_.map.range_sigma_m                 = 0.5;
    const LioPipeline lio(params_);
    EXPECT_DOUBLE_EQ(lio.map().params().range_sigma_m, 0.07);
}

// The first map is built with the world positions of the scan and the pose uncertainty of P_0 (option B): every stored
// point has the covariance that scan_to_map_points gives for (x_0, P_0's pose block). With a big P_0 pose block the pose
// term dominates, so a map built without it, or with another covariance, differs a lot.
TEST_F(LioPipelineTest, TheFirstMapCarriesThePoseUncertaintyOfTheInitialCovariance)
{
    use_large_pose_variance();
    LioPipeline lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex, kLevelAccel);
    const PointCloud scan = make_scan(rng_, 0, kFirstScanPointsPerPlane);
    ASSERT_EQ(lio.process_scan(scan).status, ScanStatus::Initialized);

    const Eigen::Matrix<double, 6, 6> pose_covariance = params_.initial_covariance.topLeftCorner<6, 6>();
    std::vector<MapPoint>             expected;
    scan_to_map_points(lio.state(), pose_covariance, params_.I_T_L, scan, params_.iekf.linearization, expected);
    ASSERT_EQ(expected.size(), scan.points.size());

    int checked = 0;
    for (const MapPoint& want : expected) {
        const std::optional<MapPoint> stored = find_stored_point(lio.map(), want.position, kStoredTolM);
        ASSERT_TRUE(stored);
        const double scale = want.covariance.cwiseAbs().maxCoeff();
        EXPECT_LT((stored->covariance - want.covariance).cwiseAbs().maxCoeff(), 1e-6 * scale);
        ++checked;
    }
    EXPECT_EQ(checked, static_cast<int>(scan.points.size()));
}

// A tilted IMU defines a gravity-aligned world: the state's rotation is the tilt, g points down in the world, and the map
// is expressed in THAT world (not in the LiDAR frame): the world position of every scan point has a voxel in the map.
TEST_F(LioPipelineTest, ATiltedImuStartsAGravityAlignedWorldAndTheMapLivesInIt)
{
    const Eigen::Matrix3d R_tilt = (Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) * Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitX()))
                                           .toRotationMatrix();
    const Eigen::Vector3d tilted_accel = R_tilt.transpose() * Eigen::Vector3d(0.0, 0.0, kGravity);  // reaction to gravity

    LioPipeline lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex, tilted_accel);
    const PointCloud scan = make_scan(rng_, 0, kFirstScanPointsPerPlane);
    ASSERT_EQ(lio.process_scan(scan).status, ScanStatus::Initialized);

    EXPECT_LT((lio.state().R.rotation() - R_tilt).norm(), kTol);
    EXPECT_LT((lio.state().g - Eigen::Vector3d(0.0, 0.0, -kGravity)).norm(), kTol);

    int in_the_map = 0;
    for (const Point3D& point : scan.points) {
        if (lio.map().find_root(R_tilt * point.xyz) != nullptr) {
            ++in_the_map;
        }
    }
    EXPECT_EQ(in_the_map, static_cast<int>(scan.points.size()));
}

// Not enough IMU for the static window: nothing is initialized and the map is untouched. The IMU only reaches back 0.3 s
// from the end of scan 0, so the first scan whose window the queue covers is scan 2.
TEST_F(LioPipelineTest, WithoutEnoughImuHistoryTheFirstScansWaitUntilTheWindowIsCovered)
{
    LioPipeline lio(params_);

    // No IMU at all.
    EXPECT_EQ(lio.process_scan(make_scan(rng_, 0, kScanPointsPerPlane)).status, ScanStatus::WaitingForImu);
    EXPECT_FALSE(lio.initialized());
    EXPECT_EQ(lio.map().num_voxels(), 0u);

    // IMU from 0.3125 s (sample 40) to the end of scan 0: reaches back only 0.3125 s before t_end.
    feed_imu(lio, 40, end_index(2), kLevelAccel);
    EXPECT_EQ(lio.process_scan(make_scan(rng_, 0, kScanPointsPerPlane)).status, ScanStatus::WaitingForImu);
    EXPECT_EQ(lio.process_scan(make_scan(rng_, 1, kScanPointsPerPlane)).status, ScanStatus::WaitingForImu);  // window [0.25, 0.75] s
    EXPECT_FALSE(lio.initialized());
    EXPECT_EQ(lio.map().num_voxels(), 0u);
    EXPECT_EQ(lio.state_time_sec(), 0.0);

    // Scan 2 ends at 0.875 s: window [0.375, 0.875] s, covered by the queue (it starts at 0.3125 s).
    const ScanResult result = lio.process_scan(make_scan(rng_, 2, kFirstScanPointsPerPlane));
    EXPECT_EQ(result.status, ScanStatus::Initialized);
    EXPECT_EQ(lio.state_time_sec(), imu_time(end_index(2)));
}

// A window in which the robot is not at rest (|ā| = 12 m/s²) is rejected and nothing changes, but the same pipeline
// initializes with the first window that is good: the rejection is not final.
TEST_F(LioPipelineTest, AWindowThatIsNotAtRestIsRejectedAndALaterOneIsAccepted)
{
    constexpr double kBadGravity = 12.0;
    LioPipeline      lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex - 1, Eigen::Vector3d(0.0, 0.0, kBadGravity));
    feed_imu(lio, kFirstScanEndIndex, end_index(4), kLevelAccel);

    const ScanResult rejected = lio.process_scan(make_scan(rng_, 0, kFirstScanPointsPerPlane));  // window: 64 bad samples, 1 good
    EXPECT_EQ(rejected.status, ScanStatus::InitRejected);
    EXPECT_FALSE(lio.initialized());
    EXPECT_EQ(lio.map().num_voxels(), 0u);
    EXPECT_EQ(lio.state_time_sec(), 0.0);

    const ScanResult accepted = lio.process_scan(make_scan(rng_, 4, kFirstScanPointsPerPlane));  // window: samples 80..144, all good
    EXPECT_EQ(accepted.status, ScanStatus::Initialized);
    EXPECT_EQ(lio.state_time_sec(), imu_time(end_index(4)));
    EXPECT_LT((lio.state().g - Eigen::Vector3d(0.0, 0.0, -kGravity)).norm(), kTol);
}

// ---------------------------------------------------------------------------------------------------------------------
// Running

// A normal scan after the initialization: the state time moves to the end of the scan, every point matches the map the
// first scan built, the update converges, and the scan is inserted. A robot at rest does not move.
TEST_F(LioPipelineTest, AScanAfterTheInitializationIsPropagatedUpdatedAndInserted)
{
    LioPipeline lio = initialized_pipeline();
    const std::size_t voxels_before = lio.map().num_voxels();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const PointCloud scan = make_scan(rng_, 1, kScanPointsPerPlane);

    const ScanResult result = lio.process_scan(scan);

    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_EQ(result.time_sec, imu_time(end_index(1)));
    EXPECT_EQ(lio.state_time_sec(), imu_time(end_index(1)));
    EXPECT_EQ(result.matches, static_cast<int>(scan.points.size()));
    EXPECT_GE(result.iterations, 1);
    EXPECT_TRUE(result.converged);
    EXPECT_TRUE(result.update_ok);
    EXPECT_TRUE(result.deskew_ok);
    EXPECT_EQ(result.clamped_points, 0u);  // the scan starts where the state time is: all its points are inside the buffer
    EXPECT_EQ(result.points_inserted, scan.points.size());
    EXPECT_GE(lio.map().num_voxels(), voxels_before);

    EXPECT_LT(lio.state().p.norm(), 1e-6);
    EXPECT_LT(lio.state().v.norm(), 1e-6);
    EXPECT_LT((lio.state().R.rotation() - Eigen::Matrix3d::Identity()).norm(), 1e-6);
    EXPECT_LT((result.state.p - lio.state().p).norm(), kTol);  // the result is the committed state
}

// The insertion uses the UPDATED state and its UPDATED covariance (the posterior, much smaller than the prior in the pose
// block): each inserted point carries what scan_to_map_points gives for (state(), covariance() pose block). The robot
// is at rest, so deskewing is the identity and the raw scan stands in for the deskewed one.
TEST_F(LioPipelineTest, TheScanIsInsertedWithTheUpdatedStateAndItsPosteriorPoseCovariance)
{
    use_large_pose_variance();
    LioPipeline lio = initialized_pipeline();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const PointCloud scan = make_scan(rng_, 1, kScanPointsPerPlane);
    ASSERT_EQ(lio.process_scan(scan).status, ScanStatus::Updated);

    const Eigen::Matrix<double, 6, 6> posterior = lio.covariance().topLeftCorner<6, 6>();
    ASSERT_LT(posterior.cwiseAbs().maxCoeff(), 0.5 * kPoseVarianceOfTheWiringTests);  // premise: the update did reduce it

    std::vector<MapPoint> expected;
    scan_to_map_points(lio.state(), posterior, params_.I_T_L, scan, params_.iekf.linearization, expected);
    ASSERT_EQ(expected.size(), scan.points.size());

    int found = 0;
    for (const MapPoint& want : expected) {
        const std::optional<MapPoint> stored = find_stored_point(lio.map(), want.position, kStoredTolM);
        if (!stored) {
            continue;  // a point within rounding of a voxel border may be looked up in the neighbour voxel
        }
        ++found;
        const double scale = want.covariance.cwiseAbs().maxCoeff();
        EXPECT_LT((stored->covariance - want.covariance).cwiseAbs().maxCoeff(), 1e-6 * scale);
    }
    EXPECT_GE(found, static_cast<int>(0.99 * static_cast<double>(expected.size())));
}

// A scan in a region the map has never seen has no matches, and is still inserted: that is how the map grows. With no
// information the committed state AND covariance are the propagated prior, which is computed here independently with
// propagate_to_time from the state after the initialization (its covariance has grown with the IMU noise: not P_0).
TEST_F(LioPipelineTest, AScanOfUnexploredSpaceHasNoMatchesStillGrowsTheMapAndCommitsThePropagatedPrior)
{
    LioPipeline lio = initialized_pipeline();
    const std::size_t voxels_before = lio.map().num_voxels();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const PointCloud scan = make_scan(rng_, 1, kFirstScanPointsPerPlane, /*x_shift=*/10.0);

    std::deque<ImuSample> samples;
    for (int k = 0; k <= end_index(1); ++k) {
        ImuSample sample;
        sample.timestamp_sec = imu_time(k);
        sample.accel         = kLevelAccel;
        samples.push_back(sample);
    }
    std::deque<tiny_lio_core::state::Pose> buffer;
    const tiny_lio_core::state::PropagationResult prior = tiny_lio_core::state::propagate_to_time(
            lio.state(), lio.covariance(), lio.state_time_sec(), samples, imu_time(end_index(1)), params_.noise_density_cov, buffer);
    ASSERT_TRUE(prior.ok);

    const ScanResult result = lio.process_scan(scan);

    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_EQ(result.matches, 0);
    EXPECT_EQ(result.points_inserted, scan.points.size());
    EXPECT_GT(lio.map().num_voxels(), voxels_before);

    EXPECT_LT(lio.state().boxminus(prior.state).norm(), 1e-9);
    // Entry by entry, relative to the scale of its own row and column (the blocks span 1e-10 .. 1).
    const State::Cov& P = lio.covariance();
    for (int r = 0; r < State::DOF; ++r) {
        for (int c = 0; c < State::DOF; ++c) {
            const double scale = std::sqrt(prior.covariance(r, r) * prior.covariance(c, c));
            EXPECT_LT(std::abs(P(r, c) - prior.covariance(r, c)), 1e-6 * scale) << "entry " << r << "," << c;
        }
    }
    // Premise: the prior is not P_0 (the propagation really added uncertainty), so the check above has teeth.
    EXPECT_GT(prior.covariance(State::Idx::P, State::Idx::P), 10.0 * params_.initial_covariance(State::Idx::P, State::Idx::P));
}

// The update pulls the state to where the map says it is, and the scan is inserted with THAT pose. The IMU says the robot is at
// rest, but this scan sees the scene 5 cm closer along x (the walls are 5 cm nearer), i.e. the robot is 5 cm further along +x:
// the committed position is (0.05, 0, 0), because the matches are much more informative than the prior. The scan is then
// inserted at the committed pose, so its points on the wall x = 3.5 land ON the wall: the plane of the wall, fitted from the first
// scan and these points, stays at x = 3.5. (Inserted at the prior pose, the 300 points per plane would sit 5 cm off the wall and
// pull the fitted planes by millimetres.)
TEST_F(LioPipelineTest, TheUpdateMovesTheCommittedStateAndTheScanIsInsertedAtTheUpdatedPose)
{
    constexpr double kShiftM          = 0.05;
    constexpr double kMaxWallErrorM   = 5e-4;
    constexpr int    kNumWallProbes   = 200;
    LioPipeline lio = initialized_pipeline();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    PointCloud scan = make_scan(rng_, 1, kScanPointsPerPlane);
    for (Point3D& point : scan.points) {
        point.xyz.x() -= kShiftM;
    }

    const ScanResult result = lio.process_scan(scan);

    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_GT(result.matches, static_cast<int>(0.9 * static_cast<double>(scan.points.size())));
    EXPECT_NEAR(lio.state().p.x(), kShiftM, 5e-4);
    EXPECT_NEAR(lio.state().p.y(), 0.0, 5e-4);
    EXPECT_NEAR(lio.state().p.z(), 0.0, 5e-4);
    EXPECT_LT((result.state.p - lio.state().p).norm(), kTol);

    std::uniform_real_distribution<double> in_patch(0.2, 2.8);
    std::uniform_real_distribution<double> in_height(-0.8, 1.8);
    int    with_plane = 0;
    double worst_m    = 0.0;
    for (int i = 0; i < kNumWallProbes; ++i) {
        const Eigen::Vector3d on_the_wall(3.5, in_patch(rng_), in_height(rng_));
        const OctoNode*       leaf = lio.map().find_leaf(on_the_wall);
        if (leaf == nullptr || !leaf->face.has_plane()) {
            continue;
        }
        ++with_plane;
        worst_m = std::max(worst_m, std::abs(tiny_lio_core::map::signed_distance_to_plane(leaf->face.fit->plane, on_the_wall)));
    }
    EXPECT_GE(with_plane, kNumWallProbes / 2);  // premise: the wall is mapped
    EXPECT_LT(worst_m, kMaxWallErrorM);
}

// The caller's IEKF parameters reach the update: with no tolerance that can be met and two iterations allowed, the update
// runs exactly two iterations and does not converge (the defaults would converge in one or two).
TEST_F(LioPipelineTest, TheIekfParametersOfTheCallerAreUsed)
{
    params_.iekf.max_iterations         = 2;
    params_.iekf.rotation_tolerance_rad = 0.0;
    params_.iekf.position_tolerance_m   = 0.0;
    LioPipeline lio = initialized_pipeline();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);

    const ScanResult result = lio.process_scan(make_scan(rng_, 1, kScanPointsPerPlane));

    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_EQ(result.iterations, 2);
    EXPECT_FALSE(result.converged);
}

// A non-trivial LiDAR -> IMU extrinsic is used the same way when the map is built and when the next scan is matched
// against it: all the points of the second scan still match. (With identity extrinsics an inconsistency between the two
// places could not show.)
TEST_F(LioPipelineTest, NonTrivialExtrinsicsAreUsedConsistentlyForTheMapAndTheMatching)
{
    Eigen::Isometry3d I_T_L = Eigen::Isometry3d::Identity();
    I_T_L.linear()          = Eigen::AngleAxisd(0.4, Eigen::Vector3d(0.0, 1.0, 1.0).normalized()).toRotationMatrix();
    I_T_L.translation()     = Eigen::Vector3d(0.1, -0.05, 0.2);
    params_                 = default_lio_params(I_T_L, 1.0 / kImuRateHz);
    params_.scan_filter             = {};  // no preprocessing: the tests count points, those that need it set it
    params_.downsample_voxel_size_m = 0.0;

    LioPipeline lio = initialized_pipeline();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const PointCloud scan = make_scan(rng_, 1, kScanPointsPerPlane);

    const ScanResult result = lio.process_scan(scan);

    // Not exactly all points, and not exactly zero: the tilted planes cross the voxel faces, so some voxels hold two planes
    // (floor and wall) and the map accepts them as one plane with a normal variance up to 0.01 m² (PV-LIO's threshold):
    // a few points get no match or a residual of 1-3 cm. What this test needs is that an inconsistent extrinsic would
    // not match at all (every point would be metres off the map).
    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_GE(result.matches, static_cast<int>(0.98 * static_cast<double>(scan.points.size())));
    EXPECT_LT(lio.state().p.norm(), 5e-3);
}

// A robot at rest, many scans: it stays at the origin, every scan matches completely, and the covariance remains a
// covariance (symmetric, positive definite).
TEST_F(LioPipelineTest, ARobotAtRestStaysAtTheOriginOverManyScans)
{
    constexpr int kNumScans = 6;
    LioPipeline   lio = initialized_pipeline();
    for (int n = 1; n <= kNumScans; ++n) {
        feed_imu(lio, end_index(n - 1) + 1, end_index(n), kLevelAccel);
        const PointCloud scan   = make_scan(rng_, n, kScanPointsPerPlane);
        const ScanResult result = lio.process_scan(scan);

        ASSERT_EQ(result.status, ScanStatus::Updated) << "scan " << n;
        EXPECT_EQ(result.matches, static_cast<int>(scan.points.size())) << "scan " << n;
        EXPECT_TRUE(result.converged) << "scan " << n;
        EXPECT_LT(lio.state().p.norm(), 1e-4) << "scan " << n;
        EXPECT_LT((lio.state().R.rotation() - Eigen::Matrix3d::Identity()).norm(), 1e-4) << "scan " << n;
    }
    EXPECT_EQ(lio.state_time_sec(), imu_time(end_index(kNumScans)));

    const State::Cov& P = lio.covariance();
    EXPECT_LT((P - P.transpose()).cwiseAbs().maxCoeff(), kTol * P.cwiseAbs().maxCoeff());
    const Eigen::SelfAdjointEigenSolver<State::Cov> solver(0.5 * (P + P.transpose()));
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
}

// The IMU does not reach the end of the scan: WaitingForImu and the filter is exactly as it was (state, covariance, time,
// map). Offering the SAME scan again after the missing samples are added gives the same result as a pipeline that had all
// the samples from the start: the failed attempt left no trace.
TEST_F(LioPipelineTest, WaitingForImuLeavesNothingChangedAndTheRetryGivesTheSameResult)
{
    const PointCloud first = make_scan(rng_, 0, kFirstScanPointsPerPlane);
    const PointCloud next  = make_scan(rng_, 1, kScanPointsPerPlane);

    LioPipeline retried(params_);
    feed_imu(retried, 0, kFirstScanEndIndex, kLevelAccel);
    ASSERT_EQ(retried.process_scan(first).status, ScanStatus::Initialized);
    feed_imu(retried, kFirstScanEndIndex + 1, end_index(1) - 3, kLevelAccel);  // 3 samples short of the end of the scan

    const State       state_before   = retried.state();
    const State::Cov  cov_before     = retried.covariance();
    const double      time_before    = retried.state_time_sec();
    const std::size_t voxels_before  = retried.map().num_voxels();

    const ScanResult waiting = retried.process_scan(next);
    ASSERT_EQ(waiting.status, ScanStatus::WaitingForImu);
    EXPECT_EQ(retried.state().boxminus(state_before).norm(), 0.0);
    EXPECT_EQ(retried.covariance(), cov_before);
    EXPECT_EQ(retried.state_time_sec(), time_before);
    EXPECT_EQ(retried.map().num_voxels(), voxels_before);

    feed_imu(retried, end_index(1) - 2, end_index(1), kLevelAccel);
    const ScanResult retry = retried.process_scan(next);

    LioPipeline direct(params_);
    feed_imu(direct, 0, kFirstScanEndIndex, kLevelAccel);
    ASSERT_EQ(direct.process_scan(first).status, ScanStatus::Initialized);
    feed_imu(direct, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const ScanResult reference = direct.process_scan(next);

    ASSERT_EQ(retry.status, ScanStatus::Updated);
    ASSERT_EQ(reference.status, ScanStatus::Updated);
    EXPECT_LT(retry.state.boxminus(reference.state).norm(), kTol);
    EXPECT_LT((retried.covariance() - direct.covariance()).cwiseAbs().maxCoeff(), kTol);
    EXPECT_EQ(retry.matches, reference.matches);
    EXPECT_EQ(retried.state_time_sec(), direct.state_time_sec());
}

// A scan that starts before the state time (scans that overlap, or a late first update) has points older than the pose buffer:
// they are deskewed with the nearest pose and the result reports how many.
TEST_F(LioPipelineTest, PointsOlderThanTheStateTimeAreReportedAsClamped)
{
    constexpr double kOverlapSecs = 0.05;
    LioPipeline lio = initialized_pipeline();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);

    PointCloud scan = make_scan(rng_, 1, kScanPointsPerPlane);
    scan.start_time_sec = imu_time(kFirstScanEndIndex) - kOverlapSecs;  // starts 0.05 s BEFORE the state time

    std::size_t expected_clamped = 0;
    for (const Point3D& point : scan.points) {
        if (scan.start_time_sec + point.offset_time_sec < imu_time(kFirstScanEndIndex)) {
            ++expected_clamped;
        }
    }
    ASSERT_GT(expected_clamped, 0u);  // premise
    // The scan ends at the state time + 0.075 s, covered by the IMU fed above (up to state time + 0.125 s).

    const ScanResult result = lio.process_scan(scan);

    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_EQ(result.clamped_points, expected_clamped);
}

// A scan that ends exactly at the state time is a zero-length interval, not an error: it is processed (nothing moves),
// and it is reported as not deskewed (a buffer with one pose has no motion to undo).
TEST_F(LioPipelineTest, AScanEndingAtTheStateTimeIsAZeroLengthInterval)
{
    LioPipeline      lio = initialized_pipeline();
    const PointCloud same_end = make_scan(rng_, 0, kScanPointsPerPlane);  // ends at the state time

    const ScanResult result = lio.process_scan(same_end);

    EXPECT_EQ(result.status, ScanStatus::Updated);
    EXPECT_FALSE(result.deskew_ok);
    EXPECT_EQ(lio.state_time_sec(), imu_time(kFirstScanEndIndex));
    EXPECT_LT(lio.state().p.norm(), 1e-6);
}

// ---------------------------------------------------------------------------------------------------------------------
// Invalid input

// A scan that cannot be used is rejected without touching anything, before and after the initialization.
TEST_F(LioPipelineTest, InvalidScansAreRejectedBeforeAndAfterTheInitialization)
{
    PointCloud empty;
    empty.start_time_sec = kFirstScanStartSecs;

    PointCloud nan_start = make_scan(rng_, 0, kScanPointsPerPlane);
    nan_start.start_time_sec = std::numeric_limits<double>::quiet_NaN();

    PointCloud nan_offset = make_scan(rng_, 0, kScanPointsPerPlane);
    nan_offset.points[7].offset_time_sec = std::numeric_limits<double>::quiet_NaN();

    PointCloud inf_offset = make_scan(rng_, 0, kScanPointsPerPlane);
    inf_offset.points[3].offset_time_sec = std::numeric_limits<double>::infinity();

    LioPipeline lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex, kLevelAccel);
    for (const PointCloud* bad : {&empty, &nan_start, &nan_offset, &inf_offset}) {
        EXPECT_EQ(lio.process_scan(*bad).status, ScanStatus::InvalidScan);
    }
    EXPECT_FALSE(lio.initialized());
    EXPECT_EQ(lio.map().num_voxels(), 0u);

    // ... the pipeline is fine afterwards.
    ASSERT_EQ(lio.process_scan(make_scan(rng_, 0, kFirstScanPointsPerPlane)).status, ScanStatus::Initialized);
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const State       state_before  = lio.state();
    const std::size_t voxels_before = lio.map().num_voxels();
    for (const PointCloud* bad : {&empty, &nan_start, &nan_offset, &inf_offset}) {
        EXPECT_EQ(lio.process_scan(*bad).status, ScanStatus::InvalidScan);
    }
    EXPECT_EQ(lio.state().boxminus(state_before).norm(), 0.0);
    EXPECT_EQ(lio.map().num_voxels(), voxels_before);
}

// A scan that ends before the state time (an old scan arriving late): rejected, the filter does not go back, and the next
// scan in order is processed normally.
TEST_F(LioPipelineTest, AScanThatEndsBeforeTheStateTimeIsRejected)
{
    LioPipeline lio = initialized_pipeline();
    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);

    PointCloud old_scan = make_scan(rng_, 0, kScanPointsPerPlane);
    old_scan.start_time_sec -= kScanDurationSecs;  // ends 0.125 s before the state time

    const State       state_before  = lio.state();
    const std::size_t voxels_before = lio.map().num_voxels();
    EXPECT_EQ(lio.process_scan(old_scan).status, ScanStatus::InvalidScan);
    EXPECT_EQ(lio.state().boxminus(state_before).norm(), 0.0);
    EXPECT_EQ(lio.state_time_sec(), imu_time(kFirstScanEndIndex));
    EXPECT_EQ(lio.map().num_voxels(), voxels_before);

    EXPECT_EQ(lio.process_scan(make_scan(rng_, 1, kScanPointsPerPlane)).status, ScanStatus::Updated);
}

// add_imu: only strictly increasing, finite samples are queued. A rejected sample must not reach the filter: here a NaN
// sample, a repeated timestamp and an old one are offered in the middle of the static window, and the initialization
// is exactly the one of a clean stream (one NaN in the sum would have made the window mean NaN and the window rejected).
TEST_F(LioPipelineTest, ImuSamplesThatAreNotIncreasingOrNotFiniteAreDropped)
{
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();
    LioPipeline      lio(params_);

    const auto sample = [](double time_sec, const Eigen::Vector3d& accel, const Eigen::Vector3d& gyro) {
        ImuSample s;
        s.timestamp_sec = time_sec;
        s.accel         = accel;
        s.gyro          = gyro;
        return s;
    };
    const Eigen::Vector3d zero = Eigen::Vector3d::Zero();

    feed_imu(lio, 0, 40, kLevelAccel);
    EXPECT_FALSE(lio.add_imu(sample(imu_time(40), kLevelAccel, zero)));        // same timestamp as the last one
    EXPECT_FALSE(lio.add_imu(sample(imu_time(39), kLevelAccel, zero)));        // older
    EXPECT_FALSE(lio.add_imu(sample(imu_time(41), Eigen::Vector3d(kNaN, 0.0, kGravity), zero)));  // NaN accel
    EXPECT_FALSE(lio.add_imu(sample(imu_time(41), kLevelAccel, Eigen::Vector3d(0.0, kInf, 0.0)))); // inf gyro
    EXPECT_FALSE(lio.add_imu(sample(kNaN, kLevelAccel, zero)));                // NaN timestamp
    EXPECT_FALSE(lio.add_imu(sample(kInf, kLevelAccel, zero)));                // inf timestamp
    EXPECT_TRUE(lio.add_imu(sample(imu_time(41), kLevelAccel, zero)));         // the same slot is still free
    feed_imu(lio, 42, kFirstScanEndIndex, kLevelAccel);

    const ScanResult result = lio.process_scan(make_scan(rng_, 0, kFirstScanPointsPerPlane));
    EXPECT_EQ(result.status, ScanStatus::Initialized);
    EXPECT_LT((lio.state().g - Eigen::Vector3d(0.0, 0.0, -kGravity)).norm(), kTol);
    EXPECT_TRUE(lio.state().bg.allFinite());
}

// ---------------------------------------------------------------------------------------------------------------------
// Preprocessing

// Range filter before deskewing, voxel downsampling after it: each stage only shrinks the scan, the update and the map
// see the downsampled points, and the accessors expose both clouds.
TEST_F(LioPipelineTest, PreprocessingFiltersTheRawScanAndDownsamplesTheDeskewedOne)
{
    constexpr double kBlindM = 1.0;
    // Well below the 1 m map voxel: a plane crossing a map voxel must keep >= kMinPointsForPlaneFit (5) points in it, or
    // the map never fits a plane (0.5 m leaves at most ~4). PV-LIO uses 0.4 m with 1 m voxels.
    constexpr double kVoxelM = 0.25;
    params_.scan_filter.min_range_m = kBlindM;
    params_.downsample_voxel_size_m = kVoxelM;

    LioPipeline lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex, kLevelAccel);
    const PointCloud first = make_scan(rng_, 0, kFirstScanPointsPerPlane);
    const ScanResult init  = lio.process_scan(first);

    ASSERT_EQ(init.status, ScanStatus::Initialized);
    EXPECT_EQ(init.points_raw, first.points.size());
    EXPECT_LT(init.points_filtered, init.points_raw);          // the floor near the sensor is inside the blind zone
    EXPECT_LT(init.points_downsampled, init.points_filtered);  // 3000 points per plane in a few hundred voxels
    EXPECT_EQ(init.points_inserted, init.points_downsampled);
    EXPECT_EQ(lio.deskewed_scan().points.size(), init.points_filtered);
    EXPECT_EQ(lio.downsampled_scan().points.size(), init.points_downsampled);
    for (const Point3D& point : lio.downsampled_scan().points) {
        EXPECT_GE(point.xyz.norm(), kBlindM);
    }

    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const ScanResult result = lio.process_scan(make_scan(rng_, 1, kScanPointsPerPlane));

    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_LT(result.points_downsampled, result.points_filtered);
    EXPECT_GT(result.matches, 0);
    EXPECT_LE(result.matches, static_cast<int>(result.points_downsampled));  // the update used the downsampled scan
    EXPECT_EQ(result.points_inserted, result.points_downsampled);
    EXPECT_TRUE(result.converged);
    EXPECT_LT(lio.state().p.norm(), 1e-6);
}

// t_end is the latest time of the points that SURVIVE the filter: it is the reference time of the deskewing of that
// cloud, so the propagation must end there too.
TEST_F(LioPipelineTest, TheEndTimeIsTakenAfterTheRangeFilter)
{
    params_.scan_filter.min_range_m = 1.0;
    LioPipeline lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex, kLevelAccel);
    ASSERT_EQ(lio.process_scan(make_scan(rng_, 0, kFirstScanPointsPerPlane)).status, ScanStatus::Initialized);

    PointCloud scan = make_scan(rng_, 1, kScanPointsPerPlane);
    scan.points.front().xyz = Eigen::Vector3d(0.3, 0.0, 0.0);  // the LAST point (offset = duration) is in the blind zone
    double max_surviving_offset = 0.0;
    for (std::size_t i = 1; i < scan.points.size(); ++i) {
        if (scan.points[i].xyz.norm() >= 1.0) {
            max_surviving_offset = std::max(max_surviving_offset, scan.points[i].offset_time_sec);
        }
    }
    ASSERT_LT(max_surviving_offset, kScanDurationSecs);

    feed_imu(lio, kFirstScanEndIndex + 1, end_index(1), kLevelAccel);
    const ScanResult result = lio.process_scan(scan);

    ASSERT_EQ(result.status, ScanStatus::Updated);
    EXPECT_DOUBLE_EQ(result.time_sec, scan.start_time_sec + max_surviving_offset);
    EXPECT_DOUBLE_EQ(lio.state_time_sec(), result.time_sec);
    EXPECT_EQ(result.clamped_points, 0u);
}

// A scan that loses every point in the filter is invalid, and does not touch the filter.
TEST_F(LioPipelineTest, AScanWithNothingLeftAfterTheFilterIsInvalid)
{
    params_.scan_filter.max_range_m = 0.5;  // every point of the scene is farther
    LioPipeline lio(params_);
    feed_imu(lio, 0, kFirstScanEndIndex, kLevelAccel);
    const ScanResult result = lio.process_scan(make_scan(rng_, 0, kScanPointsPerPlane));
    EXPECT_EQ(result.status, ScanStatus::InvalidScan);
    EXPECT_EQ(result.points_filtered, 0u);
    EXPECT_FALSE(lio.initialized());
}
