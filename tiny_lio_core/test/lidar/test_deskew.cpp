#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <deque>

#include "tiny_lio_core/lidar/deskew.hpp"

using tiny_lio_core::lidar::deskew_point;
using tiny_lio_core::lidar::deskew_pointcloud;
using tiny_lio_core::lidar::DeskewResult;
using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_core::state::Pose;
using tiny_lio_core::state::to_isometry;

namespace {

constexpr double kTol = 1e-9;

// Constant-rate IMU trajectory in the world: R(t) = Exp(ω t), p(t) = p0 + v t. Fast on purpose
// (~3 rad/s, 5 m/s) so that skipping the deskew gives an obvious error. Interpolating this
// trajectory is exact (constant rate), so the deskewed points can be compared with a closed form.
const Eigen::Vector3d kOmega_rad_s = Eigen::Vector3d(0.9, -1.5, 2.4);
const Eigen::Vector3d kP0_m        = Eigen::Vector3d(1.0, -2.0, 0.5);
const Eigen::Vector3d kVelocity_ms = Eigen::Vector3d(5.0, 0.0, -2.0);

constexpr double kScanStartSec = 10.0; // not 0: absolute times must work
constexpr double kScanLengthSec = 0.1; // 10 Hz scan

Pose closed_form_pose(double time_sec)
{
    Pose pose;
    pose.time_sec = time_sec;
    pose.p        = kP0_m + kVelocity_ms * time_sec;
    pose.R        = manif::SO3Tangentd(kOmega_rad_s * time_sec).exp();
    return pose;
}

// Poses every 5 ms (200 Hz IMU) from `first_sec` to `last_sec`.
std::deque<Pose> make_pose_buffer(double first_sec, double last_sec)
{
    constexpr double kImuPeriodSec = 5e-3;
    std::deque<Pose> buffer;
    const int        num_poses = static_cast<int>(std::lround((last_sec - first_sec) / kImuPeriodSec)) + 1;
    for (int k = 0; k < num_poses; ++k)
        buffer.push_back(closed_form_pose(first_sec + kImuPeriodSec * k));
    return buffer;
}

// A non-trivial LiDAR mounting pose I_T_L (rotated and offset from the IMU), so that a mistake in
// the extrinsics (or in the lever-arm term) cannot cancel by luck.
Eigen::Isometry3d lidar_mounting_I_T_L()
{
    Eigen::Isometry3d I_T_L = Eigen::Isometry3d::Identity();
    I_T_L.linear()          = manif::SO3Tangentd(Eigen::Vector3d(0.2, -0.1, 0.3)).exp().rotation();
    I_T_L.translation()     = Eigen::Vector3d(0.1, -0.05, 0.2);
    return I_T_L;
}

} // namespace

// If the pose at t_i IS the reference pose, nothing moved: the point must come back unchanged,
// for any extrinsics. This checks that L_T_I, I_ref_T_W, W_T_I_i and I_T_L cancel in the chain.
TEST(DeskewPointTest, NoMotionLeavesThePointUnchanged)
{
    const Pose              pose      = closed_form_pose(kScanStartSec);
    const Eigen::Isometry3d I_ref_T_W = to_isometry(pose).inverse();
    const Eigen::Isometry3d L_T_I     = lidar_mounting_I_T_L().inverse();
    const Eigen::Vector3d   point(3.0, -1.0, 2.0);

    EXPECT_LT((deskew_point(point, pose, I_ref_T_W, L_T_I) - point).norm(), kTol);
}

// Hand-computed, pure translation, identity extrinsics: the sensor was 1 m ahead (in x) of the
// reference when it saw the point, so in the reference frame the point is 1 m further in x.
//   p_ref = p + R_refᵀ (p_i − p_ref) = p + (1, 0, 0)
TEST(DeskewPointTest, PureTranslationShiftsThePointByTheRelativePosition)
{
    const Pose reference; // identity at the origin
    Pose       pose_t_i;
    pose_t_i.p = Eigen::Vector3d(1.0, 0.0, 0.0);

    const Eigen::Vector3d point(2.0, 3.0, 4.0);
    const Eigen::Vector3d deskewed = deskew_point(
            point, pose_t_i, to_isometry(reference).inverse(), Eigen::Isometry3d::Identity());

    EXPECT_LT((deskewed - Eigen::Vector3d(3.0, 3.0, 4.0)).norm(), kTol);
}

// Hand-computed, lever arm: reference = identity at the origin; at t_i the IMU is at the same
// position but turned 90° about z. The LiDAR is mounted 1 m ahead of the IMU (I_t_L = (1, 0, 0)),
// and sees a point exactly at its own origin.
//   IMU frame    : I_T_L · 0           = (1, 0, 0)
//   world / ref  : R_z(90°) · (1, 0, 0) = (0, 1, 0)
//   LiDAR at ref : (0, 1, 0) − (1, 0, 0) = (−1, 1, 0)
// A solution that ignores the extrinsics would give (0, 0, 0) instead.
TEST(DeskewPointTest, RotationWithLeverArmMatchesHandComputation)
{
    const Pose reference;
    Pose       pose_t_i;
    pose_t_i.R = manif::SO3Tangentd(Eigen::Vector3d(0.0, 0.0, M_PI / 2.0)).exp();

    Eigen::Isometry3d I_T_L = Eigen::Isometry3d::Identity();
    I_T_L.translation()     = Eigen::Vector3d(1.0, 0.0, 0.0);

    const Eigen::Vector3d deskewed
            = deskew_point(Eigen::Vector3d::Zero(), pose_t_i, to_isometry(reference).inverse(), I_T_L.inverse());

    EXPECT_LT((deskewed - Eigen::Vector3d(-1.0, 1.0, 0.0)).norm(), kTol);
}

// The plane test, on a whole scan. Static world points on the plane z = 2 are "measured" by a
// moving, rotating sensor, each at its own time (and the points are NOT in time order). Each
// measured point is built from the EXACT trajectory; the deskew only sees the 200 Hz pose buffer.
// After deskewing:
//   - every point equals the same world point seen from the reference pose (closed form), and
//   - mapped back into the world with the reference pose, all points are on z = 2 again.
TEST(DeskewPointCloudTest, StaticPlaneIsRecoveredFromAMovingSensor)
{
    constexpr int    kNumPoints = 200;
    constexpr double kPlaneZ_m  = 2.0;

    const Eigen::Isometry3d I_T_L = lidar_mounting_I_T_L();
    const Eigen::Isometry3d L_T_I = I_T_L.inverse();

    PointCloud input;
    input.start_time_sec = kScanStartSec;

    std::vector<Eigen::Vector3d> world_points;
    for (int k = 0; k < kNumPoints; ++k) {
        const Eigen::Vector3d world_point(-3.0 + 0.3 * (k % 20), -3.0 + 0.3 * (k / 20), kPlaneZ_m);

        // 37 is coprime with 200, so this visits every offset once, in a scrambled order.
        const double offset_time_sec = kScanLengthSec * ((k * 37) % kNumPoints) / (kNumPoints - 1.0);

        // What the sensor really saw: world -> IMU at its own time -> LiDAR.
        const Eigen::Isometry3d I_T_W_i = to_isometry(closed_form_pose(kScanStartSec + offset_time_sec)).inverse();

        Point3D point;
        point.xyz             = L_T_I * I_T_W_i * world_point;
        point.offset_time_sec = offset_time_sec;
        input.points.push_back(point);
        world_points.push_back(world_point);
    }

    const double max_offset_time_sec = kScanLengthSec; // reached by the point with (k*37) % 200 == 199
    const double t_ref_sec           = kScanStartSec + max_offset_time_sec;

    const std::deque<Pose> buffer = make_pose_buffer(kScanStartSec - 0.1, kScanStartSec + 0.3);

    PointCloud   output;
    DeskewResult result = deskew_pointcloud(input, buffer, L_T_I, output);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.num_clamped_points, 0u);
    EXPECT_EQ(result.num_untouched_points, 0u);
    ASSERT_EQ(output.points.size(), input.points.size());
    EXPECT_NEAR(output.start_time_sec, t_ref_sec, kTol);

    const Eigen::Isometry3d I_ref_T_W = to_isometry(closed_form_pose(t_ref_sec)).inverse();
    const Eigen::Isometry3d W_T_I_ref = I_ref_T_W.inverse();

    double largest_skew_without_deskew_m = 0.0;
    for (int k = 0; k < kNumPoints; ++k) {
        const Eigen::Vector3d expected = L_T_I * I_ref_T_W * world_points[k];

        EXPECT_LT((output.points[k].xyz - expected).norm(), kTol) << "point " << k;
        EXPECT_DOUBLE_EQ(output.points[k].offset_time_sec, 0.0);

        // Back to the world with the reference pose: the points must be on the plane again.
        const Eigen::Vector3d back_in_world = W_T_I_ref * I_T_L * output.points[k].xyz;
        EXPECT_NEAR(back_in_world.z(), kPlaneZ_m, kTol) << "point " << k;

        largest_skew_without_deskew_m
                = std::max(largest_skew_without_deskew_m, (input.points[k].xyz - expected).norm());
    }

    // The test is only meaningful if the motion distorts the raw scan noticeably.
    EXPECT_GT(largest_skew_without_deskew_m, 0.1);
}

// Points whose time lies outside the buffer are clamped to the nearest pose and counted. Buffer:
// [10.0, 10.05]. The scan reaches 10.1, so the reference time (10.1) and the second point are both
// clamped to the last pose (10.05): that point IS at the reference, so it comes back unchanged.
TEST(DeskewPointCloudTest, TimesOutsideTheBufferAreClampedAndCounted)
{
    const std::deque<Pose> buffer = make_pose_buffer(kScanStartSec, kScanStartSec + 0.05);

    PointCloud input;
    input.start_time_sec = kScanStartSec;
    input.points.push_back(Point3D{Eigen::Vector3d(1.0, 2.0, 3.0), 0.0});
    input.points.push_back(Point3D{Eigen::Vector3d(4.0, 5.0, 6.0), kScanLengthSec});

    PointCloud   output;
    DeskewResult result = deskew_pointcloud(input, buffer, lidar_mounting_I_T_L().inverse(), output);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.num_clamped_points, 1u);
    EXPECT_EQ(result.num_untouched_points, 0u);
    EXPECT_NEAR(output.start_time_sec, kScanStartSec + 0.05, kTol);
    EXPECT_LT((output.points[1].xyz - input.points[1].xyz).norm(), kTol);
}

// With fewer than two poses nothing can be interpolated: report failure and hand the scan back as is.
TEST(DeskewPointCloudTest, UnusableBufferReturnsTheInputUnchanged)
{
    PointCloud input;
    input.start_time_sec = kScanStartSec;
    input.points.push_back(Point3D{Eigen::Vector3d(1.0, 2.0, 3.0), 0.02});

    PointCloud output;

    const std::deque<Pose> empty_buffer;
    DeskewResult           result = deskew_pointcloud(input, empty_buffer, Eigen::Isometry3d::Identity(), output);
    EXPECT_FALSE(result.success);

    const std::deque<Pose> single_pose_buffer{closed_form_pose(kScanStartSec)};
    result = deskew_pointcloud(input, single_pose_buffer, Eigen::Isometry3d::Identity(), output);
    EXPECT_FALSE(result.success);

    ASSERT_EQ(output.points.size(), 1u);
    EXPECT_LT((output.points[0].xyz - input.points[0].xyz).norm(), kTol);
    EXPECT_DOUBLE_EQ(output.start_time_sec, input.start_time_sec);
}

// An empty scan is not an error: the output is empty too.
TEST(DeskewPointCloudTest, EmptyCloudGivesEmptyCloud)
{
    PointCloud input;
    PointCloud output;
    output.points.push_back(Point3D{}); // stale content from a previous scan must be removed

    const DeskewResult result = deskew_pointcloud(
            input, make_pose_buffer(kScanStartSec, kScanStartSec + 0.1), Eigen::Isometry3d::Identity(), output);

    EXPECT_TRUE(result.success);
    EXPECT_TRUE(output.points.empty());
}
