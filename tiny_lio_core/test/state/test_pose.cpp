#include <gtest/gtest.h>

#include <cmath>

#include "tiny_lio_core/state/pose.hpp"

using tiny_lio_core::state::interpolate_pose;
using tiny_lio_core::state::Pose;

namespace {

constexpr double kTol = 1e-12;

// Constant-rate trajectory: R(t) = Exp(ω t), p(t) = p0 + v t.
// Because the rate is constant, the exact pose at ANY time is known in closed form, which is what
// the interpolation must reproduce (for the rotation, this holds as long as ω Δt < π).
const Eigen::Vector3d kOmega_rad_s = Eigen::Vector3d(0.3, -0.5, 0.8); // |ω| ≈ 1.0 rad/s
const Eigen::Vector3d kP0_m        = Eigen::Vector3d(1.0, -2.0, 0.5);
const Eigen::Vector3d kVelocity_ms = Eigen::Vector3d(2.0, 0.0, -1.0);

Pose closed_form_pose(double time_sec)
{
    Pose pose;
    pose.time_sec = time_sec;
    pose.p        = kP0_m + kVelocity_ms * time_sec;
    pose.R        = manif::SO3Tangentd(kOmega_rad_s * time_sec).exp();
    return pose;
}

// Rotation error as an angle [rad]: |Log(R_aᵀ R_b)|. Zero if and only if the rotations are equal.
double rotation_error_rad(const manif::SO3d& R_a, const manif::SO3d& R_b)
{
    return R_b.rminus(R_a).coeffs().norm();
}

} // namespace

// s = 0 and s = 1 must give back the two input poses, INCLUDING the timestamp.
// Catches the two classic mistakes: a swapped s / (1 − s), and a wrong time_sec in the result.
TEST(PoseTest, EndpointsReturnTheInputPoses)
{
    const Pose pose_a = closed_form_pose(1.0);
    const Pose pose_b = closed_form_pose(3.0);

    const std::optional<Pose> at_a = interpolate_pose(pose_a, pose_b, pose_a.time_sec);
    const std::optional<Pose> at_b = interpolate_pose(pose_a, pose_b, pose_b.time_sec);

    ASSERT_TRUE(at_a.has_value());
    ASSERT_TRUE(at_b.has_value());

    EXPECT_DOUBLE_EQ(at_a->time_sec, pose_a.time_sec);
    EXPECT_LT((at_a->p - pose_a.p).norm(), kTol);
    EXPECT_LT(rotation_error_rad(at_a->R, pose_a.R), kTol);

    EXPECT_DOUBLE_EQ(at_b->time_sec, pose_b.time_sec);
    EXPECT_LT((at_b->p - pose_b.p).norm(), kTol);
    EXPECT_LT(rotation_error_rad(at_b->R, pose_b.R), kTol);
}

// Interpolating between two points of a constant-rate trajectory must reproduce the trajectory
// at every time in between (not only the midpoint), against the closed form. The query times are
// not symmetric, so a mistake in s shows up. The timestamp of the result is checked too.
TEST(PoseTest, InteriorQueriesMatchConstantRateClosedForm)
{
    const Pose pose_a = closed_form_pose(1.0);
    const Pose pose_b = closed_form_pose(3.0); // ω Δt = 2 rad < π

    for (const double query_time_sec : {1.2, 1.5, 2.0, 2.7, 2.99}) {
        const std::optional<Pose> interpolated = interpolate_pose(pose_a, pose_b, query_time_sec);
        const Pose                expected     = closed_form_pose(query_time_sec);

        ASSERT_TRUE(interpolated.has_value());
        EXPECT_DOUBLE_EQ(interpolated->time_sec, query_time_sec);
        EXPECT_LT((interpolated->p - expected.p).norm(), kTol);
        EXPECT_LT(rotation_error_rad(interpolated->R, expected.R), kTol);
    }
}

// The rotation must follow the geodesic (rotation vector scaled by s), not a linear blend of
// matrix entries. Two checks that a linear blend would fail:
//   - the result is a valid rotation (RᵀR = I, det = 1),
//   - a half-turn-ish rotation (≈ 3 rad about one axis) interpolated at s = 0.5 is ≈ 1.5 rad.
TEST(PoseTest, RotationFollowsTheGeodesic)
{
    Pose pose_a; // identity at t = 0
    Pose pose_b;
    pose_b.time_sec = 1.0;
    pose_b.R        = manif::SO3Tangentd(Eigen::Vector3d(0.0, 0.0, 3.0)).exp(); // 3 rad about z

    const std::optional<Pose> middle = interpolate_pose(pose_a, pose_b, 0.5);
    ASSERT_TRUE(middle.has_value());

    const Eigen::Matrix3d rotation = middle->R.rotation();
    EXPECT_LT((rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm(), kTol);
    EXPECT_NEAR(rotation.determinant(), 1.0, kTol);

    EXPECT_LT((middle->R.log().coeffs() - Eigen::Vector3d(0.0, 0.0, 1.5)).norm(), kTol);
}

// No extrapolation: a query outside [t_a, t_b] must be rejected, just inside must be accepted.
TEST(PoseTest, QueriesOutsideTheRangeAreRejected)
{
    const Pose pose_a = closed_form_pose(1.0);
    const Pose pose_b = closed_form_pose(3.0);

    EXPECT_FALSE(interpolate_pose(pose_a, pose_b, 0.999).has_value());
    EXPECT_FALSE(interpolate_pose(pose_a, pose_b, 3.001).has_value());

    EXPECT_TRUE(interpolate_pose(pose_a, pose_b, 1.001).has_value());
    EXPECT_TRUE(interpolate_pose(pose_a, pose_b, 2.999).has_value());
}

// Two poses with the same timestamp have no valid s (division by zero): always rejected, even
// when the query equals that timestamp.
TEST(PoseTest, EqualTimestampsAreRejected)
{
    const Pose pose_a = closed_form_pose(2.0);
    const Pose pose_b = closed_form_pose(2.0);

    EXPECT_FALSE(interpolate_pose(pose_a, pose_b, 2.0).has_value());
    EXPECT_FALSE(interpolate_pose(pose_a, pose_b, 2.5).has_value());
}
