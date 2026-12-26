#include <gtest/gtest.h>

#include <cmath>

#include "tiny_lio_ros/msg_conversion.hpp"

using tiny_lio_core::state::State;
using tiny_lio_ros::make_odometry;
using tiny_lio_ros::make_transform;
using tiny_lio_ros::pose_jacobian_ros;
using tiny_lio_ros::RosJacobian;
using tiny_lio_ros::to_ros_time;
using tiny_lio_ros::to_seconds;
using tiny_lio_ros::twist_jacobian_ros;

namespace {

constexpr double kStep   = 1e-6; // central-difference step on the error state
constexpr double kJacTol = 1e-6;

State test_state()
{
    State x;
    x.R  = manif::SO3d(0.3, -0.5, 1.2);
    x.p  = Eigen::Vector3d(1.0, -2.0, 0.5);
    x.v  = Eigen::Vector3d(1.5, 0.3, -0.2);
    x.bg = Eigen::Vector3d(0.01, -0.02, 0.03);
    x.ba = Eigen::Vector3d(0.1, 0.0, -0.1);
    return x;
}

const Eigen::Vector3d kGyroMeasured(0.2, -0.1, 0.4); // ω_m [rad/s]

// The quantities nav_msgs publishes, as functions of the state, to differentiate numerically. The rotation is compared
// with the LEFT difference (the error about the fixed world axes), as pose_jacobian_ros claims.
Eigen::Matrix<double, 6, 1> pose_error(const State& x, const State& nominal)
{
    Eigen::Matrix<double, 6, 1> e;
    e.head<3>() = x.p - nominal.p;
    e.tail<3>() = (x.R * nominal.R.inverse()).log().coeffs();
    return e;
}

Eigen::Matrix<double, 6, 1> twist(const State& x)
{
    Eigen::Matrix<double, 6, 1> t;
    t.head<3>() = x.R.rotation().transpose() * x.v;
    t.tail<3>() = kGyroMeasured - x.bg;
    return t;
}

template <typename F>
RosJacobian numerical_jacobian(const State& x, F f)
{
    RosJacobian J;
    for (int i = 0; i < State::DOF; ++i) {
        State::Tangent dx = State::Tangent::Zero();
        dx(i)             = kStep;
        J.col(i)          = (f(x.boxplus(dx)) - f(x.boxplus(-dx))) / (2.0 * kStep);
    }
    return J;
}

} // namespace

TEST(TimeConversionTest, RoundTrip)
{
    for (const double t : {0.0, 1.5, 1700000000.123456, 42.999999999}) {
        EXPECT_NEAR(to_seconds(to_ros_time(t)), t, 1e-6) << t;
        EXPECT_LT(to_ros_time(t).nanosec, 1000000000u);
    }
    const builtin_interfaces::msg::Time carry = to_ros_time(1.9999999999); // rounds up to the next second
    EXPECT_EQ(carry.sec, 2);
    EXPECT_EQ(carry.nanosec, 0u);
}

TEST(ImuConversionTest, AccelIsScaledAndGyroIsNot)
{
    sensor_msgs::msg::Imu msg;
    msg.header.stamp          = to_ros_time(12.25);
    msg.linear_acceleration.z = 1.0; // in g
    msg.angular_velocity.x    = 0.5;
    const auto sample         = tiny_lio_ros::from_ros_imu(msg, 9.81);
    EXPECT_DOUBLE_EQ(sample.timestamp_sec, 12.25);
    EXPECT_DOUBLE_EQ(sample.accel.z(), 9.81);
    EXPECT_DOUBLE_EQ(sample.gyro.x(), 0.5);
}

TEST(OdometryJacobianTest, PoseJacobianMatchesFiniteDifferences)
{
    const State x = test_state();
    const RosJacobian numerical = numerical_jacobian(x, [&](const State& s) { return pose_error(s, x); });
    EXPECT_LT((pose_jacobian_ros(x) - numerical).norm(), kJacTol) << "numerical:\n" << numerical;
}

TEST(OdometryJacobianTest, TwistJacobianMatchesFiniteDifferences)
{
    const State x = test_state();
    const RosJacobian numerical = numerical_jacobian(x, [](const State& s) { return twist(s); });
    EXPECT_LT((twist_jacobian_ros(x) - numerical).norm(), kJacTol) << "numerical:\n" << numerical;
}

TEST(OdometryTest, FieldsAndCovariances)
{
    const State x = test_state();
    State::Cov  P = State::Cov::Identity() * 1e-3;
    P(State::Idx::R, State::Idx::P) = 2e-4; // a rotation-position correlation
    P(State::Idx::P, State::Idx::R) = 2e-4;
    P(State::Idx::P, State::Idx::P) = 9e-3; // more uncertain along the body x axis: the frame of δp matters
    P(State::Idx::V, State::Idx::V) = 4e-3;
    const Eigen::Vector3d omega = kGyroMeasured - x.bg;

    const nav_msgs::msg::Odometry odom = make_odometry(x, P, omega, 7.5, "odom", "imu_link");

    EXPECT_EQ(odom.header.frame_id, "odom");
    EXPECT_EQ(odom.child_frame_id, "imu_link");
    EXPECT_DOUBLE_EQ(to_seconds(odom.header.stamp), 7.5);
    EXPECT_DOUBLE_EQ(odom.pose.pose.position.y, x.p.y());

    const Eigen::Quaterniond q(odom.pose.pose.orientation.w, odom.pose.pose.orientation.x, odom.pose.pose.orientation.y,
                               odom.pose.pose.orientation.z);
    EXPECT_LT((q.toRotationMatrix() - x.R.rotation()).norm(), 1e-12);

    const Eigen::Vector3d v_imu(odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z);
    EXPECT_LT((x.R.rotation() * v_imu - x.v).norm(), 1e-12); // the twist is in the child (IMU) frame
    EXPECT_DOUBLE_EQ(odom.twist.twist.angular.z, omega.z());

    // Row-major J P Jᵀ, symmetric.
    const Eigen::Matrix<double, 6, 6> expected = pose_jacobian_ros(x) * P * pose_jacobian_ros(x).transpose();
    const Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> published(odom.pose.covariance.data());
    EXPECT_LT((published - expected).norm(), 1e-15);
    EXPECT_LT((published - published.transpose()).norm(), 1e-18);
    // Position comes FIRST in nav_msgs, along the WORLD axes: P's position block (body axes) rotated, R P_pp Rᵀ.
    const Eigen::Matrix3d R                 = x.R.rotation();
    const Eigen::Matrix3d expected_position = R * P.block<3, 3>(State::Idx::P, State::Idx::P) * R.transpose();
    const Eigen::Matrix3d position_cov      = published.topLeftCorner<3, 3>();
    EXPECT_LT((position_cov - expected_position).norm(), 1e-15);

    const Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> twist_cov(odom.twist.covariance.data());
    EXPECT_DOUBLE_EQ(twist_cov(5, 5), P(State::Idx::BG + 2, State::Idx::BG + 2)); // ω_I = ω_m − b_g
}

TEST(TransformTest, IsThePoseOfTheImuInTheWorld)
{
    const State x  = test_state();
    const auto  tf = make_transform(x, 3.0, "odom", "imu_link");
    EXPECT_EQ(tf.header.frame_id, "odom");
    EXPECT_EQ(tf.child_frame_id, "imu_link");
    EXPECT_DOUBLE_EQ(tf.transform.translation.x, x.p.x());
    const Eigen::Quaterniond q(tf.transform.rotation.w, tf.transform.rotation.x, tf.transform.rotation.y,
                               tf.transform.rotation.z);
    EXPECT_LT((q.toRotationMatrix() - x.R.rotation()).norm(), 1e-12);
}
