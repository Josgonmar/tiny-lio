#include "tiny_lio_ros/msg_conversion.hpp"

#include <cmath>
#include <cstdint>

namespace tiny_lio_ros {

namespace {

using tiny_lio_core::state::State;

constexpr double        kNsPerSec   = 1e9;
constexpr std::uint32_t kNsPerSecU  = 1000000000u;
constexpr int           kRosCovSize = 6; // nav_msgs covariances are 6×6, row-major

Eigen::Matrix3d skew(const Eigen::Vector3d& w)
{
    Eigen::Matrix3d S;
    S << 0.0, -w.z(), w.y(), w.z(), 0.0, -w.x(), -w.y(), w.x(), 0.0;
    return S;
}

// 6×6 symmetric matrix -> the row-major float64[36] of nav_msgs.
template <typename Array>
void write_covariance(const Eigen::Matrix<double, 6, 6>& cov, Array& out)
{
    const Eigen::Matrix<double, 6, 6> symmetric = 0.5 * (cov + cov.transpose());
    for (int r = 0; r < kRosCovSize; ++r) {
        for (int c = 0; c < kRosCovSize; ++c) {
            out[static_cast<std::size_t>(r * kRosCovSize + c)] = symmetric(r, c);
        }
    }
}

} // namespace

double to_seconds(const builtin_interfaces::msg::Time& stamp) noexcept
{
    return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) / kNsPerSec;
}

builtin_interfaces::msg::Time to_ros_time(double time_sec) noexcept
{
    builtin_interfaces::msg::Time stamp;
    double                        whole_sec = std::floor(time_sec);
    std::uint32_t nanosec = static_cast<std::uint32_t>(std::llround((time_sec - whole_sec) * kNsPerSec));
    if (nanosec >= kNsPerSecU) { // rounding up to the next second
        nanosec -= kNsPerSecU;
        whole_sec += 1.0;
    }
    stamp.sec     = static_cast<std::int32_t>(whole_sec);
    stamp.nanosec = nanosec;
    return stamp;
}

tiny_lio_core::state::ImuSample from_ros_imu(const sensor_msgs::msg::Imu& msg, double accel_scale) noexcept
{
    tiny_lio_core::state::ImuSample sample;
    sample.timestamp_sec = to_seconds(msg.header.stamp);
    sample.accel = accel_scale
                 * Eigen::Vector3d(msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z);
    sample.gyro  = Eigen::Vector3d(msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z);
    return sample;
}

RosJacobian pose_jacobian_ros(const State& state)
{
    const Eigen::Matrix3d R         = state.R.rotation(); // body -> world
    RosJacobian           J         = RosJacobian::Zero();
    J.block<3, 3>(0, State::Idx::P) = R;
    J.block<3, 3>(3, State::Idx::R) = R;
    return J;
}

RosJacobian twist_jacobian_ros(const State& state)
{
    const Eigen::Vector3d v_imu      = state.R.rotation().transpose() * state.v;
    RosJacobian           J          = RosJacobian::Zero();
    J.block<3, 3>(0, State::Idx::R)  = skew(v_imu);
    J.block<3, 3>(0, State::Idx::V)  = Eigen::Matrix3d::Identity();
    J.block<3, 3>(3, State::Idx::BG) = -Eigen::Matrix3d::Identity();
    return J;
}

nav_msgs::msg::Odometry make_odometry(
        const State&           state,
        const State::Cov&      covariance,
        const Eigen::Vector3d& angular_velocity_imu,
        double                 time_sec,
        const std::string&     odom_frame,
        const std::string&     imu_frame)
{
    nav_msgs::msg::Odometry odom;
    odom.header.stamp    = to_ros_time(time_sec);
    odom.header.frame_id = odom_frame;
    odom.child_frame_id  = imu_frame;

    const Eigen::Quaterniond q   = state.R.quat();
    odom.pose.pose.position.x    = state.p.x();
    odom.pose.pose.position.y    = state.p.y();
    odom.pose.pose.position.z    = state.p.z();
    odom.pose.pose.orientation.w = q.w();
    odom.pose.pose.orientation.x = q.x();
    odom.pose.pose.orientation.y = q.y();
    odom.pose.pose.orientation.z = q.z();

    const Eigen::Vector3d v_imu = state.R.rotation().transpose() * state.v;
    odom.twist.twist.linear.x   = v_imu.x();
    odom.twist.twist.linear.y   = v_imu.y();
    odom.twist.twist.linear.z   = v_imu.z();
    odom.twist.twist.angular.x  = angular_velocity_imu.x();
    odom.twist.twist.angular.y  = angular_velocity_imu.y();
    odom.twist.twist.angular.z  = angular_velocity_imu.z();

    const RosJacobian J_pose  = pose_jacobian_ros(state);
    const RosJacobian J_twist = twist_jacobian_ros(state);
    write_covariance(J_pose * covariance * J_pose.transpose(), odom.pose.covariance);
    write_covariance(J_twist * covariance * J_twist.transpose(), odom.twist.covariance);
    return odom;
}

geometry_msgs::msg::TransformStamped make_transform(
        const State&       state,
        double             time_sec,
        const std::string& odom_frame,
        const std::string& imu_frame)
{
    geometry_msgs::msg::TransformStamped tf;
    tf.header.stamp    = to_ros_time(time_sec);
    tf.header.frame_id = odom_frame;
    tf.child_frame_id  = imu_frame;

    const Eigen::Quaterniond q = state.R.quat();
    tf.transform.translation.x = state.p.x();
    tf.transform.translation.y = state.p.y();
    tf.transform.translation.z = state.p.z();
    tf.transform.rotation.w    = q.w();
    tf.transform.rotation.x    = q.x();
    tf.transform.rotation.y    = q.y();
    tf.transform.rotation.z    = q.z();
    return tf;
}

} // namespace tiny_lio_ros
