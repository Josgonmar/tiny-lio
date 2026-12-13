#pragma once

#include <tf2_ros/transform_broadcaster.h>

#include <Eigen/Dense>
#include <deque>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <memory>
#include <mutex>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <string>

#include "tiny_lio_core/lidar/point_cloud.hpp"

namespace tiny_lio_ros {

struct Params
{
    // Topics / frames
    std::string lidar_topic;
    std::string imu_topic;
    std::string map_frame;
    std::string odom_frame;
    std::string base_frame;

    // Preprocessing
    double blind_dist;       // drop points closer than this [m]
    int    point_filter_num; // keep 1 of every N points
    double voxel_size;       // downsample leaf size [m]

    // Extrinsics: LiDAR pose in IMU frame (p_IL, R_IL)
    Eigen::Vector3d t_imu_lidar;
    Eigen::Matrix3d R_imu_lidar;

    // Noise (continuous-time densities)
    double gyr_cov;
    double acc_cov;
    double b_gyr_cov;
    double b_acc_cov;

    // IEKF
    int    max_iterations;
    double epsilon;        // convergence threshold on the state update
    double lidar_meas_cov; // point-to-plane measurement variance [m^2]

    // Map
    double map_resolution;   // ikd-tree / voxel-map resolution [m]
    double plane_threshold;  // max point-to-plane residual to accept plane fit [m]
    int    num_match_points; // k nearest neighbours for plane fit
};

class TinyLioNode : public rclcpp::Node
{
  public:
    explicit TinyLioNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

  private:
    void declare_and_load_params();
    void imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg);
    void lidar_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);

    // TODO: sync IMU/LiDAR (package measurements between two scans)
    // TODO: IMU init (gravity + gyro bias estimate while static)
    // TODO: forward propagation + backward propagation (motion undistortion)
    // TODO: iterated update with point-to-plane residuals
    // TODO: map update (incremental)

    void publish_odometry(const rclcpp::Time& stamp);
    void publish_cloud(const tiny_lio_core::lidar::PointCloud& cloud, const rclcpp::Time& stamp);

    Params params_;

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr         imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr          odom_pub_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr              path_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr    cloud_pub_;
    std::unique_ptr<tf2_ros::TransformBroadcaster>                 tf_broadcaster_;

    std::mutex                                   buffer_mutex_;
    std::deque<sensor_msgs::msg::Imu::SharedPtr> imu_buffer_;
    std::deque<tiny_lio_core::lidar::PointCloud>        lidar_buffer_;
    std::deque<double>                           lidar_time_buffer_;

    nav_msgs::msg::Path path_;
};

} // namespace tiny_lio_ros
