#include "tiny_lio_ros/lio_node.hpp"

namespace tiny_lio_ros {

TinyLioNode::TinyLioNode(const rclcpp::NodeOptions& options) : rclcpp::Node("tiny_lio_node", options)
{
    declare_and_load_params();

    // IMU needs a deep queue (200+ Hz) and best-effort is typical for sensor data.
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
            params_.imu_topic,
            rclcpp::SensorDataQoS().keep_last(2000),
            std::bind(&TinyLioNode::imu_callback, this, std::placeholders::_1));
    lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
            params_.lidar_topic,
            rclcpp::SensorDataQoS(),
            std::bind(&TinyLioNode::lidar_callback, this, std::placeholders::_1));

    odom_pub_       = create_publisher<nav_msgs::msg::Odometry>("odometry", 10);
    path_pub_       = create_publisher<nav_msgs::msg::Path>("path", 10);
    cloud_pub_      = create_publisher<sensor_msgs::msg::PointCloud2>("cloud_registered", 10);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(this);

    path_.header.frame_id = params_.odom_frame;

    RCLCPP_INFO(
            get_logger(),
            "tiny_lio started. lidar: %s, imu: %s",
            params_.lidar_topic.c_str(),
            params_.imu_topic.c_str());
}

void TinyLioNode::declare_and_load_params()
{
    params_.lidar_topic = declare_parameter<std::string>("topics.lidar", "/points");
    params_.imu_topic   = declare_parameter<std::string>("topics.imu", "/imu");
    params_.map_frame   = declare_parameter<std::string>("frames.map", "map");
    params_.odom_frame  = declare_parameter<std::string>("frames.odom", "odom");
    params_.base_frame  = declare_parameter<std::string>("frames.base", "base_link");

    params_.blind_dist       = declare_parameter<double>("preprocess.blind_dist", 0.5);
    params_.point_filter_num = declare_parameter<int>("preprocess.point_filter_num", 3);
    params_.voxel_size       = declare_parameter<double>("preprocess.voxel_size", 0.5);

    const auto t = declare_parameter<std::vector<double>>("extrinsic.t_imu_lidar", {0.0, 0.0, 0.0});
    const auto R = declare_parameter<std::vector<double>>(
            "extrinsic.R_imu_lidar", {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    params_.t_imu_lidar = Eigen::Vector3d(t[0], t[1], t[2]);
    params_.R_imu_lidar = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(R.data());

    params_.gyr_cov   = declare_parameter<double>("noise.gyr_cov", 0.1);
    params_.acc_cov   = declare_parameter<double>("noise.acc_cov", 0.1);
    params_.b_gyr_cov = declare_parameter<double>("noise.b_gyr_cov", 0.0001);
    params_.b_acc_cov = declare_parameter<double>("noise.b_acc_cov", 0.0001);

    params_.max_iterations = declare_parameter<int>("iekf.max_iterations", 4);
    params_.epsilon        = declare_parameter<double>("iekf.epsilon", 0.001);
    params_.lidar_meas_cov = declare_parameter<double>("iekf.lidar_meas_cov", 0.001);

    params_.map_resolution   = declare_parameter<double>("map.resolution", 0.5);
    params_.plane_threshold  = declare_parameter<double>("map.plane_threshold", 0.1);
    params_.num_match_points = declare_parameter<int>("map.num_match_points", 5);
}

void TinyLioNode::imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg)
{
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    imu_buffer_.push_back(msg);
    // TODO: check for time going backwards
}

void TinyLioNode::lidar_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
    // TODO: convert PointCloud2 -> our Cloud type
    tiny_lio_core::lidar::PointCloud cloud;

    std::lock_guard<std::mutex> lock(buffer_mutex_);
    lidar_buffer_.push_back(std::move(cloud));
    lidar_time_buffer_.push_back(rclcpp::Time(msg->header.stamp).seconds());
    // TODO: preprocess (blind zone, point filter, per-point timestamps),
    //       then trigger the sync + filter pipeline.
}

void TinyLioNode::publish_odometry(const rclcpp::Time& stamp)
{
    // TODO: fill from the filter state (pose of base/IMU in odom frame)
    nav_msgs::msg::Odometry odom;
    odom.header.stamp    = stamp;
    odom.header.frame_id = params_.odom_frame;
    odom.child_frame_id  = params_.base_frame;
    odom_pub_->publish(odom);
}

void TinyLioNode::publish_cloud(const tiny_lio_core::lidar::PointCloud& /*cloud*/, const rclcpp::Time& stamp)
{
    sensor_msgs::msg::PointCloud2 msg;
    // TODO: convert our Cloud type -> PointCloud2
    msg.header.stamp    = stamp;
    msg.header.frame_id = params_.odom_frame;
    cloud_pub_->publish(msg);
}

} // namespace tiny_lio_ros
