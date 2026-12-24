#pragma once

#include <tf2_ros/transform_broadcaster.h>

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <nav_msgs/msg/odometry.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <string>
#include <vector>

#include "tiny_lio_core/filter/lio_pipeline.hpp"
#include "tiny_lio_core/lidar/point_cloud.hpp"
#include "tiny_lio_core/state/imu.hpp"
#include "tiny_lio_core/state/imu_forward_propagator.hpp"
#include "tiny_lio_core/state/state.hpp"
#include "tiny_lio_ros/cloud_conversion.hpp"
#include "tiny_lio_ros/dashboard.hpp"
#include "tiny_lio_ros/display_map.hpp"

namespace tiny_lio_ros {

// Everything the node reads from its ROS parameters (see config/default.yaml for each one, with units).
struct NodeParams
{
    std::string imu_topic;
    std::string lidar_topic;
    std::string odom_frame; // W: the gravity-aligned world of the filter (the IMU pose at initialization, yaw 0)
    std::string imu_frame;  // I: child frame of the odometry and the TF

    double accel_scale           = 1.0; // IMU accel · this = m/s² (9.81 if the driver publishes g)
    double imu_history_secs      = 1.0; // IMU kept to replay the IMU-rate prediction after each update [s]
    double imu_wait_timeout_secs = 0.1; // max wait, in the LiDAR callback, for the IMU to reach the end of a scan [s]
    int    max_pending_scans     = 5;   // scans waiting for IMU; older ones are dropped beyond this
    double lidar_time_offset_secs = 0.0; // added to the LiDAR times to express them in the IMU clock [s]

    bool publish_imu_rate_odometry = true;
    bool publish_tf                = true;
    bool tf_at_imu_rate            = true; // TF from the IMU-rate prediction (smooth) or from the LiDAR updates
    bool publish_registered_cloud  = true;

    bool        publish_map      = false; // accumulate the scans in a map for visualization and publish it
    double      map_rate_hz      = 1.0;   // publications per second: each one sends the whole map
    double      map_voxel_size_m = 0.2;   // one point is kept per voxel of this side [m]
    std::string map_save_dir     = ".";   // where save_map() writes the accumulated map; empty: it is not saved

    bool   dashboard_enabled = false; // draw the state and the performance of the node in the terminal (stdout)
    double dashboard_rate_hz = 4.0;   // redraws per second

    tiny_lio_core::filter::LioParams lio;
};

// ROS 2 adapter of tiny_lio_core::filter::LioPipeline. Two callbacks, each in its own MutuallyExclusive callback group,
// run in parallel on a MultiThreadedExecutor:
//
//   IMU callback (every sample)                          LiDAR callback (every scan)
//   ──────────────────────────                           ─────────────────────────────────────────
//   convert ─┬─► imu_for_pipeline_ ──(shared, mutex)──►  drain into the pipeline
//            │   notify ───────────────────────────────► wait (bounded) until the IMU covers the scan
//            │                                           pipeline: filter, propagate, deskew, downsample, IEKF, map
//   reset ◄──┴── posterior_for_imu_ ◄──(shared, mutex)── hand over the new posterior (x⁺, P⁺, t)
//   ImuForwardPropagator: x, P at the sample time        publish odometry (LiDAR rate), cloud, [TF]
//   publish odometry (IMU rate), [TF]
//
// Ownership: the pipeline is touched ONLY by the LiDAR callback, the forward propagator ONLY by the IMU callback; the
// mutex protects only the two hand-over slots, so no callback ever waits for the other one's computation (the IMU
// callback holds the lock for a push_back, never during an update).
//
// The accumulated map (optional, visualization only) has its own timer and callback group. The LiDAR callback only
// copies the downsampled scan into a queue; the timer adds the queued scans to the map and publishes it.
class TinyLioNode : public rclcpp::Node
{
  public:
    explicit TinyLioNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

    // Writes the accumulated map to a new PCD file in publish.map_save_dir. Does nothing if the map is disabled or the
    // directory is empty. Call it only when no callback can run: after the executor has stopped (see main.cpp).
    void save_map();

  private:
    // A posterior handed from the LiDAR callback to the IMU callback.
    struct Posterior
    {
        tiny_lio_core::state::State      state;
        tiny_lio_core::state::State::Cov covariance;
        double                           time_sec = 0.0;
    };

    void imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr& msg);
    void lidar_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg);

    // Dashboard: its timer, and a warning for its "last warning" line. Both do nothing when it is disabled.
    void draw_dashboard();
    void note_warning(const std::string& text);

    // LiDAR callback only.
    bool            process_pending_scans(); // true if at least one scan was initialized or updated
    void            handle_result(const tiny_lio_core::filter::ScanResult& result, double processing_ms);
    void            publish_lidar_rate_outputs();
    Eigen::Vector3d gyro_at(double time_sec) const;

    // Accumulated map: queue the last scan (LiDAR callback), and add the queued ones to the map and publish it (its
    // timer).
    void queue_scan_for_map();
    void add_queued_scans_to_map();
    void publish_map();

    // Parameters first: the members below are built from them.
    NodeParams params_;

    rclcpp::CallbackGroup::SharedPtr imu_group_;
    rclcpp::CallbackGroup::SharedPtr lidar_group_;
    rclcpp::CallbackGroup::SharedPtr map_group_;

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr         imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr          odom_pub_;     // LiDAR rate (posterior)
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr          odom_imu_pub_; // IMU rate (prediction)
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr    cloud_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr    map_pub_; // null when the map is disabled
    std::unique_ptr<tf2_ros::TransformBroadcaster>                 tf_broadcaster_;

    std::unique_ptr<Dashboard>   dashboard_; // null when disabled. Thread-safe
    rclcpp::TimerBase::SharedPtr dashboard_timer_;

    // ---- Shared between the callbacks: guarded by shared_mutex_ ----
    std::mutex                                  shared_mutex_;
    std::condition_variable                     imu_arrived_;
    std::deque<tiny_lio_core::state::ImuSample> imu_for_pipeline_;    // IMU -> LiDAR callback
    double                                      latest_imu_time_sec_; // newest sample accepted [s]
    std::optional<Posterior>                    posterior_for_imu_;   // LiDAR -> IMU callback

    // ---- LiDAR callback -> map timer: guarded by map_mutex_ ----
    // A deskewed and downsampled scan, with the pose of the LiDAR at its reference time.
    struct MapScan
    {
        tiny_lio_core::lidar::PointCloud scan;
        Eigen::Isometry3d                W_T_L    = Eigen::Isometry3d::Identity();
        double                           time_sec = 0.0;
    };
    std::mutex           map_mutex_;
    std::vector<MapScan> scans_for_map_;

    // ---- Map timer only (and save_map, when the executor has stopped) ----
    std::unique_ptr<DisplayMap>  display_map_; // null when the map is disabled
    rclcpp::TimerBase::SharedPtr map_timer_;

    // ---- IMU callback only ----
    tiny_lio_core::state::ImuForwardPropagator imu_propagator_;

    // ---- LiDAR callback only ----
    tiny_lio_core::filter::LioPipeline           pipeline_;
    std::optional<CloudLayout>                   cloud_layout_;  // detected from the first message
    std::deque<tiny_lio_core::lidar::PointCloud> pending_scans_; // converted, waiting for IMU (oldest first)
    std::deque<tiny_lio_core::state::ImuSample>  recent_imu_;    // the IMU given to the pipeline, for ω at the scan end
    sensor_msgs::msg::PointCloud2                cloud_msg_;     // reused between scans
};

} // namespace tiny_lio_ros
