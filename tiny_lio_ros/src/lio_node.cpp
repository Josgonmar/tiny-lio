#include "tiny_lio_ros/lio_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <limits>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tiny_lio_core/state/pose.hpp"
#include "tiny_lio_ros/msg_conversion.hpp"

namespace tiny_lio_ros {

namespace {

namespace core = tiny_lio_core;
using core::filter::ScanResult;
using core::filter::ScanStatus;

constexpr double kPi       = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

// QoS depths [messages]. The IMU callback never waits for the filter, so its queue only absorbs scheduling jitter (and
// bag playback bursts); the LiDAR queue holds the scans that arrive while one is being processed.
constexpr std::size_t kImuQueueDepth    = 1000;
constexpr std::size_t kLidarQueueDepth  = 10;
constexpr std::size_t kOutputQueueDepth = 10;
constexpr std::size_t kMapQueueDepth    = 1; // each map message contains all the previous ones

constexpr int    kThrottleMs           = 2000; // period of the throttled warnings [ms] (ROS time)
constexpr int    kFewMatchesWarning    = 30;   // fewer point-plane matches than this: the update is mostly the prior
constexpr double kMaxScanDurationSecs  = 1.0;  // a longer scan means the time field was misread [s]
constexpr double kRotationOrthoTol     = 1e-6; // |RᵀR − I| allowed in the extrinsic rotation [-]
constexpr double kNominalImuPeriodSecs = 1.0 / 200.0; // IMU rate assumed by the DEFAULT noise densities [s]

// Monotonic wall clock [s], for the dashboard.
double steady_seconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// "tiny_lio_map_20261224_153012.pcd", from the local time: a run never overwrites the map of another one.
std::string map_file_name()
{
    const std::time_t now = std::time(nullptr);
    std::tm           local{};
    localtime_r(&now, &local);
    char name[64];
    std::strftime(name, sizeof(name), "tiny_lio_map_%Y%m%d_%H%M%S.pcd", &local);
    return name;
}

// ---------------------------------------------------------------- parameters

template <typename T>
T declare(rclcpp::Node& node, const std::string& name, const T& default_value, const std::string& description)
{
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.description = description;
    descriptor.read_only   = true; // read once at start-up: changing it later would have no effect
    return node.declare_parameter<T>(name, default_value, descriptor);
}

Eigen::Isometry3d declare_extrinsics(rclcpp::Node& node)
{
    const std::vector<double> t = declare<std::vector<double>>(
            node, "extrinsic.I_t_L", {0.0, 0.0, 0.0}, "position of the LiDAR in the IMU frame [m]");
    const std::vector<double> R = declare<std::vector<double>>(
            node,
            "extrinsic.I_R_L",
            {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},
            "rotation LiDAR -> IMU, row-major 3x3 (p_I = I_R_L p_L + I_t_L)");
    if (t.size() != 3 || R.size() != 9) {
        throw std::invalid_argument("extrinsic.I_t_L needs 3 values and extrinsic.I_R_L 9 (row-major)");
    }
    Eigen::Isometry3d I_T_L        = Eigen::Isometry3d::Identity();
    I_T_L.translation()            = Eigen::Vector3d(t[0], t[1], t[2]);
    I_T_L.linear()                 = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(R.data());
    const Eigen::Matrix3d rotation = I_T_L.linear();
    if ((rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() > kRotationOrthoTol
        || rotation.determinant() < 0.0) {
        throw std::invalid_argument("extrinsic.I_R_L is not a rotation matrix (orthonormal, det = +1)");
    }
    return I_T_L;
}

// Declares one parameter for the 3×3 block of `cov` that starts at (index, index), taken as isotropic (value · I). The
// default is the value the block already holds, so it is written only in default_lio_params.
template <int Size>
void declare_isotropic_block(
        rclcpp::Node&                      node,
        const std::string&                 name,
        int                                index,
        Eigen::Matrix<double, Size, Size>& cov,
        const std::string&                 description)
{
    const double value = declare<double>(node, name, cov(index, index), description);
    cov.template block<3, 3>(index, index).diagonal().setConstant(value);
}

NodeParams declare_params(rclcpp::Node& node)
{
    NodeParams p;
    p.imu_topic   = declare<std::string>(node, "topics.imu", "/imu", "sensor_msgs/Imu input");
    p.lidar_topic = declare<std::string>(node, "topics.lidar", "/points", "sensor_msgs/PointCloud2 input");
    p.odom_frame  = declare<std::string>(node, "frames.odom", "odom", "world frame of the odometry (gravity aligned)");
    p.imu_frame   = declare<std::string>(node, "frames.imu", "imu_link", "IMU frame: child frame of odometry and TF");

    p.accel_scale = declare<double>(node, "imu.accel_scale", 1.0, "accel * this = m/s^2 (9.81 if in g)");
    p.imu_history_secs
            = declare<double>(node, "imu.history_secs", 1.0, "IMU replay window of the IMU-rate odometry [s]");

    p.imu_wait_timeout_secs = declare<double>(
            node, "sync.imu_wait_timeout_secs", 0.1, "max wait for the IMU to cover a scan in the LiDAR callback [s]");
    p.max_pending_scans = declare<int>(node, "sync.max_pending_scans", 5, "scans buffered while waiting for IMU");
    p.lidar_time_offset_secs = declare<double>(
            node, "sync.lidar_time_offset_secs", 0.0, "added to the LiDAR times to express them in the IMU clock [s]");
    if (!std::isfinite(p.lidar_time_offset_secs)) {
        throw std::invalid_argument("sync.lidar_time_offset_secs must be finite");
    }

    p.publish_imu_rate_odometry = declare<bool>(node, "publish.imu_rate_odometry", true, "publish odometry/imu");
    p.publish_tf                = declare<bool>(node, "publish.tf", true, "broadcast odom -> imu");
    p.tf_at_imu_rate            = declare<bool>(node, "publish.tf_at_imu_rate", true, "TF from the IMU-rate odometry");
    p.publish_registered_cloud  = declare<bool>(node, "publish.registered_cloud", true, "publish cloud_registered");

    p.publish_map      = declare<bool>(node, "publish.map", false, "accumulate and publish the map (visualization)");
    p.map_rate_hz      = declare<double>(node, "publish.map_rate_hz", 1.0, "publications of the whole map [Hz]");
    p.map_voxel_size_m = declare<double>(node, "publish.map_voxel_size_m", 0.2, "one point per voxel of this side [m]");
    p.map_save_dir     = declare<std::string>(
            node, "publish.map_save_dir", ".", "where the map is saved as PCD when the node stops; empty: not saved");
    if (!std::isfinite(p.map_rate_hz) || p.map_rate_hz <= 0.0) {
        throw std::invalid_argument("publish.map_rate_hz must be finite and > 0");
    }
    if (!std::isfinite(p.map_voxel_size_m) || p.map_voxel_size_m <= 0.0) {
        throw std::invalid_argument("publish.map_voxel_size_m must be finite and > 0");
    }

    p.dashboard_enabled = declare<bool>(node, "dashboard.enabled", false, "draw the terminal dashboard");
    p.dashboard_rate_hz = declare<double>(node, "dashboard.rate_hz", 4.0, "redraws of the dashboard per second [Hz]");
    if (!(p.dashboard_rate_hz > 0.0)) {
        throw std::invalid_argument("dashboard.rate_hz must be > 0");
    }

    // The filter. Every fallback below is read from default_lio_params: do not write a default value here.
    core::filter::LioParams& lio = p.lio;
    lio                          = core::filter::default_lio_params(declare_extrinsics(node), kNominalImuPeriodSecs);

    lio.scan_filter.min_range_m
            = declare<double>(node, "preprocess.min_range_m", lio.scan_filter.min_range_m, "blind distance [m]");
    lio.scan_filter.max_range_m
            = declare<double>(node, "preprocess.max_range_m", lio.scan_filter.max_range_m, "max range [m]");
    lio.scan_filter.keep_every_n = declare<int>(
            node, "preprocess.keep_every_n", lio.scan_filter.keep_every_n, "keep 1 of every N raw points");
    lio.downsample_voxel_size_m = declare<double>(
            node,
            "preprocess.voxel_size_m",
            lio.downsample_voxel_size_m,
            "downsampling of the deskewed scan [m], <= 0 disables it");

    core::lidar::SensorSigmas& sigmas = lio.iekf.linearization.sigmas;
    sigmas.range_m                    = declare<double>(node, "sensor.range_sigma_m", sigmas.range_m, "sigma_r [m]");
    sigmas.bearing_rad
            = kDegToRad
            * declare<double>(node, "sensor.bearing_sigma_deg", sigmas.bearing_rad / kDegToRad, "sigma_theta [deg]");

    using core::state::NoiseIdx;
    declare_isotropic_block(
            node, "noise.gyro_density", NoiseIdx::NG, lio.noise_density_cov, "gyro noise density [(rad/s)^2 s]");
    declare_isotropic_block(
            node, "noise.accel_density", NoiseIdx::NA, lio.noise_density_cov, "accel noise density [(m/s^2)^2 s]");
    declare_isotropic_block(
            node,
            "noise.gyro_bias_density",
            NoiseIdx::NBG,
            lio.noise_density_cov,
            "gyro bias random walk [(rad/s)^2/s]");
    declare_isotropic_block(
            node,
            "noise.accel_bias_density",
            NoiseIdx::NBA,
            lio.noise_density_cov,
            "accel bias random walk [(m/s^2)^2/s]");

    lio.iekf.max_iterations         = declare<int>(node, "iekf.max_iterations", lio.iekf.max_iterations, "GN steps");
    lio.iekf.rotation_tolerance_rad = declare<double>(
            node,
            "iekf.rotation_tolerance_rad",
            lio.iekf.rotation_tolerance_rad,
            "convergence on the rotation step [rad]");
    lio.iekf.position_tolerance_m = declare<double>(
            node, "iekf.position_tolerance_m", lio.iekf.position_tolerance_m, "convergence on the position step [m]");
    lio.iekf.linearization.gates.distance_gate_sigmas = declare<double>(
            node, "iekf.distance_gate_sigmas", lio.iekf.linearization.gates.distance_gate_sigmas, "k_r [-]");
    lio.iekf.linearization.gates.patch_gate_sigmas = declare<double>(
            node, "iekf.patch_gate_sigmas", lio.iekf.linearization.gates.patch_gate_sigmas, "k_d [-]");

    lio.static_init.window_secs = declare<double>(
            node, "init.window_secs", lio.static_init.window_secs, "static IMU window before the first scan [s]");
    lio.static_init.min_samples = declare<int>(node, "init.min_samples", lio.static_init.min_samples, "[-]");
    lio.static_init.nominal_gravity_m_s2
            = declare<double>(node, "init.gravity_m_s2", lio.static_init.nominal_gravity_m_s2, "[m/s^2]");
    lio.static_init.gravity_tolerance_m_s2
            = declare<double>(node, "init.gravity_tolerance_m_s2", lio.static_init.gravity_tolerance_m_s2, "[m/s^2]");

    using Idx = core::state::State::Idx;
    declare_isotropic_block(
            node, "init.rotation_variance_rad2", Idx::R, lio.initial_covariance, "P_0, rotation [rad^2]");
    declare_isotropic_block(node, "init.position_variance_m2", Idx::P, lio.initial_covariance, "P_0, position [m^2]");
    declare_isotropic_block(
            node, "init.velocity_variance_m2_s2", Idx::V, lio.initial_covariance, "P_0, velocity [(m/s)^2]");
    declare_isotropic_block(
            node, "init.gyro_bias_variance_rad2_s2", Idx::BG, lio.initial_covariance, "P_0, gyro bias [(rad/s)^2]");
    declare_isotropic_block(
            node, "init.accel_bias_variance_m2_s4", Idx::BA, lio.initial_covariance, "P_0, accel bias [(m/s^2)^2]");
    declare_isotropic_block(
            node, "init.gravity_variance_m2_s4", Idx::G, lio.initial_covariance, "P_0, gravity [(m/s^2)^2]");
    // P_0 is diagonal: it is positive definite, as the IEKF update requires, when every variance is positive.
    const Eigen::Matrix<double, core::state::State::DOF, 1> variances = lio.initial_covariance.diagonal();
    if (!variances.allFinite() || variances.minCoeff() <= 0.0) {
        throw std::invalid_argument("the initial variances (init.*_variance_*) must be finite and > 0");
    }

    lio.map.voxel_size_m = declare<double>(node, "map.voxel_size_m", lio.map.voxel_size_m, "root voxel side [m]");
    lio.map.max_layer    = declare<int>(node, "map.max_layer", lio.map.max_layer, "deepest octree layer [-]");
    lio.map.max_normal_variance_m2 = declare<double>(
            node, "map.max_normal_variance_m2", lio.map.max_normal_variance_m2, "planarity threshold [m^2]");
    lio.map.in_plane_fraction   = declare<double>(node, "map.in_plane_fraction", lio.map.in_plane_fraction, "[-]");
    lio.map.max_points_per_node = static_cast<std::size_t>(
            declare<int>(node, "map.max_points_per_node", static_cast<int>(lio.map.max_points_per_node), "[-]"));

    const double min_beam_angle_deg = declare<double>(
            node, "map.min_beam_angle_deg", lio.map.min_beam_angle_rad / kDegToRad,
            "min angle between a plane and its beams [deg], 0: off");
    if (!(min_beam_angle_deg >= 0.0 && min_beam_angle_deg < 90.0)) { // also false for NaN
        throw std::invalid_argument("map.min_beam_angle_deg must be in [0, 90)");
    }
    lio.map.min_beam_angle_rad = min_beam_angle_deg * kDegToRad;

    lio.num_threads = declare<int>(node, "num_threads", lio.num_threads, "threads of the plane search and map refit");
    if (lio.num_threads < 1) {
        throw std::invalid_argument("num_threads must be >= 1");
    }

    if (lio.downsample_voxel_size_m * 2.0 > lio.map.voxel_size_m) {
        RCLCPP_WARN(
                node.get_logger(),
                "preprocess.voxel_size_m (%.2f m) is more than half of map.voxel_size_m (%.2f m): a plane crossing a "
                "map voxel may keep fewer than 5 points and never be fitted",
                lio.downsample_voxel_size_m,
                lio.map.voxel_size_m);
    }
    return p;
}

// Pose of the LiDAR in the world: W_T_L = W_T_I · I_T_L.
Eigen::Isometry3d lidar_pose(const core::state::State& state, const Eigen::Isometry3d& I_T_L)
{
    core::state::Pose pose;
    pose.p = state.p;
    pose.R = state.R;
    return core::state::to_isometry(pose) * I_T_L;
}

double scan_end_time_sec(const core::lidar::PointCloud& scan)
{
    double max_offset_sec = 0.0;
    for (const core::lidar::Point3D& point : scan.points) {
        max_offset_sec = std::max(max_offset_sec, point.offset_time_sec);
    }
    return scan.start_time_sec + max_offset_sec;
}

} // namespace

TinyLioNode::TinyLioNode(const rclcpp::NodeOptions& options) :
        rclcpp::Node("tiny_lio_node", options),
        params_(declare_params(*this)),
        latest_imu_time_sec_(-std::numeric_limits<double>::infinity()),
        imu_propagator_(params_.lio.noise_density_cov, params_.imu_history_secs),
        pipeline_(params_.lio)
{
    imu_group_   = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    lidar_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    rclcpp::SubscriptionOptions imu_options;
    imu_options.callback_group = imu_group_;
    imu_sub_                   = create_subscription<sensor_msgs::msg::Imu>(
            params_.imu_topic,
            rclcpp::SensorDataQoS().keep_last(kImuQueueDepth),
            [this](const sensor_msgs::msg::Imu::ConstSharedPtr& msg) { imu_callback(msg); },
            imu_options);

    rclcpp::SubscriptionOptions lidar_options;
    lidar_options.callback_group = lidar_group_;
    lidar_sub_                   = create_subscription<sensor_msgs::msg::PointCloud2>(
            params_.lidar_topic,
            rclcpp::SensorDataQoS().keep_last(kLidarQueueDepth),
            [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) { lidar_callback(msg); },
            lidar_options);

    const rclcpp::QoS output_qos = rclcpp::QoS(kOutputQueueDepth).reliable();
    odom_pub_                    = create_publisher<nav_msgs::msg::Odometry>("odometry", output_qos);
    odom_imu_pub_                = create_publisher<nav_msgs::msg::Odometry>("odometry/imu", output_qos);
    cloud_pub_                   = create_publisher<sensor_msgs::msg::PointCloud2>("cloud_registered", output_qos);
    tf_broadcaster_              = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    if (params_.publish_map) {
        if (!params_.map_save_dir.empty()) {
            // Now and not in save_map: a wrong path must be noticed before the run, not after it. Throws if it fails.
            std::filesystem::create_directories(params_.map_save_dir);
        }
        display_map_ = std::make_unique<DisplayMap>(params_.map_voxel_size_m, params_.odom_frame);
        map_pub_     = create_publisher<sensor_msgs::msg::PointCloud2>("map", rclcpp::QoS(kMapQueueDepth).reliable());
        map_group_   = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        map_timer_   = create_wall_timer(
                std::chrono::duration<double>(1.0 / params_.map_rate_hz), [this] { publish_map(); }, map_group_);
    }

    RCLCPP_INFO(
            get_logger(),
            "tiny_lio started. imu: %s, lidar: %s, odometry %s -> %s",
            params_.imu_topic.c_str(),
            params_.lidar_topic.c_str(),
            params_.odom_frame.c_str(),
            params_.imu_frame.c_str());
    RCLCPP_INFO(
            get_logger(),
            "keep the sensor STILL for the first %.2f s: the first scan initializes the filter",
            params_.lio.static_init.window_secs);

    if (params_.dashboard_enabled) {
        dashboard_ = std::make_unique<Dashboard>();
        std::fputs("\x1b[2J\n", stdout); // clear the terminal once; every frame then overwrites the previous one
        dashboard_timer_ = create_wall_timer(
                std::chrono::duration<double>(1.0 / params_.dashboard_rate_hz), [this] { draw_dashboard(); });
    }
}

// ------------------------------------------------------------------------------------------------ dashboard

void TinyLioNode::draw_dashboard()
{
    const double now = steady_seconds();
    dashboard_->add_process_sample(now, process_cpu_seconds(), process_memory_mb());
    const std::string frame = dashboard_->render(now);
    std::fwrite(frame.data(), 1, frame.size(), stdout);
    std::fflush(stdout);
}

void TinyLioNode::note_warning(const std::string& text)
{
    if (dashboard_) {
        dashboard_->add_warning(text, steady_seconds());
    }
}

// ------------------------------------------------------------------------------------------------ IMU callback

void TinyLioNode::imu_callback(const sensor_msgs::msg::Imu::ConstSharedPtr& msg)
{
    const core::state::ImuSample sample = from_ros_imu(*msg, params_.accel_scale);
    if (!std::isfinite(sample.timestamp_sec) || !sample.accel.allFinite() || !sample.gyro.allFinite()) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), kThrottleMs, "IMU sample with non-finite values dropped");
        note_warning("IMU sample with non-finite values");
        if (dashboard_) {
            dashboard_->count_dropped_imu();
        }
        return;
    }

    std::optional<Posterior> posterior;
    {
        std::lock_guard<std::mutex> lock(shared_mutex_);
        if (sample.timestamp_sec <= latest_imu_time_sec_) {
            RCLCPP_WARN_THROTTLE(
                    get_logger(),
                    *get_clock(),
                    kThrottleMs,
                    "IMU sample at %.6f s is not newer than the previous one (%.6f s): dropped",
                    sample.timestamp_sec,
                    latest_imu_time_sec_);
            note_warning("IMU sample out of order");
            if (dashboard_) {
                dashboard_->count_dropped_imu();
            }
            return;
        }
        imu_for_pipeline_.push_back(sample);
        latest_imu_time_sec_ = sample.timestamp_sec;
        posterior.swap(posterior_for_imu_);
    }
    imu_arrived_.notify_one();
    if (dashboard_) {
        dashboard_->add_imu(sample.timestamp_sec, steady_seconds());
    }

    // From here on, only objects that this callback owns.
    if (posterior) {
        imu_propagator_.reset(posterior->state, posterior->covariance, posterior->time_sec);
    }
    if (!imu_propagator_.add(sample) || !imu_propagator_.advanced()) {
        return; // not initialized yet
    }
    if (params_.publish_imu_rate_odometry) {
        odom_imu_pub_->publish(make_odometry(
                imu_propagator_.state(),
                imu_propagator_.covariance(),
                imu_propagator_.angular_velocity(),
                imu_propagator_.time_sec(),
                params_.odom_frame,
                params_.imu_frame));
    }
    if (params_.publish_tf && params_.tf_at_imu_rate) {
        tf_broadcaster_->sendTransform(make_transform(
                imu_propagator_.state(), imu_propagator_.time_sec(), params_.odom_frame, params_.imu_frame));
    }
}

// ------------------------------------------------------------------------------------------------ LiDAR callback

void TinyLioNode::lidar_callback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg)
{
    const double callback_start_sec = steady_seconds();
    if (dashboard_) {
        dashboard_->add_lidar(to_seconds(msg->header.stamp), callback_start_sec);
    }

    std::string error;
    if (!cloud_layout_) {
        cloud_layout_ = detect_cloud_layout(*msg, error);
        if (!cloud_layout_) {
            RCLCPP_ERROR_THROTTLE(
                    get_logger(), *get_clock(), kThrottleMs, "cannot read the LiDAR cloud: %s", error.c_str());
            note_warning("cannot read the LiDAR cloud: " + error);
            return;
        }
        RCLCPP_INFO(
                get_logger(),
                "LiDAR detected: %s (time field '%s', %s, x%g to seconds)",
                to_string(cloud_layout_->type),
                cloud_layout_->time_field_name.c_str(),
                cloud_layout_->time_is_absolute ? "absolute" : "relative to the stamp",
                cloud_layout_->time_scale_to_sec);
    }

    core::lidar::PointCloud scan;
    if (!from_ros_cloud(*msg, *cloud_layout_, scan, error)) {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), kThrottleMs, "LiDAR cloud dropped: %s", error.c_str());
        note_warning("LiDAR cloud dropped: " + error);
        if (dashboard_) {
            dashboard_->count_dropped_scan();
        }
        return;
    }
    if (scan.points.empty()) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), kThrottleMs, "LiDAR cloud without valid points dropped");
        note_warning("LiDAR cloud without valid points");
        if (dashboard_) {
            dashboard_->count_dropped_scan();
        }
        return;
    }
    scan.start_time_sec += params_.lidar_time_offset_secs; // point times are relative to it: this shifts them all

    const double duration_secs = scan_end_time_sec(scan) - scan.start_time_sec;
    if (duration_secs > kMaxScanDurationSecs) {
        RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                kThrottleMs,
                "scan lasts %.3f s: the per-point time field is probably misread",
                duration_secs);
        note_warning("scan too long: the per-point time field is probably misread");
    }

    pending_scans_.push_back(std::move(scan));
    // Before the initialization only the newest scan is useful (the static window is the one that ends with it); after
    // it, scans must be processed in order and the oldest is dropped only if the IMU stalls for too long.
    const std::size_t max_pending
            = pipeline_.initialized() ? static_cast<std::size_t>(std::max(params_.max_pending_scans, 1)) : 1;
    while (pending_scans_.size() > max_pending) {
        pending_scans_.pop_front();
        if (pipeline_.initialized()) {
            RCLCPP_WARN_THROTTLE(
                    get_logger(),
                    *get_clock(),
                    kThrottleMs,
                    "more than %zu scans waiting for IMU: the oldest one was dropped",
                    max_pending);
            note_warning("IMU is late: a scan was dropped");
            if (dashboard_) {
                dashboard_->count_dropped_scan();
            }
        }
    }

    // Wait (bounded) for the IMU to cover the oldest pending scan, then take everything the IMU callback queued. The
    // wait runs in this callback's own thread: the IMU callback keeps running meanwhile.
    const double                       needed_sec = scan_end_time_sec(pending_scans_.front());
    std::deque<core::state::ImuSample> new_imu;
    const double                       wait_start_sec = steady_seconds();
    double                             wait_secs      = 0.0;
    {
        std::unique_lock<std::mutex> lock(shared_mutex_);
        imu_arrived_.wait_for(lock, std::chrono::duration<double>(params_.imu_wait_timeout_secs), [&] {
            return latest_imu_time_sec_ >= needed_sec;
        });
        wait_secs = steady_seconds() - wait_start_sec;
        new_imu.swap(imu_for_pipeline_);
    }
    for (const core::state::ImuSample& sample : new_imu) {
        pipeline_.add_imu(sample);
        recent_imu_.push_back(sample);
    }

    if (process_pending_scans() && dashboard_) {
        dashboard_->add_callback_time(1e3 * (steady_seconds() - callback_start_sec - wait_secs));
    }
}

bool TinyLioNode::process_pending_scans()
{
    bool processed = false;
    while (!pending_scans_.empty()) {
        const auto       start  = std::chrono::steady_clock::now();
        const ScanResult result = pipeline_.process_scan(pending_scans_.front());
        const double     processing_ms
                = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

        if (result.status == ScanStatus::WaitingForImu) {
            RCLCPP_DEBUG(get_logger(), "scan waiting for IMU (%zu pending)", pending_scans_.size());
            break; // retried with the next scan
        }
        pending_scans_.pop_front();
        processed = processed || result.status == ScanStatus::Initialized || result.status == ScanStatus::Updated;
        handle_result(result, processing_ms);
    }
    return processed;
}

void TinyLioNode::handle_result(const ScanResult& result, double processing_ms)
{
    switch (result.status) {
        case ScanStatus::Initialized:
            RCLCPP_INFO(
                    get_logger(),
                    "initialized at t = %.3f s: |g| = %.3f m/s^2, bg = [%.4f %.4f %.4f] rad/s, %zu map points",
                    result.time_sec,
                    pipeline_.state().g.norm(),
                    pipeline_.state().bg.x(),
                    pipeline_.state().bg.y(),
                    pipeline_.state().bg.z(),
                    result.points_inserted);
            break;
        case ScanStatus::Updated:
            RCLCPP_DEBUG(
                    get_logger(),
                    "scan %.3f s: %zu raw, %zu filtered, %zu downsampled, %d matches, %d iterations%s, %.1f ms",
                    result.time_sec,
                    result.points_raw,
                    result.points_filtered,
                    result.points_downsampled,
                    result.matches,
                    result.iterations,
                    result.converged ? "" : " (not converged)",
                    processing_ms);
            if (!result.update_ok) {
                RCLCPP_WARN(
                        get_logger(),
                        "IEKF update failed numerically at %.3f s: the state is the IMU prediction",
                        result.time_sec);
                note_warning("IEKF update failed: the state is the IMU prediction");
            } else if (result.matches < kFewMatchesWarning) {
                RCLCPP_WARN_THROTTLE(
                        get_logger(),
                        *get_clock(),
                        kThrottleMs,
                        "only %d point-plane matches: the update relies mostly on the IMU",
                        result.matches);
                note_warning("few point-plane matches: " + std::to_string(result.matches));
            }
            if (!result.deskew_ok) {
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), kThrottleMs, "scan used without deskewing");
                note_warning("scan used without deskewing");
            }
            break;
        case ScanStatus::InitRejected:
            RCLCPP_WARN_THROTTLE(
                    get_logger(),
                    *get_clock(),
                    kThrottleMs,
                    "initialization rejected: |accel| is far from gravity. Is the sensor still, and is the "
                    "accelerometer in m/s^2 (imu.accel_scale)?");
            note_warning("initialization rejected: |accel| is far from gravity");
            return;
        case ScanStatus::InvalidScan:
            RCLCPP_WARN_THROTTLE(
                    get_logger(),
                    *get_clock(),
                    kThrottleMs,
                    "invalid scan dropped (%zu raw points, %zu after the range filter, or older than the "
                    "state)",
                    result.points_raw,
                    result.points_filtered);
            note_warning("invalid scan dropped");
            if (dashboard_) {
                dashboard_->count_dropped_scan();
            }
            return;
        case ScanStatus::WaitingForImu: return;
    }

    // Initialized or Updated: hand the posterior to the IMU callback, and publish.
    {
        std::lock_guard<std::mutex> lock(shared_mutex_);
        posterior_for_imu_ = Posterior{pipeline_.state(), pipeline_.covariance(), pipeline_.state_time_sec()};
    }
    publish_lidar_rate_outputs();
    if (display_map_) {
        queue_scan_for_map();
    }
    if (dashboard_) {
        dashboard_->add_scan(
                result,
                pipeline_.covariance(),
                gyro_at(result.time_sec) - result.state.bg,
                processing_ms,
                pipeline_.map().num_voxels());
    }

    // The IMU kept for gyro_at: only what can still cover the next scan end (the last sample at or before this one stays).
    while (recent_imu_.size() > 1 && recent_imu_[1].timestamp_sec <= pipeline_.state_time_sec()) {
        recent_imu_.pop_front();
    }
}

Eigen::Vector3d TinyLioNode::gyro_at(double time_sec) const
{
    // Interpolated between the two samples around time_sec, as the filter does. Without an earlier sample, the first one.
    for (std::size_t i = 0; i < recent_imu_.size(); ++i) {
        if (recent_imu_[i].timestamp_sec >= time_sec) {
            return (i > 0) ? core::state::interpolate(recent_imu_[i - 1], recent_imu_[i], time_sec).gyro
                           : recent_imu_[i].gyro;
        }
    }
    return recent_imu_.empty() ? Eigen::Vector3d::Zero() : recent_imu_.back().gyro;
}

void TinyLioNode::publish_lidar_rate_outputs()
{
    const core::state::State& x = pipeline_.state();
    const double              t = pipeline_.state_time_sec();

    odom_pub_->publish(
            make_odometry(x, pipeline_.covariance(), gyro_at(t) - x.bg, t, params_.odom_frame, params_.imu_frame));

    if (params_.publish_tf && !params_.tf_at_imu_rate) {
        tf_broadcaster_->sendTransform(make_transform(x, t, params_.odom_frame, params_.imu_frame));
    }

    if (params_.publish_registered_cloud && cloud_pub_->get_subscription_count() > 0) {
        // The deskewed scan is in the LiDAR frame at t.
        const Eigen::Isometry3d W_T_L = lidar_pose(x, params_.lio.I_T_L);

        std_msgs::msg::Header header;
        header.stamp    = to_ros_time(t);
        header.frame_id = params_.odom_frame;
        to_ros_cloud(pipeline_.deskewed_scan(), W_T_L, header, cloud_msg_);
        cloud_pub_->publish(cloud_msg_);
    }
}

// ------------------------------------------------------------------------------------------------ accumulated map

void TinyLioNode::queue_scan_for_map()
{
    // Copied before taking the lock, so this callback holds it only for a push_back.
    MapScan item{
            pipeline_.downsampled_scan(), lidar_pose(pipeline_.state(), params_.lio.I_T_L), pipeline_.state_time_sec()};
    std::lock_guard<std::mutex> lock(map_mutex_);
    scans_for_map_.push_back(std::move(item));
}

void TinyLioNode::add_queued_scans_to_map()
{
    std::vector<MapScan> scans;
    {
        std::lock_guard<std::mutex> lock(map_mutex_);
        scans.swap(scans_for_map_);
    }
    for (const MapScan& item : scans) {
        display_map_->add_scan(item.scan, item.W_T_L, item.time_sec);
    }
}

void TinyLioNode::publish_map()
{
    add_queued_scans_to_map(); // even without subscribers: a late one gets the whole map
    if (display_map_->num_points() > 0 && map_pub_->get_subscription_count() > 0) {
        map_pub_->publish(display_map_->message());
    }
}

void TinyLioNode::save_map()
{
    if (!display_map_ || params_.map_save_dir.empty()) {
        return;
    }
    add_queued_scans_to_map(); // the ones that arrived after the last tick of the timer
    if (display_map_->num_points() == 0) {
        RCLCPP_WARN(get_logger(), "the accumulated map is empty: nothing to save");
        return;
    }

    const std::filesystem::path path
            = (std::filesystem::absolute(params_.map_save_dir) / map_file_name()).lexically_normal();
    std::string error;
    if (display_map_->save_pcd(path, error)) {
        RCLCPP_INFO(get_logger(), "accumulated map saved: %s (%zu points)", path.c_str(), display_map_->num_points());
    } else {
        RCLCPP_ERROR(get_logger(), "the accumulated map was NOT saved: %s", error.c_str());
    }
}

} // namespace tiny_lio_ros
