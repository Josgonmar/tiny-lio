#pragma once

#include <Eigen/Geometry>
#include <cstdint>
#include <optional>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>

#include "tiny_lio_core/lidar/point_cloud.hpp"

namespace tiny_lio_ros {

// LiDAR families told apart by the fields of their sensor_msgs/PointCloud2 (no proprietary messages). What matters for
// the filter is only the per-point TIME field: its name, its type, its unit and what it is relative to.
//
//   type              time field     type      unit  relative to            other fields that identify it
//   Ouster            "t"            uint32    ns    header.stamp           reflectivity, ambient, range
//                     "t"            float32   s     header.stamp           ring        (MVSim simulated Ouster)
//   Velodyne          "time"         float32   s     header.stamp (*)       ring
//   HesaiOrRobosense  "timestamp"    float64   s     absolute (epoch)       ring        (same layout:
//   indistinguishable) Livox             "timestamp"    float64   ns    absolute (epoch)       tag, line
//   (livox_ros_driver2, PointCloud2)
//                     "offset_time"  uint32    ns    header.stamp           tag, line
//
// (*) Depending on the driver version the offsets can be NEGATIVE (stamp = end of the scan). The conversion handles it:
//     every time is first made absolute, then the earliest one becomes start_time_sec.
//
// These layouts come from the public drivers (ouster-ros, velodyne_pointcloud, HesaiLidar_ROS_2.0, rslidar_sdk,
// livox_ros_driver2) and can change between versions: check yours with
//   ros2 topic echo --once <topic> --field fields
// The time field may have any numeric type: it is read as such and converted to double, so a driver that uses float64
// for "time" or uint64 for "t" still works. The unit of "timestamp" is decided from its magnitude (see detect).
enum class LidarType {
    Ouster,
    Velodyne,
    HesaiOrRobosense,
    Livox
};

const char* to_string(LidarType type) noexcept;

// Where one numeric field lives inside a point of the message.
struct FieldAccessor
{
    std::uint32_t offset   = 0; // bytes from the start of the point
    std::uint8_t  datatype = 0; // sensor_msgs::msg::PointField::FLOAT32, UINT32, ...
};

// How to read the points of one LiDAR's messages. Detected once, from the first message, and reused.
struct CloudLayout
{
    LidarType     type = LidarType::Velodyne;
    FieldAccessor x, y, z;
    FieldAccessor time;
    std::string   time_field_name;
    bool          time_is_absolute  = false; // true: epoch time; false: offset from header.stamp
    double        time_scale_to_sec = 1.0;   // raw value · scale = seconds
};

// Detects the layout from the field names (and, for "timestamp", from the magnitude of the first point's value:
// >= 1e14 is epoch in ns, >= 1e6 is epoch in s, anything smaller is taken as an offset from the stamp in s).
// Returns std::nullopt and a human-readable `error` when x/y/z are missing or not float32/float64, when there is no
// known time field (a scan without per-point times cannot be deskewed), or when the message is empty.
std::optional<CloudLayout> detect_cloud_layout(const sensor_msgs::msg::PointCloud2& msg, std::string& error);

// PointCloud2 -> lidar::PointCloud (LiDAR frame, raw, each point with its own time).
//   - points with non-finite coordinates or time, and points exactly at the origin (no return), are skipped;
//   - every time is made absolute (stamp + offset, or the epoch value), the EARLIEST one becomes start_time_sec, and
//     offset_time_sec = t − start_time_sec >= 0, whatever the driver's convention for the stamp is.
// `out` is cleared first; reuse it to avoid allocations. Returns false (with `error`) if the message is inconsistent
// with itself or with the layout (big-endian data, a field outside point_step, data shorter than row_step · height).
// An empty result (no valid point) is not an error.
bool from_ros_cloud(
        const sensor_msgs::msg::PointCloud2& msg,
        const CloudLayout&                   layout,
        tiny_lio_core::lidar::PointCloud&    out,
        std::string&                         error);

// lidar::PointCloud -> PointCloud2 with x, y, z (float32), transformed by T (for instance W_T_L to publish a scan in
// the world frame). `msg` is resized and its data overwritten; reuse it to avoid allocations.
void to_ros_cloud(
        const tiny_lio_core::lidar::PointCloud& cloud,
        const Eigen::Isometry3d&                T,
        const std_msgs::msg::Header&            header,
        sensor_msgs::msg::PointCloud2&          msg);

} // namespace tiny_lio_ros
