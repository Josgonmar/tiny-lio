#pragma once

#include <Eigen/Dense>
#include <bonxai/bonxai.hpp>
#include <cstddef>
#include <filesystem>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <string>

#include "tiny_lio_core/lidar/point_cloud.hpp"

namespace tiny_lio_ros {

// The accumulated map, for visualization only: the filter never reads it. It is NOT the VoxelMap, but it is built from
// the same scans and poses. A point never moves once added (no loop closure), so the cloud can be built incrementally.
//
// It keeps the first point that falls in each display voxel, so its size depends on the explored area and not on the
// time. The occupied voxels are a Bonxai grid without values (about one bit per voxel); the points are appended
// directly to the message, which is therefore always ready to be published.
//
// Not thread-safe.
class DisplayMap
{
  public:
    // voxel_size_m: side of a display voxel [m], must be finite and > 0 (std::invalid_argument).
    // frame_id: the world frame, of the message.
    DisplayMap(double voxel_size_m, const std::string& frame_id);

    // Adds a scan. W_T_L: pose of the LiDAR in the world at the reference time of the (deskewed) scan, `time_sec` [s],
    // which becomes the stamp of the message. Points that are not finite in the world are skipped.
    void add_scan(const tiny_lio_core::lidar::PointCloud& scan, const Eigen::Isometry3d& W_T_L, double time_sec);

    // x, y, z (float32) in the world frame. Valid until the next add_scan.
    const sensor_msgs::msg::PointCloud2& message() const noexcept { return msg_; }
    std::size_t                          num_points() const noexcept { return msg_.width; }

    // Writes the points to `path` as a binary PCD file (x, y, z float32, world frame), which PCL, CloudCompare and
    // Open3D can read. The directory must exist. The file appears under its name only when it is complete: an
    // interrupted save leaves at most a "<path>.tmp". Returns false, with the reason in `error`, if it cannot be
    // written.
    bool save_pcd(const std::filesystem::path& path, std::string& error) const;

  private:
    Bonxai::BinaryVoxelGrid       occupied_;
    sensor_msgs::msg::PointCloud2 msg_;
};

} // namespace tiny_lio_ros
