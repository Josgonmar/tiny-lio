#include "tiny_lio_ros/display_map.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "tiny_lio_ros/msg_conversion.hpp"

namespace tiny_lio_ros {

namespace {

double checked_voxel_size(double voxel_size_m)
{
    if (!std::isfinite(voxel_size_m) || voxel_size_m <= 0.0) {
        throw std::invalid_argument("the voxel size of the display map must be finite and > 0");
    }
    return voxel_size_m;
}

} // namespace

DisplayMap::DisplayMap(double voxel_size_m, const std::string& frame_id) : occupied_(checked_voxel_size(voxel_size_m))
{
    msg_.header.frame_id = frame_id;
    msg_.height          = 1;
    msg_.is_dense        = true;
    sensor_msgs::PointCloud2Modifier modifier(msg_);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(0);
}

void DisplayMap::add_scan(const tiny_lio_core::lidar::PointCloud& scan, const Eigen::Isometry3d& W_T_L, double time_sec)
{
    msg_.header.stamp = to_ros_time(time_sec);
    if (scan.points.empty()) {
        return;
    }

    // Room for the whole scan, cut at the end to the points really added. The vector grows geometrically and never gives
    // memory back, so most scans do not allocate.
    const std::size_t                old_size = num_points();
    sensor_msgs::PointCloud2Modifier modifier(msg_);
    modifier.resize(old_size + scan.points.size());
    sensor_msgs::PointCloud2Iterator<float> out(msg_, "x"); // out[0], out[1], out[2] = x, y, z
    out += static_cast<int>(old_size);

    auto        voxels = occupied_.createAccessor(); // caches the last block visited: neighbouring points are cheap
    std::size_t added  = 0;
    for (const tiny_lio_core::lidar::Point3D& point : scan.points) {
        const Eigen::Vector3d p_W = W_T_L * point.xyz;
        if (!p_W.allFinite()) {
            continue;
        }
        const bool was_occupied = voxels.setCellOn(occupied_.posToCoord(p_W.x(), p_W.y(), p_W.z()));
        if (was_occupied) {
            continue;
        }
        out[0] = static_cast<float>(p_W.x());
        out[1] = static_cast<float>(p_W.y());
        out[2] = static_cast<float>(p_W.z());
        ++out;
        ++added;
    }
    modifier.resize(old_size + added);
}

} // namespace tiny_lio_ros
