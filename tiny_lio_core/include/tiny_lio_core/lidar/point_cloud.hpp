#pragma once

#include <Eigen/Dense>
#include <vector>

namespace tiny_lio_core::lidar {

// One LiDAR return. No ROS types here: the conversion from/to PointCloud2 (including the vendor
// time format, which must be turned into seconds) lives in tiny_lio_ros.
struct Point3D
{
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero(); // coordinates [m], in the frame the cloud is in (see Cloud)
    double          offset_time_sec = 0.0;         // time since Cloud::start_time_sec [s]
};

// One LiDAR scan.
//
// Frame: raw points are in the LiDAR frame AT THE INSTANT EACH POINT WAS MEASURED (start_time_sec +
// offset_time_sec). After deskewing, all points are in the LiDAR frame at one common reference time
// and offset_time_sec no longer has a meaning.
struct PointCloud
{
    std::vector<Point3D> points; // reserve() outside per-point loops
    double start_time_sec = 0.0; // timestamp of the point with offset 0 [s] (a double: a float cannot hold a Unix time)
};

} // namespace tiny_lio_core::lidar
