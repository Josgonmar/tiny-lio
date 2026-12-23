#pragma once

#include <Eigen/Dense>

namespace tiny_lio_core::map {

// One LiDAR point as stored in the map: its position, its uncertainty and where it was seen from, all in the WORLD
// frame.
// (Not to be confused with Point3D, a raw return in the LiDAR frame at the instant it was measured.)
//
// The plane fit needs the positions and the plane covariance needs the covariances, so they travel
// together: one covariance per point, never out of order with its position.
struct MapPoint
{
    Eigen::Vector3d position   = Eigen::Vector3d::Zero(); // p_W: position in the world frame [m]
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero(); // Σ_p: covariance of p_W [m²], symmetric PSD; from point_covariance()

    // Origin of the LiDAR when it measured the point [m]. A beam stops at the first surface it meets, so this tells
    // which face of a wall was hit (see orient_towards in plane.hpp).
    Eigen::Vector3d sensor_position = Eigen::Vector3d::Zero();
};

} // namespace tiny_lio_core::map
