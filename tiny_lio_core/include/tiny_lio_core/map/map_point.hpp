#pragma once

#include <Eigen/Dense>

namespace tiny_lio_core::map {

// One LiDAR point as given to the map (and as used to query it): its position, its uncertainty and where it was seen
// from, all in the WORLD frame. The map keeps it as a StoredPoint, see below.
// (Not to be confused with Point3D, a raw return in the LiDAR frame at the instant it was measured.)
//
// The plane fit needs the positions and the plane covariance needs the covariances, so they travel
// together: one covariance per point, never out of order with its position.
struct MapPoint
{
    Eigen::Vector3d position = Eigen::Vector3d::Zero(); // p_W: position in the world frame [m]
    Eigen::Matrix3d covariance
            = Eigen::Matrix3d::Zero(); // Σ_p: covariance of p_W [m²], symmetric PSD; from point_covariance()

    // Origin of the LiDAR when it measured the point [m]. A beam stops at the first surface it meets, so this tells
    // which face of a wall was hit (see orient_towards in plane.hpp).
    Eigen::Vector3d sensor_position = Eigen::Vector3d::Zero();
};

// The same point as kept in a leaf of the octree. The points are most of the memory of the map, so it is compact: 48 bytes
// instead of the 120 of a MapPoint. Built by to_stored_point (plane_moments.hpp).
//
// The position is relative to the center of the node that holds the point, so a float is enough: |r| < 1 m in a 1 m voxel
// has a rounding error below 1e-7 m, wherever the node is. (A world position would lose ~1e-4 m at 2 km.) The price is
// that the offset means nothing without its node, and must be recomputed when the point moves to a child.
struct StoredPoint
{
    Eigen::Vector3f offset_center = Eigen::Vector3f::Zero(); // r = p_W − (center of the node), world axes [m]

    // Σ_p [m²]: the 6 distinct elements of MapPoint::covariance, in the order of PackedSym3: (00, 11, 22, 01, 02, 12).
    Eigen::Matrix<float, 6, 1> packed_cov = Eigen::Matrix<float, 6, 1>::Zero();

    // Same as MapPoint::sensor_position: world frame [m], NOT relative to the node. Its rounding does not matter: it is
    // only used to know on which side of a plane the sensor was.
    Eigen::Vector3f sensor_position = Eigen::Vector3f::Zero();
};
static_assert(sizeof(StoredPoint) == 48, "StoredPoint must stay compact: the map keeps millions of them");

} // namespace tiny_lio_core::map
