#pragma once

#include <Eigen/Dense>
#include <optional>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/point_plane.hpp"
#include "tiny_lio_core/map/voxel_map.hpp"

namespace tiny_lio_core::map {

// One accepted match (point, plane of the map): what the IEKF update needs of it. Copies of the
// plane data, not a pointer into the tree: it stays valid after the map changes (insert_batch).
//
// Work in progress (step 5e): fields are added here as the filter needs them. The query point itself is not
// stored: the caller has it (and its LiDAR-frame version, which the filter's Jacobian needs).
struct Correspondence
{
    Eigen::Vector3d plane_normal
            = Eigen::Vector3d::UnitZ(); // n: unit normal of the matched plane (sign arbitrary, see Plane)
    Eigen::Vector3d    plane_center = Eigen::Vector3d::Zero(); // c: centroid of the plane [m], world frame
    PointPlaneResidual residual;                               // r [m] and σ² [m²] of this match
    int                layer = 0;                              // octree layer of the matched leaf (0 = whole voxel)
    double             score = 0.0; // log-likelihood used to choose between candidates (see below)
};

// Finds the plane of the map that best explains the world-frame point `point` (p_W [m], Σ_p [m²]), or
// std::nullopt if there is none.
//
// Search (VoxelMap / PV-LIO):
//   1. Find the root of the voxel that contains the point (VoxelMap::find_root). No voxel -> no match.
//   2. Visit EVERY leaf under that root (not only the one containing the point: a plane fitted in the
//      neighbouring octant can still be the right one near the boundary; the patch gate decides, not the cell).
//   3. For each face of the leaf with a plane: discard it if the sensor that saw the point (point.sensor_position) is
//      clearly behind it (sensor_is_behind). residual = point_plane_residual(plane, plane_covariance, point);
//      discard it unless passes_gates(...); otherwise it is a candidate.
//   4. Keep the candidate with the highest score:
//
//        score = −½ ( ln σ² + r²/σ² )  =  ln of the likelihood (1/σ) exp(−½ r²/σ²) up to a constant
//
//      The 1/σ factor makes a precise plane (small σ) win over an uncertain one that only looks close
//      because its σ is large (plain r²/σ² would favour the uncertain one). Ties are broken by whichever is
//      visited first (irrelevant in practice).
//
// Pure and read-only: it does not modify the map or keep any state, so several points can be searched in
// parallel (all callers only read the map; do not insert while searching).
//
// Fallback (PV-LIO), only when the steps above found no match: if the point is in the outer band of its voxel
// on some axis (neighbour_voxel_index), the same search is run on ONE neighbouring voxel, the one obtained by
// moving the voxel index by the steps of all the outer axes together: the voxel diagonally across an edge or
// corner, not the neighbours across a single face (a known limitation of PV-LIO, kept for now). It is also tried
// when the point's own voxel is empty (PV-LIO does not). A match found in the own voxel is never compared
// with the neighbour's: the fallback does not run.
std::optional<Correspondence> find_correspondence(
        const VoxelMap&   map,
        const MapPoint&   point,
        const GateParams& params) noexcept;

} // namespace tiny_lio_core::map
