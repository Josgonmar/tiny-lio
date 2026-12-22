#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/map/plane_moments.hpp"

namespace tiny_lio_core::map {

// A voxel of the map is an octree. Layer 0 is the voxel itself (side voxel_size_m); every split halves
// the side:  L(layer) = voxel_size_m / 2^layer.
//
// A node is in one of two states:
//   LEAF      holds points; once it has enough of them, also a Plane and its 6×6 covariance. No children.
//   INTERNAL  holds children only (no points, no plane).
// A leaf becomes internal when its fit says "not a plane" and it can still go deeper (layer < max_layer):
// its points are redistributed to the children. This also covers a plane that stops being one because
// later points of another surface fell in the same node (e.g. the ground, then a wall at a corner).

constexpr int    kNumChildren           = 8;        // octants of a cube
constexpr double kUniformVarianceFactor = 1.0 / 12; // variance of a uniform distribution of width L is L²/12

struct OctoTreeParams
{
    double voxel_size_m = 1.0; // side of a layer-0 node (the map voxel) [m]; PV-LIO: 1.0

    // Deepest layer a node can have (0 = never split). PV-LIO: 4, i.e. 6.25 cm leaves for 1 m voxels. Note
    // that kMinEigenGapM2 (1e-4 m²) is a minimum in-plane variance too: a patch of side L has at most
    // L²/12, so below L ≈ 3.5 cm nothing can be a plane whatever this says.
    int max_layer = 4;

    // Planarity thresholds, see plane_fit_params_for_layer:
    double max_normal_variance_m2 = 1e-2; // max variance along the normal [m²], any layer (sensor noise). PV-LIO: 0.01
    double in_plane_fraction      = 0.1;  // min in-plane variance as a fraction of the full patch value L²/12 [-]

    // A leaf stops accepting points when it has this many (extra points are dropped). It bounds the memory
    // and the cost of a split (O(N)); a refit does not depend on it. PV-LIO: 1000.
    std::size_t max_points_per_node = 1000;
};

struct OctoNode
{
    OctoNode(const Eigen::Vector3d& center, int node_layer) : center_W(center), layer(node_layer) {}

    Eigen::Vector3d center_W; // center of the cube [m], world frame
    int             layer;    // 0 = root voxel

    // --- leaf data (empty / default in internal nodes) ---
    std::vector<MapPoint>       points;  // kept for a future split: the children need them
    PlaneMoments                moments; // running sums over `points` about center_W: updated with every point added
    Plane                       plane;                                                  // valid only if plane.is_plane
    Eigen::Matrix<double, 6, 6> plane_covariance = Eigen::Matrix<double, 6, 6>::Zero(); // (n, c), see plane.hpp
    bool                        needs_refit      = false; // points were added since the last refit()

    // --- internal data (all null in leaves). Created on demand: an octant without points has no node ---
    std::array<std::unique_ptr<OctoNode>, kNumChildren> children;

    // Derived from the children, not a flag, so it cannot disagree with them. A split always creates at
    // least one child (a leaf is only split when it has points).
    bool is_leaf() const
    {
        return std::none_of(children.begin(), children.end(), [](const std::unique_ptr<OctoNode>& child) {
            return child != nullptr;
        });
    }
};

// Side of a node of layer `layer` [m]: voxel_size_m / 2^layer.
inline double layer_side_m(double voxel_size_m, int layer)
{
    return std::ldexp(voxel_size_m, -layer);
}

// Thresholds for `layer`. The extent of a patch scales with the node side L, the sensor noise does not:
//   max_normal_variance_m2   = params.max_normal_variance_m2                (same for every layer)
//   min_in_plane_variance_m2 = params.in_plane_fraction · L²/12             (L²/12: a fully covered patch)
PlaneFitParams plane_fit_params_for_layer(const OctoTreeParams& params, int layer);

// Which octant of the cube centered at `center` contains `point`: bit 2 = x, bit 1 = y, bit 0 = z, each
// set when point ≥ center on that axis (>= : the lower face belongs to the lower half, as in VoxelIndex).
// So child = 4 [x ≥ cx] + 2 [y ≥ cy] + [z ≥ cz], in 0..7.
int child_index(const Eigen::Vector3d& center, const Eigen::Vector3d& point);

// Center of child `index` (0..7) of a node with center `parent_center` and layer `parent_layer`: a quarter
// of the parent side away on each axis, + where the bit of `index` is set, − where it is not.
Eigen::Vector3d child_center(
        const Eigen::Vector3d& parent_center,
        int                    parent_layer,
        int                    index,
        const OctoTreeParams&  params);

// Adds `point` (world frame, MUST be inside the cube of `root`) to the leaf that contains it, creating the
// nodes on the way. It does NOT fit anything: call refit() after inserting a batch (e.g. one scan), so each
// node is fitted once per batch and not once per point. If the leaf is full
// (params.max_points_per_node) the point is dropped.
void insert(OctoNode& root, const MapPoint& point, const OctoTreeParams& params);

// Refits every leaf below `root` that received points since its last refit. A leaf with fewer than
// kMinPointsForPlaneFit points just waits. A leaf whose fit is a plane gets its plane_covariance computed.
// A leaf whose fit is NOT a plane is split (if layer < max_layer) and its children are refitted in turn.
void refit(OctoNode& root, const OctoTreeParams& params);

// Leaf of `root` whose cube contains `point`, or nullptr if that octant has no node (no point ever fell
// there). Meant for the correspondence search (step 5) and for tests.
const OctoNode* find_leaf(const OctoNode& root, const Eigen::Vector3d& point);

} // namespace tiny_lio_core::map
