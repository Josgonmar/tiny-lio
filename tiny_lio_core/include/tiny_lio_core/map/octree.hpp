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
//
// The two sides of a thin wall can fall in the same leaf. Fitted together they give one plane in the middle of the
// wall, where there is no surface. A beam only hits the side that faces the sensor, so the points are told apart by the
// sensor position s they were seen from: the sign of nᵀ (s − c), with n and c of the plane of the leaf, when it is
// significant (see sensor_is_behind). Each side is a Face with its own points and plane.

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

    // σ_r, noise of the LiDAR along the beam [m]: a plane must be clearly wider than it, see is_wider_than_range_noise.
    // 0 disables the check. LioPipeline always sets it from the sigmas of the sensor model, so that there is one value.
    double range_sigma_m = 0.0;

    // Minimum angle between a plane and the beams that built it [rad], see is_crossed_by_its_beams. 0 disables the check.
    double min_beam_angle_rad = 0.0;

    // A face of a leaf stops accepting points when it has this many (extra points are dropped). It bounds the memory
    // and the cost of a split (O(N)); a refit does not depend on it. PV-LIO: 1000.
    std::size_t max_points_per_node = 1000;
};

// What it takes to fit a plane to the points of a face, and the result.
struct FaceFit
{
    PlaneMoments moments; // running sums over ALL the points of the face, about the node's center_W

    // Σ u_i u_iᵀ over the same points, u_i: unit vector of the beam of point i, world axes [-]. For
    // is_wider_than_range_noise and is_crossed_by_its_beams.
    Eigen::Matrix3d sum_beam_projector = Eigen::Matrix3d::Zero();

    Plane plane; // valid only if plane.is_plane. Its normal points to the side the face was seen from
    Eigen::Matrix<double, 6, 6> plane_covariance = Eigen::Matrix<double, 6, 6>::Zero(); // (n, c), see plane.hpp
};

// One surface seen inside a leaf: its points and, once there are enough of them, the plane fitted to them.
//
// `fit` exists if and only if there are at least kMinPointsForPlaneFit points. A FaceFit takes about 1 kB, and most
// nodes have nothing to fit: the internal ones (no points) and the leaves with too few points (at most 4 · 48 B).
struct Face
{
    std::vector<StoredPoint> points; // kept for a future split: the children need them. Offsets from center_W
    std::unique_ptr<FaceFit> fit;    // null: too few points. Not null does NOT mean that there is a plane: has_plane()

    // Check it before reading fit->plane or fit->plane_covariance.
    bool has_plane() const noexcept { return fit != nullptr && fit->plane.is_plane; }
};

struct OctoNode
{
    OctoNode(const Eigen::Vector3d& center, int node_layer) : center_W(center), layer(node_layer) {}

    Eigen::Vector3d center_W; // center of the cube [m], world frame
    int             layer;    // 0 = root voxel

    // --- leaf data (empty / default in internal nodes) ---
    // While no plane is known, all the points are in `face`. The other side of the surface, back_face, exists only once
    // points seen from there arrived. After refit(), if back_face exists at least one of the two has a plane, so there
    // is always a normal to choose the face of the next point.
    Face                  face;
    std::unique_ptr<Face> back_face;
    bool                  needs_refit = false; // points were added since the last refit()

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

// The same, from the offset of the point from the center, r = point − center:  x ≥ cx  <=>  r_x ≥ 0.
int child_index(const Eigen::Vector3f& offset_center);

// Center of child `index` (0..7) of a node with center `parent_center` and layer `parent_layer`: a quarter
// of the parent side away on each axis, + where the bit of `index` is set, − where it is not.
Eigen::Vector3d child_center(
        const Eigen::Vector3d& parent_center,
        int                    parent_layer,
        int                    index,
        const OctoTreeParams&  params);

// Adds `point` (world frame, MUST be inside the cube of `root`) to the leaf that contains it, creating the
// nodes on the way. It does NOT fit anything: call refit() after inserting a batch (e.g. one scan), so each
// node is fitted once per batch and not once per point. If the leaf has a plane, the point goes to the face that its
// sensor position can see (in doubt, to the face that has the plane). If that face is full (params.max_points_per_node)
// the point is dropped.
void insert(OctoNode& root, const MapPoint& point, const OctoTreeParams& params);

// Refits every leaf below `root` that received points since its last refit. A leaf with fewer than
// kMinPointsForPlaneFit points just waits. A leaf whose fit is a plane gets its normal oriented towards the sensor
// position of its first point, and its plane_covariance computed.
// The first time a leaf gets a plane, the points seen from the other side are moved to back_face and both faces are
// fitted again. That is O(N), but only then: later points go straight to their face.
// A fit that is a plane but not clearly wider than the range noise (see is_wider_than_range_noise), or that contains its
// own beams (see is_crossed_by_its_beams), is not used, and the leaf waits for more points instead of splitting: its
// children would see the same ring, with the same noise.
// A leaf with a face whose fit is NOT a plane is split (if layer < max_layer): the points of both faces go to the
// children, which are refitted in turn.
void refit(OctoNode& root, const OctoTreeParams& params);

// Leaf of `root` whose cube contains `point`, or nullptr if that octant has no node (no point ever fell
// there). Meant for the correspondence search (step 5) and for tests.
const OctoNode* find_leaf(const OctoNode& root, const Eigen::Vector3d& point);

} // namespace tiny_lio_core::map
