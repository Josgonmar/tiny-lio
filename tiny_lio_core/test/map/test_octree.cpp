#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/map/voxel_index.hpp"

using tiny_lio_core::map::child_center;
using tiny_lio_core::map::child_index;
using tiny_lio_core::map::Face;
using tiny_lio_core::map::find_leaf;
using tiny_lio_core::map::insert;
using tiny_lio_core::map::kMinPointsForPlaneFit;
using tiny_lio_core::map::kNumChildren;
using tiny_lio_core::map::layer_side_m;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::OctoNode;
using tiny_lio_core::map::OctoTreeParams;
using tiny_lio_core::map::plane_covariance;
using tiny_lio_core::map::plane_fit_params_for_layer;
using tiny_lio_core::map::PlaneMoments;
using tiny_lio_core::map::refit;
using tiny_lio_core::map::StoredPoint;
using tiny_lio_core::map::unpack_symmetric;
using tiny_lio_core::map::VoxelIndex;
using tiny_lio_core::map::voxel_center_world;

namespace {

constexpr double   kTol  = 1e-9;
// For what comes from the stored points: their offsets are floats (rounding < 3e-8 m per coordinate in a 1 m voxel).
constexpr double kStoredTolM = 1e-7;

constexpr unsigned kSeed = 7; // fixed: the tests are deterministic

constexpr double kPointSigmaM = 0.01; // 1 cm of noise per coordinate, the covariance given to every point

// Points per surface. 2 × 400 stays below max_points_per_node (1000): all of them are inserted into the
// root BEFORE it is split, and the cap would drop the excess.
constexpr int kPointsPerSurface = 400;

using Matrix6d = Eigen::Matrix<double, 6, 6>;

MapPoint make_point(const Eigen::Vector3d& position)
{
    MapPoint point;
    point.position   = position;
    point.covariance = kPointSigmaM * kPointSigmaM * Eigen::Matrix3d::Identity();
    return point;
}

// The points of a face back in the world frame. `node_center`: center of the node that holds them.
std::vector<MapPoint> to_map_points(const std::vector<StoredPoint>& stored_points, const Eigen::Vector3d& node_center)
{
    std::vector<MapPoint> points;
    for (const StoredPoint& stored : stored_points) {
        MapPoint point;
        point.position        = node_center + stored.offset_center.cast<double>();
        point.covariance      = unpack_symmetric(stored.packed_cov.cast<double>());
        point.sensor_position = stored.sensor_position.cast<double>();
        points.push_back(point);
    }
    return points;
}

// Root node of the voxel (0, 0, 0): the cube [0, 1)³, center (0.5, 0.5, 0.5).
OctoNode make_root(const OctoTreeParams& params)
{
    return OctoNode(voxel_center_world(VoxelIndex{0, 0, 0}, params.voxel_size_m), 0);
}

// `count` random points of the patch  origin + a·u + b·v,  a, b uniform in [0, 1) (u, v: unit vectors
// along the patch, so it is a 1 m × 1 m square) inserted into `root`. Noiseless: eigenvalue 0 is exactly 0.
void insert_patch(
        OctoNode&              root,
        const OctoTreeParams&  params,
        std::mt19937&          rng,
        int                    count,
        const Eigen::Vector3d& origin,
        const Eigen::Vector3d& u,
        const Eigen::Vector3d& v)
{
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int i = 0; i < count; ++i) {
        const double a = uniform(rng);
        const double b = uniform(rng);
        insert(root, make_point(origin + a * u + b * v), params);
    }
}

// The corner of a room inside the voxel: ground z = 0.2 (below the voxel center 0.5) and a wall x = 0.7
// (above it). They share the octants with x ≥ 0.5 and z < 0.5 and cross each other at the line x = 0.7, z = 0.2.
void insert_ground(OctoNode& root, const OctoTreeParams& params, std::mt19937& rng)
{
    insert_patch(root, params, rng, kPointsPerSurface, {0.0, 0.0, 0.2}, Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY());
}
void insert_wall(OctoNode& root, const OctoTreeParams& params, std::mt19937& rng)
{
    insert_patch(root, params, rng, kPointsPerSurface, {0.7, 0.0, 0.0}, Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ());
}

// A point on the ground far from the wall (alone in its octant) and one on the wall far from the ground.
const Eigen::Vector3d kGroundPoint(0.2, 0.2, 0.2);
const Eigen::Vector3d kWallPoint(0.7, 0.8, 0.8);

void collect_leaves(const OctoNode& node, std::vector<const OctoNode*>& leaves)
{
    if (node.is_leaf()) {
        leaves.push_back(&node);
        return;
    }
    for (const auto& child : node.children) {
        if (child)
            collect_leaves(*child, leaves);
    }
}

std::size_t count_points(const OctoNode& root)
{
    std::vector<const OctoNode*> leaves;
    collect_leaves(root, leaves);
    std::size_t total = 0;
    for (const OctoNode* leaf : leaves)
        total += leaf->face.points.size() + (leaf->back_face ? leaf->back_face->points.size() : 0);
    return total;
}

bool is_symmetric_psd(const Matrix6d& matrix)
{
    const double scale = std::max(matrix.cwiseAbs().maxCoeff(), 1e-300);
    if ((matrix - matrix.transpose()).cwiseAbs().maxCoeff() > 1e-9 * scale)
        return false;
    const Eigen::SelfAdjointEigenSolver<Matrix6d> solver(matrix);
    return solver.eigenvalues().minCoeff() >= -1e-9 * scale;
}

// The rule of Face: the fit exists if and only if there are enough points, and its sums describe ALL of them. The sums
// are compared exactly: they must be the ones of adding the stored points one by one, in order.
void expect_fit_matches_points(const Face& face)
{
    ASSERT_EQ(face.fit != nullptr, face.points.size() >= kMinPointsForPlaneFit) << face.points.size() << " points";
    if (!face.fit)
        return;

    PlaneMoments expected;
    for (const StoredPoint& point : face.points) expected.add(point);
    EXPECT_EQ(face.fit->moments.num_points, expected.num_points);
    EXPECT_EQ(face.fit->moments.sum_r, expected.sum_r);
    EXPECT_EQ(face.fit->moments.sum_rr, expected.sum_rr);
    EXPECT_EQ(face.fit->moments.sum_cov, expected.sum_cov);
    EXPECT_EQ(face.fit->moments.sum_r_cov, expected.sum_r_cov);
    EXPECT_EQ(face.fit->moments.sum_rr_cov, expected.sum_rr_cov);

    // Every projector has trace 1 (unit vectors), so the sum counts the points.
    EXPECT_NEAR(face.fit->sum_beam_projector.trace(), expected.num_points, 1e-9 * expected.num_points);
}

// Properties that must hold for any tree after refit(), whatever the points were:
//   - an internal node keeps nothing but its children (no points, no fit);
//   - a face has a fit exactly when it has enough points for it;
//   - children are placed and numbered as child_center / layer + 1 say;
//   - every point of a leaf is inside the cube of its leaf;
//   - a leaf with a plane has a symmetric PSD covariance;
//   - a leaf with enough points that is not a plane can only be there because it cannot split any more, or because it is
//     waiting: its plane is not wider than the range noise, or it contains its own beams.
void expect_tree_invariants(const OctoNode& node, const OctoTreeParams& params)
{
    const double half_side_m = 0.5 * layer_side_m(params.voxel_size_m, node.layer);

    if (node.is_leaf()) {
        expect_fit_matches_points(node.face);
        if (node.back_face)
            expect_fit_matches_points(*node.back_face);
        EXPECT_LE(node.face.points.size(), params.max_points_per_node);
        for (const StoredPoint& point : node.face.points) {
            EXPECT_LE(point.offset_center.cwiseAbs().maxCoeff(), half_side_m + kStoredTolM);
        }
        if (node.face.has_plane()) {
            EXPECT_TRUE(is_symmetric_psd(node.face.fit->plane_covariance));
        }
        if (node.face.points.size() >= kMinPointsForPlaneFit && !node.face.has_plane()) {
            EXPECT_TRUE(node.layer == params.max_layer || params.range_sigma_m > 0.0 || params.min_beam_angle_rad > 0.0)
                    << "layer " << node.layer;
        }
        EXPECT_FALSE(node.needs_refit);
        return;
    }

    EXPECT_TRUE(node.face.points.empty());
    EXPECT_EQ(node.face.points.capacity(), 0u); // the buffer was really released
    EXPECT_EQ(node.face.fit, nullptr);
    EXPECT_EQ(node.back_face, nullptr);
    for (int i = 0; i < kNumChildren; ++i) {
        const auto& child = node.children[static_cast<std::size_t>(i)];
        if (!child)
            continue;
        EXPECT_EQ(child->layer, node.layer + 1);
        EXPECT_LT((child->center_W - child_center(node.center_W, node.layer, i, params)).norm(), kTol);
        expect_tree_invariants(*child, params);
    }
}

} // namespace

// The index is 4 [x ≥ cx] + 2 [y ≥ cy] + [z ≥ cz]. Eight points, one per octant of the cube centered at
// (1, 2, 3), each 0.1 m away from the center on every axis, checked against the table written out by
// hand. A point exactly on a dividing plane belongs to the UPPER half (>=, as the lower face of a voxel
// belongs to that voxel in VoxelIndex): at the center itself all three bits are set.
TEST(OctoTreeTest, ChildIndexFollowsTheBitConvention)
{
    const Eigen::Vector3d center(1.0, 2.0, 3.0);
    constexpr double      d = 0.1;

    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(-d, -d, -d)), 0);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(-d, -d, +d)), 1);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(-d, +d, -d)), 2);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(-d, +d, +d)), 3);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(+d, -d, -d)), 4);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(+d, -d, +d)), 5);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(+d, +d, -d)), 6);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(+d, +d, +d)), 7);

    EXPECT_EQ(child_index(center, center), 7);
    EXPECT_EQ(child_index(center, center + Eigen::Vector3d(0.0, -d, -d)), 4); // x on the plane: upper
}

// The child center is a quarter of the PARENT side away on each axis (half of the child side), with +
// where the bit of the index is set. Hand-computed for the parent (1, 2, 3), side 1 (layer 0) and side
// 0.5 (layer 1); and for all 8 children, consistency with child_index (the center of child i is
// routed to i) and with the tiling (neighbouring children are half a parent side apart).
TEST(OctoTreeTest, ChildCenterIsAQuarterOfTheParentSideAway)
{
    const OctoTreeParams  params; // voxel_size_m = 1
    const Eigen::Vector3d parent(1.0, 2.0, 3.0);

    EXPECT_LT((child_center(parent, 0, 0, params) - Eigen::Vector3d(0.75, 1.75, 2.75)).norm(), kTol);
    EXPECT_LT((child_center(parent, 0, 7, params) - Eigen::Vector3d(1.25, 2.25, 3.25)).norm(), kTol);
    EXPECT_LT((child_center(parent, 0, 5, params) - Eigen::Vector3d(1.25, 1.75, 3.25)).norm(), kTol);
    EXPECT_LT((child_center(parent, 1, 2, params) - Eigen::Vector3d(0.875, 2.125, 2.875)).norm(), kTol);

    for (int i = 0; i < kNumChildren; ++i) {
        const Eigen::Vector3d center_i = child_center(parent, 0, i, params);
        EXPECT_EQ(child_index(parent, center_i), i);
    }
    // children 0 and 4 differ only in the x bit: their centers are half a parent side apart along x
    EXPECT_NEAR(child_center(parent, 0, 4, params).x() - child_center(parent, 0, 0, params).x(), 0.5, kTol);
    EXPECT_NEAR(child_center(parent, 0, 2, params).y() - child_center(parent, 0, 0, params).y(), 0.5, kTol);
    EXPECT_NEAR(child_center(parent, 0, 1, params).z() - child_center(parent, 0, 0, params).z(), 0.5, kTol);
}

// The side halves per layer, and so the L²/12 in-plane threshold falls by 4 per layer; the normal
// threshold (sensor noise) does not depend on the layer. Hand-computed: 0.1 · 1² / 12 at layer 0,
// 0.1 · (1/8)² / 12 at layer 3.
TEST(OctoTreeTest, ThresholdsScaleWithTheLayer)
{
    OctoTreeParams params;
    params.voxel_size_m           = 1.0;
    params.in_plane_fraction      = 0.1;
    params.max_normal_variance_m2 = 0.01;

    EXPECT_DOUBLE_EQ(layer_side_m(1.0, 0), 1.0);
    EXPECT_DOUBLE_EQ(layer_side_m(1.0, 3), 0.125);
    EXPECT_DOUBLE_EQ(layer_side_m(0.5, 2), 0.125);

    const auto layer0 = plane_fit_params_for_layer(params, 0);
    const auto layer3 = plane_fit_params_for_layer(params, 3);
    EXPECT_NEAR(layer0.min_in_plane_variance_m2, 0.1 / 12.0, 1e-15);
    EXPECT_NEAR(layer3.min_in_plane_variance_m2, 0.1 / 12.0 / 64.0, 1e-15);
    EXPECT_DOUBLE_EQ(layer0.max_normal_variance_m2, 0.01);
    EXPECT_DOUBLE_EQ(layer3.max_normal_variance_m2, 0.01);
}

// One surface in the voxel: the root stays a single leaf and becomes a plane. insert() must not fit
// anything by itself (that is refit's job, once per batch). After refit: normal along z, center at the
// height of the surface, and the stored covariance is exactly what plane_covariance gives (and is
// symmetric PSD).
TEST(OctoTreeTest, OnePlanarSurfaceStaysOneLeaf)
{
    const OctoTreeParams params;
    OctoNode             root = make_root(params);
    std::mt19937         rng(kSeed);

    insert_patch(root, params, rng, 300, {0.0, 0.0, 0.3}, Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY());
    EXPECT_TRUE(root.is_leaf());
    EXPECT_TRUE(root.needs_refit);
    EXPECT_FALSE(root.face.has_plane()); // inserted, not fitted yet

    refit(root, params);

    ASSERT_TRUE(root.is_leaf());
    EXPECT_FALSE(root.needs_refit);
    EXPECT_EQ(root.face.points.size(), 300u);
    ASSERT_TRUE(root.face.has_plane());
    EXPECT_NEAR(std::abs(root.face.fit->plane.eigenvectors.col(0).dot(Eigen::Vector3d::UnitZ())), 1.0, kTol);
    EXPECT_NEAR(root.face.fit->plane.center.z(), 0.3, kStoredTolM);

    const Matrix6d expected = plane_covariance(root.face.fit->plane, to_map_points(root.face.points, root.center_W));
    EXPECT_LT((root.face.fit->plane_covariance - expected).cwiseAbs().maxCoeff(), kTol);
    EXPECT_TRUE(is_symmetric_psd(root.face.fit->plane_covariance));
    EXPECT_GT(root.face.fit->plane_covariance.cwiseAbs().maxCoeff(), 0.0); // not left at zero
}

// With fewer than kMinPointsForPlaneFit points nothing can be said: the leaf waits (no split, no plane).
// With the next batch it gets fitted.
TEST(OctoTreeTest, TooFewPointsWaitForTheNextBatch)
{
    const OctoTreeParams params;
    OctoNode             root = make_root(params);
    std::mt19937         rng(kSeed);

    insert_patch(
            root, params, rng, static_cast<int>(kMinPointsForPlaneFit) - 1, {0.0, 0.0, 0.3}, Eigen::Vector3d::UnitX(),
            Eigen::Vector3d::UnitY());
    refit(root, params);
    EXPECT_TRUE(root.is_leaf());
    EXPECT_FALSE(root.face.has_plane());

    insert_patch(root, params, rng, 100, {0.0, 0.0, 0.3}, Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY());
    refit(root, params);
    EXPECT_TRUE(root.is_leaf());
    EXPECT_TRUE(root.face.has_plane());
}

// The fit appears with point number kMinPointsForPlaneFit and must include the ones that were waiting. In particular the
// plane goes through the mean of all of them.
TEST(OctoTreeTest, TheFitStartsWithAllThePointsThatWereWaiting)
{
    const OctoTreeParams params;
    OctoNode             root = make_root(params);
    std::mt19937         rng(kSeed);

    for (std::size_t count = 1; count <= kMinPointsForPlaneFit + 2; ++count) {
        insert_patch(root, params, rng, 1, {0.0, 0.0, 0.3}, Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY());
        ASSERT_EQ(root.face.points.size(), count);
        expect_fit_matches_points(root.face);
    }
    refit(root, params);
    ASSERT_TRUE(root.face.has_plane());

    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const MapPoint& point : to_map_points(root.face.points, root.center_W)) mean += point.position;
    mean /= static_cast<double>(root.face.points.size());
    EXPECT_LT((root.face.fit->plane.center - mean).norm(), kTol);
}

// Two surfaces (ground and wall) in the voxel: the root cannot be a plane, so it splits, and the
// children split further around the line where the surfaces meet. The result must (1) keep every
// point, (2) be a consistent tree, and (3) in the octants where only one surface lives, have a plane leaf
// with the right normal: z for the ground, x for the wall.
TEST(OctoTreeTest, TwoSurfacesSplitTheRoot)
{
    const OctoTreeParams params;
    OctoNode             root = make_root(params);
    std::mt19937         rng(kSeed);

    insert_ground(root, params, rng);
    insert_wall(root, params, rng);
    refit(root, params);

    EXPECT_FALSE(root.is_leaf());
    EXPECT_EQ(count_points(root), 2u * kPointsPerSurface);
    expect_tree_invariants(root, params);

    const OctoNode* ground = find_leaf(root, kGroundPoint);
    ASSERT_NE(ground, nullptr);
    ASSERT_TRUE(ground->face.has_plane());
    EXPECT_NEAR(std::abs(ground->face.fit->plane.eigenvectors.col(0).dot(Eigen::Vector3d::UnitZ())), 1.0, kTol);

    const OctoNode* wall = find_leaf(root, kWallPoint);
    ASSERT_NE(wall, nullptr);
    ASSERT_TRUE(wall->face.has_plane());
    EXPECT_NEAR(std::abs(wall->face.fit->plane.eigenvectors.col(0).dot(Eigen::Vector3d::UnitX())), 1.0, kTol);
}

// The failure that motivated "split on refit": the ground arrives first and the root is a plane. A later
// scan adds the wall to the same voxel. The refit now says "not a plane", so the root must split and
// keep the points it already had (PV-LIO frees them here), not stay as a leaf with mixed points that
// is never usable again.
TEST(OctoTreeTest, APlanarLeafSplitsWhenAnotherSurfaceArrivesLater)
{
    const OctoTreeParams params;
    OctoNode             root = make_root(params);
    std::mt19937         rng(kSeed);

    insert_ground(root, params, rng);
    refit(root, params);
    ASSERT_TRUE(root.is_leaf());
    ASSERT_TRUE(root.face.has_plane());

    insert_wall(root, params, rng);
    refit(root, params);

    EXPECT_FALSE(root.is_leaf());
    EXPECT_EQ(count_points(root), 2u * kPointsPerSurface);
    expect_tree_invariants(root, params);

    // the ground points of the first scan are still there, in a leaf that fits a horizontal plane
    const OctoNode* ground = find_leaf(root, kGroundPoint);
    ASSERT_NE(ground, nullptr);
    ASSERT_TRUE(ground->face.has_plane());
    EXPECT_NEAR(std::abs(ground->face.fit->plane.eigenvectors.col(0).dot(Eigen::Vector3d::UnitZ())), 1.0, kTol);
    EXPECT_NEAR(ground->face.fit->plane.center.z(), 0.2, kStoredTolM);
}

// max_points_per_node bounds a leaf: the extra points are dropped, and the ones kept are the first ones.
TEST(OctoTreeTest, AFullLeafDropsTheExtraPoints)
{
    OctoTreeParams params;
    params.max_points_per_node = 50;
    OctoNode root              = make_root(params);

    for (int i = 0; i < 100; ++i) insert(root, make_point({0.1 + 0.001 * i, 0.2, 0.3}), params);

    ASSERT_EQ(root.face.points.size(), 50u);
    const std::vector<MapPoint> points = to_map_points(root.face.points, root.center_W);
    EXPECT_NEAR(points.front().position.x(), 0.1, kStoredTolM);
    EXPECT_NEAR(points.back().position.x(), 0.1 + 0.001 * 49, kStoredTolM);
}

// max_layer limits the depth. With 0 the root can never split: two surfaces leave it as a leaf that is
// not a plane. With 1 it splits once and its children are leaves, even if some are not planes.
TEST(OctoTreeTest, MaxLayerLimitsTheSplit)
{
    {
        OctoTreeParams params;
        params.max_layer = 0;
        OctoNode     root = make_root(params);
        std::mt19937 rng(kSeed);
        insert_ground(root, params, rng);
        insert_wall(root, params, rng);
        refit(root, params);

        EXPECT_TRUE(root.is_leaf());
        EXPECT_FALSE(root.face.has_plane());
        EXPECT_EQ(root.face.points.size(), 2u * kPointsPerSurface);
        expect_tree_invariants(root, params);
    }
    {
        OctoTreeParams params;
        params.max_layer = 1;
        OctoNode     root = make_root(params);
        std::mt19937 rng(kSeed);
        insert_ground(root, params, rng);
        insert_wall(root, params, rng);
        refit(root, params);

        EXPECT_FALSE(root.is_leaf());
        std::vector<const OctoNode*> leaves;
        collect_leaves(root, leaves);
        for (const OctoNode* leaf : leaves) EXPECT_EQ(leaf->layer, 1);
        EXPECT_EQ(count_points(root), 2u * kPointsPerSurface);
        expect_tree_invariants(root, params);
    }
}

// refit() works only on the leaves that received points: a point inserted in the ground octant marks that
// leaf, and only that one; refit clears the mark.
TEST(OctoTreeTest, OnlyLeavesThatReceivedPointsAreMarkedForRefit)
{
    const OctoTreeParams params;
    OctoNode             root = make_root(params);
    std::mt19937         rng(kSeed);

    insert_ground(root, params, rng);
    insert_wall(root, params, rng);
    refit(root, params);

    insert(root, make_point(kGroundPoint), params);

    const OctoNode* ground = find_leaf(root, kGroundPoint);
    const OctoNode* wall   = find_leaf(root, kWallPoint);
    ASSERT_NE(ground, nullptr);
    ASSERT_NE(wall, nullptr);
    EXPECT_TRUE(ground->needs_refit);
    EXPECT_FALSE(wall->needs_refit);

    refit(root, params);
    EXPECT_FALSE(find_leaf(root, kGroundPoint)->needs_refit);
    EXPECT_TRUE(find_leaf(root, kGroundPoint)->face.has_plane());
}

// A solid blob (random points filling the voxel) has no planar structure at the coarse layers: the tree
// must split down, keep all the points, and stay consistent. (Not about the particular shape: it is a
// check of the invariants on a messy tree.)
TEST(OctoTreeTest, InvariantsHoldForASolidBlob)
{
    const OctoTreeParams params;
    OctoNode             root = make_root(params);
    std::mt19937         rng(kSeed);

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    constexpr int                          kNumPoints = 600;
    for (int i = 0; i < kNumPoints; ++i)
        insert(root, make_point({uniform(rng), uniform(rng), uniform(rng)}), params);
    refit(root, params);

    EXPECT_FALSE(root.is_leaf());
    EXPECT_EQ(count_points(root), static_cast<std::size_t>(kNumPoints));
    expect_tree_invariants(root, params);
}

// A second voxel_index helper used by the octree: the center of voxel (i, j, k) is (index + 1/2)·size.
TEST(OctoTreeTest, VoxelCenterIsInsideItsVoxel)
{
    const Eigen::Vector3d center = voxel_center_world(VoxelIndex{-3, 0, 5}, 0.5);
    EXPECT_LT((center - Eigen::Vector3d(-1.25, 0.25, 2.75)).norm(), kTol);
    EXPECT_EQ(tiny_lio_core::map::world_to_voxel_index(center, 0.5), (VoxelIndex{-3, 0, 5}));
}

// The same wall seen from each side: the normal follows the sensor, and the stored covariance is the one of THAT sign
// (Σ_nc flips, the other blocks do not). Unequal covariances, otherwise Σ_nc would be ~0 and prove nothing.
TEST(OctoTreeTest, TheNormalAndItsCovarianceFollowTheSideOfTheSensor)
{
    const OctoTreeParams                   params;
    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    std::vector<MapPoint> points;
    for (int i = 0; i < 50; ++i) {
        MapPoint point = make_point(Eigen::Vector3d(0.5, uniform(rng), uniform(rng)));
        point.covariance *= 1.0 + 10.0 * point.position.y();
        points.push_back(point);
    }

    OctoNode from_plus_x  = make_root(params);
    OctoNode from_minus_x = make_root(params);
    for (MapPoint point : points) {
        point.sensor_position = Eigen::Vector3d(4.0, 0.0, 0.0);
        insert(from_plus_x, point, params);
        point.sensor_position = Eigen::Vector3d(-4.0, 0.0, 0.0);
        insert(from_minus_x, point, params);
    }
    refit(from_plus_x, params);
    refit(from_minus_x, params);

    ASSERT_TRUE(from_plus_x.face.has_plane());
    ASSERT_TRUE(from_minus_x.face.has_plane());
    EXPECT_NEAR(from_plus_x.face.fit->plane.eigenvectors.col(0).x(), 1.0, kTol);
    EXPECT_NEAR(from_minus_x.face.fit->plane.eigenvectors.col(0).x(), -1.0, kTol);

    const Matrix6d&       plus     = from_plus_x.face.fit->plane_covariance;
    const Matrix6d&       minus    = from_minus_x.face.fit->plane_covariance;
    const Eigen::Matrix3d plus_nc  = plus.topRightCorner<3, 3>();
    const Eigen::Matrix3d minus_nc = minus.topRightCorner<3, 3>();
    ASSERT_GT(plus_nc.norm(), 1e-3 * std::sqrt(plus.topLeftCorner<3, 3>().norm() * plus.bottomRightCorner<3, 3>().norm()));
    EXPECT_LT((plus_nc + minus_nc).norm(), kTol * plus_nc.norm());
    EXPECT_LT((plus.topLeftCorner<3, 3>() - minus.topLeftCorner<3, 3>()).norm(), kTol * plus.norm());
    EXPECT_LT((plus.bottomRightCorner<3, 3>() - minus.bottomRightCorner<3, 3>()).norm(), kTol * plus.norm());
}

namespace {

// A wall of 5 cm seen from both sides: one side is x = 0.45 (seen from +x), the other x = 0.40 (seen from −x).
constexpr double kFrontX = 0.45;
constexpr double kBackX  = 0.40;

// `count` points of the side at x = `wall_x`, seen from 4 m away on the +x (`from_plus_x`) or −x side.
void insert_wall_side(
        OctoNode& root, const OctoTreeParams& params, std::mt19937& rng, int count, double wall_x, bool from_plus_x)
{
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int i = 0; i < count; ++i) {
        MapPoint point        = make_point({wall_x, uniform(rng), uniform(rng)});
        point.sensor_position = Eigen::Vector3d(from_plus_x ? 4.0 : -4.0, 0.5, 0.5);
        insert(root, point, params);
    }
}

void expect_face(const OctoNode& leaf, bool front, double expected_x, double expected_normal_x, std::size_t count)
{
    ASSERT_TRUE(front || leaf.back_face);
    const auto& face = front ? leaf.face : *leaf.back_face;
    EXPECT_EQ(face.points.size(), count);
    ASSERT_TRUE(face.has_plane());
    EXPECT_NEAR(face.fit->plane.center.x(), expected_x, kStoredTolM);
    EXPECT_NEAR(face.fit->plane.eigenvectors.col(0).x(), expected_normal_x, kTol);
    const Matrix6d expected_cov = plane_covariance(face.fit->plane, to_map_points(face.points, leaf.center_W));
    EXPECT_LT((face.fit->plane_covariance - expected_cov).cwiseAbs().maxCoeff(), kTol);
}

} // namespace

// The two sides of a thin wall are two planes, each on its real surface: not one in the middle. Both when they arrive in
// the same batch (the leaf is separated at its first fit) and one after the other (the known plane chooses the face).
TEST(OctoTreeTest, TheTwoSidesOfAThinWallAreTwoPlanes)
{
    const OctoTreeParams params;
    for (const bool same_batch : {true, false}) {
        std::mt19937 rng(kSeed);
        OctoNode     root = make_root(params);
        insert_wall_side(root, params, rng, 60, kFrontX, true);
        if (!same_batch)
            refit(root, params);
        insert_wall_side(root, params, rng, 40, kBackX, false);
        refit(root, params);

        ASSERT_TRUE(root.is_leaf());
        expect_face(root, true, kFrontX, 1.0, 60);
        expect_face(root, false, kBackX, -1.0, 40);
    }
}

// A surface seen from one side only never gets a second face, wherever on that side the sensor is.
TEST(OctoTreeTest, ASurfaceSeenFromOneSideHasOneFace)
{
    const OctoTreeParams                   params;
    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    OctoNode                               root = make_root(params);
    for (const double sensor_x : {-20.0, 0.0, 20.0}) {
        for (int i = 0; i < 30; ++i) {
            MapPoint point        = make_point({uniform(rng), uniform(rng), 0.3});
            point.sensor_position = Eigen::Vector3d(sensor_x, 0.0, 1.5);
            insert(root, point, params);
        }
        refit(root, params);
    }
    EXPECT_EQ(root.back_face, nullptr);
    EXPECT_EQ(root.face.points.size(), 90u);
}

// Flat ground with the noise its covariances claim, mapped from nearby and then seen from 40 m away by a sensor 0.3 m above
// it (0.4°). The error of a normal fitted to 10 points is enough to put that sensor below the plane in many of the
// trials, but never by a significant distance: the ground must not get a second face.
TEST(OctoTreeTest, ASurfaceSeenAtAShallowAngleHasOneFace)
{
    constexpr int    kTrials        = 200;
    constexpr int    kPointsPerSide = 10;
    constexpr double kGroundZ       = 0.5;
    constexpr double kSensorHeightM = 0.3;

    const OctoTreeParams                   params;
    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(0.05, 0.95);
    std::normal_distribution<double>       noise(0.0, kPointSigmaM);

    int planes          = 0;
    int below_the_plane = 0;
    for (int trial = 0; trial < kTrials; ++trial) {
        OctoNode   root             = make_root(params);
        const auto insert_seen_from = [&](const Eigen::Vector3d& sensor_position) {
            for (int i = 0; i < kPointsPerSide; ++i) {
                MapPoint point        = make_point({uniform(rng), uniform(rng), kGroundZ + noise(rng)});
                point.sensor_position = sensor_position;
                insert(root, point, params);
            }
            refit(root, params);
        };
        const Eigen::Vector3d far_sensor(40.0, 0.5, kGroundZ + kSensorHeightM);

        insert_seen_from({3.0, 0.5, kGroundZ + kSensorHeightM});
        if (!root.face.has_plane())
            continue; // 10 random points can be too close to a line
        ++planes;
        below_the_plane += signed_distance_to_plane(root.face.fit->plane, far_sensor) < 0.0 ? 1 : 0;

        insert_seen_from(far_sensor);
        EXPECT_EQ(root.back_face, nullptr) << "trial " << trial;
        EXPECT_EQ(root.face.points.size(), 2u * kPointsPerSide);
    }
    EXPECT_GT(planes, kTrials / 2);           // premises: most of the trials count, and the sign alone would have been
    EXPECT_GT(below_the_plane, kTrials / 10); // wrong often
}

// After separating, `face` is left with 3 points (no plane) and back_face has one. The next points must still find their
// face, with the normal of back_face reversed.
TEST(OctoTreeTest, TheFaceWithoutAPlaneStillGetsItsPoints)
{
    const OctoTreeParams params;
    std::mt19937         rng(kSeed);
    OctoNode             root = make_root(params);
    insert_wall_side(root, params, rng, 3, kFrontX, true); // the first point of the leaf decides which side is `face`
    insert_wall_side(root, params, rng, 12, kBackX, false);
    refit(root, params);

    ASSERT_TRUE(root.is_leaf());
    EXPECT_EQ(root.face.points.size(), 3u);
    EXPECT_EQ(root.face.fit, nullptr); // not even a fit: the side must come from back_face
    expect_face(root, false, kBackX, -1.0, 12);

    // The back first: `face` still has no fit when they arrive.
    insert_wall_side(root, params, rng, 20, kBackX, false);
    insert_wall_side(root, params, rng, 20, kFrontX, true);
    refit(root, params);
    expect_face(root, true, kFrontX, 1.0, 23);
    expect_face(root, false, kBackX, -1.0, 32);
}

// 3 + 3 points: enough for a mixed plane, not for a plane on either side. The mixed plane must not be used, no point may
// be lost, and the sides are separated when more points arrive.
TEST(OctoTreeTest, TooFewPointsOnBothSidesWaitWithoutAPlane)
{
    const OctoTreeParams params;
    std::mt19937         rng(kSeed);
    OctoNode             root = make_root(params);
    // The same wide triangle on each side: random points could be too close to a line, and the leaf would split.
    for (const bool from_plus_x : {true, false}) {
        for (const Eigen::Vector2d& yz : {Eigen::Vector2d(0.1, 0.1), Eigen::Vector2d(0.9, 0.1), Eigen::Vector2d(0.5, 0.9)}) {
            MapPoint point        = make_point({from_plus_x ? kFrontX : kBackX, yz.x(), yz.y()});
            point.sensor_position = Eigen::Vector3d(from_plus_x ? 4.0 : -4.0, 0.5, 0.5);
            insert(root, point, params);
        }
    }
    refit(root, params);

    ASSERT_TRUE(root.is_leaf());
    EXPECT_FALSE(root.face.has_plane());
    EXPECT_EQ(root.back_face, nullptr);
    EXPECT_EQ(root.face.points.size(), 6u);

    insert_wall_side(root, params, rng, 20, kFrontX, true);
    insert_wall_side(root, params, rng, 20, kBackX, false);
    refit(root, params);
    expect_face(root, true, kFrontX, 1.0, 23);
    expect_face(root, false, kBackX, -1.0, 23);
}

// The limit of points is per face: a full front must not keep the back out.
TEST(OctoTreeTest, AFullFaceDoesNotBlockTheOther)
{
    OctoTreeParams params;
    params.max_points_per_node = 50;
    std::mt19937 rng(kSeed);
    OctoNode     root = make_root(params);
    insert_wall_side(root, params, rng, 80, kFrontX, true);
    refit(root, params);
    insert_wall_side(root, params, rng, 30, kBackX, false);
    refit(root, params);

    expect_face(root, true, kFrontX, 1.0, 50);
    expect_face(root, false, kBackX, -1.0, 30);
}

// When the front stops being a plane (the ground arrives), the leaf splits and the points of BOTH faces go down.
TEST(OctoTreeTest, ASplitKeepsThePointsOfBothFaces)
{
    const OctoTreeParams params;
    std::mt19937         rng(kSeed);
    OctoNode             root = make_root(params);
    insert_wall_side(root, params, rng, 200, kFrontX, true);
    insert_wall_side(root, params, rng, 200, kBackX, false);
    refit(root, params);
    ASSERT_TRUE(root.back_face);

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int i = 0; i < 200; ++i) {
        MapPoint point        = make_point({kFrontX + (1.0 - kFrontX) * uniform(rng), uniform(rng), 0.1});
        point.sensor_position = Eigen::Vector3d(4.0, 0.5, 0.5);
        insert(root, point, params);
    }
    refit(root, params);

    ASSERT_FALSE(root.is_leaf());
    EXPECT_EQ(root.back_face, nullptr);
    EXPECT_EQ(count_points(root), 600u);

    // Far from the ground, each side is again a plane on its real surface.
    const OctoNode* wall = find_leaf(root, {kFrontX, 0.8, 0.8});
    ASSERT_NE(wall, nullptr);
    ASSERT_TRUE(wall->back_face);
    EXPECT_NEAR(wall->face.fit->plane.center.x(), kFrontX, kStoredTolM);
    EXPECT_NEAR(wall->back_face->fit->plane.center.x(), kBackX, kStoredTolM);
}

// The octant from the stored offset must be the one from the world position, also on the planes between octants (offset
// 0: upper half).
TEST(OctoTreeTest, ChildIndexFromTheOffsetMatchesTheWorldVersion)
{
    const Eigen::Vector3d center(0.5, -1.5, 2.5);
    for (const double x : {-0.25, 0.0, 0.25}) {
        for (const double y : {-0.25, 0.0, 0.25}) {
            for (const double z : {-0.25, 0.0, 0.25}) {
                const Eigen::Vector3d offset(x, y, z);
                EXPECT_EQ(child_index(offset.cast<float>()), child_index(center, center + offset)) << offset.transpose();
            }
        }
    }
}

// A split measures the offsets again from the centers of the children, once per layer. The point must stay at the same
// place in the world, with its own covariance and sensor position, also far from the origin.
TEST(OctoTreeTest, SplitsKeepThePointsInTheSamePlaceOfTheWorld)
{
    const OctoTreeParams params;
    std::mt19937         rng(kSeed);
    const VoxelIndex     far_voxel{1000, -2001, 10};
    OctoNode             root(voxel_center_world(far_voxel, params.voxel_size_m), 0);

    // Points everywhere in the voxel: no node is a plane, so they go down until there are too few or max_layer.
    std::uniform_real_distribution<double> offset_m(-0.499, 0.499);
    std::uniform_real_distribution<double> sensor_m(-10.0, 10.0);
    std::uniform_real_distribution<double> variance_m2(1e-4, 9e-4);
    std::vector<MapPoint>                  inserted;
    for (int i = 0; i < 500; ++i) {
        MapPoint point = make_point(root.center_W + Eigen::Vector3d(offset_m(rng), offset_m(rng), offset_m(rng)));
        point.covariance.diagonal() << variance_m2(rng), variance_m2(rng), variance_m2(rng);
        point.sensor_position = root.center_W + Eigen::Vector3d(sensor_m(rng), sensor_m(rng), sensor_m(rng));
        inserted.push_back(point);
        insert(root, point, params);
    }
    refit(root, params);
    ASSERT_FALSE(root.is_leaf());
    ASSERT_EQ(count_points(root), inserted.size());

    constexpr double kSensorTolM     = 2e-4;  // stored in the world frame: consecutive floats are 1.2e-4 m apart at 2 km
    constexpr double kCovarianceTol  = 1e-10; // [m²], the values are ~1e-4
    int              deepest_layer   = 0;
    for (const MapPoint& expected : inserted) {
        const OctoNode* leaf = find_leaf(root, expected.position);
        ASSERT_NE(leaf, nullptr);
        deepest_layer = std::max(deepest_layer, leaf->layer);

        std::vector<MapPoint> points = to_map_points(leaf->face.points, leaf->center_W);
        if (leaf->back_face) {
            const std::vector<MapPoint> back = to_map_points(leaf->back_face->points, leaf->center_W);
            points.insert(points.end(), back.begin(), back.end());
        }
        const auto found = std::find_if(points.begin(), points.end(), [&](const MapPoint& point) {
            return (point.position - expected.position).norm() < kStoredTolM;
        });
        ASSERT_NE(found, points.end());
        EXPECT_LT((found->covariance - expected.covariance).cwiseAbs().maxCoeff(), kCovarianceTol);
        EXPECT_LT((found->sensor_position - expected.sensor_position).norm(), kSensorTolM);
    }
    EXPECT_GE(deepest_layer, 2); // premise: the offsets were moved more than once
}

// One LiDAR ring on a wall 35 m away: a horizontal line of points, spread along the beam (x) by the range noise. The
// large leaves reject it with in_plane_fraction, but without the check the small ones (0.25 m and below) take it for a
// horizontal plane. With the check no leaf has a plane, however deep the tree goes.
TEST(OctoTreeTest, ARingSpreadByTheRangeNoiseIsNotAPlane)
{
    constexpr double      kRangeSigmaM = 0.03;
    const Eigen::Vector3d sensor(-35.0, 0.5, 0.3);

    std::normal_distribution<double>       wall_x(0.3, kRangeSigmaM);
    std::normal_distribution<double>       ring_z(0.3, 0.005);
    std::uniform_real_distribution<double> ring_y(0.0, 1.0);

    for (const double range_sigma_m : {0.0, kRangeSigmaM}) {
        OctoTreeParams params;
        params.range_sigma_m = range_sigma_m;

        std::mt19937 rng(kSeed); // the same points in both cases
        OctoNode     root = make_root(params);
        for (int i = 0; i < kPointsPerSurface; ++i) {
            MapPoint point        = make_point({wall_x(rng), ring_y(rng), ring_z(rng)});
            point.sensor_position = sensor;
            insert(root, point, params);
        }
        refit(root, params);
        expect_tree_invariants(root, params);

        std::vector<const OctoNode*> leaves;
        collect_leaves(root, leaves);
        int num_horizontal_planes = 0;
        int num_planes            = 0;
        for (const OctoNode* leaf : leaves) {
            if (!leaf->face.has_plane())
                continue;
            ++num_planes;
            if (std::abs(leaf->face.fit->plane.eigenvectors.col(0).z()) > 0.95)
                ++num_horizontal_planes;
        }

        if (range_sigma_m == 0.0)
            ASSERT_GE(num_horizontal_planes, 3); // premise: the points do pass the other conditions
        else
            EXPECT_EQ(num_planes, 0);
        EXPECT_EQ(count_points(root), static_cast<std::size_t>(kPointsPerSurface)); // rejected, not lost
    }
}

// A small patch of ground (25 cm, 7 cm of std) seen at a shallow angle is too narrow for a noise of 3 cm along the
// beam: no plane. As points seen from above arrive, less and less of its width can be noise, and it becomes a plane. The
// FIRST point is always a shallow one, so its sensor position alone would never let that happen.
TEST(OctoTreeTest, APatchSeenAgainFromAboveBecomesAPlane)
{
    OctoTreeParams params;
    params.voxel_size_m  = 0.25;
    params.range_sigma_m = 0.03;

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(0.0, params.voxel_size_m);
    OctoNode                               root = make_root(params);

    const auto insert_seen_from = [&](const Eigen::Vector3d& sensor, int count) {
        for (int i = 0; i < count; ++i) {
            MapPoint point        = make_point({uniform(rng), uniform(rng), 0.1});
            point.sensor_position = sensor;
            insert(root, point, params);
        }
        refit(root, params);
    };

    insert_seen_from({-20.0, 0.1, 0.5}, 50); // ~1° above the ground
    EXPECT_FALSE(root.face.has_plane());
    ASSERT_TRUE(root.is_leaf()); // it waits: splitting would only make it narrower

    insert_seen_from({0.1, 0.1, 20.0}, 200);
    EXPECT_TRUE(root.face.has_plane());
    expect_tree_invariants(root, params);
}

// One LiDAR ring on something with depth (a tree) 57 m away: the leaf takes the fan swept by the laser for a horizontal
// plane, also with the range noise check. With a minimum beam angle it waits, without splitting, until the surface is
// seen from another direction: here the same points, as if they were flat ground seen from above.
TEST(OctoTreeTest, TheFanOfOneRingIsNotAPlaneUntilItIsSeenFromAnotherDirection)
{
    constexpr double kMinBeamAngleRad = 2.0 * M_PI / 180.0;

    for (const double min_beam_angle_rad : {0.0, kMinBeamAngleRad}) {
        SCOPED_TRACE(testing::Message() << "min_beam_angle_rad = " << min_beam_angle_rad);
        OctoTreeParams params;
        params.range_sigma_m      = 0.03;
        params.min_beam_angle_rad = min_beam_angle_rad;

        std::mt19937                           rng(kSeed); // the same points in both cases
        std::uniform_real_distribution<double> uniform(0.1, 0.9);
        std::normal_distribution<double>       ring_z(0.3, 0.005);
        OctoNode                               root = make_root(params);

        const auto insert_seen_from = [&](const Eigen::Vector3d& sensor, int count) {
            for (int i = 0; i < count; ++i) {
                MapPoint point        = make_point({uniform(rng), uniform(rng), ring_z(rng)});
                point.sensor_position = sensor;
                insert(root, point, params);
            }
            refit(root, params);
            expect_tree_invariants(root, params);
            ASSERT_TRUE(root.is_leaf());
        };

        // The first sensor position is IN the fan, so it does not say which side is the front: the points seen from above
        // may go to either face.
        const auto has_plane = [&root] {
            return root.face.has_plane() || (root.back_face && root.back_face->has_plane());
        };

        insert_seen_from({-57.0, 0.5, 0.3}, 100);
        EXPECT_EQ(has_plane(), min_beam_angle_rad == 0.0); // premise: without the check it is a plane

        insert_seen_from({0.5, 0.5, 20.0}, 100);
        EXPECT_TRUE(has_plane());
        EXPECT_EQ(count_points(root), 200u);
    }
}
