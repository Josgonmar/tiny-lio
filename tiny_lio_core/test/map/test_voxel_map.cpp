#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/voxel_map.hpp"

using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::OctoNode;
using tiny_lio_core::map::OctoTreeParams;
using tiny_lio_core::map::VoxelMap;

namespace {

constexpr double   kTol  = 1e-9;
constexpr unsigned kSeed = 11; // fixed: the tests are deterministic

// For the positions of the planes: the map keeps the offsets of its points as floats (rounding < 3e-8 m per coordinate).
constexpr double kStoredTolM = 1e-7;

MapPoint make_point(const Eigen::Vector3d& position)
{
    MapPoint point;
    point.position   = position;
    point.covariance = 1e-4 * Eigen::Matrix3d::Identity(); // 1 cm of noise per coordinate
    return point;
}

// `count` random points of the rectangle  origin + a·u + b·v,  a ∈ [0, size_u), b ∈ [0, size_v).
std::vector<MapPoint> make_patch(
        std::mt19937&          rng,
        int                    count,
        const Eigen::Vector3d& origin,
        const Eigen::Vector3d& u,
        double                 size_u,
        const Eigen::Vector3d& v,
        double                 size_v)
{
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<MapPoint>                  points;
    for (int i = 0; i < count; ++i)
        points.push_back(make_point(origin + uniform(rng) * size_u * u + uniform(rng) * size_v * v));
    return points;
}

double normal_alignment(const OctoNode& leaf, const Eigen::Vector3d& axis)
{
    return std::abs(leaf.face.plane.eigenvectors.col(0).dot(axis));
}

} // namespace

// Nothing inserted: no voxels, and a lookup finds nothing (nullptr, not a crash).
TEST(VoxelMapTest, EmptyMapFindsNothing)
{
    const VoxelMap map{OctoTreeParams{}};
    EXPECT_EQ(map.num_voxels(), 0u);
    EXPECT_EQ(map.find_leaf(Eigen::Vector3d(0.5, 0.5, 0.5)), nullptr);
}

// Each point goes to the voxel of its position, negative coordinates included (floor, not truncation).
// Three points in three different voxels -> 3 voxels; a point in a fourth voxel finds nothing; two
// points in the same voxel make a single one.
TEST(VoxelMapTest, PointsGoToTheVoxelOfTheirPosition)
{
    VoxelMap map{OctoTreeParams{}};
    map.insert_batch({
            make_point({0.5, 0.5, 0.5}),    // voxel (0, 0, 0)
            make_point({-0.5, 0.5, 0.5}),   // voxel (−1, 0, 0): −0.5 is NOT in voxel 0
            make_point({2.5, -3.5, 10.5}),  // voxel (2, −4, 10)
            make_point({0.6, 0.6, 0.6}),    // same voxel as the first one
    });

    EXPECT_EQ(map.num_voxels(), 3u);

    const OctoNode* origin = map.find_leaf({0.5, 0.5, 0.5});
    ASSERT_NE(origin, nullptr);
    EXPECT_EQ(origin->face.points.size(), 2u);
    EXPECT_LT((origin->center_W - Eigen::Vector3d(0.5, 0.5, 0.5)).norm(), kTol);

    const OctoNode* negative = map.find_leaf({-0.5, 0.5, 0.5});
    ASSERT_NE(negative, nullptr);
    EXPECT_EQ(negative->face.points.size(), 1u);
    EXPECT_LT((negative->center_W - Eigen::Vector3d(-0.5, 0.5, 0.5)).norm(), kTol);

    EXPECT_NE(map.find_leaf({2.7, -3.2, 10.1}), nullptr);
    EXPECT_EQ(map.find_leaf({5.5, 5.5, 5.5}), nullptr); // empty voxel
}

// The voxel size is a parameter: with 0.5 m the point (0.6, 0.1, 0.1) is in voxel (1, 0, 0), whose center
// is (0.75, 0.25, 0.25) (hand-computed: (index + 1/2) · 0.5).
TEST(VoxelMapTest, VoxelSizeIsAParameter)
{
    OctoTreeParams params;
    params.voxel_size_m = 0.5;
    VoxelMap map{params};
    map.insert_batch({make_point({0.6, 0.1, 0.1})});

    const OctoNode* leaf = map.find_leaf({0.6, 0.1, 0.1});
    ASSERT_NE(leaf, nullptr);
    EXPECT_LT((leaf->center_W - Eigen::Vector3d(0.75, 0.25, 0.25)).norm(), kTol);
}

// A flat floor of 3 m × 3 m at z = 0.2 spans 9 voxels. After ONE batch each of them has been refitted:
// the root of each voxel is a plane leaf with a vertical normal and a center at z = 0.2.
TEST(VoxelMapTest, AFloorGivesOnePlanePerVoxel)
{
    constexpr int kFloorPointsPerSquareMeter = 200;
    constexpr int kFloorSideM                = 3;

    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};
    map.insert_batch(make_patch(
            rng, kFloorPointsPerSquareMeter * kFloorSideM * kFloorSideM, {0.0, 0.0, 0.2}, Eigen::Vector3d::UnitX(),
            kFloorSideM, Eigen::Vector3d::UnitY(), kFloorSideM));

    EXPECT_EQ(map.num_voxels(), 9u);
    for (int x = 0; x < kFloorSideM; ++x) {
        for (int y = 0; y < kFloorSideM; ++y) {
            const OctoNode* leaf = map.find_leaf({x + 0.5, y + 0.5, 0.2});
            ASSERT_NE(leaf, nullptr) << "voxel " << x << ", " << y;
            ASSERT_TRUE(leaf->face.plane.is_plane) << "voxel " << x << ", " << y;
            EXPECT_NEAR(normal_alignment(*leaf, Eigen::Vector3d::UnitZ()), 1.0, kTol);
            EXPECT_NEAR(leaf->face.plane.center.z(), 0.2, kStoredTolM);
        }
    }
}

// The map is incremental: a second batch (a later scan) adds a wall to a voxel that already has its floor.
// That voxel splits (floor and wall are kept, in different leaves); another voxel that the second batch
// did not touch keeps being the same plane leaf.
TEST(VoxelMapTest, ALaterBatchCanSplitAnExistingVoxel)
{
    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};

    // batch 1: floor of 2 m × 1 m = voxels (0, 0, 0) and (1, 0, 0)
    map.insert_batch(make_patch(rng, 800, {0.0, 0.0, 0.2}, Eigen::Vector3d::UnitX(), 2.0, Eigen::Vector3d::UnitY(), 1.0));
    ASSERT_EQ(map.num_voxels(), 2u);
    const OctoNode* before = map.find_leaf({0.2, 0.2, 0.2});
    ASSERT_NE(before, nullptr);
    ASSERT_TRUE(before->face.plane.is_plane);

    // batch 2: a wall x = 0.7 inside voxel (0, 0, 0) only
    map.insert_batch(make_patch(rng, 400, {0.7, 0.0, 0.0}, Eigen::Vector3d::UnitY(), 1.0, Eigen::Vector3d::UnitZ(), 1.0));
    EXPECT_EQ(map.num_voxels(), 2u);

    const OctoNode* floor_leaf = map.find_leaf({0.2, 0.2, 0.2}); // far from the wall: floor only
    ASSERT_NE(floor_leaf, nullptr);
    EXPECT_TRUE(floor_leaf->face.plane.is_plane);
    EXPECT_NEAR(normal_alignment(*floor_leaf, Eigen::Vector3d::UnitZ()), 1.0, kTol);
    EXPECT_GT(floor_leaf->layer, 0); // it is a child now, not the root

    const OctoNode* wall_leaf = map.find_leaf({0.7, 0.8, 0.8}); // far from the floor: wall only
    ASSERT_NE(wall_leaf, nullptr);
    EXPECT_TRUE(wall_leaf->face.plane.is_plane);
    EXPECT_NEAR(normal_alignment(*wall_leaf, Eigen::Vector3d::UnitX()), 1.0, kTol);

    const OctoNode* untouched = map.find_leaf({1.5, 0.5, 0.2}); // voxel (1, 0, 0)
    ASSERT_NE(untouched, nullptr);
    EXPECT_EQ(untouched->layer, 0);
    EXPECT_TRUE(untouched->face.plane.is_plane);
}

// Adding many other voxels makes the hash table rehash. The OctoNode of an existing voxel must not move
// (the nodes of an unordered_map are stable): a pointer taken before is the same object after, and the
// points of the voxel are intact.
TEST(VoxelMapTest, ExistingVoxelsDoNotMoveWhenTheMapGrows)
{
    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};
    map.insert_batch(make_patch(rng, 100, {0.0, 0.0, 0.2}, Eigen::Vector3d::UnitX(), 1.0, Eigen::Vector3d::UnitY(), 1.0));

    const OctoNode* before = map.find_leaf({0.5, 0.5, 0.2});
    ASSERT_NE(before, nullptr);
    const std::size_t num_points_before = before->face.points.size();

    constexpr int kManyVoxels = 500; // far more than the initial bucket count
    std::vector<MapPoint> far_points;
    for (int i = 1; i <= kManyVoxels; ++i) far_points.push_back(make_point({i + 0.5, 0.5, 0.5}));
    map.insert_batch(far_points);

    EXPECT_EQ(map.num_voxels(), static_cast<std::size_t>(kManyVoxels) + 1u);
    EXPECT_EQ(map.find_leaf({0.5, 0.5, 0.2}), before);
    EXPECT_EQ(before->face.points.size(), num_points_before);
}

// find_root gives the layer-0 node of the voxel of the point (even when that node has split and is
// internal), the same node for every point of the voxel, and nullptr for a voxel with no points.
// find_leaf must agree with it: it is the descent of that same root.
TEST(VoxelMapTest, FindRootReturnsTheVoxelRootOrNullptr)
{
    VoxelMap map{OctoTreeParams{}};
    EXPECT_EQ(map.find_root({0.5, 0.5, 0.5}), nullptr);

    std::mt19937 rng(kSeed);
    map.insert_batch(make_patch(rng, 50, {0.0, 0.0, 0.0}, Eigen::Vector3d::UnitX(), 1.0, Eigen::Vector3d::UnitY(), 1.0));
    map.insert_batch(make_patch(rng, 50, {0.0, 0.0, 0.0}, Eigen::Vector3d::UnitX(), 1.0, Eigen::Vector3d::UnitZ(), 1.0));

    const OctoNode* root = map.find_root({0.2, 0.3, 0.4});
    ASSERT_NE(root, nullptr);
    EXPECT_EQ(root->layer, 0);
    EXPECT_LT((root->center_W - Eigen::Vector3d(0.5, 0.5, 0.5)).norm(), kTol);
    EXPECT_EQ(map.find_root({0.9, 0.8, 0.7}), root); // same voxel, same node
    EXPECT_FALSE(root->is_leaf());                   // floor + wall: it split, and it is still the root

    EXPECT_EQ(map.find_root({1.5, 0.5, 0.5}), nullptr);      // neighbouring voxel, no points
    EXPECT_EQ(map.find_root({-0.5, 0.5, 0.5}), nullptr);     // negative side: floor, not truncation
    EXPECT_NE(map.find_leaf({0.2, 0.3, 0.4}), root);         // a leaf, not the root
}
