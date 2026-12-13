#include <gtest/gtest.h>

#include <unordered_map>

#include "tiny_lio_core/map/voxel_index.hpp"

using tiny_lio_core::map::VoxelIndex;
using tiny_lio_core::map::VoxelIndexHash;
using tiny_lio_core::map::world_to_voxel_index;

namespace {

constexpr double kVoxelSizeM = 1.0;

VoxelIndex index_of(double x, double y, double z, double voxel_size_m = kVoxelSizeM)
{
    return world_to_voxel_index(Eigen::Vector3d(x, y, z), voxel_size_m);
}

} // namespace

// Positive coordinates: the lower face belongs to the voxel, the upper face to the next one.
//   [0, 1) -> 0,  1.0 -> 1
TEST(VoxelIndexTest, PositiveCoordinatesAndBoundaries)
{
    EXPECT_EQ(index_of(0.0, 0.0, 0.0), (VoxelIndex{0, 0, 0}));
    EXPECT_EQ(index_of(0.5, 0.5, 0.5), (VoxelIndex{0, 0, 0}));
    EXPECT_EQ(index_of(0.9999, 0.9999, 0.9999), (VoxelIndex{0, 0, 0}));
    EXPECT_EQ(index_of(1.0, 1.0, 1.0), (VoxelIndex{1, 1, 1}));
    EXPECT_EQ(index_of(2.5, 0.2, 7.9), (VoxelIndex{2, 0, 7}));
}

// Negative coordinates are where a plain integer cast fails: it truncates toward zero, so −0.0001
// would land in voxel 0 (the same voxel as +0.0001) and the voxel around the origin would be
// twice as big. With floor: [−1, 0) -> −1, and the point exactly on −1.0 belongs to voxel −1
// (PV-LIO's "cast, then subtract 1" gives −2 there).
TEST(VoxelIndexTest, NegativeCoordinatesUseFloor)
{
    EXPECT_EQ(index_of(-0.0001, -0.0001, -0.0001), (VoxelIndex{-1, -1, -1}));
    EXPECT_EQ(index_of(-0.5, -0.5, -0.5), (VoxelIndex{-1, -1, -1}));
    EXPECT_EQ(index_of(-1.0, -1.0, -1.0), (VoxelIndex{-1, -1, -1}));
    EXPECT_EQ(index_of(-1.0001, -1.0001, -1.0001), (VoxelIndex{-2, -2, -2}));
    EXPECT_EQ(index_of(-2.5, 0.5, -0.2), (VoxelIndex{-3, 0, -1}));
}

// A voxel of 0.5 m: boundaries at multiples of 0.5.   0.74 / 0.5 = 1.48 -> 1,  −0.74 / 0.5 = −1.48 -> −2
TEST(VoxelIndexTest, VoxelSizeScalesTheGrid)
{
    constexpr double kHalfMeterVoxelM = 0.5;
    EXPECT_EQ(index_of(0.74, 0.49, 0.5, kHalfMeterVoxelM), (VoxelIndex{1, 0, 1}));
    EXPECT_EQ(index_of(-0.74, -0.25, -0.5, kHalfMeterVoxelM), (VoxelIndex{-2, -1, -1}));
}

// Far from the origin the answer must still be exact (double, no float rounding): 1 km away, a
// point 1 mm inside a voxel must not slip into its neighbour.
TEST(VoxelIndexTest, FarFromTheOriginIsStillExact)
{
    EXPECT_EQ(index_of(1000.001, -1000.001, 999.999), (VoxelIndex{1000, -1001, 999}));
    EXPECT_EQ(index_of(1.0e6 + 0.5, 0.0, 0.0), (VoxelIndex{1000000, 0, 0}));
}

// Equal indices must hash equally (required by unordered_map), and the map must find 27 distinct
// neighbouring voxels (3x3x3 block around the origin, including negatives) without collisions
// merging them.
TEST(VoxelIndexTest, HashWorksAsAMapKey)
{
    EXPECT_EQ(VoxelIndexHash{}(VoxelIndex{3, -4, 5}), VoxelIndexHash{}(VoxelIndex{3, -4, 5}));

    std::unordered_map<VoxelIndex, int, VoxelIndexHash> map;
    int                                                 value = 0;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z)
                map[VoxelIndex{x, y, z}] = value++;

    ASSERT_EQ(map.size(), 27u);

    value = 0;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            for (int z = -1; z <= 1; ++z) {
                const auto it = map.find(VoxelIndex{x, y, z});
                ASSERT_NE(it, map.end());
                EXPECT_EQ(it->second, value++);
            }

    EXPECT_EQ(map.find(VoxelIndex{2, 0, 0}), map.end());
}
