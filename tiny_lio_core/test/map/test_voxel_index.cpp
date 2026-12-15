#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <optional>
#include <random>
#include <unordered_map>

#include "tiny_lio_core/map/voxel_index.hpp"

using tiny_lio_core::map::kNeighbourBandFraction;
using tiny_lio_core::map::neighbour_step;
using tiny_lio_core::map::neighbour_voxel_index;
using tiny_lio_core::map::voxel_center_world;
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

// ---- neighbour_step: one axis, from the offset a = p − c [m] ----

// What it checks: the three outcomes, with the table of the design (L = 1 m, voxel 0 spans [0, 1), c = 0.5):
// x = 0.9 (a = +0.4) -> +1,  x = 0.6 (a = +0.1) -> 0,  x = 0.1 (a = −0.4) -> −1. And a = 0 -> 0.
TEST(NeighbourStepTest, ThreeOutcomes)
{
    EXPECT_EQ(neighbour_step(+0.4, kVoxelSizeM), +1);
    EXPECT_EQ(neighbour_step(+0.1, kVoxelSizeM), 0);
    EXPECT_EQ(neighbour_step(0.0, kVoxelSizeM), 0);
    EXPECT_EQ(neighbour_step(-0.1, kVoxelSizeM), 0);
    EXPECT_EQ(neighbour_step(-0.4, kVoxelSizeM), -1);
}

// What it checks: the threshold is L/4 (not L/2, which a point inside a voxel never exceeds) and it is
// STRICT, as in PV-LIO: exactly at ±0.25 L is still the middle band; just past it is outer. 0.25 is a power
// of two, so for L = 1 the comparison is exact.
TEST(NeighbourStepTest, ThresholdIsAQuarterOfTheSideAndStrict)
{
    ASSERT_DOUBLE_EQ(kNeighbourBandFraction, 0.25); // the numbers below assume it

    const double threshold_m = kNeighbourBandFraction * kVoxelSizeM;
    EXPECT_EQ(neighbour_step(threshold_m, kVoxelSizeM), 0);
    EXPECT_EQ(neighbour_step(-threshold_m, kVoxelSizeM), 0);
    EXPECT_EQ(neighbour_step(std::nextafter(threshold_m, 1.0), kVoxelSizeM), +1);
    EXPECT_EQ(neighbour_step(std::nextafter(-threshold_m, -1.0), kVoxelSizeM), -1);

    // The face itself (a = ±L/2) is outer, of course.
    EXPECT_EQ(neighbour_step(0.5 * kVoxelSizeM, kVoxelSizeM), +1);
    EXPECT_EQ(neighbour_step(-0.5 * kVoxelSizeM, kVoxelSizeM), -1);
}

// What it checks: the band scales with the voxel size, in METERS (the PV-LIO bug compares a position in voxel
// units with a center in meters, which is only right for L = 1). Thresholds: L = 0.5 -> 0.125 m, L = 4 -> 1 m.
// The same 0.2 m offset is outer for the small voxel and middle for the big one.
TEST(NeighbourStepTest, BandScalesWithTheVoxelSize)
{
    EXPECT_EQ(neighbour_step(0.13, 0.5), +1);
    EXPECT_EQ(neighbour_step(0.12, 0.5), 0);
    EXPECT_EQ(neighbour_step(0.2, 0.5), +1);
    EXPECT_EQ(neighbour_step(0.2, 4.0), 0);
    EXPECT_EQ(neighbour_step(1.1, 4.0), +1);
    EXPECT_EQ(neighbour_step(-1.1, 4.0), -1);
}

// What it checks: the rule has no preferred side: step(−a) = −step(a) for a range of offsets and sizes.
TEST(NeighbourStepTest, IsAntisymmetric)
{
    for (const double voxel_size_m : {0.25, 0.5, 1.0, 2.5})
        for (int i = 0; i <= 100; ++i)
        {
            const double offset_m = voxel_size_m * (0.5 * i / 100.0); // from the center to the face
            EXPECT_EQ(neighbour_step(-offset_m, voxel_size_m), -neighbour_step(offset_m, voxel_size_m));
        }
}

// ---- neighbour_voxel_index: the three axes combined ----

// What it checks: one axis at a time, from the middle of voxel (0,0,0): the neighbour is the voxel across the
// face the point is near (+x: (1,0,0); −x: (−1,0,0)), and nothing for a point in the middle band.
TEST(NeighbourVoxelIndexTest, OneOuterAxisGivesTheFaceNeighbour)
{
    const std::optional<VoxelIndex> up_x   = neighbour_voxel_index({0.9, 0.5, 0.5}, kVoxelSizeM);
    const std::optional<VoxelIndex> down_x = neighbour_voxel_index({0.1, 0.5, 0.5}, kVoxelSizeM);
    const std::optional<VoxelIndex> up_y   = neighbour_voxel_index({0.5, 0.9, 0.5}, kVoxelSizeM);
    const std::optional<VoxelIndex> down_z = neighbour_voxel_index({0.5, 0.5, 0.1}, kVoxelSizeM);

    ASSERT_TRUE(up_x.has_value());
    ASSERT_TRUE(down_x.has_value());
    ASSERT_TRUE(up_y.has_value());
    ASSERT_TRUE(down_z.has_value());
    EXPECT_EQ(*up_x, (VoxelIndex{1, 0, 0}));
    EXPECT_EQ(*down_x, (VoxelIndex{-1, 0, 0}));
    EXPECT_EQ(*up_y, (VoxelIndex{0, 1, 0}));
    EXPECT_EQ(*down_z, (VoxelIndex{0, 0, -1}));
}

// What it checks: a point in the middle band on every axis has NO neighbour (nullopt), also when it is not at
// the exact center. This is what skips the fallback for most points.
TEST(NeighbourVoxelIndexTest, MiddleOfTheVoxelHasNoNeighbour)
{
    EXPECT_FALSE(neighbour_voxel_index({0.5, 0.5, 0.5}, kVoxelSizeM).has_value());
    EXPECT_FALSE(neighbour_voxel_index({0.7, 0.3, 0.6}, kVoxelSizeM).has_value());
    EXPECT_FALSE(neighbour_voxel_index({0.74, 0.26, 0.5}, kVoxelSizeM).has_value()); // just inside the band
}

// What it checks: the axes are COMBINED into one index, as in PV-LIO. Near an edge the result is the diagonal
// voxel across the edge, not a face neighbour: the case from the design, step (+1, 0, −1): x near the upper face,
// y in the middle, z near the lower face. A corner combines three steps.
TEST(NeighbourVoxelIndexTest, SeveralOuterAxesGiveTheDiagonalVoxel)
{
    const std::optional<VoxelIndex> edge = neighbour_voxel_index({0.9, 0.5, 0.1}, kVoxelSizeM);
    ASSERT_TRUE(edge.has_value());
    EXPECT_EQ(*edge, (VoxelIndex{1, 0, -1}));
    EXPECT_FALSE(*edge == (VoxelIndex{1, 0, 0}));  // not the face neighbours
    EXPECT_FALSE(*edge == (VoxelIndex{0, 0, -1}));

    const std::optional<VoxelIndex> upper_corner = neighbour_voxel_index({0.9, 0.9, 0.9}, kVoxelSizeM);
    const std::optional<VoxelIndex> lower_corner = neighbour_voxel_index({0.1, 0.1, 0.1}, kVoxelSizeM);
    const std::optional<VoxelIndex> mixed_corner = neighbour_voxel_index({0.9, 0.1, 0.9}, kVoxelSizeM);
    ASSERT_TRUE(upper_corner.has_value());
    ASSERT_TRUE(lower_corner.has_value());
    ASSERT_TRUE(mixed_corner.has_value());
    EXPECT_EQ(*upper_corner, (VoxelIndex{1, 1, 1}));
    EXPECT_EQ(*lower_corner, (VoxelIndex{-1, -1, -1}));
    EXPECT_EQ(*mixed_corner, (VoxelIndex{1, -1, 1}));
}

// What it checks: the offset is measured from the center of the point's OWN voxel, also on the negative side
// (floor, not truncation). Voxel −1 spans [−1, 0), center −0.5. x = −0.9 is near its LOWER face (a = −0.4):
// neighbour −2. x = −0.1 is near its UPPER face (a = +0.4): neighbour 0.
TEST(NeighbourVoxelIndexTest, NegativeCoordinatesUseTheirOwnVoxel)
{
    const std::optional<VoxelIndex> lower = neighbour_voxel_index({-0.9, -0.5, -0.5}, kVoxelSizeM);
    const std::optional<VoxelIndex> upper = neighbour_voxel_index({-0.1, -0.5, -0.5}, kVoxelSizeM);
    ASSERT_TRUE(lower.has_value());
    ASSERT_TRUE(upper.has_value());
    EXPECT_EQ(*lower, (VoxelIndex{-2, -1, -1}));
    EXPECT_EQ(*upper, (VoxelIndex{0, -1, -1}));
}

// What it checks: a voxel size other than 1 and a voxel far from the origin (the PV-LIO unit bug). With
// L = 0.5, voxel (10, −4, 3) has center (5.25, −1.75, 1.75) and the band is ±0.125 m. Offsets (+0.2, −0.2, 0.05)
// give steps (+1, −1, 0): neighbour (11, −5, 3). A small offset on all three axes gives nothing.
TEST(NeighbourVoxelIndexTest, WorksForAnyVoxelSizeAndPosition)
{
    constexpr double kSizeM = 0.5;
    const VoxelIndex own{10, -4, 3};
    const Eigen::Vector3d center = voxel_center_world(own, kSizeM);

    const std::optional<VoxelIndex> neighbour =
            neighbour_voxel_index(center + Eigen::Vector3d(0.2, -0.2, 0.05), kSizeM);
    ASSERT_TRUE(neighbour.has_value());
    EXPECT_EQ(*neighbour, (VoxelIndex{11, -5, 3}));

    EXPECT_FALSE(neighbour_voxel_index(center + Eigen::Vector3d(0.1, -0.1, 0.05), kSizeM).has_value());
}

// What it checks: the general property, for many random points and sizes. The result is either nullopt or a
// voxel that differs from the point's own by at most 1 on each axis, and on every axis that moved, the point is
// within L/4 of the face it shares with the neighbour; on every axis that did not move, the point is in the
// middle band. (Written from the geometry, not from the implementation: faces are at multiples of L.)
TEST(NeighbourVoxelIndexTest, NeighbourIsAcrossTheNearbyFaces)
{
    std::mt19937                           rng(7);
    std::uniform_real_distribution<double> coordinate(-20.0, 20.0);
    std::uniform_real_distribution<double> size(0.2, 3.0);

    for (int trial = 0; trial < 2000; ++trial)
    {
        const double          voxel_size_m = size(rng);
        const Eigen::Vector3d point(coordinate(rng), coordinate(rng), coordinate(rng));
        const VoxelIndex      own = world_to_voxel_index(point, voxel_size_m);

        const std::optional<VoxelIndex> neighbour = neighbour_voxel_index(point, voxel_size_m);
        const double                    band_m    = kNeighbourBandFraction * voxel_size_m;
        const std::int64_t              own_coord[3] = {own.x, own.y, own.z};

        if (!neighbour.has_value())
        {
            // Middle band on every axis.
            for (int axis = 0; axis < 3; ++axis)
                EXPECT_LE(std::abs(point(axis) - (own_coord[axis] + 0.5) * voxel_size_m), band_m + 1e-9);
            continue;
        }

        const std::int64_t other_coord[3] = {neighbour->x, neighbour->y, neighbour->z};
        bool               moved          = false;
        for (int axis = 0; axis < 3; ++axis)
        {
            const std::int64_t step = other_coord[axis] - own_coord[axis];
            ASSERT_LE(std::abs(step), 1);
            if (step == 0)
            {
                EXPECT_LE(std::abs(point(axis) - (own_coord[axis] + 0.5) * voxel_size_m), band_m + 1e-9);
                continue;
            }
            moved = true;
            // Face shared with the neighbour: upper face of own if step = +1, lower face if step = −1.
            const double face_m = (own_coord[axis] + (step > 0 ? 1 : 0)) * voxel_size_m;
            EXPECT_LE(std::abs(point(axis) - face_m), band_m + 1e-9);
        }
        EXPECT_TRUE(moved);
    }
}

// What it checks: the documented guards. A non-finite point or a non-positive voxel size has no neighbour
// (nullopt) instead of an undefined index. Documents the current behavior; if the guards become asserts, remove it.
TEST(NeighbourVoxelIndexTest, InvalidInputHasNoNeighbour)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(neighbour_voxel_index({nan, 0.9, 0.9}, kVoxelSizeM).has_value());
    EXPECT_FALSE(neighbour_voxel_index({0.9, 0.9, 0.9}, 0.0).has_value());
    EXPECT_FALSE(neighbour_voxel_index({0.9, 0.9, 0.9}, -1.0).has_value());
}
