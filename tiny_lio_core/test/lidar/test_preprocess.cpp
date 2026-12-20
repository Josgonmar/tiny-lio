#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "tiny_lio_core/lidar/preprocess.hpp"

using tiny_lio_core::lidar::filter_scan;
using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_core::lidar::ScanFilterParams;
using tiny_lio_core::lidar::voxel_downsample;
using tiny_lio_core::lidar::VoxelDownsampleScratch;

namespace {

Point3D make_point(double x, double y, double z, double offset_sec = 0.0)
{
    Point3D point;
    point.xyz             = Eigen::Vector3d(x, y, z);
    point.offset_time_sec = offset_sec;
    return point;
}

} // namespace

// ---------------------------------------------------------------- filter_scan

TEST(FilterScanTest, DefaultsKeepEveryValidPointInOrder)
{
    PointCloud raw;
    raw.start_time_sec = 1234.5;
    for (int i = 0; i < 10; ++i) {
        raw.points.push_back(make_point(1.0 + i, 0.0, 0.0, 0.01 * i));
    }
    PointCloud out;
    filter_scan(raw, ScanFilterParams{}, out);

    ASSERT_EQ(out.points.size(), raw.points.size());
    EXPECT_DOUBLE_EQ(out.start_time_sec, raw.start_time_sec);
    for (std::size_t i = 0; i < raw.points.size(); ++i) {
        EXPECT_EQ(out.points[i].xyz, raw.points[i].xyz);
        EXPECT_DOUBLE_EQ(out.points[i].offset_time_sec, raw.points[i].offset_time_sec); // times untouched
    }
}

TEST(FilterScanTest, RangeLimitsAreApplied)
{
    PointCloud raw;
    raw.points = {make_point(0.3, 0.0, 0.0), make_point(0.0, 2.0, 0.0), make_point(0.0, 0.0, 150.0)};
    ScanFilterParams params;
    params.min_range_m = 1.0;
    params.max_range_m = 100.0;

    PointCloud out;
    filter_scan(raw, params, out);
    ASSERT_EQ(out.points.size(), 1u);
    EXPECT_EQ(out.points[0].xyz, Eigen::Vector3d(0.0, 2.0, 0.0));
}

TEST(FilterScanTest, InvalidPointsAreDropped)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    PointCloud   raw;
    raw.points = {make_point(nan, 1.0, 1.0), make_point(0.0, 0.0, 0.0), make_point(1.0, 1.0, 1.0, nan),
                  make_point(1.0, 1.0, 1.0)};
    PointCloud out;
    filter_scan(raw, ScanFilterParams{}, out);
    ASSERT_EQ(out.points.size(), 1u);
    EXPECT_EQ(out.points[0].xyz, Eigen::Vector3d(1.0, 1.0, 1.0));
}

TEST(FilterScanTest, DecimationUsesTheRawIndex)
{
    PointCloud raw;
    for (int i = 0; i < 10; ++i) {
        raw.points.push_back(make_point(1.0 + i, 0.0, 0.0));
    }
    raw.points[3].xyz.setConstant(std::numeric_limits<double>::quiet_NaN()); // dropping it must not shift the pattern

    ScanFilterParams params;
    params.keep_every_n = 3;
    PointCloud out;
    filter_scan(raw, params, out);

    // Raw indices 0, 3, 6, 9; index 3 is invalid.
    ASSERT_EQ(out.points.size(), 3u);
    EXPECT_DOUBLE_EQ(out.points[0].xyz.x(), 1.0);
    EXPECT_DOUBLE_EQ(out.points[1].xyz.x(), 7.0);
    EXPECT_DOUBLE_EQ(out.points[2].xyz.x(), 10.0);
}

TEST(FilterScanTest, NonPositiveDecimationMeansKeepAll)
{
    PointCloud raw;
    raw.points = {make_point(1.0, 0.0, 0.0), make_point(2.0, 0.0, 0.0)};
    ScanFilterParams params;
    params.keep_every_n = 0;
    PointCloud out;
    filter_scan(raw, params, out);
    EXPECT_EQ(out.points.size(), 2u);
}

TEST(FilterScanTest, EmptyInputGivesEmptyOutput)
{
    PointCloud raw;
    raw.start_time_sec = 3.0;
    PointCloud out;
    out.points.push_back(make_point(1.0, 1.0, 1.0)); // leftover from a previous call
    filter_scan(raw, ScanFilterParams{}, out);
    EXPECT_TRUE(out.points.empty());
    EXPECT_DOUBLE_EQ(out.start_time_sec, 3.0);
}

// ---------------------------------------------------------------- voxel_downsample

TEST(VoxelDownsampleTest, OnePointPerVoxelAndItIsTheOneClosestToTheCentroid)
{
    PointCloud in;
    in.start_time_sec = 10.0;
    // Voxel (0,0,0) with side 1: centroid of the three is (0.5, 0.5, 0.5); the middle one is closest.
    in.points = {make_point(0.1, 0.1, 0.1, 0.01), make_point(0.45, 0.5, 0.55, 0.02), make_point(0.95, 0.9, 0.85, 0.03),
                 // Voxel (2,0,0): a single point.
                 make_point(2.5, 0.2, 0.3, 0.04)};

    PointCloud             out;
    VoxelDownsampleScratch scratch;
    voxel_downsample(in, 1.0, out, scratch);

    ASSERT_EQ(out.points.size(), 2u);
    EXPECT_DOUBLE_EQ(out.start_time_sec, 10.0);
    EXPECT_EQ(out.points[0].xyz, in.points[1].xyz);              // a REAL point of the input, not the centroid
    EXPECT_DOUBLE_EQ(out.points[0].offset_time_sec, 0.02);       // with its own fields
    EXPECT_EQ(out.points[1].xyz, in.points[3].xyz);
}

TEST(VoxelDownsampleTest, NegativeCoordinatesUseFloorNotTruncation)
{
    PointCloud in;
    // −0.3 and +0.3 are in DIFFERENT voxels (−1 and 0); a truncating cast would merge them.
    in.points = {make_point(-0.3, 0.5, 0.5), make_point(0.3, 0.5, 0.5)};
    PointCloud             out;
    VoxelDownsampleScratch scratch;
    voxel_downsample(in, 1.0, out, scratch);
    EXPECT_EQ(out.points.size(), 2u);
}

TEST(VoxelDownsampleTest, TiesKeepTheLowestIndex)
{
    PointCloud in;
    // Symmetric around the centroid (0.5, 0.5, 0.5): both are at the same distance.
    in.points = {make_point(0.7, 0.5, 0.5, 0.2), make_point(0.3, 0.5, 0.5, 0.1)};
    PointCloud             out;
    VoxelDownsampleScratch scratch;
    voxel_downsample(in, 1.0, out, scratch);
    ASSERT_EQ(out.points.size(), 1u);
    EXPECT_DOUBLE_EQ(out.points[0].offset_time_sec, 0.2);
}

TEST(VoxelDownsampleTest, NonPositiveVoxelSizeIsACopy)
{
    PointCloud in;
    in.points = {make_point(0.1, 0.1, 0.1), make_point(0.2, 0.1, 0.1)};
    PointCloud             out;
    VoxelDownsampleScratch scratch;
    voxel_downsample(in, 0.0, out, scratch);
    EXPECT_EQ(out.points.size(), 2u);
}

TEST(VoxelDownsampleTest, EveryOutputPointComesFromTheInputAndVoxelsAreUnique)
{
    PointCloud in;
    for (int i = 0; i < 500; ++i) {
        // A deterministic spread of points over a few metres.
        in.points.push_back(make_point(std::sin(0.37 * i) * 3.0, std::cos(0.11 * i) * 2.0, 0.01 * i, 1e-4 * i));
    }
    const double           voxel = 0.5;
    PointCloud             out;
    VoxelDownsampleScratch scratch;
    voxel_downsample(in, voxel, out, scratch);

    ASSERT_FALSE(out.points.empty());
    EXPECT_LT(out.points.size(), in.points.size());
    for (std::size_t a = 0; a < out.points.size(); ++a) {
        bool found = false;
        for (const Point3D& p : in.points) {
            found = found || (p.xyz == out.points[a].xyz && p.offset_time_sec == out.points[a].offset_time_sec);
        }
        EXPECT_TRUE(found) << "output point " << a << " is not an input point";
        for (std::size_t b = a + 1; b < out.points.size(); ++b) {
            const Eigen::Vector3d va = (out.points[a].xyz / voxel).array().floor();
            const Eigen::Vector3d vb = (out.points[b].xyz / voxel).array().floor();
            EXPECT_NE(va, vb) << "two output points in the same voxel";
        }
    }
}
