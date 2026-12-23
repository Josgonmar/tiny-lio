#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "tiny_lio_ros/display_map.hpp"
#include "tiny_lio_ros/msg_conversion.hpp"

using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_ros::DisplayMap;

namespace {

constexpr double kVoxelM = 0.2;
constexpr double kTol    = 1e-6; // float32 at these magnitudes [m]

PointCloud make_scan(const std::vector<Eigen::Vector3d>& points)
{
    PointCloud scan;
    for (const Eigen::Vector3d& p : points) {
        Point3D point;
        point.xyz = p;
        scan.points.push_back(point);
    }
    return scan;
}

std::vector<Eigen::Vector3d> read_points(const sensor_msgs::msg::PointCloud2& msg)
{
    std::vector<Eigen::Vector3d> points;
    for (sensor_msgs::PointCloud2ConstIterator<float> it(msg, "x"); it != it.end(); ++it) {
        points.emplace_back(it[0], it[1], it[2]);
    }
    return points;
}

void expect_consistent(const sensor_msgs::msg::PointCloud2& msg)
{
    EXPECT_EQ(msg.height, 1u);
    EXPECT_EQ(msg.row_step, msg.width * msg.point_step);
    EXPECT_EQ(msg.data.size(), static_cast<std::size_t>(msg.row_step) * msg.height);
}

} // namespace

TEST(DisplayMap, StartsEmptyAndConsistent)
{
    const DisplayMap map(kVoxelM, "odom");
    EXPECT_EQ(map.num_points(), 0u);
    EXPECT_EQ(map.message().header.frame_id, "odom");
    expect_consistent(map.message());
}

TEST(DisplayMap, KeepsTheFirstRealPointOfEachVoxel)
{
    DisplayMap map(kVoxelM, "odom");
    map.add_scan(make_scan({{0.05, 0.05, 0.05}, {0.15, 0.15, 0.15}, {0.25, 0.05, 0.05}}), Eigen::Isometry3d::Identity(),
                 1.0);
    // Same voxels again, from a later scan, and one new voxel.
    map.add_scan(make_scan({{0.10, 0.10, 0.10}, {1.05, 0.05, 0.05}, {0.30, 0.10, 0.10}}), Eigen::Isometry3d::Identity(),
                 2.0);

    expect_consistent(map.message());
    const std::vector<Eigen::Vector3d> points = read_points(map.message());
    ASSERT_EQ(points.size(), 3u);
    EXPECT_NEAR((points[0] - Eigen::Vector3d(0.05, 0.05, 0.05)).norm(), 0.0, kTol);
    EXPECT_NEAR((points[1] - Eigen::Vector3d(0.25, 0.05, 0.05)).norm(), 0.0, kTol);
    EXPECT_NEAR((points[2] - Eigen::Vector3d(1.05, 0.05, 0.05)).norm(), 0.0, kTol);
    EXPECT_NEAR(tiny_lio_ros::to_seconds(map.message().header.stamp), 2.0, kTol);
}

TEST(DisplayMap, VoxelsOnBothSidesOfZeroAreDifferent)
{
    DisplayMap map(kVoxelM, "odom");
    map.add_scan(make_scan({{0.05, 0.05, 0.05}, {-0.05, 0.05, 0.05}, {0.05, -0.05, 0.05}, {0.05, 0.05, -0.05}}),
                 Eigen::Isometry3d::Identity(), 1.0);
    EXPECT_EQ(map.num_points(), 4u);
}

TEST(DisplayMap, PlacesThePointsInTheWorld)
{
    // 90° about z and a translation: p_W = (-y, x, z) + t.
    Eigen::Isometry3d W_T_L = Eigen::Isometry3d::Identity();
    W_T_L.linear()          = Eigen::AngleAxisd(std::acos(0.0), Eigen::Vector3d::UnitZ()).toRotationMatrix();
    W_T_L.translation()     = Eigen::Vector3d(10.0, 20.0, 30.0);

    DisplayMap map(kVoxelM, "odom");
    map.add_scan(make_scan({{1.0, 2.0, 3.0}}), W_T_L, 1.0);
    const std::vector<Eigen::Vector3d> points = read_points(map.message());
    ASSERT_EQ(points.size(), 1u);
    EXPECT_NEAR((points[0] - Eigen::Vector3d(8.0, 21.0, 33.0)).norm(), 0.0, 1e-5);
}

TEST(DisplayMap, SkipsNonFinitePointsAndAcceptsEmptyScans)
{
    DisplayMap map(kVoxelM, "odom");
    map.add_scan(PointCloud{}, Eigen::Isometry3d::Identity(), 1.0);
    EXPECT_EQ(map.num_points(), 0u);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    map.add_scan(make_scan({{nan, 0.0, 0.0}, {1.0, 1.0, 1.0}, {0.0, inf, 0.0}}), Eigen::Isometry3d::Identity(), 2.0);
    EXPECT_EQ(map.num_points(), 1u);
    expect_consistent(map.message());
}

TEST(DisplayMap, RejectsAnInvalidVoxelSize)
{
    EXPECT_THROW(DisplayMap(0.0, "odom"), std::invalid_argument);
    EXPECT_THROW(DisplayMap(-0.1, "odom"), std::invalid_argument);
    EXPECT_THROW(DisplayMap(std::numeric_limits<double>::quiet_NaN(), "odom"), std::invalid_argument);
}

// The header must announce exactly the points that follow, packed as 3 floats (the message pads them to 16 bytes).
TEST(DisplayMap, SavesThePointsAsBinaryPcd)
{
    DisplayMap map(kVoxelM, "odom");
    map.add_scan(make_scan({{0.05, 0.05, 0.05}, {-1.25, 2.5, 3.75}, {100.5, -200.25, 7.0}}), Eigen::Isometry3d::Identity(),
                 1.0);

    const std::filesystem::path path = std::filesystem::path(testing::TempDir()) / "tiny_lio_test_display_map.pcd";
    std::string                 error;
    ASSERT_TRUE(map.save_pcd(path, error)) << error;
    EXPECT_FALSE(std::filesystem::exists(path.string() + ".tmp"));

    std::ifstream     file(path, std::ios::binary);
    const std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::filesystem::remove(path);

    const std::string data_line = "DATA binary\n";
    const std::size_t data      = content.find(data_line);
    ASSERT_NE(data, std::string::npos);
    const std::string header = content.substr(0, data);
    EXPECT_NE(header.find("FIELDS x y z\n"), std::string::npos);
    EXPECT_NE(header.find("WIDTH 3\n"), std::string::npos);
    EXPECT_NE(header.find("POINTS 3\n"), std::string::npos);

    const std::string bytes = content.substr(data + data_line.size());
    ASSERT_EQ(bytes.size(), 3u * 3u * sizeof(float));
    const std::vector<Eigen::Vector3d> expected = read_points(map.message());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        Eigen::Vector3f point;
        std::memcpy(point.data(), bytes.data() + i * 3 * sizeof(float), 3 * sizeof(float));
        EXPECT_EQ((point.cast<double>() - expected[i]).norm(), 0.0);
    }
}

TEST(DisplayMap, ReportsWhyItCannotSave)
{
    const DisplayMap map(kVoxelM, "odom");
    std::string      error;
    EXPECT_FALSE(map.save_pcd("/this_directory_does_not_exist/map.pcd", error));
    EXPECT_FALSE(error.empty());
}
