#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <sensor_msgs/msg/point_field.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "tiny_lio_ros/cloud_conversion.hpp"
#include "tiny_lio_ros/msg_conversion.hpp"

using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;
using tiny_lio_ros::CloudLayout;
using tiny_lio_ros::detect_cloud_layout;
using tiny_lio_ros::from_ros_cloud;
using tiny_lio_ros::LidarType;
using tiny_lio_ros::to_ros_cloud;
using tiny_lio_ros::to_ros_time;

namespace {

constexpr double kTimeTol = 1e-6; // [s]: float32 offsets and epoch doubles are exact to well below this

std::size_t size_of(std::uint8_t datatype)
{
    switch (datatype) {
    case PointField::UINT8: return 1;
    case PointField::UINT16: return 2;
    case PointField::UINT32:
    case PointField::FLOAT32: return 4;
    case PointField::FLOAT64: return 8;
    default: return 0;
    }
}

// A PointCloud2 with the given fields, packed in order. Each point is a list of values, one per field (as double).
// `row_padding` bytes are added at the end of every row, to test row_step != width · point_step.
PointCloud2 make_cloud(const std::vector<std::pair<std::string, std::uint8_t>>& fields,
                       const std::vector<std::vector<double>>& points, double stamp_sec, std::uint32_t height = 1,
                       std::uint32_t row_padding = 0)
{
    PointCloud2 msg;
    msg.header.stamp    = to_ros_time(stamp_sec);
    msg.header.frame_id = "lidar";
    std::uint32_t offset = 0;
    for (const auto& [name, datatype] : fields) {
        PointField field;
        field.name     = name;
        field.offset   = offset;
        field.datatype = datatype;
        field.count    = 1;
        msg.fields.push_back(field);
        offset += static_cast<std::uint32_t>(size_of(datatype));
    }
    msg.point_step   = offset;
    msg.height       = height;
    msg.width        = static_cast<std::uint32_t>(points.size()) / height;
    msg.row_step     = msg.width * msg.point_step + row_padding;
    msg.is_bigendian = false;
    msg.is_dense     = false;
    msg.data.assign(static_cast<std::size_t>(msg.row_step) * height, 0);

    for (std::size_t i = 0; i < points.size(); ++i) {
        const std::size_t row = i / msg.width;
        const std::size_t col = i % msg.width;
        std::uint8_t*     dst = msg.data.data() + row * msg.row_step + col * msg.point_step;
        for (std::size_t f = 0; f < fields.size(); ++f) {
            const double  value = points[i][f];
            std::uint8_t* at    = dst + msg.fields[f].offset;
            switch (fields[f].second) {
            case PointField::UINT8: { const auto v = static_cast<std::uint8_t>(value); std::memcpy(at, &v, sizeof v); break; }
            case PointField::UINT16: { const auto v = static_cast<std::uint16_t>(value); std::memcpy(at, &v, sizeof v); break; }
            case PointField::UINT32: { const auto v = static_cast<std::uint32_t>(value); std::memcpy(at, &v, sizeof v); break; }
            case PointField::FLOAT32: { const auto v = static_cast<float>(value); std::memcpy(at, &v, sizeof v); break; }
            case PointField::FLOAT64: { std::memcpy(at, &value, sizeof value); break; }
            default: break;
            }
        }
    }
    return msg;
}

const std::vector<std::pair<std::string, std::uint8_t>> kOusterFields = {
        {"x", PointField::FLOAT32},       {"y", PointField::FLOAT32},    {"z", PointField::FLOAT32},
        {"intensity", PointField::FLOAT32}, {"t", PointField::UINT32}, {"reflectivity", PointField::UINT16},
        {"ring", PointField::UINT16}};

const std::vector<std::pair<std::string, std::uint8_t>> kVelodyneFields = {
        {"x", PointField::FLOAT32},         {"y", PointField::FLOAT32},  {"z", PointField::FLOAT32},
        {"intensity", PointField::FLOAT32}, {"ring", PointField::UINT16}, {"time", PointField::FLOAT32}};

const std::vector<std::pair<std::string, std::uint8_t>> kHesaiFields = {
        {"x", PointField::FLOAT32},         {"y", PointField::FLOAT32},   {"z", PointField::FLOAT32},
        {"intensity", PointField::FLOAT32}, {"ring", PointField::UINT16}, {"timestamp", PointField::FLOAT64}};

const std::vector<std::pair<std::string, std::uint8_t>> kLivoxFields = {
        {"x", PointField::FLOAT32},       {"y", PointField::FLOAT32},  {"z", PointField::FLOAT32},
        {"intensity", PointField::FLOAT32}, {"tag", PointField::UINT8}, {"line", PointField::UINT8},
        {"timestamp", PointField::FLOAT64}};

CloudLayout detect_or_fail(const PointCloud2& msg)
{
    std::string error;
    const auto  layout = detect_cloud_layout(msg, error);
    EXPECT_TRUE(layout.has_value()) << error;
    return layout.value_or(CloudLayout{});
}

} // namespace

// ---------------------------------------------------------------- detection

TEST(DetectCloudLayoutTest, Ouster)
{
    const CloudLayout layout = detect_or_fail(make_cloud(kOusterFields, {{1, 2, 3, 0, 0, 0, 0}}, 10.0));
    EXPECT_EQ(layout.type, LidarType::Ouster);
    EXPECT_EQ(layout.time_field_name, "t");
    EXPECT_FALSE(layout.time_is_absolute);
    EXPECT_DOUBLE_EQ(layout.time_scale_to_sec, 1e-9);
}

TEST(DetectCloudLayoutTest, FloatTIsInSeconds)
{
    // MVSim's simulated Ouster: same "t" name, but float32 seconds instead of uint32 ns.
    const std::vector<std::pair<std::string, std::uint8_t>> mvsim_fields = {
            {"x", PointField::FLOAT32}, {"y", PointField::FLOAT32},  {"z", PointField::FLOAT32},
            {"t", PointField::FLOAT32}, {"ring", PointField::UINT16}};
    const CloudLayout layout = detect_or_fail(make_cloud(mvsim_fields, {{1, 2, 3, 0.05, 0}}, 10.0));
    EXPECT_EQ(layout.time_field_name, "t");
    EXPECT_FALSE(layout.time_is_absolute);
    EXPECT_DOUBLE_EQ(layout.time_scale_to_sec, 1.0);
}

TEST(DetectCloudLayoutTest, Velodyne)
{
    const CloudLayout layout = detect_or_fail(make_cloud(kVelodyneFields, {{1, 2, 3, 0, 0, 0}}, 10.0));
    EXPECT_EQ(layout.type, LidarType::Velodyne);
    EXPECT_FALSE(layout.time_is_absolute);
    EXPECT_DOUBLE_EQ(layout.time_scale_to_sec, 1.0);
}

TEST(DetectCloudLayoutTest, HesaiOrRobosenseWithEpochSeconds)
{
    const CloudLayout layout = detect_or_fail(make_cloud(kHesaiFields, {{1, 2, 3, 0, 0, 1.7e9}}, 1.7e9));
    EXPECT_EQ(layout.type, LidarType::HesaiOrRobosense);
    EXPECT_TRUE(layout.time_is_absolute);
    EXPECT_DOUBLE_EQ(layout.time_scale_to_sec, 1.0);
}

TEST(DetectCloudLayoutTest, LivoxWithEpochNanoseconds)
{
    const CloudLayout layout = detect_or_fail(make_cloud(kLivoxFields, {{1, 2, 3, 0, 0, 0, 1.7e18}}, 1.7e9));
    EXPECT_EQ(layout.type, LidarType::Livox);
    EXPECT_TRUE(layout.time_is_absolute);
    EXPECT_DOUBLE_EQ(layout.time_scale_to_sec, 1e-9);
}

TEST(DetectCloudLayoutTest, ACloudWithoutTimeIsRefused)
{
    std::string error;
    const auto  layout = detect_cloud_layout(
            make_cloud({{"x", PointField::FLOAT32}, {"y", PointField::FLOAT32}, {"z", PointField::FLOAT32}}, {{1, 2, 3}},
                       10.0),
            error);
    EXPECT_FALSE(layout.has_value());
    EXPECT_NE(error.find("time"), std::string::npos);
    EXPECT_NE(error.find("x, y, z"), std::string::npos); // the fields are listed, to help the user
}

TEST(DetectCloudLayoutTest, ACloudWithoutCoordinatesIsRefused)
{
    std::string error;
    EXPECT_FALSE(detect_cloud_layout(make_cloud({{"time", PointField::FLOAT32}}, {{0}}, 10.0), error).has_value());
}

// ---------------------------------------------------------------- conversion

TEST(FromRosCloudTest, OusterNanosecondOffsetsBecomeSeconds)
{
    const double      stamp = 100.5;
    const PointCloud2 msg   = make_cloud(kOusterFields, {{1, 0, 0, 0, 0, 0, 0}, {0, 2, 0, 0, 50e6, 0, 0}, {0, 0, 3, 0, 100e6, 0, 0}}, stamp);

    tiny_lio_core::lidar::PointCloud cloud;
    std::string                      error;
    ASSERT_TRUE(from_ros_cloud(msg, detect_or_fail(msg), cloud, error)) << error;
    ASSERT_EQ(cloud.points.size(), 3u);
    EXPECT_NEAR(cloud.start_time_sec, stamp, kTimeTol);
    EXPECT_NEAR(cloud.points[0].offset_time_sec, 0.0, kTimeTol);
    EXPECT_NEAR(cloud.points[1].offset_time_sec, 0.05, kTimeTol);
    EXPECT_NEAR(cloud.points[2].offset_time_sec, 0.10, kTimeTol);
    EXPECT_EQ(cloud.points[1].xyz, Eigen::Vector3d(0, 2, 0));
}

TEST(FromRosCloudTest, NegativeVelodyneOffsetsAreShiftedToTheEarliestPoint)
{
    // Stamp at the END of the scan, offsets <= 0.
    const double      stamp = 200.0;
    const PointCloud2 msg   = make_cloud(kVelodyneFields, {{1, 0, 0, 0, 0, -0.1}, {2, 0, 0, 0, 0, -0.05}, {3, 0, 0, 0, 0, 0.0}}, stamp);

    tiny_lio_core::lidar::PointCloud cloud;
    std::string                      error;
    ASSERT_TRUE(from_ros_cloud(msg, detect_or_fail(msg), cloud, error)) << error;
    ASSERT_EQ(cloud.points.size(), 3u);
    EXPECT_NEAR(cloud.start_time_sec, 199.9, kTimeTol);
    EXPECT_NEAR(cloud.points[0].offset_time_sec, 0.0, kTimeTol);
    EXPECT_NEAR(cloud.points[1].offset_time_sec, 0.05, kTimeTol);
    EXPECT_NEAR(cloud.points[2].offset_time_sec, 0.1, kTimeTol);
}

TEST(FromRosCloudTest, AbsoluteTimestampsAreMadeRelative)
{
    const double      stamp = 1.7e9;
    const PointCloud2 msg   = make_cloud(kHesaiFields, {{1, 0, 0, 0, 0, stamp + 0.07}, {2, 0, 0, 0, 0, stamp + 0.02}}, stamp);

    tiny_lio_core::lidar::PointCloud cloud;
    std::string                      error;
    ASSERT_TRUE(from_ros_cloud(msg, detect_or_fail(msg), cloud, error)) << error;
    ASSERT_EQ(cloud.points.size(), 2u);
    EXPECT_NEAR(cloud.start_time_sec, stamp + 0.02, kTimeTol);
    EXPECT_NEAR(cloud.points[0].offset_time_sec, 0.05, kTimeTol);
    EXPECT_NEAR(cloud.points[1].offset_time_sec, 0.0, kTimeTol);
}

TEST(FromRosCloudTest, InvalidPointsAreSkipped)
{
    const double      nan = std::numeric_limits<double>::quiet_NaN();
    const PointCloud2 msg = make_cloud(kVelodyneFields, {{nan, 1, 1, 0, 0, 0.01}, {0, 0, 0, 0, 0, 0.02}, {1, 1, 1, 0, 0, 0.03}}, 5.0);

    tiny_lio_core::lidar::PointCloud cloud;
    std::string                      error;
    ASSERT_TRUE(from_ros_cloud(msg, detect_or_fail(msg), cloud, error)) << error;
    ASSERT_EQ(cloud.points.size(), 1u);
    EXPECT_EQ(cloud.points[0].xyz, Eigen::Vector3d(1, 1, 1));
}

TEST(FromRosCloudTest, OrganizedCloudsWithRowPaddingAreRead)
{
    const PointCloud2 msg = make_cloud(
            kOusterFields, {{1, 0, 0, 0, 0, 0, 0}, {2, 0, 0, 0, 1e6, 0, 0}, {3, 0, 0, 0, 2e6, 0, 0}, {4, 0, 0, 0, 3e6, 0, 0}},
            1.0, /*height*/ 2, /*row_padding*/ 6);

    tiny_lio_core::lidar::PointCloud cloud;
    std::string                      error;
    ASSERT_TRUE(from_ros_cloud(msg, detect_or_fail(msg), cloud, error)) << error;
    ASSERT_EQ(cloud.points.size(), 4u);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(cloud.points[i].xyz.x(), static_cast<double>(i + 1));
        EXPECT_NEAR(cloud.points[i].offset_time_sec, 1e-3 * static_cast<double>(i), kTimeTol);
    }
}

TEST(FromRosCloudTest, InconsistentMessagesAreRejected)
{
    PointCloud2       msg    = make_cloud(kVelodyneFields, {{1, 0, 0, 0, 0, 0}}, 1.0);
    const CloudLayout layout = detect_or_fail(msg);
    tiny_lio_core::lidar::PointCloud cloud;
    std::string                      error;

    PointCloud2 big_endian = msg;
    big_endian.is_bigendian = true;
    EXPECT_FALSE(from_ros_cloud(big_endian, layout, cloud, error));

    PointCloud2 truncated = msg;
    truncated.data.pop_back();
    EXPECT_FALSE(from_ros_cloud(truncated, layout, cloud, error));
}

TEST(ToRosCloudTest, PointsAreTransformed)
{
    tiny_lio_core::lidar::PointCloud cloud;
    cloud.points.resize(2);
    cloud.points[0].xyz = Eigen::Vector3d(1, 0, 0);
    cloud.points[1].xyz = Eigen::Vector3d(0, 1, 0);

    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear()          = Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    T.translation()     = Eigen::Vector3d(10, 20, 30);

    std_msgs::msg::Header header;
    header.frame_id = "odom";
    PointCloud2 msg;
    to_ros_cloud(cloud, T, header, msg);

    ASSERT_EQ(msg.width * msg.height, 2u);
    EXPECT_EQ(msg.header.frame_id, "odom");
    sensor_msgs::PointCloud2ConstIterator<float> x(msg, "x");
    sensor_msgs::PointCloud2ConstIterator<float> y(msg, "y");
    sensor_msgs::PointCloud2ConstIterator<float> z(msg, "z");
    EXPECT_NEAR(*x, 10.0, 1e-5); // R (1,0,0) = (0,1,0)
    EXPECT_NEAR(*y, 21.0, 1e-5);
    EXPECT_NEAR(*z, 30.0, 1e-5);
    ++x;
    ++y;
    EXPECT_NEAR(*x, 9.0, 1e-5); // R (0,1,0) = (−1,0,0)
    EXPECT_NEAR(*y, 20.0, 1e-5);
}
