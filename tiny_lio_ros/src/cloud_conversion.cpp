#include "tiny_lio_ros/cloud_conversion.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sensor_msgs/msg/point_field.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "tiny_lio_ros/msg_conversion.hpp"

namespace tiny_lio_ros {

namespace {

using sensor_msgs::msg::PointField;

// Thresholds of the "timestamp" unit detection (see detect_cloud_layout). Today's epoch is ~1.7e9 s = ~1.7e18 ns.
constexpr double kMinEpochNs  = 1e14; // anything this large is an epoch in ns (1e14 ns = 1.15 days after 1970)
constexpr double kMinEpochSec = 1e6;  // anything this large is an epoch in s (12 days after 1970); smaller: an offset
constexpr double kNsToSec     = 1e-9;

std::size_t datatype_size(std::uint8_t datatype) noexcept
{
    switch (datatype) {
        case PointField::INT8:
        case PointField::UINT8: return 1;
        case PointField::INT16:
        case PointField::UINT16: return 2;
        case PointField::INT32:
        case PointField::UINT32:
        case PointField::FLOAT32: return 4;
        case PointField::FLOAT64: return 8;
        default: return 0; // unknown
    }
}

bool is_integer(std::uint8_t datatype) noexcept
{
    return datatype != PointField::FLOAT32 && datatype != PointField::FLOAT64 && datatype_size(datatype) != 0;
}

template <typename T>
double read_as(const std::uint8_t* data) noexcept
{
    T value;
    std::memcpy(&value, data, sizeof(T)); // the data of a PointCloud2 is not aligned for T
    return static_cast<double>(value);
}

// Any numeric field as double. Precondition: datatype_size(datatype) != 0.
double read_field(const std::uint8_t* point, const FieldAccessor& field) noexcept
{
    const std::uint8_t* data = point + field.offset;
    switch (field.datatype) {
        case PointField::INT8: return read_as<std::int8_t>(data);
        case PointField::UINT8: return read_as<std::uint8_t>(data);
        case PointField::INT16: return read_as<std::int16_t>(data);
        case PointField::UINT16: return read_as<std::uint16_t>(data);
        case PointField::INT32: return read_as<std::int32_t>(data);
        case PointField::UINT32: return read_as<std::uint32_t>(data);
        case PointField::FLOAT32: return read_as<float>(data);
        case PointField::FLOAT64: return read_as<double>(data);
        default: return std::numeric_limits<double>::quiet_NaN();
    }
}

const PointField* find_field(const sensor_msgs::msg::PointCloud2& msg, const std::string& name)
{
    for (const PointField& field : msg.fields) {
        if (field.name == name && datatype_size(field.datatype) != 0) {
            return &field;
        }
    }
    return nullptr;
}

FieldAccessor accessor(const PointField& field)
{
    FieldAccessor result;
    result.offset   = field.offset;
    result.datatype = field.datatype;
    return result;
}

std::string field_names(const sensor_msgs::msg::PointCloud2& msg)
{
    std::string names;
    for (const PointField& field : msg.fields) {
        names += (names.empty() ? "" : ", ") + field.name;
    }
    return names.empty() ? "<none>" : names;
}

bool fits(const FieldAccessor& field, std::uint32_t point_step) noexcept
{
    return static_cast<std::size_t>(field.offset) + datatype_size(field.datatype) <= point_step;
}

} // namespace

const char* to_string(LidarType type) noexcept
{
    switch (type) {
        case LidarType::Ouster: return "Ouster";
        case LidarType::Velodyne: return "Velodyne";
        case LidarType::HesaiOrRobosense: return "Hesai/RoboSense";
        case LidarType::Livox: return "Livox (PointCloud2)";
    }
    return "unknown";
}

std::optional<CloudLayout> detect_cloud_layout(const sensor_msgs::msg::PointCloud2& msg, std::string& error)
{
    const PointField* x = find_field(msg, "x");
    const PointField* y = find_field(msg, "y");
    const PointField* z = find_field(msg, "z");
    for (const PointField* coordinate : {x, y, z}) {
        if (coordinate == nullptr
            || (coordinate->datatype != PointField::FLOAT32 && coordinate->datatype != PointField::FLOAT64)) {
            error = "the cloud has no float32/float64 x, y, z fields (fields: " + field_names(msg) + ")";
            return std::nullopt;
        }
    }

    CloudLayout layout;
    layout.x = accessor(*x);
    layout.y = accessor(*y);
    layout.z = accessor(*z);

    const bool livox_fields = find_field(msg, "tag") != nullptr || find_field(msg, "line") != nullptr;

    if (const PointField* t = find_field(msg, "t")) {
        layout.type              = LidarType::Ouster;
        layout.time              = accessor(*t);
        layout.time_field_name   = "t";
        layout.time_is_absolute  = false;
        // Ouster publishes an integer in ns; simulators with the same layout (e.g. MVSim) a float in s.
        layout.time_scale_to_sec = is_integer(t->datatype) ? kNsToSec : 1.0;
    } else if (const PointField* time = find_field(msg, "time")) {
        layout.type              = LidarType::Velodyne;
        layout.time              = accessor(*time);
        layout.time_field_name   = "time";
        layout.time_is_absolute  = false;
        layout.time_scale_to_sec = 1.0;
    } else if (const PointField* offset_time = find_field(msg, "offset_time")) {
        layout.type              = LidarType::Livox;
        layout.time              = accessor(*offset_time);
        layout.time_field_name   = "offset_time";
        layout.time_is_absolute  = false;
        layout.time_scale_to_sec = kNsToSec;
    } else if (const PointField* timestamp = find_field(msg, "timestamp")) {
        layout.type            = livox_fields ? LidarType::Livox : LidarType::HesaiOrRobosense;
        layout.time            = accessor(*timestamp);
        layout.time_field_name = "timestamp";

        // The unit is not in the message: decide it from the first point's value.
        if (msg.data.size() < msg.point_step || !fits(layout.time, msg.point_step)) {
            error = "empty cloud: cannot tell the unit of 'timestamp' yet";
            return std::nullopt;
        }
        const double value = std::abs(read_field(msg.data.data(), layout.time));
        if (value >= kMinEpochNs) {
            layout.time_is_absolute  = true;
            layout.time_scale_to_sec = kNsToSec;
        } else if (value >= kMinEpochSec) {
            layout.time_is_absolute  = true;
            layout.time_scale_to_sec = 1.0;
        } else {
            layout.time_is_absolute  = false;
            layout.time_scale_to_sec = 1.0;
        }
    } else {
        error = "the cloud has no per-point time field ('t', 'time', 'offset_time' or 'timestamp'), so it cannot be "
                "deskewed (fields: "
              + field_names(msg) + ")";
        return std::nullopt;
    }

    for (const FieldAccessor* field : {&layout.x, &layout.y, &layout.z, &layout.time}) {
        if (!fits(*field, msg.point_step)) {
            error = "a field lies outside point_step (" + std::to_string(msg.point_step) + " bytes)";
            return std::nullopt;
        }
    }
    // An integer time in seconds would have a 1 s resolution: a scan lasts ~0.1 s, so it must be a mistake.
    if (is_integer(layout.time.datatype) && layout.time_scale_to_sec == 1.0) {
        error = "integer time field '" + layout.time_field_name + "' taken as seconds: unsupported layout";
        return std::nullopt;
    }
    return layout;
}

bool from_ros_cloud(
        const sensor_msgs::msg::PointCloud2& msg,
        const CloudLayout&                   layout,
        tiny_lio_core::lidar::PointCloud&    out,
        std::string&                         error)
{
    out.points.clear();
    out.start_time_sec = to_seconds(msg.header.stamp);

    if (msg.is_bigendian) {
        error = "big-endian PointCloud2 is not supported";
        return false;
    }
    for (const FieldAccessor* field : {&layout.x, &layout.y, &layout.z, &layout.time}) {
        if (!fits(*field, msg.point_step)) {
            error = "the layout does not match this message (field outside point_step): did the driver change?";
            return false;
        }
    }
    const std::size_t width = msg.width;
    if (msg.row_step < width * msg.point_step
        || msg.data.size() < static_cast<std::size_t>(msg.row_step) * msg.height) {
        error = "inconsistent PointCloud2: data, row_step, width and height do not agree";
        return false;
    }

    const double stamp_sec = out.start_time_sec;
    out.points.reserve(width * msg.height);

    // 1. Every valid point with its time relative to the stamp (small numbers: no precision lost on epoch times).
    double min_offset_sec = std::numeric_limits<double>::infinity();
    for (std::size_t row = 0; row < msg.height; ++row) {
        const std::uint8_t* row_data = msg.data.data() + row * msg.row_step;
        for (std::size_t col = 0; col < width; ++col) {
            const std::uint8_t* point = row_data + col * msg.point_step;

            const Eigen::Vector3d xyz(
                    read_field(point, layout.x), read_field(point, layout.y), read_field(point, layout.z));
            if (!xyz.allFinite() || xyz.isZero(0.0)) {
                continue;
            }
            const double raw_time = read_field(point, layout.time) * layout.time_scale_to_sec;
            const double offset   = layout.time_is_absolute ? raw_time - stamp_sec : raw_time;
            if (!std::isfinite(offset)) {
                continue;
            }

            tiny_lio_core::lidar::Point3D p;
            p.xyz             = xyz;
            p.offset_time_sec = offset;
            out.points.push_back(p);
            min_offset_sec = std::min(min_offset_sec, offset);
        }
    }

    // 2. The earliest point defines the start of the scan, so every offset is >= 0 (core convention).
    if (!out.points.empty()) {
        out.start_time_sec = stamp_sec + min_offset_sec;
        for (tiny_lio_core::lidar::Point3D& p : out.points) {
            p.offset_time_sec -= min_offset_sec;
        }
    }
    return true;
}

void to_ros_cloud(
        const tiny_lio_core::lidar::PointCloud& cloud,
        const Eigen::Isometry3d&                T,
        const std_msgs::msg::Header&            header,
        sensor_msgs::msg::PointCloud2&          msg)
{
    msg.header = header;
    msg.height = 1;
    sensor_msgs::PointCloud2Modifier modifier(msg);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(cloud.points.size());
    msg.is_dense = true;

    sensor_msgs::PointCloud2Iterator<float> out_x(msg, "x");
    sensor_msgs::PointCloud2Iterator<float> out_y(msg, "y");
    sensor_msgs::PointCloud2Iterator<float> out_z(msg, "z");
    for (const tiny_lio_core::lidar::Point3D& point : cloud.points) {
        const Eigen::Vector3d p = T * point.xyz;
        *out_x                  = static_cast<float>(p.x());
        *out_y                  = static_cast<float>(p.y());
        *out_z                  = static_cast<float>(p.z());
        ++out_x;
        ++out_y;
        ++out_z;
    }
}

} // namespace tiny_lio_ros
