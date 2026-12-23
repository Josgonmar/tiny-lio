#include "tiny_lio_core/lidar/deskew.hpp"

#include <algorithm>
#include <limits>
#include <optional>

namespace tiny_lio_core::lidar {

namespace {

struct PoseLookup
{
    state::Pose pose;
    bool        clamped; // the requested time was outside the buffer
};

// IMU pose at `time_sec`, interpolated from the two buffered poses around it. A time outside the
// buffer is clamped to its first/last pose. Returns nullopt if the buffer has fewer than two poses
// (or two poses with the same timestamp, which breaks the precondition).
std::optional<PoseLookup> pose_at(const std::deque<state::Pose>& pose_buffer, double time_sec)
{
    if (pose_buffer.size() < 2)
        return std::nullopt;

    const double first_time_sec = pose_buffer.front().time_sec;
    const double last_time_sec  = pose_buffer.back().time_sec;
    const bool   clamped        = time_sec < first_time_sec || time_sec > last_time_sec;
    const double query_time_sec = std::clamp(time_sec, first_time_sec, last_time_sec);

    // First pose with time >= query. It always exists because query <= last_time_sec.
    auto upper = std::lower_bound(
            pose_buffer.begin(), pose_buffer.end(), query_time_sec, [](const state::Pose& pose, double time) {
                return pose.time_sec < time;
            });

    // query == first pose time: there is no pose before it, so bracket with (first, second) at s = 0.
    if (upper == pose_buffer.begin())
        ++upper;

    const std::optional<state::Pose> pose = state::interpolate_pose(*(upper - 1), *upper, query_time_sec);
    if (!pose)
        return std::nullopt;

    return PoseLookup{*pose, clamped};
}

} // namespace

Eigen::Isometry3d deskew_transform(
        const state::Pose&       pose_t_i,
        const Eigen::Isometry3d& I_ref_T_W,
        const Eigen::Isometry3d& L_T_I)
{
    const Eigen::Isometry3d W_T_I_i = state::to_isometry(pose_t_i);
    const Eigen::Isometry3d I_T_L   = L_T_I.inverse(); // cheap for a rigid transform: Rᵀ, −Rᵀt

    return L_T_I * I_ref_T_W * W_T_I_i * I_T_L;
}

Eigen::Vector3d deskew_point(
        const Eigen::Vector3d&   skewed_point,
        const state::Pose&       pose_t_i,
        const Eigen::Isometry3d& I_ref_T_W,
        const Eigen::Isometry3d& L_T_I)
{
    // Isometry3d * Vector3d applies rotation AND translation to a 3D point: no homogeneous vector needed.
    return deskew_transform(pose_t_i, I_ref_T_W, L_T_I) * skewed_point;
}

DeskewResult deskew_pointcloud(
        const PointCloud&              input,
        const std::deque<state::Pose>& pose_buffer,
        const Eigen::Isometry3d&       L_T_I,
        PointCloud&                    output)
{
    DeskewResult result;

    if (input.points.empty()) {
        output.points.clear();
        output.start_time_sec = input.start_time_sec;
        result.success        = true;
        return result;
    }

    // Reference time: the latest point of the scan. The points are not assumed to be sorted.
    double max_offset_time_sec = input.points.front().offset_time_sec;
    for (const Point3D& point : input.points)
        max_offset_time_sec = std::max(max_offset_time_sec, point.offset_time_sec);

    const std::optional<PoseLookup> reference = pose_at(pose_buffer, input.start_time_sec + max_offset_time_sec);
    if (!reference) {
        output = input; // nothing can be deskewed: hand the scan back untouched
        return result;
    }

    // Once per scan: the part of the chain that does not depend on the point.
    const Eigen::Isometry3d I_ref_T_W = state::to_isometry(reference->pose).inverse();

    output.points.resize(input.points.size());
    output.start_time_sec = reference->pose.time_sec;

    // Pose and transform of the last time seen. All the lasers of a spinning LiDAR fire together, so consecutive points
    // often share their time and the interpolation (a Log and an Exp) is not repeated. NaN: different from any time.
    double                    current_time_sec = std::numeric_limits<double>::quiet_NaN();
    std::optional<PoseLookup> lookup;
    Eigen::Isometry3d         L_ref_T_L_i = Eigen::Isometry3d::Identity();

    for (std::size_t i = 0; i < input.points.size(); ++i) {
        const Point3D& point_in  = input.points[i];
        Point3D&       point_out = output.points[i];

        point_out.offset_time_sec = 0.0; // every output point is at the reference instant

        const double point_time_sec = input.start_time_sec + point_in.offset_time_sec;
        if (point_time_sec != current_time_sec) {
            current_time_sec = point_time_sec;
            lookup           = pose_at(pose_buffer, point_time_sec);
            if (lookup)
                L_ref_T_L_i = deskew_transform(lookup->pose, I_ref_T_W, L_T_I);
        }

        if (!lookup) {
            point_out.xyz = point_in.xyz;
            ++result.num_untouched_points;
            continue;
        }
        if (lookup->clamped)
            ++result.num_clamped_points;

        point_out.xyz = L_ref_T_L_i * point_in.xyz;
    }

    result.success = true;
    return result;
}

} // namespace tiny_lio_core::lidar
