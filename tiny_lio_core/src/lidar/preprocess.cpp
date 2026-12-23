#include "tiny_lio_core/lidar/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace tiny_lio_core::lidar {

void filter_scan(const PointCloud& raw, const ScanFilterParams& params, PointCloud& output)
{
    output.points.clear();
    output.points.reserve(raw.points.size());
    output.start_time_sec = raw.start_time_sec;

    const std::size_t keep_every_n = static_cast<std::size_t>(std::max(params.keep_every_n, 1));
    const double      min_range_sq = params.min_range_m * params.min_range_m;
    const double      max_range_sq = params.max_range_m * params.max_range_m; // inf stays inf

    for (std::size_t i = 0; i < raw.points.size(); ++i) {
        if (i % keep_every_n != 0) {
            continue;
        }
        const Point3D& point = raw.points[i];
        if (!point.xyz.allFinite() || !std::isfinite(point.offset_time_sec)) {
            continue;
        }
        const double range_sq = point.xyz.squaredNorm();
        if (range_sq <= 0.0 || range_sq < min_range_sq || range_sq > max_range_sq) {
            continue;
        }
        output.points.push_back(point);
    }
}

void voxel_downsample(const PointCloud& input, double voxel_size_m, PointCloud& output, VoxelDownsampleScratch& scratch)
{
    output.start_time_sec = input.start_time_sec;
    if (!(voxel_size_m > 0.0) || !std::isfinite(voxel_size_m)) {
        output.points = input.points;
        return;
    }

    // 1. Voxel of every point. Floor division (a cast would truncate −0.3 to voxel 0 instead of −1).
    const double inv_voxel = 1.0 / voxel_size_m;
    scratch.entries.resize(input.points.size());
    for (std::size_t i = 0; i < input.points.size(); ++i) {
        const Eigen::Vector3d&         p     = input.points[i].xyz;
        VoxelDownsampleScratch::Entry& entry = scratch.entries[i];
        entry.x                              = static_cast<std::int64_t>(std::floor(p.x() * inv_voxel));
        entry.y                              = static_cast<std::int64_t>(std::floor(p.y() * inv_voxel));
        entry.z                              = static_cast<std::int64_t>(std::floor(p.z() * inv_voxel));
        entry.index                          = static_cast<std::uint32_t>(i);
    }

    // 2. Group the points of each voxel together. Sorting needs no hash map (no allocation per call) and makes the
    //    output order deterministic. The index is part of the key so that equal voxels keep the input order.
    using Entry = VoxelDownsampleScratch::Entry;
    std::sort(scratch.entries.begin(), scratch.entries.end(), [](const Entry& a, const Entry& b) {
        return std::tie(a.x, a.y, a.z, a.index) < std::tie(b.x, b.y, b.z, b.index);
    });

    // 3. One point per run of equal voxels: the one closest to the centroid of the run.
    output.points.clear();
    output.points.reserve(input.points.size());
    std::size_t begin = 0;
    while (begin < scratch.entries.size()) {
        const Entry& first = scratch.entries[begin];
        std::size_t  end   = begin + 1;
        while (end < scratch.entries.size() && scratch.entries[end].x == first.x && scratch.entries[end].y == first.y
               && scratch.entries[end].z == first.z) {
            ++end;
        }

        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        for (std::size_t k = begin; k < end; ++k) {
            centroid += input.points[scratch.entries[k].index].xyz;
        }
        centroid /= static_cast<double>(end - begin);

        // Runs are sorted by index, so a strict < keeps the lowest index on a tie.
        std::uint32_t best_index   = first.index;
        double        best_dist_sq = (input.points[best_index].xyz - centroid).squaredNorm();
        for (std::size_t k = begin + 1; k < end; ++k) {
            const std::uint32_t index   = scratch.entries[k].index;
            const double        dist_sq = (input.points[index].xyz - centroid).squaredNorm();
            if (dist_sq < best_dist_sq) {
                best_dist_sq = dist_sq;
                best_index   = index;
            }
        }
        output.points.push_back(input.points[best_index]);
        begin = end;
    }
}

} // namespace tiny_lio_core::lidar
