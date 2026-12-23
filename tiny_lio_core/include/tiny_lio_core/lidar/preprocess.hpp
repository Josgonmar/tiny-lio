#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "tiny_lio_core/lidar/point_cloud.hpp"

namespace tiny_lio_core::lidar {

// Filters applied to the RAW scan, before deskewing. Both keep real measurements with their own time, so the
// deskewing that follows is still exact for every point that survives.
struct ScanFilterParams
{
    double min_range_m  = 0.0;                                     // "blind": drop |p_L| < this [m] (the robot itself)
    double max_range_m  = std::numeric_limits<double>::infinity(); // drop |p_L| > this [m]
    int    keep_every_n = 1;                                       // keep 1 of every N raw points (by index), N >= 1
};

// Copies into `output` the points of `raw` that pass, in their original order:
//   1. decimation: raw index i is kept only if i % keep_every_n == 0 (as PV-LIO's point_filter_num; it is decided on
//      the RAW index, so it is independent of which points the other tests drop),
//   2. finite coordinates and finite offset_time_sec,
//   3. min_range_m <= |p_L| <= max_range_m.
// A point exactly at the origin is always dropped (it has no direction: no-return of some drivers, and
// point_covariance needs |p_L| > 0).
//
// output.start_time_sec = raw.start_time_sec; the offsets are NOT renormalized (the times stay the same).
// output must be a different object from raw; reuse it between scans to avoid allocations.
void filter_scan(const PointCloud& raw, const ScanFilterParams& params, PointCloud& output);

// Scratch memory of voxel_downsample, reused between calls so it does not allocate in steady state.
struct VoxelDownsampleScratch
{
    struct Entry
    {
        std::int64_t  x = 0, y = 0, z = 0; // voxel coordinates
        std::uint32_t index = 0;           // index of the point in the input
    };
    std::vector<Entry> entries;
};

// Voxel-grid downsampling that keeps REAL points: the input is split into cubes of side voxel_size_m, and every
// non-empty cube is replaced by the input point that is CLOSEST to the centroid of the points inside it.
//
// Why not the centroid itself (PCL's VoxelGrid, used by FAST-LIO / PV-LIO): on a plane the centroid lies on the plane,
// but on an edge, a corner or a thin object it is a point that was never measured. Here every point keeps being a
// single LiDAR return, so the ranging model of point_covariance (σ_r along the beam, r σ_θ across it) still describes
// it. The price is that the noise of the points in a voxel is not averaged.
//
// Meant for a DESKEWED scan (all points at one instant): the voxels are in the frame the points are in. The kept points
// keep all their fields (offset_time_sec included).
//
// voxel_size_m <= 0 (or not finite) disables it: output is a plain copy of input.
// Output order: by voxel, deterministic (ties are broken by the lowest input index).
// output.start_time_sec = input.start_time_sec. output must be a different object from input.
// Precondition: finite coordinates (run filter_scan first).
void voxel_downsample(
        const PointCloud&       input,
        double                  voxel_size_m,
        PointCloud&             output,
        VoxelDownsampleScratch& scratch);

} // namespace tiny_lio_core::lidar
