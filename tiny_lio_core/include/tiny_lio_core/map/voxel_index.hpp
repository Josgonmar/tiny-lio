#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace tiny_lio_core::map {

// Integer coordinates of a voxel of the (infinite, regular) grid. Voxel (i, j, k) with edge
// `voxel_size_m` covers [i·s, (i+1)·s) × [j·s, (j+1)·s) × [k·s, (k+1)·s): the lower face belongs to
// the voxel, the upper face to the next one.
struct VoxelIndex
{
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;

    bool operator==(const VoxelIndex& other) const { return x == other.x && y == other.y && z == other.z; }
};

// Hash for std::unordered_map<VoxelIndex, ...>: the classic spatial hash (Teschner et al., 2003),
// XOR of each coordinate times a large prime. Unsigned arithmetic, so negative indices and
// overflow wrap around in a well-defined way.
struct VoxelIndexHash
{
    std::size_t operator()(const VoxelIndex& index) const noexcept
    {
        constexpr std::uint64_t kPrimeX = 73856093;
        constexpr std::uint64_t kPrimeY = 19349663;
        constexpr std::uint64_t kPrimeZ = 83492791;
        return static_cast<std::size_t>(
                (static_cast<std::uint64_t>(index.x) * kPrimeX) ^ (static_cast<std::uint64_t>(index.y) * kPrimeY)
                ^ (static_cast<std::uint64_t>(index.z) * kPrimeZ));
    }
};

// Voxel that contains `point_world` [m]. Pure floor division, in double: for negative coordinates
// a plain cast to integer truncates toward zero and would put −0.3 in voxel 0 instead of −1.
// Precondition: voxel_size_m > 0 and a finite point (a NaN/inf or a huge value is undefined).
inline VoxelIndex world_to_voxel_index(const Eigen::Vector3d& point_world, double voxel_size_m)
{
    VoxelIndex index;
    index.x = static_cast<std::int64_t>(std::floor(point_world.x() / voxel_size_m));
    index.y = static_cast<std::int64_t>(std::floor(point_world.y() / voxel_size_m));
    index.z = static_cast<std::int64_t>(std::floor(point_world.z() / voxel_size_m));
    return index;
}

// Center of the voxel `index` [m]: (index + 1/2) · voxel_size. Inverse of world_to_voxel_index for the
// center: world_to_voxel_index(voxel_center_world(i, s), s) == i.
inline Eigen::Vector3d voxel_center_world(const VoxelIndex& index, double voxel_size_m)
{
    constexpr double kHalfVoxel = 0.5; // the center is half a voxel from the lower face
    return Eigen::Vector3d(
            (static_cast<double>(index.x) + kHalfVoxel) * voxel_size_m,
            (static_cast<double>(index.y) + kHalfVoxel) * voxel_size_m,
            (static_cast<double>(index.z) + kHalfVoxel) * voxel_size_m);
}

// Width of the "middle band" of a voxel, as a fraction of the voxel side measured from the center: a point is
// OUTER on an axis when its offset from the voxel center exceeds kNeighbourBandFraction · voxel_size_m. A
// voxel spans ±0.5 · voxel_size_m around its center (the face), so 0.25 is half way between the center and
// the face. Chosen by PV-LIO, not derived; to tune with data (step 8).
constexpr double kNeighbourBandFraction = 0.25;

// Step [−1, 0, +1] to the neighbouring voxel on ONE axis, from the offset of the point from the center of
// its voxel on that axis (a = p − c, in meters, NOT in voxel units).
//   a >  kNeighbourBandFraction · voxel_size_m  ->  +1   (outer band next to the upper face)
//   a < −kNeighbourBandFraction · voxel_size_m  ->  −1   (outer band next to the lower face)
//   otherwise                                   ->   0   (the point is far from both faces)
// Precondition: voxel_size_m > 0.
inline int neighbour_step(double offset_m, double voxel_size_m) noexcept
{
    if (voxel_size_m <= 0.0)
        return 0;

    if (offset_m > kNeighbourBandFraction * voxel_size_m) {
        return 1;
    } else if (offset_m < -kNeighbourBandFraction * voxel_size_m) {
        return -1;
    } else {
        return 0;
    }
}

// Voxel to try when the search in the point's own voxel found no match (the point may be near the boundary
// and the plane that explains it may have been fitted on the other side). It is the point's voxel moved by
// neighbour_step on each axis, all three combined into ONE index as in PV-LIO: near an edge or a corner this is
// the voxel diagonally across it, NOT the neighbours across a single face (a known limitation, kept for now).
//
// Returns std::nullopt when all three steps are 0: the point is in the middle band on every axis and has no
// neighbour worth trying.
//
// Pure geometry: it does not look at the map, so the neighbour may not exist (the caller does the lookup).
// Precondition: voxel_size_m > 0 and a finite point (as world_to_voxel_index).
inline std::optional<VoxelIndex> neighbour_voxel_index(const Eigen::Vector3d& point_world, double voxel_size_m) noexcept
{
    if (voxel_size_m <= 0.0)
        return std::nullopt;

    if (!point_world.allFinite())
        return std::nullopt;

    const VoxelIndex      voxel_index    = world_to_voxel_index(point_world, voxel_size_m);
    const Eigen::Vector3d voxel_center_w = voxel_center_world(voxel_index, voxel_size_m);

    // a = p − c on each axis [m], SIGNED: the sign says which face the point is near.
    const Eigen::Vector3d offset_m = point_world - voxel_center_w;

    // One step per axis: each axis has its own offset, so each one is decided on its own.
    const int step_x = neighbour_step(offset_m.x(), voxel_size_m);
    const int step_y = neighbour_step(offset_m.y(), voxel_size_m);
    const int step_z = neighbour_step(offset_m.z(), voxel_size_m);

    if (step_x == 0 && step_y == 0 && step_z == 0)
        return std::nullopt;

    VoxelIndex neighbour = voxel_index;
    neighbour.x += step_x;
    neighbour.y += step_y;
    neighbour.z += step_z;
    return neighbour;
}

} // namespace tiny_lio_core::map
