#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdint>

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

} // namespace tiny_lio_core::map
