#include "tiny_lio_core/map/voxel_map.hpp"

#include <tbb/parallel_for_each.h>

namespace tiny_lio_core::map {

void VoxelMap::insert_batch(const std::vector<MapPoint>& points)
{
    touched_.clear();

    for (const MapPoint& point : points) {
        const VoxelIndex index = world_to_voxel_index(point.position, params_.voxel_size_m);

        // try_emplace builds the root in place only when the voxel is new (OctoNode is move-only and
        // has no default constructor): args = (center, layer 0).
        auto it = voxels_.try_emplace(index, voxel_center_world(index, params_.voxel_size_m), 0).first;

        insert(it->second, point, params_);
        touched_.insert(&it->second); // stable: the map never moves its nodes
    }

    // Refit in parallel: each voxel owns its octree, so two tasks never touch the same node.
    tbb::parallel_for_each(touched_.begin(), touched_.end(), [this](OctoNode* root) { refit(*root, params_); });
}

const OctoNode* VoxelMap::find_root(const Eigen::Vector3d& point_world) const
{
    const auto it = voxels_.find(world_to_voxel_index(point_world, params_.voxel_size_m));
    return it == voxels_.end() ? nullptr : &it->second;
}

const OctoNode* VoxelMap::find_leaf(const Eigen::Vector3d& point_world) const
{
    const OctoNode* root = find_root(point_world);
    return root == nullptr ? nullptr : tiny_lio_core::map::find_leaf(*root, point_world);
}

} // namespace tiny_lio_core::map
