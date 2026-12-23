#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/voxel_index.hpp"

namespace tiny_lio_core::map {

// The local map (VoxelMap / PV-LIO): an infinite regular grid of voxels of side params.voxel_size_m, each
// one holding an octree (OctoNode, layer 0) created when the first point falls in it. Everything is in the
// world frame.
//
// Not copyable (the octrees own their nodes). Not thread-safe.
// The map never removes voxels yet: it grows with the explored area (sliding window: later, with data).
class VoxelMap
{
  public:
    explicit VoxelMap(const OctoTreeParams& params) : params_(params) {}

    // Adds a batch of points (e.g. one scan, already in the world frame, with their covariance in the
    // world frame) and then refits ONCE every voxel that received points, so a fit is
    // paid per leaf and per batch, not per point. The refits run on the threads of the current TBB arena.
    void insert_batch(const std::vector<MapPoint>& points);

    // Root node (layer 0) of the voxel that contains `point_world` [m], or nullptr if no point of the map
    // ever fell in that voxel. The whole octree of the voxel hangs from it (for the correspondence search,
    // which visits several leaves of the same voxel). Same pointer lifetime as find_leaf.
    const OctoNode* find_root(const Eigen::Vector3d& point_world) const;

    // Leaf of the map that contains `point_world` [m] (voxel lookup + octree descent), or nullptr if
    // that region has no node: no point of the map ever fell in that voxel / octant. The leaf may or may
    // not be a plane (check leaf->face.has_plane()). The pointer stays valid while the map lives, except
    // that a leaf that splits (a later insert_batch) becomes an internal node: do not keep it across batches.
    const OctoNode* find_leaf(const Eigen::Vector3d& point_world) const;

    std::size_t           num_voxels() const { return voxels_.size(); }
    const OctoTreeParams& params() const { return params_; }

  private:
    OctoTreeParams params_;

    // Node-based container: the OctoNode of a voxel does not move when other voxels are inserted
    // (a rehash only moves the buckets), so pointers to it stay valid.
    std::unordered_map<VoxelIndex, OctoNode, VoxelIndexHash> voxels_;

    // Voxels that received points in the current batch. Member (not local) to reuse its memory.
    std::unordered_set<OctoNode*> touched_;
};

} // namespace tiny_lio_core::map
