#include "tiny_lio_core/map/octree.hpp"

#include <optional>

namespace tiny_lio_core::map {

namespace {

// Bit of the child index owned by each axis: index = 4 [x ≥ cx] + 2 [y ≥ cy] + [z ≥ cz].
constexpr int kBitX = 4;
constexpr int kBitY = 2;
constexpr int kBitZ = 1;

// A child of side L/2 is centered L/4 from the center of its parent, on each axis.
constexpr double kChildOffsetOverParentSide = 0.25;

// Child `index` of `parent`, created (empty, no points) if the octant had no node yet.
OctoNode& get_or_create_child(OctoNode& parent, int index, const OctoTreeParams& params)
{
    std::unique_ptr<OctoNode>& slot = parent.children[static_cast<std::size_t>(index)];
    if (!slot) {
        slot = std::make_unique<OctoNode>(child_center(parent.center_W, parent.layer, index, params), parent.layer + 1);
    }
    return *slot;
}

// The ONLY way to add a point to a leaf: the running sums must always describe exactly `points`.
void add_point(OctoNode& leaf, const MapPoint& point)
{
    leaf.points.push_back(point);
    leaf.moments.add(point, leaf.center_W);
    leaf.needs_refit = true;
}

// Leaf -> internal node: every point goes to the child of its octant, then the node gives up its points,
// its plane and its covariance (they described a fit that failed, nothing reads them anymore).
void split(OctoNode& node, const OctoTreeParams& params)
{
    // Count first so each child allocates once (no reallocation while pushing).
    std::array<std::size_t, kNumChildren> points_per_child{};
    for (const MapPoint& point : node.points)
        ++points_per_child[static_cast<std::size_t>(child_index(node.center_W, point.position))];

    for (int i = 0; i < kNumChildren; ++i) {
        const std::size_t count = points_per_child[static_cast<std::size_t>(i)];
        if (count > 0)
            get_or_create_child(node, i, params).points.reserve(count);
    }

    for (const MapPoint& point : node.points) {
        OctoNode& child = get_or_create_child(node, child_index(node.center_W, point.position), params);
        add_point(child, point);
    }

    // clear() would keep the capacity: swap with an empty vector really frees the buffer.
    std::vector<MapPoint>().swap(node.points);
    node.moments          = PlaneMoments{};
    node.plane            = Plane{};
    node.plane_covariance = Eigen::Matrix<double, 6, 6>::Zero();
    node.needs_refit      = false;
}

} // namespace

PlaneFitParams plane_fit_params_for_layer(const OctoTreeParams& params, int layer)
{
    const double side_m = layer_side_m(params.voxel_size_m, layer);
    return PlaneFitParams{
            params.max_normal_variance_m2, params.in_plane_fraction * side_m * side_m * kUniformVarianceFactor};
}

int child_index(const Eigen::Vector3d& center, const Eigen::Vector3d& point)
{
    return (point.x() >= center.x() ? kBitX : 0) | (point.y() >= center.y() ? kBitY : 0)
         | (point.z() >= center.z() ? kBitZ : 0);
}

Eigen::Vector3d child_center(
        const Eigen::Vector3d& parent_center,
        int                    parent_layer,
        int                    index,
        const OctoTreeParams&  params)
{
    const double offset_m = kChildOffsetOverParentSide * layer_side_m(params.voxel_size_m, parent_layer);
    const double sign_x   = (index & kBitX) ? 1.0 : -1.0;
    const double sign_y   = (index & kBitY) ? 1.0 : -1.0;
    const double sign_z   = (index & kBitZ) ? 1.0 : -1.0;
    return parent_center + offset_m * Eigen::Vector3d(sign_x, sign_y, sign_z);
}

void insert(OctoNode& root, const MapPoint& point, const OctoTreeParams& params)
{
    OctoNode* node = &root;
    while (!node->is_leaf()) node = &get_or_create_child(*node, child_index(node->center_W, point.position), params);

    if (node->points.size() >= params.max_points_per_node)
        return; // full: drop the point

    add_point(*node, point);
}

void refit(OctoNode& root, const OctoTreeParams& params)
{
    if (!root.is_leaf()) {
        for (const std::unique_ptr<OctoNode>& child : root.children) {
            if (child)
                refit(*child, params);
        }
        return;
    }

    if (!root.needs_refit)
        return;
    root.needs_refit = false;

    // From the running sums: the cost does not depend on the number of points.
    const std::optional<Plane> fit
            = fit_plane(root.moments, root.center_W, plane_fit_params_for_layer(params, root.layer));
    if (!fit) { // too few points (or the decomposition failed): wait for the next batch
        root.plane = Plane{};
        return;
    }

    root.plane = *fit;
    if (root.plane.is_plane) {
        root.plane_covariance = plane_covariance(root.plane, root.moments);
        return;
    }

    root.plane_covariance = Eigen::Matrix<double, 6, 6>::Zero();
    if (root.layer < params.max_layer) {
        split(root, params);
        refit(root, params); // now internal: refits the children that just received points
    }
}

const OctoNode* find_leaf(const OctoNode& root, const Eigen::Vector3d& point)
{
    const OctoNode* node = &root;
    while (!node->is_leaf()) {
        node = node->children[static_cast<std::size_t>(child_index(node->center_W, point))].get();
        if (node == nullptr)
            return nullptr;
    }
    return node;
}

} // namespace tiny_lio_core::map
