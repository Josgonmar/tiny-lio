#include "tiny_lio_core/map/octree.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include "tiny_lio_core/map/point_plane.hpp"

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

// Adds to the sums of `fit` one point of the node centered at `node_center`.
void add_to_fit(FaceFit& fit, const StoredPoint& point, const Eigen::Vector3d& node_center)
{
    fit.moments.add(point);

    const Eigen::Vector3d position = node_center + point.offset_center.cast<double>();
    const Eigen::Vector3d beam     = (position - point.sensor_position.cast<double>()).normalized();
    fit.sum_beam_projector += beam * beam.transpose();
}

// The ONLY way to add a point to a face: the fit must exist from kMinPointsForPlaneFit points on, and its running sums
// must always describe exactly the points of the face.
// The offset of `point` must be measured from `node_center`, the center of the node of the face.
void add_point(Face& face, const StoredPoint& point, const Eigen::Vector3d& node_center)
{
    face.points.push_back(point);

    if (face.fit) {
        add_to_fit(*face.fit, point, node_center);
    } else if (face.points.size() >= kMinPointsForPlaneFit) {
        // The sums start now: they need the points that were waiting too, not only this one.
        face.fit = std::make_unique<FaceFit>();
        for (const StoredPoint& stored : face.points) add_to_fit(*face.fit, stored, node_center);
    }
}

// `point`, stored in a node centered at `old_center`, as stored in a node centered at `new_center`:
//
//   r_new = p − c_new = r_old − (c_new − c_old)
//
// The world position p is not needed. The centers of a node and its child are only a quarter of a side away, so their
// difference (computed in double) fits in a float.
StoredPoint move_to_node(const StoredPoint& point, const Eigen::Vector3d& old_center, const Eigen::Vector3d& new_center)
{
    StoredPoint moved = point;
    moved.offset_center -= (new_center - old_center).cast<float>();
    return moved;
}

// Does a point seen from `sensor_position` belong to `leaf.face`? The two faces are parallel and opposite, so if only
// back_face has a plane the answer is the opposite of what it says. With no plane at all, everything belongs to
// `leaf.face`.
// When the sensor is too close to the plane to tell its side, the point goes to the face that has the plane: otherwise a
// surface seen at a shallow angle would get a back face that does not exist.
bool belongs_to_front(const OctoNode& leaf, const Eigen::Vector3d& sensor_position)
{
    if (leaf.face.has_plane())
        return !sensor_is_behind(leaf.face.fit->plane, leaf.face.fit->plane_covariance, sensor_position);
    if (leaf.back_face && leaf.back_face->has_plane())
        return sensor_is_behind(leaf.back_face->fit->plane, leaf.back_face->fit->plane_covariance, sensor_position);
    return true;
}

// Leaf -> internal node: every point of both faces goes to the child of its octant, then the node gives up its faces
// (they described a fit that failed, nothing reads them anymore). The children separate the two sides again on their
// own.
void split(OctoNode& node, const OctoTreeParams& params)
{
    if (node.back_face) {
        node.face.points.insert(node.face.points.end(), node.back_face->points.begin(), node.back_face->points.end());
        node.back_face.reset();
    }

    // Count first so each child allocates once (no reallocation while pushing).
    std::array<std::size_t, kNumChildren> points_per_child{};
    for (const StoredPoint& point : node.face.points)
        ++points_per_child[static_cast<std::size_t>(child_index(point.offset_center))];

    for (int i = 0; i < kNumChildren; ++i) {
        const std::size_t count = points_per_child[static_cast<std::size_t>(i)];
        if (count > 0)
            get_or_create_child(node, i, params).face.points.reserve(count);
    }

    for (const StoredPoint& point : node.face.points) {
        OctoNode& child = get_or_create_child(node, child_index(point.offset_center), params);
        add_point(child.face, move_to_node(point, node.center_W, child.center_W), child.center_W);
        child.needs_refit = true;
    }

    node.face        = Face{}; // frees the fit and the buffer of the points (clear() would keep its capacity)
    node.needs_refit = false;
}

enum class FitResult {
    Wait, // no plane yet, but splitting would not help: too few points, or a single LiDAR ring
    IsPlane,
    NotAPlane
};

// Fits `face` from its running sums: the cost does not depend on the number of points.
FitResult fit_face(
        Face&                  face,
        const Eigen::Vector3d& node_center,
        const PlaneFitParams&  fit_params,
        const OctoTreeParams&  params)
{
    if (!face.fit)
        return FitResult::Wait;

    FaceFit& fit         = *face.fit;
    fit.plane_covariance = Eigen::Matrix<double, 6, 6>::Zero();

    const std::optional<Plane> plane = fit_plane(fit.moments, node_center, fit_params);
    if (!plane) {
        fit.plane = Plane{};
        return FitResult::Wait;
    }

    fit.plane = *plane;

    if (!fit.plane.is_plane)
        return FitResult::NotAPlane;

    // The points of one LiDAR ring pass the conditions of fit_plane when they are spread along the beam, by the range
    // noise or by the depth of what they hit, but that is not a surface. It does not split: the children would see the
    // same ring, and be narrower. Points seen from another direction can still make it a plane.
    const Eigen::Matrix3d mean_beam_projector = fit.sum_beam_projector / fit.moments.num_points;
    if (!is_wider_than_range_noise(fit.plane, mean_beam_projector, params.range_sigma_m)
        || !is_crossed_by_its_beams(fit.plane, mean_beam_projector, params.min_beam_angle_rad)) {
        fit.plane.is_plane = false;
        return FitResult::Wait;
    }

    // Before the covariance, which depends on the sign of n. The first point decides the side: once the leaf has a
    // plane, all the points of a face were seen from the same one.
    orient_towards(fit.plane, face.points.front().sensor_position.cast<double>());
    fit.plane_covariance = plane_covariance(fit.plane, fit.moments);
    return FitResult::IsPlane;
}

// Result of a leaf from those of its two faces: one that is not a plane is enough to split the leaf.
FitResult combine(FitResult a, FitResult b)
{
    if (a == FitResult::NotAPlane || b == FitResult::NotAPlane)
        return FitResult::NotAPlane;
    return (a == FitResult::IsPlane || b == FitResult::IsPlane) ? FitResult::IsPlane : FitResult::Wait;
}

// `leaf.face` has just got its first plane, fitted to all the points of the leaf. If some were seen from the other
// side, that plane is a mixture of both: its position is wrong, but its normal is good enough to tell the sides apart.
// Moves those points to back_face and fits both faces again.
FitResult separate_faces(OctoNode& leaf, const PlaneFitParams& fit_params, const OctoTreeParams& params)
{
    const bool one_side = std::all_of(leaf.face.points.begin(), leaf.face.points.end(), [&](const StoredPoint& point) {
        return belongs_to_front(leaf, point.sensor_position.cast<double>());
    });
    if (one_side)
        return FitResult::IsPlane;

    // The running sums cannot give points back, so both faces are built from zero.
    Face front;
    auto back = std::make_unique<Face>();
    for (const StoredPoint& point : leaf.face.points)
        add_point(belongs_to_front(leaf, point.sensor_position.cast<double>()) ? front : *back, point, leaf.center_W);

    const FitResult front_result = fit_face(front, leaf.center_W, fit_params, params);
    const FitResult back_result  = fit_face(*back, leaf.center_W, fit_params, params);

    if (front.has_plane() || back->has_plane()) {
        leaf.face      = std::move(front);
        leaf.back_face = std::move(back);
    } else {
        // No normal would be left for the next points: keep them together, without the mixed plane, and try again
        // later. The fit exists (it has just given that plane), and its sums stay: they still describe the points of
        // the face.
        leaf.face.fit->plane            = Plane{};
        leaf.face.fit->plane_covariance = Eigen::Matrix<double, 6, 6>::Zero();
    }
    return combine(front_result, back_result);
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

int child_index(const Eigen::Vector3f& offset_center)
{
    return (offset_center.x() >= 0.0F ? kBitX : 0) | (offset_center.y() >= 0.0F ? kBitY : 0)
         | (offset_center.z() >= 0.0F ? kBitZ : 0);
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

    const bool to_front = belongs_to_front(*node, point.sensor_position);
    if (!to_front && !node->back_face)
        node->back_face = std::make_unique<Face>();

    Face& face = to_front ? node->face : *node->back_face;
    if (face.points.size() >= params.max_points_per_node)
        return; // full: drop the point

    add_point(face, to_stored_point(point, node->center_W), node->center_W);
    node->needs_refit = true;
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

    const PlaneFitParams fit_params = plane_fit_params_for_layer(params, root.layer);
    const bool           had_plane  = root.face.has_plane();

    FitResult result = fit_face(root.face, root.center_W, fit_params, params);
    if (root.back_face)
        result = combine(result, fit_face(*root.back_face, root.center_W, fit_params, params));
    else if (!had_plane && result == FitResult::IsPlane)
        result = separate_faces(root, fit_params, params);

    if (result == FitResult::NotAPlane && root.layer < params.max_layer) {
        split(root, params);
        refit(root, params); // now internal: refits the children that just received points
        return;
    }

    // It cannot split and neither face is a plane any more: back to a single face (see OctoNode).
    if (root.back_face && !root.face.has_plane() && !root.back_face->has_plane()) {
        for (const StoredPoint& point : root.back_face->points) add_point(root.face, point, root.center_W);
        root.back_face.reset();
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
