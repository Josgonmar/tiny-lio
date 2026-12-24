#include "tiny_lio_core/map/correspondence.hpp"

#include <cmath>
#include <optional>

#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/point_plane.hpp"
#include "tiny_lio_core/map/voxel_index.hpp"

namespace tiny_lio_core::map {

namespace {

// Log-likelihood of the residual under N(0, σ²), without the constant ln(1/√(2π)): −½ (ln σ² + r²/σ²).
// PRECONDITION: variance_m2 > 0. It holds for any residual that passed the distance gate: the distance gate is
// r² < k² σ² with r² ≥ 0, which is false for σ² = 0 (and for σ² < 0).
double score_of(const PointPlaneResidual& residual) noexcept
{
    const double normalized_squared_residual = residual.value_m * residual.value_m / residual.variance_m2; // r²/σ²
    return -0.5 * (std::log(residual.variance_m2) + normalized_squared_residual);
}

// Updates `best` with the plane of `face` if it is a better match for `point`. `layer`: the one of its leaf.
void consider_face(
        const Face&                    face,
        int                            layer,
        const MapPoint&                point,
        const GateParams&              params,
        std::optional<Correspondence>& best) noexcept
{
    if (!face.has_plane())
        return;
    const FaceFit& fit = *face.fit;

    // The sensor is behind this face, so its beam cannot have hit it: it hit the other side of the wall. No match is
    // better than one that is wrong by the thickness of the wall.
    if (sensor_is_behind(fit.plane, fit.plane_covariance, point.sensor_position))
        return;

    // The cheap gate first: most leaves of the voxel are too far away along their own plane, and this rejects them
    // without computing the variance of the residual.
    if (!passes_patch_gate(fit.plane, point, signed_distance_to_plane(fit.plane, point.position), params))
        return;

    const PointPlaneResidual residual = point_plane_residual(fit.plane, fit.plane_covariance, point);
    if (!passes_distance_gate(residual, params))
        return;

    const double score = score_of(residual);
    if (best && score <= best->score)
        return;

    // Only a winner is built: rejected candidates cost nothing.
    Correspondence match;
    match.plane_normal = fit.plane.eigenvectors.col(0);
    match.plane_center = fit.plane.center;
    match.residual     = residual;
    match.layer        = layer;
    match.score        = score;
    best               = match;
}

// Updates `best` with the best candidate in the subtree of `node` (see the contract in correspondence.hpp).
void search_node(
        const OctoNode&                node,
        const MapPoint&                point,
        const GateParams&              params,
        std::optional<Correspondence>& best) noexcept
{
    if (!node.is_leaf()) {
        for (const std::unique_ptr<OctoNode>& child : node.children) {
            if (child)
                search_node(*child, point, params, best);
        }
        return;
    }

    consider_face(node.face, node.layer, point, params, best);
    if (node.back_face)
        consider_face(*node.back_face, node.layer, point, params, best);
}

} // namespace

std::optional<Correspondence> find_correspondence(
        const VoxelMap&   map,
        const MapPoint&   point,
        const GateParams& params) noexcept
{
    std::optional<Correspondence> best;
    const double                  voxel_size_m = map.params().voxel_size_m;

    const OctoNode* root = map.find_root(point.position);
    if (root != nullptr)
        search_node(*root, point, params, best);

    // Fallback (PV-LIO): only if the point's own voxel gave nothing, and only if the point is close to a face
    // of its voxel. The plane that explains it may have been fitted on the other side of that face. ONE
    // neighbour (the steps of the three axes combined), see neighbour_voxel_index. The same search_node is
    // reused with the same `best`. Unlike PV-LIO, it is also tried when the own voxel does not exist (a point
    // next to an occupied voxel, in an empty one, is exactly the case this is for).
    if (!best) {
        const std::optional<VoxelIndex> neighbour = neighbour_voxel_index(point.position, voxel_size_m);
        if (neighbour) {
            // The center of a voxel is inside it, so looking it up by its center finds that voxel.
            const OctoNode* neighbour_root = map.find_root(voxel_center_world(*neighbour, voxel_size_m));
            if (neighbour_root != nullptr)
                search_node(*neighbour_root, point, params, best);
        }
    }

    return best;
}

} // namespace tiny_lio_core::map
