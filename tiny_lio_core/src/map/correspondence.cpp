#include "tiny_lio_core/map/correspondence.hpp"

#include <cmath>
#include <optional>

#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/point_plane_gates.hpp"
#include "tiny_lio_core/map/point_plane_residual.hpp"

namespace tiny_lio_core::map {

namespace {

// Log-likelihood of the residual under N(0, σ²), without the constant ln(1/√(2π)): −½ (ln σ² + r²/σ²).
// PRECONDITION: variance_m2 > 0. It holds for any residual that passed passes_gates: the distance gate is
// r² < k² σ² with r² ≥ 0, which is false for σ² = 0 (and for σ² < 0).
double score_of(const PointPlaneResidual& residual) noexcept
{
    const double normalized_squared_residual = residual.value_m * residual.value_m / residual.variance_m2; // r²/σ²
    return -0.5 * (std::log(residual.variance_m2) + normalized_squared_residual);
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

    if (!node.plane.is_plane)
        return;

    const PointPlaneResidual residual = point_plane_residual(node.plane, node.plane_covariance, point);
    if (!passes_gates(node.plane, point, residual, params))
        return;

    const double score = score_of(residual);
    if (best && score <= best->score)
        return;

    // Only a winner is built: rejected candidates cost nothing.
    Correspondence match;
    match.plane_normal = node.plane.eigenvectors.col(0);
    match.plane_center = node.plane.center;
    match.residual     = residual;
    match.layer        = node.layer;
    match.score        = score;
    best               = match;
}

} // namespace

std::optional<Correspondence> find_correspondence(
        const VoxelMap&   map,
        const MapPoint&   point,
        const GateParams& params) noexcept
{
    std::optional<Correspondence> best;

    const OctoNode* root = map.find_root(point.position);
    if (root != nullptr)
        search_node(*root, point, params, best);

    return best;
}

} // namespace tiny_lio_core::map
