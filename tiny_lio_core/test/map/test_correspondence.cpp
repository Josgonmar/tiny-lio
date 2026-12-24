#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "tiny_lio_core/map/correspondence.hpp"
#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/map/point_plane.hpp"
#include "tiny_lio_core/map/voxel_index.hpp"
#include "tiny_lio_core/map/voxel_map.hpp"

using tiny_lio_core::map::Correspondence;
using tiny_lio_core::map::find_correspondence;
using tiny_lio_core::map::GateParams;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::OctoNode;
using tiny_lio_core::map::OctoTreeParams;
using tiny_lio_core::map::point_plane_residual;
using tiny_lio_core::map::PointPlaneResidual;
using tiny_lio_core::map::neighbour_voxel_index;
using tiny_lio_core::map::VoxelIndex;
using tiny_lio_core::map::VoxelMap;

namespace {

constexpr double   kTol  = 1e-9;
constexpr unsigned kSeed = 13; // fixed: the tests are deterministic

// For the positions of the planes: the map keeps the offsets of its points as floats (rounding < 3e-8 m per coordinate).
constexpr double kStoredTolM = 1e-7;

constexpr double kMapSigmaM   = 0.01; // claimed noise of every map point, per coordinate (isotropic) [m]
constexpr double kQuerySigmaM = 0.01; // claimed noise of every query point, per coordinate [m]

MapPoint make_point(const Eigen::Vector3d& position, double sigma_m)
{
    MapPoint point;
    point.position   = position;
    point.covariance = sigma_m * sigma_m * Eigen::Matrix3d::Identity();
    return point;
}

// `count` random points of the rectangle  origin + a·u + b·v,  a ∈ [0, size_u), b ∈ [0, size_v). The points
// are exactly planar: the uncertainty is only CLAIMED (their covariance `sigma_m`), not simulated.
std::vector<MapPoint> make_patch(
        std::mt19937&          rng,
        int                    count,
        const Eigen::Vector3d& origin,
        const Eigen::Vector3d& u,
        double                 size_u,
        const Eigen::Vector3d& v,
        double                 size_v,
        double                 sigma_m = kMapSigmaM)
{
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<MapPoint>                  points;
    for (int i = 0; i < count; ++i)
        points.push_back(make_point(origin + uniform(rng) * size_u * u + uniform(rng) * size_v * v, sigma_m));
    return points;
}

// Horizontal patch (normal z) at height z_m over [x0, x0 + size_x) × [y0, y0 + size_y).
std::vector<MapPoint> horizontal_patch(
        std::mt19937& rng, int count, double z_m, double x0, double size_x, double y0, double size_y,
        double sigma_m = kMapSigmaM)
{
    return make_patch(rng, count, Eigen::Vector3d(x0, y0, z_m), Eigen::Vector3d::UnitX(), size_x,
                      Eigen::Vector3d::UnitY(), size_y, sigma_m);
}

void append(std::vector<MapPoint>& all, const std::vector<MapPoint>& more)
{
    all.insert(all.end(), more.begin(), more.end());
}

MapPoint query_at(const Eigen::Vector3d& position)
{
    return make_point(position, kQuerySigmaM);
}

// Log-likelihood of a residual, written independently of the implementation.
double expected_score(const PointPlaneResidual& residual)
{
    return -0.5 * (std::log(residual.variance_m2) + residual.value_m * residual.value_m / residual.variance_m2);
}

} // namespace

// What it checks: nothing to find. An empty map, and a map whose only voxel is somewhere else, give
// std::nullopt (not a crash and not a bogus match).
TEST(CorrespondenceTest, NoVoxelGivesNoMatch)
{
    VoxelMap map{OctoTreeParams{}};
    EXPECT_FALSE(find_correspondence(map, query_at({0.5, 0.5, 0.01}), GateParams{}).has_value());

    std::mt19937 rng(kSeed);
    map.insert_batch(horizontal_patch(rng, 200, 0.0, 0.0, 1.0, 0.0, 1.0)); // voxel (0, 0, 0)
    EXPECT_FALSE(find_correspondence(map, query_at({5.5, 0.5, 0.01}), GateParams{}).has_value());
}

// What it checks: the simplest real case. A 1 m floor (z = 0) fills the voxel, so the root is a single plane
// leaf (layer 0). A query 1 cm above it must give: a normal along z, the center on the floor, |r| = 1 cm, and
// EXACTLY what point_plane_residual gives for that leaf (the search adds no arithmetic of its own to the
// residual), plus the score formula.
TEST(CorrespondenceTest, FindsASinglePlane)
{
    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};
    map.insert_batch(horizontal_patch(rng, 200, 0.0, 0.0, 1.0, 0.0, 1.0));

    const MapPoint                      query = query_at({0.5, 0.5, 0.01});
    const std::optional<Correspondence> match = find_correspondence(map, query, GateParams{});
    ASSERT_TRUE(match.has_value());

    EXPECT_EQ(match->layer, 0);
    EXPECT_NEAR(std::abs(match->plane_normal.dot(Eigen::Vector3d::UnitZ())), 1.0, kTol);
    EXPECT_NEAR(match->plane_normal.norm(), 1.0, kTol);
    EXPECT_NEAR(match->plane_center.z(), 0.0, kStoredTolM);
    EXPECT_NEAR(std::abs(match->residual.value_m), 0.01, kStoredTolM);
    EXPECT_GE(match->residual.variance_m2, kQuerySigmaM * kQuerySigmaM); // at least the noise of the query itself

    // Same numbers as the pure function on the same leaf.
    const OctoNode* leaf = map.find_leaf(query.position);
    ASSERT_NE(leaf, nullptr);
    const PointPlaneResidual direct = point_plane_residual(leaf->face.fit->plane, leaf->face.fit->plane_covariance, query);
    EXPECT_DOUBLE_EQ(match->residual.value_m, direct.value_m);
    EXPECT_DOUBLE_EQ(match->residual.variance_m2, direct.variance_m2);
    EXPECT_NEAR(match->score, expected_score(direct), kTol);

    // r = nᵀ(p − c) must be consistent with the returned n and c (so the filter can rebuild it).
    EXPECT_NEAR(match->plane_normal.dot(query.position - match->plane_center), match->residual.value_m, kTol);
}

// What it checks: the distance gate inside the search. 50 cm above the floor is nowhere near 3σ (σ ≈ 1.4 cm).
TEST(CorrespondenceTest, PointFarFromThePlaneIsRejected)
{
    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};
    map.insert_batch(horizontal_patch(rng, 200, 0.0, 0.0, 1.0, 0.0, 1.0));

    EXPECT_FALSE(find_correspondence(map, query_at({0.5, 0.5, 0.5}), GateParams{}).has_value());
    EXPECT_TRUE(find_correspondence(map, query_at({0.5, 0.5, 0.01}), GateParams{}).has_value());
}

// What it checks: the patch gate inside the search. The floor was only measured on a 20 cm patch in the
// corner of the voxel. A query on the EXTENDED floor at the far corner has r ≈ 0, but nothing was measured
// there: no match. A query on the patch matches. (in_plane_fraction is lowered so that the 20 cm patch counts
// as a plane already at layer 0, which keeps the tree to a single leaf.)
TEST(CorrespondenceTest, PointOutsideThePatchIsRejected)
{
    OctoTreeParams params;
    params.in_plane_fraction = 0.01;

    std::mt19937 rng(kSeed);
    VoxelMap     map{params};
    map.insert_batch(horizontal_patch(rng, 100, 0.0, 0.0, 0.2, 0.0, 0.2));

    EXPECT_TRUE(find_correspondence(map, query_at({0.1, 0.1, 0.0}), GateParams{}).has_value());
    EXPECT_FALSE(find_correspondence(map, query_at({0.95, 0.95, 0.0}), GateParams{}).has_value());
}

// What it checks: the search goes through INTERNAL nodes and reaches the right leaf at depth. Floor (z = 0)
// and a wall (x = 0.9) in the same voxel: the root is not a plane, so it splits (and the octants where
// they meet split again). Queries next to each surface, away from their intersection line, must find THAT
// surface: normal along z for the floor, along x for the wall, and layer ≥ 1 (the root has no plane).
TEST(CorrespondenceTest, FloorAndWallEachFindTheirOwnPlane)
{
    std::mt19937          rng(kSeed);
    std::vector<MapPoint> points;
    append(points, horizontal_patch(rng, 300, 0.0, 0.0, 1.0, 0.0, 1.0));
    append(points, make_patch(rng, 300, Eigen::Vector3d(0.9, 0.0, 0.0), Eigen::Vector3d::UnitY(), 1.0,
                              Eigen::Vector3d::UnitZ(), 1.0));

    VoxelMap map{OctoTreeParams{}};
    map.insert_batch(points);

    const std::optional<Correspondence> floor_match =
            find_correspondence(map, query_at({0.2, 0.5, 0.01}), GateParams{});
    ASSERT_TRUE(floor_match.has_value());
    EXPECT_NEAR(std::abs(floor_match->plane_normal.z()), 1.0, 1e-6);
    EXPECT_GE(floor_match->layer, 1);

    const std::optional<Correspondence> wall_match =
            find_correspondence(map, query_at({0.91, 0.5, 0.8}), GateParams{});
    ASSERT_TRUE(wall_match.has_value());
    EXPECT_NEAR(std::abs(wall_match->plane_normal.x()), 1.0, 1e-6);
    EXPECT_GE(wall_match->layer, 1);

    // Close to the floor but under the wall's octant: still the floor (a multi-level descent: this octant
    // holds both surfaces, so it splits a second time).
    const std::optional<Correspondence> deep_match =
            find_correspondence(map, query_at({0.7, 0.5, 0.01}), GateParams{});
    ASSERT_TRUE(deep_match.has_value());
    EXPECT_NEAR(std::abs(deep_match->plane_normal.z()), 1.0, 1e-6);
    EXPECT_GE(deep_match->layer, 2);
}

// What it checks: option B of the design, the reason we visit ALL children and not only the one that contains
// the point. A plane at z = 0.49 (octant "low z") and another at z = 0.9 (octant "high z"), both over
// x, y ∈ [0, 0.5). The query (0.25, 0.25, 0.5) lies in the "high z" octant (z ≥ 0.5 goes up), whose plane is 40 cm
// away: useless. The good plane (1 cm away) is in the SIBLING octant. A search that only descends into the
// containing child would return nothing.
TEST(CorrespondenceTest, FindsThePlaneInASiblingOctant)
{
    std::mt19937          rng(kSeed);
    std::vector<MapPoint> points;
    append(points, horizontal_patch(rng, 100, 0.49, 0.0, 0.5, 0.0, 0.5));
    append(points, horizontal_patch(rng, 100, 0.90, 0.0, 0.5, 0.0, 0.5));

    VoxelMap map{OctoTreeParams{}};
    map.insert_batch(points);

    const Eigen::Vector3d query_position(0.25, 0.25, 0.5);
    const OctoNode*       containing_leaf = map.find_leaf(query_position);
    ASSERT_NE(containing_leaf, nullptr);
    ASSERT_GT(containing_leaf->face.fit->plane.center.z(), 0.5); // premise: the containing octant is the far plane's

    const std::optional<Correspondence> match = find_correspondence(map, query_at(query_position), GateParams{});
    ASSERT_TRUE(match.has_value());
    EXPECT_NEAR(match->plane_center.z(), 0.49, kStoredTolM);
    EXPECT_NEAR(std::abs(match->residual.value_m), 0.01, kStoredTolM);
    EXPECT_EQ(match->layer, 1);
}

namespace {

// Two parallel horizontal planes in sibling octants over x, y ∈ [0, 0.5), seen from (0.25, 0.25, 0.5):
//   PRECISE   at z = z_precise_m,   many points with a small claimed noise  -> small σ
//   UNCERTAIN at z = z_uncertain_m, only a few points with a big noise      -> large σ
// max_normal_variance is lowered (they are exact planes) so that the root, which holds both, is NOT a plane
// and splits. First asserts the premises (both pass the gates; r²/σ² would pick UNCERTAIN; the likelihood
// picks PRECISE) so the test cannot pass by accident, then asserts that PRECISE is returned.
void expect_precise_plane_wins(double z_precise_m, double z_uncertain_m)
{
    OctoTreeParams params;
    params.max_normal_variance_m2 = 1e-5;

    constexpr double kUncertainSigmaM = 0.1;  // claimed noise of the few points of the uncertain plane [m]
    constexpr double kPreciseSigmaM   = 1e-3; // claimed noise of the many points of the precise plane [m]

    std::mt19937          rng(kSeed);
    std::vector<MapPoint> points;
    append(points, horizontal_patch(rng, 200, z_precise_m, 0.0, 0.5, 0.0, 0.5, kPreciseSigmaM));
    append(points, horizontal_patch(rng, 6, z_uncertain_m, 0.0, 0.5, 0.0, 0.5, kUncertainSigmaM));

    VoxelMap map{params};
    map.insert_batch(points);

    const Eigen::Vector3d query_position(0.25, 0.25, 0.5);
    const MapPoint        query = query_at(query_position);

    // The leaf of each plane: the octant below z = 0.5 and the one at or above it.
    const OctoNode* leaf_low  = map.find_leaf({0.25, 0.25, 0.4});
    const OctoNode* leaf_high = map.find_leaf(query_position);
    ASSERT_NE(leaf_low, nullptr);
    ASSERT_NE(leaf_high, nullptr);
    ASSERT_TRUE(leaf_low->face.has_plane());
    ASSERT_TRUE(leaf_high->face.has_plane());
    const bool      precise_is_low = z_precise_m < 0.5;
    const OctoNode* leaf_precise   = precise_is_low ? leaf_low : leaf_high;
    const OctoNode* leaf_uncertain = precise_is_low ? leaf_high : leaf_low;

    const PointPlaneResidual precise =
            point_plane_residual(leaf_precise->face.fit->plane, leaf_precise->face.fit->plane_covariance, query);
    const PointPlaneResidual uncertain =
            point_plane_residual(leaf_uncertain->face.fit->plane, leaf_uncertain->face.fit->plane_covariance, query);

    const GateParams gate;
    for (const PointPlaneResidual* residual : {&precise, &uncertain})
        ASSERT_LT(residual->value_m * residual->value_m,
                  gate.distance_gate_sigmas * gate.distance_gate_sigmas * residual->variance_m2)
                << "both candidates must pass the distance gate for this test to mean anything";

    ASSERT_LT(uncertain.value_m * uncertain.value_m / uncertain.variance_m2,
              precise.value_m * precise.value_m / precise.variance_m2);   // r²/σ² would pick the uncertain one
    ASSERT_GT(expected_score(precise), expected_score(uncertain));          // the likelihood picks the precise one

    const std::optional<Correspondence> match = find_correspondence(map, query, gate);
    ASSERT_TRUE(match.has_value());
    EXPECT_NEAR(match->plane_center.z(), z_precise_m, kStoredTolM);
    EXPECT_NEAR(match->score, expected_score(precise), kTol);
}

} // namespace

// What it checks: with several candidates, the choice is by likelihood, not by r²/σ² (see the exercise in the
// design): the PRECISE plane (r = 1 cm, small σ) wins over an UNCERTAIN one (r = 2 cm) that only looks closer
// in Mahalanobis terms because its σ is large. Run in BOTH orders: the children are visited with z ascending,
// so the precise plane is visited first in one test and second in the other. A search that keeps the first
// candidate it sees (or the last) passes only one of them.
TEST(CorrespondenceTest, PrefersThePreciseCandidateVisitedFirst)
{
    expect_precise_plane_wins(0.49, 0.52);
}

TEST(CorrespondenceTest, PrefersThePreciseCandidateVisitedLast)
{
    expect_precise_plane_wins(0.51, 0.48);
}

// What it checks: a leaf that is NOT a plane never matches, even when the query is right at its centroid
// (r = 0, d = 0: the gates alone would accept it). A blob of random points in a 40 cm cube with max_layer = 0
// (it cannot split into planes) stays a non-planar leaf. The residual of such a "plane" is meaningless.
TEST(CorrespondenceTest, NonPlanarLeafNeverMatches)
{
    OctoTreeParams params;
    params.max_layer = 0;

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(0.3, 0.7);
    std::vector<MapPoint>                  blob;
    for (int i = 0; i < 300; ++i)
        blob.push_back(make_point({uniform(rng), uniform(rng), uniform(rng)}, kMapSigmaM));

    VoxelMap map{params};
    map.insert_batch(blob);

    const OctoNode* leaf = map.find_leaf({0.5, 0.5, 0.5});
    ASSERT_NE(leaf, nullptr);
    ASSERT_FALSE(leaf->face.has_plane()); // premise

    // Query exactly at the centroid: r = 0, d = 0, σ² > 0. Only the is_plane check can reject it.
    EXPECT_FALSE(find_correspondence(map, query_at(leaf->face.fit->plane.center), GateParams{}).has_value());
}

// What it checks: the search only reads the map. Two identical calls give identical results, and the map keeps
// the same number of voxels (a const function with no hidden state: the condition for searching points in
// parallel later).
TEST(CorrespondenceTest, SearchDoesNotChangeTheMap)
{
    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};
    map.insert_batch(horizontal_patch(rng, 200, 0.0, 0.0, 1.0, 0.0, 1.0));

    const MapPoint                      query = query_at({0.5, 0.5, 0.01});
    const std::optional<Correspondence> first = find_correspondence(map, query, GateParams{});
    const std::optional<Correspondence> again = find_correspondence(map, query, GateParams{});
    ASSERT_TRUE(first.has_value());
    ASSERT_TRUE(again.has_value());

    EXPECT_EQ(map.num_voxels(), 1u);
    EXPECT_DOUBLE_EQ(first->residual.value_m, again->residual.value_m);
    EXPECT_DOUBLE_EQ(first->residual.variance_m2, again->residual.variance_m2);
    EXPECT_DOUBLE_EQ(first->score, again->score);
}

// ---- Fallback to the neighbouring voxel (step 5d) ----

namespace {

// Vertical wall (normal x) at x = x_m over y ∈ [y0, y0 + size_y) × z ∈ [z0, z0 + size_z).
std::vector<MapPoint> vertical_wall(
        std::mt19937& rng, int count, double x_m, double y0, double size_y, double z0, double size_z)
{
    return make_patch(rng, count, Eigen::Vector3d(x_m, y0, z0), Eigen::Vector3d::UnitY(), size_y,
                      Eigen::Vector3d::UnitZ(), size_z);
}

} // namespace

// What it checks: the point is near the +x face of its voxel, nothing in that voxel explains it, and the wall
// that does is in the voxel across the face. Voxel (0,0,0) holds only a floor at z = 0.1 (40 cm below the
// query: rejected by the distance gate), voxel (1,0,0) holds a wall at x = 1.01. The query
// (0.99, 0.5, 0.5) is 2 cm from the wall: outer on x only (steps (+1, 0, 0)), so the neighbour is exactly (1,0,0).
TEST(CorrespondenceFallbackTest, FindsThePlaneOfTheNeighbouringVoxel)
{
    std::mt19937          rng(kSeed);
    std::vector<MapPoint> points;
    append(points, horizontal_patch(rng, 200, 0.1, 0.0, 1.0, 0.0, 1.0));     // voxel (0,0,0): useless floor
    append(points, vertical_wall(rng, 200, 1.01, 0.0, 1.0, 0.0, 1.0));       // voxel (1,0,0): the wall

    VoxelMap map{OctoTreeParams{}};
    map.insert_batch(points);

    const std::optional<Correspondence> match = find_correspondence(map, query_at({0.99, 0.5, 0.5}), GateParams{});
    ASSERT_TRUE(match.has_value());
    EXPECT_NEAR(std::abs(match->plane_normal.x()), 1.0, 1e-6);
    EXPECT_NEAR(match->plane_center.x(), 1.01, kStoredTolM);
    EXPECT_NEAR(std::abs(match->residual.value_m), 0.02, kStoredTolM);
}

// What it checks: the own voxel does not exist at all (empty), the point is near the face of an occupied one:
// still found. (PV-LIO does not try in this case; we do, on purpose.)
TEST(CorrespondenceFallbackTest, WorksWhenTheOwnVoxelIsEmpty)
{
    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};
    map.insert_batch(vertical_wall(rng, 200, 1.01, 0.0, 1.0, 0.0, 1.0)); // only voxel (1,0,0)
    ASSERT_EQ(map.num_voxels(), 1u);

    EXPECT_TRUE(find_correspondence(map, query_at({0.99, 0.5, 0.5}), GateParams{}).has_value());
}

// What it checks: the fallback runs ONLY when the own voxel gave nothing. The own voxel holds a floor at
// z = 0.48 that matches (r = 2 cm); the neighbour holds a wall that would match BETTER (r = 2 mm: the query
// (0.999, 0.5, 0.5) is next to the wall at x = 1.001; only x is outer, so the neighbour is exactly (1,0,0)).
// The floor must win anyway. The test asserts the premise first (the wall alone does give a better match).
TEST(CorrespondenceFallbackTest, IsNotUsedWhenTheOwnVoxelMatches)
{
    std::mt19937          rng(kSeed);
    std::vector<MapPoint> floor_points = horizontal_patch(rng, 200, 0.48, 0.0, 1.0, 0.0, 1.0);
    std::vector<MapPoint> wall_points  = vertical_wall(rng, 200, 1.001, 0.0, 1.0, 0.0, 1.0);

    const MapPoint query = query_at({0.999, 0.5, 0.5});

    VoxelMap wall_only{OctoTreeParams{}};
    wall_only.insert_batch(wall_points);
    const std::optional<Correspondence> wall_match = find_correspondence(wall_only, query, GateParams{});
    ASSERT_TRUE(wall_match.has_value()); // premise: the neighbour alone would match

    VoxelMap both{OctoTreeParams{}};
    both.insert_batch(floor_points);
    both.insert_batch(wall_points);
    const std::optional<Correspondence> match = find_correspondence(both, query, GateParams{});
    ASSERT_TRUE(match.has_value());
    EXPECT_NEAR(match->plane_center.z(), 0.48, kStoredTolM); // the floor of the own voxel
    EXPECT_LT(match->score, wall_match->score);       // and it is the worse of the two: no comparison was made
}

// What it checks: a point in the middle band of its voxel does not try any neighbour. The wall in voxel (1,0,0)
// would be accepted by the gates if it were searched (the distance gate is opened to 1000σ for that), but the
// query (0.6, 0.5, 0.5) is in the middle of its (empty) voxel on every axis: no fallback, no match.
TEST(CorrespondenceFallbackTest, IsNotTriedFromTheMiddleOfTheVoxel)
{
    std::mt19937 rng(kSeed);
    VoxelMap     map{OctoTreeParams{}};
    map.insert_batch(vertical_wall(rng, 200, 1.01, 0.0, 1.0, 0.0, 1.0));

    GateParams open_gate;
    open_gate.distance_gate_sigmas = 1000.0;

    const MapPoint query = query_at({0.6, 0.5, 0.5});
    ASSERT_FALSE(neighbour_voxel_index(query.position, 1.0).has_value()); // premise

    EXPECT_FALSE(find_correspondence(map, query, open_gate).has_value());
    // The same wall is found from an outer point (x = 0.99), so the gate setting is not what rejected it.
    EXPECT_TRUE(find_correspondence(map, query_at({0.99, 0.5, 0.5}), open_gate).has_value());
}

// What it checks: only the COMBINED neighbour is tried (PV-LIO). The query (0.99, 0.5, 0.01) is outer on x (+1)
// and on z (−1): the voxel tried is (1, 0, −1). A wall in the face neighbour (1,0,0) that would match is NOT
// found (documents the known limitation: if the fallback is extended to the face neighbours, this test changes
// to expect a match), and a wall in the diagonal voxel is.
TEST(CorrespondenceFallbackTest, TriesOnlyTheCombinedNeighbour)
{
    std::mt19937 rng(kSeed);

    VoxelMap face_neighbour_map{OctoTreeParams{}};
    face_neighbour_map.insert_batch(vertical_wall(rng, 200, 1.01, 0.0, 1.0, 0.0, 1.0)); // voxel (1,0,0)

    VoxelMap diagonal_map{OctoTreeParams{}};
    diagonal_map.insert_batch(vertical_wall(rng, 200, 1.01, 0.0, 1.0, -1.0, 1.0)); // voxel (1,0,−1)

    const MapPoint query = query_at({0.99, 0.5, 0.01});
    const std::optional<VoxelIndex> expected = neighbour_voxel_index(query.position, 1.0);
    ASSERT_TRUE(expected.has_value());
    ASSERT_EQ(*expected, (VoxelIndex{1, 0, -1})); // premise

    EXPECT_FALSE(find_correspondence(face_neighbour_map, query, GateParams{}).has_value());

    const std::optional<Correspondence> match = find_correspondence(diagonal_map, query, GateParams{});
    ASSERT_TRUE(match.has_value());
    EXPECT_NEAR(match->plane_center.z(), -0.5, 0.1); // the wall of voxel z = −1 (center of its random points)
}

// What it checks: the voxel size comes from the map, in meters (a hard-coded 1 m would look in the wrong
// place). Voxels of 0.5 m: the query (0.495, 0.25, 0.25) is in voxel (0,0,0), 5 mm
// from its +x face, and the wall at x = 0.505 is in voxel (1,0,0).
TEST(CorrespondenceFallbackTest, UsesTheVoxelSizeOfTheMap)
{
    OctoTreeParams params;
    params.voxel_size_m = 0.5;

    std::mt19937 rng(kSeed);
    VoxelMap     map{params};
    map.insert_batch(vertical_wall(rng, 200, 0.505, 0.0, 0.5, 0.0, 0.5));
    ASSERT_EQ(map.num_voxels(), 1u);

    const std::optional<Correspondence> match = find_correspondence(map, query_at({0.495, 0.25, 0.25}), GateParams{});
    ASSERT_TRUE(match.has_value());
    EXPECT_NEAR(match->plane_center.x(), 0.505, kStoredTolM);
}

// A wall of 3 cm, thin enough for the distance gate to accept its wrong side (3 σ ≈ 3 cm or more). A point of the back
// must never match the front: no match while the back is not mapped, and the back once it is.
TEST(CorrespondenceTest, APointOnlyMatchesTheSideOfTheWallItsSensorSees)
{
    constexpr double      kFrontX = 0.45;
    constexpr double      kBackX  = 0.42;
    const Eigen::Vector3d front_sensor(4.0, 0.5, 0.5);
    const Eigen::Vector3d back_sensor(-4.0, 0.5, 0.5);

    std::mt19937 rng(kSeed);
    const auto   wall_side = [&](double x, const Eigen::Vector3d& sensor) {
        std::vector<MapPoint> points
                = make_patch(rng, 200, {x, 0.0, 0.0}, Eigen::Vector3d::UnitY(), 1.0, Eigen::Vector3d::UnitZ(), 1.0);
        for (MapPoint& point : points) point.sensor_position = sensor;
        return points;
    };
    MapPoint front_query        = query_at({kFrontX, 0.5, 0.5});
    front_query.sensor_position = front_sensor;
    MapPoint back_query         = query_at({kBackX, 0.5, 0.5});
    back_query.sensor_position  = back_sensor;

    VoxelMap map{OctoTreeParams{}};
    map.insert_batch(wall_side(kFrontX, front_sensor));
    EXPECT_FALSE(find_correspondence(map, back_query, GateParams{}).has_value());
    MapPoint same_place        = back_query; // premise: only the side rejects it, the gates do not
    same_place.sensor_position = front_sensor;
    EXPECT_TRUE(find_correspondence(map, same_place, GateParams{}).has_value());

    map.insert_batch(wall_side(kBackX, back_sensor));
    const std::optional<Correspondence> front = find_correspondence(map, front_query, GateParams{});
    const std::optional<Correspondence> back  = find_correspondence(map, back_query, GateParams{});
    ASSERT_TRUE(front.has_value());
    ASSERT_TRUE(back.has_value());
    EXPECT_NEAR(front->plane_center.x(), kFrontX, kStoredTolM);
    EXPECT_NEAR(back->plane_center.x(), kBackX, kStoredTolM);
    EXPECT_NEAR(front->plane_normal.x(), 1.0, kTol);
    EXPECT_NEAR(back->plane_normal.x(), -1.0, kTol);
}

// The side only rejects a match when it is certain. Seen from 30 m away, a plane fitted to 10 points does not say whether
// a sensor 5 cm below it is in front or behind, but it does for one 5 m below.
TEST(CorrespondenceTest, AnUncertainSideDoesNotRejectTheMatch)
{
    constexpr double kFloorZ = 0.5;

    std::mt19937          rng(kSeed);
    std::vector<MapPoint> floor = horizontal_patch(rng, 10, kFloorZ, 0.0, 1.0, 0.0, 1.0);
    for (MapPoint& point : floor) point.sensor_position = Eigen::Vector3d(0.5, 0.5, 2.0);
    VoxelMap map{OctoTreeParams{}};
    map.insert_batch(floor);

    MapPoint query        = query_at({0.5, 0.5, kFloorZ});
    query.sensor_position = Eigen::Vector3d(30.0, 0.5, kFloorZ - 0.05);
    EXPECT_TRUE(find_correspondence(map, query, GateParams{}).has_value());

    query.sensor_position = Eigen::Vector3d(30.0, 0.5, kFloorZ - 5.0);
    EXPECT_FALSE(find_correspondence(map, query, GateParams{}).has_value());
}
