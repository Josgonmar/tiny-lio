#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/map/point_plane_gates.hpp"
#include "tiny_lio_core/map/point_plane_residual.hpp"

using tiny_lio_core::map::fit_plane;
using tiny_lio_core::map::GateParams;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::passes_gates;
using tiny_lio_core::map::Plane;
using tiny_lio_core::map::PlaneFitParams;
using tiny_lio_core::map::plane_covariance;
using tiny_lio_core::map::point_plane_residual;
using tiny_lio_core::map::PointPlaneResidual;

namespace {

constexpr unsigned kSeed = 11; // fixed: the tests are deterministic

// Hand-made plane: horizontal (n = z) through `center`, with the largest in-plane variance λ_max [m²]. The gates
// only read center and eigenvalues(2); the middle eigenvalue and the eigenvectors are placeholders.
constexpr double kMidVarianceM2 = 1e-2;

Plane make_plane(const Eigen::Vector3d& center, double lambda_max_m2)
{
    Plane plane;
    plane.center = center;
    // columns: (0, 0, 1) = n,  (1, 0, 0),  (0, 1, 0)
    plane.eigenvectors << 0.0, 1.0, 0.0, //
                          0.0, 0.0, 1.0, //
                          1.0, 0.0, 0.0;
    plane.eigenvalues = Eigen::Vector3d(0.0, kMidVarianceM2, lambda_max_m2);
    plane.is_plane    = true;
    return plane;
}

// A query that is `in_plane_m` away from the center along the plane (x direction) and `r_m` above it (along n = z),
// with the residual it would have: value r and variance `variance_m2`.
struct Query
{
    MapPoint           point;
    PointPlaneResidual residual;
};

Query make_query(const Plane& plane, double in_plane_m, double r_m, double variance_m2)
{
    Query query;
    query.point.position    = plane.center + Eigen::Vector3d(in_plane_m, 0.0, r_m);
    query.residual.value_m  = r_m;
    query.residual.variance_m2 = variance_m2;
    return query;
}

bool gates(const Plane& plane, const Query& query, const GateParams& params = GateParams{})
{
    return passes_gates(plane, query.point, query.residual, params);
}

} // namespace

// What it checks: the defaults are the 3σ of PV-LIO. If someone changes them, the tests below (written with
// explicit parameters) still pass, but this makes the change a conscious one.
TEST(PointPlaneGatesTest, DefaultsAreThreeSigma)
{
    const GateParams params;
    EXPECT_DOUBLE_EQ(params.distance_gate_sigmas, 3.0);
    EXPECT_DOUBLE_EQ(params.patch_gate_sigmas, 3.0);
}

// What it checks: the distance gate on its own. σ² = 1e-4 m² (σ = 1 cm) and k_r = 3, so the limit is |r| < 3 cm.
// The point is at the center (in-plane distance 0), so the patch gate cannot be what decides. Both signs of r:
// the gate is about |r|.
TEST(PointPlaneGatesTest, DistanceGateAcceptsInsideThreeSigmaAndRejectsOutside)
{
    const Plane       plane = make_plane(Eigen::Vector3d(1.0, 2.0, 3.0), 1.0);
    constexpr double  kVarianceM2 = 1e-4;

    EXPECT_TRUE(gates(plane, make_query(plane, 0.0, 0.029, kVarianceM2)));
    EXPECT_TRUE(gates(plane, make_query(plane, 0.0, -0.029, kVarianceM2)));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.0, 0.031, kVarianceM2)));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.0, -0.031, kVarianceM2)));
}

// What it checks: the patch gate on its own. λ_max = 0.04 m² (√ = 20 cm) and k_d = 3, so the limit is d ≤ 60 cm.
// r = 0 and a large variance, so the distance gate cannot be what decides.
TEST(PointPlaneGatesTest, PatchGateAcceptsInsideThreeSigmaAndRejectsOutside)
{
    const Plane      plane = make_plane(Eigen::Vector3d(1.0, 2.0, 3.0), 0.04);
    constexpr double kVarianceM2 = 1.0;

    EXPECT_TRUE(gates(plane, make_query(plane, 0.59, 0.0, kVarianceM2)));
    EXPECT_TRUE(gates(plane, make_query(plane, -0.59, 0.0, kVarianceM2)));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.61, 0.0, kVarianceM2)));
    EXPECT_FALSE(gates(plane, make_query(plane, -0.61, 0.0, kVarianceM2)));
}

// What it checks: each parameter is used by its own gate (a mix-up is invisible while both are 3.0). With
// k_r = 2 and k_d = 5:
//   distance limit: |r| < 2 σ      = 2 · 0.01          = 0.02 m   (σ² = 1e-4)
//   patch limit   : d  ≤ 5 √λ_max  = 5 · 0.1           = 0.5  m   (λ_max = 0.01)
// If the patch gate used k_r (limit 0.2 m) the point at d = 0.49 would be rejected; if the distance gate used k_d
// (limit 0.05 m) the point at r = 0.04 would be accepted.
TEST(PointPlaneGatesTest, EachGateUsesItsOwnSigmaCount)
{
    const Plane      plane = make_plane(Eigen::Vector3d::Zero(), 0.01);
    constexpr double kVarianceM2 = 1e-4;

    GateParams params;
    params.distance_gate_sigmas = 2.0;
    params.patch_gate_sigmas    = 5.0;

    EXPECT_TRUE(gates(plane, make_query(plane, 0.49, 0.019, kVarianceM2), params));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.49, 0.021, kVarianceM2), params));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.51, 0.019, kVarianceM2), params));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.0, 0.04, kVarianceM2), params));
}

// What it checks: the two gates are an AND. A point that passes one and fails the other is rejected, in both
// combinations (and a point that fails both too).
TEST(PointPlaneGatesTest, BothGatesMustPass)
{
    const Plane      plane = make_plane(Eigen::Vector3d::Zero(), 0.04); // patch limit 0.6 m
    constexpr double kVarianceM2 = 1e-4;                                // distance limit 0.03 m

    EXPECT_TRUE(gates(plane, make_query(plane, 0.5, 0.02, kVarianceM2)));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.5, 0.05, kVarianceM2)));  // only the distance gate fails
    EXPECT_FALSE(gates(plane, make_query(plane, 0.7, 0.02, kVarianceM2)));  // only the patch gate fails
    EXPECT_FALSE(gates(plane, make_query(plane, 0.7, 0.05, kVarianceM2)));  // both fail
}

// What it checks: the gates are measured from the plane's center, whatever the plane's position, and the
// in-plane distance uses the full 3-D offset, not just one axis. Center far from the origin; the offset along y
// (the other in-plane axis) must count as much as along x. d = √(0.3² + 0.4²) = 0.5 with λ_max = 0.04, k_d = 3
// (limit 0.6): accepted; the same offsets scaled by 1.3 give d = 0.65: rejected.
TEST(PointPlaneGatesTest, InPlaneDistanceUsesBothInPlaneAxes)
{
    const Plane      plane = make_plane(Eigen::Vector3d(100.0, -50.0, 7.0), 0.04);
    constexpr double kVarianceM2 = 1.0;

    Query near_query;
    near_query.point.position      = plane.center + Eigen::Vector3d(0.3, 0.4, 0.0);
    near_query.residual.variance_m2 = kVarianceM2;
    EXPECT_TRUE(gates(plane, near_query));

    Query far_query = near_query;
    far_query.point.position = plane.center + 1.3 * Eigen::Vector3d(0.3, 0.4, 0.0);
    EXPECT_FALSE(gates(plane, far_query));
}

// What it checks: the case that motivates the patch gate. A plane is fitted to a small patch (20 cm) in one
// corner of a 1 m voxel. A query point on the floor at the far corner of the voxel is on the EXTENDED plane
// (r ≈ 0) and passes the distance gate, but nothing was ever measured there: the patch gate rejects it. A query
// inside the patch is accepted, and one 10 cm above it fails the distance gate. All with the real fit, the real
// covariance and the real residual.
TEST(PointPlaneGatesTest, FarPointOnTheExtendedPlaneIsRejectedByThePatchGate)
{
    constexpr double kPatchSideM      = 0.2;
    constexpr double kMapNoiseM       = 0.005;
    constexpr int    kNumMapPoints    = 100;
    constexpr double kMaxNormalVarM2  = 1e-2;
    constexpr double kMinInPlaneVarM2 = 1e-4;

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(0.0, kPatchSideM);
    std::normal_distribution<double>       noise(0.0, kMapNoiseM);

    std::vector<MapPoint> map_points;
    for (int i = 0; i < kNumMapPoints; ++i)
    {
        MapPoint point;
        point.position   = Eigen::Vector3d(uniform(rng), uniform(rng), noise(rng)); // floor z = 0, corner of the voxel
        point.covariance = kMapNoiseM * kMapNoiseM * Eigen::Matrix3d::Identity();
        map_points.push_back(point);
    }
    const Plane plane =
            fit_plane(map_points, PlaneFitParams{kMaxNormalVarM2, kMinInPlaneVarM2}).value();
    ASSERT_TRUE(plane.is_plane);
    const Eigen::Matrix<double, 6, 6> plane_cov = plane_covariance(plane, map_points);

    auto query_at = [&](const Eigen::Vector3d& position) {
        MapPoint query;
        query.position   = position;
        query.covariance = kMapNoiseM * kMapNoiseM * Eigen::Matrix3d::Identity();
        return query;
    };

    const MapPoint inside_patch = query_at(Eigen::Vector3d(0.1, 0.1, 0.0));
    const MapPoint far_corner   = query_at(Eigen::Vector3d(0.95, 0.95, 0.0));
    const MapPoint above_patch  = query_at(Eigen::Vector3d(0.1, 0.1, 0.1));

    const GateParams params;
    const PointPlaneResidual inside_res = point_plane_residual(plane, plane_cov, inside_patch);
    const PointPlaneResidual far_res    = point_plane_residual(plane, plane_cov, far_corner);
    const PointPlaneResidual above_res  = point_plane_residual(plane, plane_cov, above_patch);

    // The far point really is a "good" residual: it is on the extended plane, inside 3σ.
    EXPECT_LT(far_res.value_m * far_res.value_m,
              params.distance_gate_sigmas * params.distance_gate_sigmas * far_res.variance_m2);

    EXPECT_TRUE(passes_gates(plane, inside_patch, inside_res, params));
    EXPECT_FALSE(passes_gates(plane, far_corner, far_res, params)); // rejected by the patch gate alone
    EXPECT_FALSE(passes_gates(plane, above_patch, above_res, params)); // rejected by the distance gate alone
}

// What it checks: a point on the normal axis through the center (d = 0). Rounding can make ‖q‖² − r² slightly
// NEGATIVE; the patch gate must still accept it (no sqrt, no NaN). The test builds that case on purpose: the
// residual is 1e-12 relative larger than ‖q‖, so d² ≈ −1e-13 < 0, and it asserts that first.
TEST(PointPlaneGatesTest, NegativeSquaredInPlaneDistanceFromRoundingPasses)
{
    const Plane      plane = make_plane(Eigen::Vector3d(1.0, 2.0, 3.0), 0.04);
    constexpr double kRelativeExcess = 1e-12;
    constexpr double kHeightM        = 0.3;

    Query query;
    query.point.position       = plane.center + Eigen::Vector3d(0.0, 0.0, kHeightM); // exactly on the normal axis
    query.residual.value_m     = kHeightM * (1.0 + kRelativeExcess);                // limit |r| < 0.6
    query.residual.variance_m2 = 0.04;
    ASSERT_LT((query.point.position - plane.center).squaredNorm() - query.residual.value_m * query.residual.value_m,
              0.0);

    EXPECT_TRUE(gates(plane, query));
}

// What it checks: the boundary of each gate. The distance gate is STRICT (r² < k²σ²) and the patch gate is
// INCLUSIVE (d² ≤ k²λ_max), as in PV-LIO. Powers of two are exact in floating point, so the equalities are exact:
// k = 2, σ² = 1/16 (limit r = 0.5 exactly), λ_max = 1/16 and k = 2 (limit d = 0.5 exactly).
TEST(PointPlaneGatesTest, BoundariesAreStrictForDistanceAndInclusiveForPatch)
{
    const Plane plane = make_plane(Eigen::Vector3d::Zero(), 0.0625);

    GateParams params;
    params.distance_gate_sigmas = 2.0;
    params.patch_gate_sigmas    = 2.0;

    // r = limit exactly: rejected (strict). d = 0 so the patch gate is fine.
    EXPECT_FALSE(gates(plane, make_query(plane, 0.0, 0.5, 0.0625), params));
    // d = limit exactly: accepted (inclusive). r = 0.
    EXPECT_TRUE(gates(plane, make_query(plane, 0.5, 0.0, 0.0625), params));
}

// What it checks: zero variance. With σ² = 0 the distance gate is 0 < 0, false even for r = 0: such a
// correspondence is rejected. It only happens with zero noise (point_covariance and plane_covariance never
// give that), so the behavior is documented rather than relied on.
TEST(PointPlaneGatesTest, ZeroVarianceRejects)
{
    const Plane plane = make_plane(Eigen::Vector3d::Zero(), 1.0);
    EXPECT_FALSE(gates(plane, make_query(plane, 0.0, 0.0, 0.0)));
}

// What it checks: the height above the plane is NOT part of the in-plane distance. d² = ‖q‖² − r², so a point
// far from the plane but close to the center along the plane is inside the patch. λ_max = 0.04 (limit d ≤ 0.6)
// and a huge variance so that only the patch gate decides:
//   (d, r) = (0.5, 0.5): ‖q‖² = 0.5, d² = 0.25 ≤ 0.36 -> accepted. With d² = ‖q‖² + r² = 0.5 it would be rejected.
//   (d, r) = (0.7, 0.5): ‖q‖² = 0.74, d² = 0.49 > 0.36 -> rejected. With d² = ‖q‖² alone it would also be rejected,
//   so this one only guards the other direction (not accepting everything).
// The other patch tests use r = 0 or a small r, which cannot tell ‖q‖² − r² from ‖q‖² + r².
TEST(PointPlaneGatesTest, HeightAboveThePlaneIsNotInPlaneDistance)
{
    const Plane      plane = make_plane(Eigen::Vector3d(1.0, 2.0, 3.0), 0.04);
    constexpr double kHugeVarianceM2 = 100.0; // distance limit 30 m: the distance gate always passes

    EXPECT_TRUE(gates(plane, make_query(plane, 0.5, 0.5, kHugeVarianceM2)));
    EXPECT_TRUE(gates(plane, make_query(plane, 0.5, -0.5, kHugeVarianceM2)));
    EXPECT_FALSE(gates(plane, make_query(plane, 0.7, 0.5, kHugeVarianceM2)));
}
