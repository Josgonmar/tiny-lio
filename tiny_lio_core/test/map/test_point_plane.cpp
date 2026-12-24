#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/map/point_plane.hpp"

using tiny_lio_core::map::GateParams;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::Plane;
using tiny_lio_core::map::PlaneFitParams;
using tiny_lio_core::map::PointPlaneResidual;
using tiny_lio_core::map::fit_plane;
using tiny_lio_core::map::passes_gates;
using tiny_lio_core::map::plane_covariance;
using tiny_lio_core::map::point_plane_residual;
using tiny_lio_core::map::kSensorSideSigmas;
using tiny_lio_core::map::sensor_is_behind;

namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;

constexpr double   kTol  = 1e-12;
constexpr unsigned kResidualSeed = 5; // fixed: the tests are deterministic

constexpr double kMapPointSigmaM = 0.005; // noise of every map point, per coordinate (isotropic) [m]
constexpr double kQuerySigmaM    = 0.003; // scale of the noise of the query point [m]

// Thresholds of fit_plane for the 1 m patches used here: far from every limit.
constexpr double kMaxNormalVarianceM2  = 1.0;
constexpr double kMinInPlaneVarianceM2 = 1e-4;

MapPoint make_point(const Eigen::Vector3d& position, const Eigen::Matrix3d& covariance = Eigen::Matrix3d::Zero())
{
    MapPoint point;
    point.position   = position;
    point.covariance = covariance;
    return point;
}

// Points on a square patch of side `patch_side_m` centered at `center`, lying in the plane with normal
// `normal`, plus Gaussian noise of `noise_sigma_m` along the normal. Covariances are set by the caller.
// (Same generator as in test_plane.cpp.)
std::vector<MapPoint> make_plane_points(
        const Eigen::Vector3d& center,
        const Eigen::Vector3d& normal,
        int                    num_points,
        double                 patch_side_m,
        double                 noise_sigma_m,
        std::mt19937&          rng)
{
    const Eigen::Vector3d n    = normal.normalized();
    const Eigen::Vector3d axis = (std::abs(n.x()) < 0.9) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d u    = n.cross(axis).normalized();
    const Eigen::Vector3d v    = n.cross(u);

    std::uniform_real_distribution<double> uniform(-0.5 * patch_side_m, 0.5 * patch_side_m);
    std::normal_distribution<double>       noise(0.0, noise_sigma_m);

    std::vector<MapPoint> points;
    points.reserve(static_cast<std::size_t>(num_points));
    for (int i = 0; i < num_points; ++i)
        points.push_back(make_point(center + uniform(rng) * u + uniform(rng) * v + noise(rng) * n));
    return points;
}

// Σ = σ² (B Bᵀ + 0.1 I): random, anisotropic, correlated, always symmetric positive definite.
Eigen::Matrix3d random_spd_covariance(std::mt19937& rng, double sigma_m)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    Eigen::Matrix3d                        b;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) b(r, c) = uniform(rng);
    return sigma_m * sigma_m * (b * b.transpose() + 0.1 * Eigen::Matrix3d::Identity());
}

Plane fit(const std::vector<MapPoint>& points)
{
    return fit_plane(points, PlaneFitParams{kMaxNormalVarianceM2, kMinInPlaneVarianceM2}).value();
}

// Horizontal plane through `center`: normal n = +z (eigenvectors.col(0)); the in-plane directions are x and y.
Plane make_horizontal_plane(const Eigen::Vector3d& center)
{
    Plane plane;
    plane.center = center;
    // columns: (0, 0, 1) = n,  (1, 0, 0),  (0, 1, 0)
    plane.eigenvectors << 0.0, 1.0, 0.0, //
                          0.0, 0.0, 1.0, //
                          1.0, 0.0, 0.0;
    plane.is_plane = true;
    return plane;
}

// A noisy patch with a random SPD covariance on every point, its fit and the covariance of the fit.
struct Scene
{
    std::vector<MapPoint> points;
    Plane                 plane;
    Matrix6d              plane_cov;
};

Scene make_scene(std::mt19937& rng, int num_points = 40)
{
    Scene scene;
    scene.points = make_plane_points(
            Eigen::Vector3d(1.0, -2.0, 3.0), Eigen::Vector3d(0.3, -0.5, 0.8), num_points, 1.0, 0.01, rng);
    for (MapPoint& point : scene.points) point.covariance = random_spd_covariance(rng, kMapPointSigmaM);
    scene.plane     = fit(scene.points);
    scene.plane_cov = plane_covariance(scene.plane, scene.points);
    return scene;
}

// A point inside the patch of `plane` (offsets along its two in-plane directions) and `height_m` above it.
Eigen::Vector3d point_near_plane(const Plane& plane, double along_1_m, double along_2_m, double height_m)
{
    return plane.center + along_1_m * plane.eigenvectors.col(1) + along_2_m * plane.eigenvectors.col(2)
         + height_m * plane.eigenvectors.col(0);
}

} // namespace

// What it checks: the numbers on a case small enough to do by hand, one term of σ² at a time. Horizontal plane
// (n = z) through c = (1, 2, 3); point at (1.3, 2.2, 3.1), so q = p − c = (0.3, 0.2, 0.1) and r = nᵀq = 0.1.
// With J = [qᵀ, −nᵀ] and a covariance with a single non-zero block:
//   Σ_p only      :  nᵀ Σ_p n         = Σ_p(z,z)                         = 3e-4
//   Σ_cc only     :  nᵀ Σ_cc n        = Σ_cc(z,z)                        = 4e-4
//   Σ_nn only     :  qᵀ Σ_nn q        = 0.3² 2e-4 + 0.2² 9e-4            = 5.4e-5   (δn ⟂ n: no z entry)
//   with Σ_nc     :  qᵀΣ_nn q + Σ_cc(z,z) − 2 q_y Σ_nc(y,z) = 3.6e-5 + 4e-4 − 2·0.2·3e-4 = 3.16e-4
// The last one catches a wrong sign of the δc block of J: with +n it would be 5.56e-4.
TEST(PointPlaneResidualTest, HandComputedHorizontalPlane)
{
    const Plane           plane = make_horizontal_plane(Eigen::Vector3d(1.0, 2.0, 3.0));
    const Eigen::Vector3d above(1.3, 2.2, 3.1);
    const Eigen::Vector3d below(1.3, 2.2, 2.9);

    // Signed distance, no noise at all.
    EXPECT_NEAR(point_plane_residual(plane, Matrix6d::Zero(), make_point(above)).value_m, 0.1, kTol);
    EXPECT_NEAR(point_plane_residual(plane, Matrix6d::Zero(), make_point(below)).value_m, -0.1, kTol);
    EXPECT_DOUBLE_EQ(point_plane_residual(plane, Matrix6d::Zero(), make_point(above)).variance_m2, 0.0);

    // Point noise only: only the component along the normal matters.
    Eigen::Matrix3d point_cov = Eigen::Matrix3d::Zero();
    point_cov.diagonal() << 1e-4, 2e-4, 3e-4;
    EXPECT_NEAR(point_plane_residual(plane, Matrix6d::Zero(), make_point(above, point_cov)).variance_m2, 3e-4, kTol);

    // Plane center noise only: again only the component along n.
    Matrix6d center_noise = Matrix6d::Zero();
    center_noise.bottomRightCorner<3, 3>().diagonal() << 5e-4, 6e-4, 4e-4;
    EXPECT_NEAR(point_plane_residual(plane, center_noise, make_point(above)).variance_m2, 4e-4, kTol);

    // Normal noise only: tilts about the in-plane axes (x, y entries), weighted by the in-plane part of q.
    Matrix6d normal_noise = Matrix6d::Zero();
    normal_noise.topLeftCorner<3, 3>().diagonal() << 2e-4, 9e-4, 0.0;
    EXPECT_NEAR(point_plane_residual(plane, normal_noise, make_point(above)).variance_m2, 5.4e-5, kTol);

    // Normal and center noise correlated (ρ = 0.5 between δn_y and δc_z: 3e-4 = 0.5 · sqrt(9e-4 · 4e-4)).
    Matrix6d correlated = Matrix6d::Zero();
    correlated(1, 1)    = 9e-4;
    correlated(5, 5)    = 4e-4;
    correlated(1, 5)    = 3e-4;
    correlated(5, 1)    = 3e-4;
    EXPECT_NEAR(point_plane_residual(plane, correlated, make_point(above)).variance_m2, 3.16e-4, kTol);
}

// What it checks: the Jacobian INSIDE the function (it is not returned) against finite differences of the
// function's own residual. For the real fit of a random noisy patch (so Σ_plane is a real, correlated
// 6×6), every input of the residual is perturbed by ±h on each axis; the gradients with respect to n, c and p
// give a numerical J, and σ²_fd = J_fd Σ_plane J_fdᵀ + g_pᵀ Σ_p g_p must equal the function's variance.
//   - n is perturbed and then RE-NORMALIZED (the function requires a unit n), which differentiates only the
//     part of J_n perpendicular to n, i.e. (I − n nᵀ) q instead of q. That is the same σ²: the noise of n
//     is perpendicular to n (nᵀ Σ_nn = 0 and nᵀ Σ_nc = 0). It is checked here too.
TEST(PointPlaneResidualTest, VarianceMatchesFiniteDifferenceJacobian)
{
    constexpr double kStepM        = 1e-6;
    constexpr double kRelTol       = 1e-6;
    std::mt19937     rng(kResidualSeed);
    const Scene      scene = make_scene(rng);

    const MapPoint query = make_point(
            point_near_plane(scene.plane, 0.3, -0.2, 0.02), random_spd_covariance(rng, kQuerySigmaM));

    auto residual = [&](const Plane& plane, const Eigen::Vector3d& position) {
        return point_plane_residual(plane, Matrix6d::Zero(), make_point(position)).value_m;
    };

    Eigen::Matrix<double, 1, 6> j_fd;
    Eigen::Vector3d             grad_p;
    for (int k = 0; k < 3; ++k) {
        const Eigen::Vector3d step = kStepM * Eigen::Vector3d::Unit(k);

        Plane plus  = scene.plane;
        Plane minus = scene.plane;
        plus.eigenvectors.col(0)  = (scene.plane.eigenvectors.col(0) + step).normalized();
        minus.eigenvectors.col(0) = (scene.plane.eigenvectors.col(0) - step).normalized();
        j_fd(k) = (residual(plus, query.position) - residual(minus, query.position)) / (2.0 * kStepM);

        plus        = scene.plane;
        minus       = scene.plane;
        plus.center += step;
        minus.center -= step;
        j_fd(3 + k) = (residual(plus, query.position) - residual(minus, query.position)) / (2.0 * kStepM);

        grad_p(k) = (residual(scene.plane, query.position + step) - residual(scene.plane, query.position - step))
                  / (2.0 * kStepM);
    }

    const Eigen::Vector3d normal = scene.plane.eigenvectors.col(0);
    const Eigen::Vector3d q      = query.position - scene.plane.center;

    // the gradients are what the derivation says (n part: only the component of q perpendicular to n)
    EXPECT_LT((j_fd.leftCols<3>().transpose() - (q - normal.dot(q) * normal)).norm(), 1e-6);
    EXPECT_LT((j_fd.rightCols<3>().transpose() + normal).norm(), 1e-6);
    EXPECT_LT((grad_p - normal).norm(), 1e-6);

    const double variance_fd = (j_fd * scene.plane_cov * j_fd.transpose()).value() + grad_p.dot(query.covariance * grad_p);
    const PointPlaneResidual result = point_plane_residual(scene.plane, scene.plane_cov, query);

    EXPECT_NEAR(result.variance_m2, variance_fd, kRelTol * variance_fd);
    EXPECT_NEAR(result.value_m, normal.dot(q), kTol);
}

// What it checks: n and −n are the same plane. Flip n (eigenvectors.col(0) → −col(0)) and the covariance to
// match (T Σ T with T = diag(−1, −1, −1, 1, 1, 1): Σ_nn and Σ_cc unchanged, Σ_nc changes sign). Then r changes
// sign and σ² does not move. Without flipping Σ_nc the variance would change (negative control): it proves the
// cross term is really there and has the effect it should.
TEST(PointPlaneResidualTest, FlippingTheNormalFlipsTheResidualNotTheVariance)
{
    std::mt19937 rng(kResidualSeed);
    const Scene  scene = make_scene(rng);
    const MapPoint query = make_point(
            point_near_plane(scene.plane, 0.4, -0.3, 0.03), random_spd_covariance(rng, kQuerySigmaM));

    Plane flipped = scene.plane;
    flipped.eigenvectors.col(0) = -scene.plane.eigenvectors.col(0);

    Matrix6d flipped_cov = scene.plane_cov;
    flipped_cov.topRightCorner<3, 3>() *= -1.0;
    flipped_cov.bottomLeftCorner<3, 3>() *= -1.0;

    const PointPlaneResidual original = point_plane_residual(scene.plane, scene.plane_cov, query);
    const PointPlaneResidual same     = point_plane_residual(flipped, flipped_cov, query);
    EXPECT_NEAR(same.value_m, -original.value_m, kTol);
    EXPECT_NEAR(same.variance_m2, original.variance_m2, 1e-9 * original.variance_m2);

    const PointPlaneResidual wrong = point_plane_residual(flipped, scene.plane_cov, query);
    EXPECT_GT(std::abs(wrong.variance_m2 - original.variance_m2), 1e-3 * original.variance_m2);
}

// What it checks: the argument "δn is perpendicular to n". Keep ONLY the Σ_nn block of a real Σ_plane (the
// function asserts nᵀΣ_nn = 0) and move the point along the normal: p' = p + t·n. The in-plane part of
// q = p − c is unchanged and the part along n is the only one that changed, so σ² (with Σ_p = 0) must not
// change at all, however far the point is from the plane. It would if the normal noise could act along n.
TEST(PointPlaneResidualTest, NormalNoiseIgnoresTheDistanceAlongTheNormal)
{
    std::mt19937 rng(kResidualSeed);
    const Scene  scene = make_scene(rng);

    Matrix6d normal_only                = Matrix6d::Zero();
    normal_only.topLeftCorner<3, 3>()   = scene.plane_cov.topLeftCorner<3, 3>();

    const Eigen::Vector3d    near_point = point_near_plane(scene.plane, 0.4, -0.3, 0.0);
    const Eigen::Vector3d    far_point  = near_point + 0.5 * scene.plane.eigenvectors.col(0);
    const PointPlaneResidual near       = point_plane_residual(scene.plane, normal_only, make_point(near_point));
    const PointPlaneResidual far        = point_plane_residual(scene.plane, normal_only, make_point(far_point));

    EXPECT_GT(near.variance_m2, 0.0);                                  // not trivially zero
    EXPECT_NEAR(far.variance_m2, near.variance_m2, 1e-9 * near.variance_m2);
    EXPECT_NEAR(near.value_m, 0.0, kTol);
    EXPECT_NEAR(far.value_m, 0.5, kTol);
}

// What it checks: σ² is a variance, so it cannot be negative, for many random planes, query points and
// covariances (σ² = a sum of two quadratic forms of PSD matrices; the function also asserts it in debug).
TEST(PointPlaneResidualTest, VarianceIsNeverNegative)
{
    constexpr int kNumTrials = 50;
    std::mt19937  rng(kResidualSeed);
    for (int trial = 0; trial < kNumTrials; ++trial) {
        const Scene                            scene = make_scene(rng);
        std::uniform_real_distribution<double> offset(-0.5, 0.5);
        const MapPoint                         query = make_point(
                point_near_plane(scene.plane, offset(rng), offset(rng), offset(rng)),
                random_spd_covariance(rng, kQuerySigmaM));
        const PointPlaneResidual result = point_plane_residual(scene.plane, scene.plane_cov, query);
        EXPECT_GT(result.variance_m2, 0.0);
    }
}

// What it checks: the formula against the real behaviour of fit + residual, not against its own derivative.
// Noisy map points are fitted, a query point is projected on that plane, and the whole thing is repeated
// S times with new noise on the map points and/or on the query. The sample variance of the error of r
// (about the noiseless value) must match the prediction. Three runs, each against its own prediction:
//   - only the map points move  -> J Σ_plane Jᵀ           (the plane noise: Σ_nn, Σ_cc AND the cross term)
//   - only the query moves      -> nᵀ Σ_p n               (the point noise)
//   - both move                 -> the sum (independence: the cross term of the derivation vanishes)
// S = 2000 gives a 3 % sampling error in a variance, so 15 % is ≈ 5 sigma.
TEST(PointPlaneResidualTest, MatchesMonteCarloOfFitAndQuery)
{
    constexpr int    kNumMapPoints = 50;
    constexpr int    kNumSamples   = 2000;
    constexpr double kRelTol       = 0.15;

    std::mt19937 rng(kResidualSeed);

    std::vector<MapPoint> map_points = make_plane_points(
            Eigen::Vector3d(1.0, -2.0, 3.0), Eigen::Vector3d(0.3, -0.5, 0.8), kNumMapPoints, 1.0, 0.01, rng);
    for (MapPoint& point : map_points)
        point.covariance = kMapPointSigmaM * kMapPointSigmaM * Eigen::Matrix3d::Identity();

    const Plane           plane      = fit(map_points);
    const Matrix6d        plane_cov  = plane_covariance(plane, map_points);
    const Eigen::Vector3d normal_ref = plane.eigenvectors.col(0);

    // A point near the edge of the patch (large lever arm for the tilt of the normal), 2 cm off the plane.
    const MapPoint query = make_point(
            point_near_plane(plane, 0.4, -0.3, 0.02), random_spd_covariance(rng, kQuerySigmaM));
    const Eigen::Matrix3d query_chol = Eigen::LLT<Eigen::Matrix3d>(query.covariance).matrixL();

    const double residual_ref = normal_ref.dot(query.position - plane.center);

    std::normal_distribution<double> standard_normal(0.0, 1.0);
    auto random_vector = [&]() { return Eigen::Vector3d(standard_normal(rng), standard_normal(rng), standard_normal(rng)); };

    auto sample_variance = [&](bool perturb_map, bool perturb_query) {
        std::vector<MapPoint> noisy_map = map_points;
        double                sum_sq    = 0.0;
        for (int s = 0; s < kNumSamples; ++s) {
            if (perturb_map) {
                for (int i = 0; i < kNumMapPoints; ++i)
                    noisy_map[static_cast<std::size_t>(i)].position
                            = map_points[static_cast<std::size_t>(i)].position + kMapPointSigmaM * random_vector();
            }
            const Plane noisy_plane = fit(noisy_map);
            Eigen::Vector3d n = noisy_plane.eigenvectors.col(0);
            if (n.dot(normal_ref) < 0.0)
                n = -n; // the solver may return n or −n: keep the sign of the reference

            const Eigen::Vector3d noisy_query = perturb_query ? Eigen::Vector3d(query.position + query_chol * random_vector())
                                                              : query.position;
            const double          error       = n.dot(noisy_query - noisy_plane.center) - residual_ref;
            sum_sq += error * error;
        }
        return sum_sq / static_cast<double>(kNumSamples);
    };

    MapPoint query_exact = query;
    query_exact.covariance.setZero();
    const double predicted_plane = point_plane_residual(plane, plane_cov, query_exact).variance_m2;
    const double predicted_point = point_plane_residual(plane, Matrix6d::Zero(), query).variance_m2;
    const double predicted_both  = point_plane_residual(plane, plane_cov, query).variance_m2;

    EXPECT_NEAR(predicted_both, predicted_plane + predicted_point, 1e-9 * predicted_both); // additivity
    EXPECT_NEAR(sample_variance(true, false), predicted_plane, kRelTol * predicted_plane);
    EXPECT_NEAR(sample_variance(false, true), predicted_point, kRelTol * predicted_point);
    EXPECT_NEAR(sample_variance(true, true), predicted_both, kRelTol * predicted_both);
}


namespace {

constexpr unsigned kGatesSeed = 11; // fixed: the tests are deterministic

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

    std::mt19937                           rng(kGatesSeed);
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

// Plane z = 0 with normal +z, hand-computed: σ² = 1e-6 rad² for the tilts of n (n_x, n_y) and 1e-4 m² for the height of
// c, no cross term. A sensor at (x, 0, −d) then has σ_d² = 1e-6 x² + 1e-4.
TEST(SensorIsBehindTest, NeedsASignificantDistanceThatGrowsWithTheRange)
{
    Plane plane;
    plane.center       = Eigen::Vector3d::Zero();
    plane.eigenvectors.col(0) = Eigen::Vector3d::UnitZ();
    plane.eigenvectors.col(1) = Eigen::Vector3d::UnitX();
    plane.eigenvectors.col(2) = Eigen::Vector3d::UnitY();
    Matrix6d plane_cov = Matrix6d::Zero();
    plane_cov(0, 0) = plane_cov(1, 1) = 1e-6; // n_x, n_y
    plane_cov(5, 5)                   = 1e-4; // c_z

    for (const double x : {0.0, 10.0, 50.0}) {
        const double limit_m = kSensorSideSigmas * std::sqrt(1e-6 * x * x + 1e-4);
        EXPECT_FALSE(sensor_is_behind(plane, plane_cov, {x, 0.0, -0.99 * limit_m})) << "x = " << x;
        EXPECT_TRUE(sensor_is_behind(plane, plane_cov, {x, 0.0, -1.01 * limit_m})) << "x = " << x;
        EXPECT_FALSE(sensor_is_behind(plane, plane_cov, {x, 0.0, 1.01 * limit_m})) << "x = " << x; // in front
    }
}

// With a perfect plane there is nothing to doubt: only the sign counts. On the plane itself the sensor is not behind.
TEST(SensorIsBehindTest, WithoutNoiseOnlyTheSignCounts)
{
    Plane plane;
    plane.center       = Eigen::Vector3d::Zero();
    plane.eigenvectors = Eigen::Matrix3d::Identity(); // n = +x
    EXPECT_TRUE(sensor_is_behind(plane, Matrix6d::Zero(), {-1e-3, 5.0, 5.0}));
    EXPECT_FALSE(sensor_is_behind(plane, Matrix6d::Zero(), {0.0, 5.0, 5.0}));
    EXPECT_FALSE(sensor_is_behind(plane, Matrix6d::Zero(), {1e-3, 5.0, 5.0}));
}
