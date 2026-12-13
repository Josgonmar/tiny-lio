#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"
#include "tiny_lio_core/map/point_plane_residual.hpp"

using tiny_lio_core::map::fit_plane;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::Plane;
using tiny_lio_core::map::PlaneFitParams;
using tiny_lio_core::map::plane_covariance;
using tiny_lio_core::map::point_plane_residual;
using tiny_lio_core::map::PointPlaneResidual;

namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;

constexpr double   kTol  = 1e-12;
constexpr unsigned kSeed = 5; // fixed: the tests are deterministic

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
    std::mt19937     rng(kSeed);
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
    std::mt19937 rng(kSeed);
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
    std::mt19937 rng(kSeed);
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
    std::mt19937  rng(kSeed);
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

    std::mt19937 rng(kSeed);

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
