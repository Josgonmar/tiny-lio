#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/plane.hpp"

using tiny_lio_core::map::fit_plane;
using tiny_lio_core::map::is_crossed_by_its_beams;
using tiny_lio_core::map::is_wider_than_range_noise;
using tiny_lio_core::map::kMinPointsForPlaneFit;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::orient_towards;
using tiny_lio_core::map::Plane;
using tiny_lio_core::map::PlaneFitParams;
using tiny_lio_core::map::signed_distance_to_plane;

namespace {

constexpr double   kTol  = 1e-9;
constexpr unsigned kSeed = 42; // fixed: the tests are deterministic

// Every patch used here is at least 1 m wide (in-plane variance ~0.08 m²), far above this.
constexpr double kMinInPlaneVarianceM2 = 1e-4;

// fit_plane with the default in-plane requirement, so most tests only name the normal threshold.
std::optional<Plane> fit(const std::vector<MapPoint>& points, double max_normal_variance_m2)
{
    return fit_plane(points, PlaneFitParams{max_normal_variance_m2, kMinInPlaneVarianceM2});
}

// A map point at (x, y, z) with a zero covariance (fit_plane ignores the covariance).
MapPoint make_point(double x, double y, double z)
{
    MapPoint point;
    point.position = Eigen::Vector3d(x, y, z);
    return point;
}

MapPoint make_point(const Eigen::Vector3d& position)
{
    MapPoint point;
    point.position = position;
    return point;
}

// Points on a square patch of side `patch_side_m`, centred at `center`, lying in the plane with
// unit normal `normal`, plus Gaussian noise of `noise_sigma_m` along the normal. Covariances are zero.
// For a uniform patch of side L the in-plane variance is L²/12 in every direction.
std::vector<MapPoint> make_plane_points(
        const Eigen::Vector3d& center,
        const Eigen::Vector3d& normal,
        int                    num_points,
        double                 patch_side_m,
        double                 noise_sigma_m,
        std::mt19937&          rng)
{
    // Orthonormal in-plane basis (u, v) from the normal: cross with the axis least aligned with it.
    const Eigen::Vector3d n    = normal.normalized();
    const Eigen::Vector3d axis = (std::abs(n.x()) < 0.9) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d u    = n.cross(axis).normalized();
    const Eigen::Vector3d v    = n.cross(u);

    std::uniform_real_distribution<double> uniform(-0.5 * patch_side_m, 0.5 * patch_side_m);
    std::normal_distribution<double>       noise(0.0, noise_sigma_m > 0.0 ? noise_sigma_m : 1.0);

    std::vector<MapPoint> points;
    points.reserve(num_points);
    for (int i = 0; i < num_points; ++i) {
        const double out_of_plane_m = noise_sigma_m > 0.0 ? noise(rng) : 0.0;
        points.push_back(make_point(center + uniform(rng) * u + uniform(rng) * v + out_of_plane_m * n));
    }
    return points;
}

// 1 − |a·b| for unit vectors: 0 when they are parallel or anti-parallel (a normal's sign is arbitrary).
double normal_mismatch(const Eigen::Vector3d& a, const Eigen::Vector3d& b)
{
    return 1.0 - std::abs(a.dot(b));
}

} // namespace

// With fewer than kMinPointsForPlaneFit points nothing can be said (3 points are always a "perfect" plane).
TEST(FitPlaneTest, TooFewPointsGivesNoResult)
{
    std::mt19937 rng(kSeed);

    EXPECT_FALSE(fit({}, 1.0).has_value());

    const std::vector<MapPoint> points = make_plane_points(
            Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitZ(), kMinPointsForPlaneFit - 1, 1.0, 0.0, rng);
    EXPECT_FALSE(fit(points, 1.0).has_value());

    const std::vector<MapPoint> enough_points = make_plane_points(
            Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitZ(), kMinPointsForPlaneFit, 1.0, 0.0, rng);
    EXPECT_TRUE(fit(enough_points, 1.0).has_value());
}

// Hand-computed. Five points on z = 0: (±1,0,0), (0,±1,0), (0,0,0).
//   mean = 0,  Σ x² = 2 (and Σ y² = 2),  N = 5   =>   S = diag(0.4, 0.4, 0)
//   eigenvalues (ascending) = (0, 0.4, 0.4),  normal = ±z,  center = origin
TEST(FitPlaneTest, HandComputedCross)
{
    const std::vector<MapPoint> points{
            make_point(1.0, 0.0, 0.0),
            make_point(-1.0, 0.0, 0.0),
            make_point(0.0, 1.0, 0.0),
            make_point(0.0, -1.0, 0.0),
            make_point(0.0, 0.0, 0.0)};

    const std::optional<Plane> plane = fit(points, 1e-6);

    ASSERT_TRUE(plane.has_value());
    EXPECT_TRUE(plane->is_plane);
    EXPECT_LT(plane->center.norm(), kTol);
    EXPECT_NEAR(plane->eigenvalues(0), 0.0, kTol);
    EXPECT_NEAR(plane->eigenvalues(1), 0.4, kTol);
    EXPECT_NEAR(plane->eigenvalues(2), 0.4, kTol);
    EXPECT_LT(normal_mismatch(plane->eigenvectors.col(0), Eigen::Vector3d::UnitZ()), kTol);
}

// Noiseless planes in several orientations (including axis-aligned and tilted ones, and a plane
// not through the origin): the fitted normal is the true one (up to sign), the variance along it
// is ~0, the eigenvalues come out ascending and the center lies on the plane.
TEST(FitPlaneTest, NoiselessPlanesInManyOrientations)
{
    std::mt19937 rng(kSeed);

    const std::vector<Eigen::Vector3d> normals{
            {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {1.0, 2.0, 3.0}, {-0.3, 0.8, -0.5}, {1.0, 1.0, 0.0}};
    const Eigen::Vector3d center(2.0, -1.0, 3.0);

    for (const Eigen::Vector3d& true_normal : normals) {
        const std::vector<MapPoint> points = make_plane_points(center, true_normal, 300, 1.0, 0.0, rng);

        const std::optional<Plane> plane = fit(points, 1e-6);

        ASSERT_TRUE(plane.has_value());
        EXPECT_TRUE(plane->is_plane);
        EXPECT_NEAR(plane->eigenvectors.col(0).norm(), 1.0, kTol);
        EXPECT_LT(normal_mismatch(plane->eigenvectors.col(0), true_normal.normalized()), kTol);
        EXPECT_NEAR(plane->eigenvalues(0), 0.0, kTol);
        EXPECT_LE(plane->eigenvalues(0), plane->eigenvalues(1));
        EXPECT_LE(plane->eigenvalues(1), plane->eigenvalues(2));

        // The mean of points on a plane is on the plane; every input point has distance ~0.
        EXPECT_NEAR(signed_distance_to_plane(*plane, center), 0.0, kTol);
        for (const MapPoint& point : points) ASSERT_NEAR(signed_distance_to_plane(*plane, point.position), 0.0, kTol);
    }
}

// A plane with Gaussian noise sigma: the variance along the normal is sigma², and the in-plane
// variances are L²/12 for a uniform square patch of side L. The threshold decides is_plane:
// above sigma² it is a plane, below it is not.
TEST(FitPlaneTest, NoiseGivesVarianceAlongTheNormal)
{
    constexpr int    kNumPoints   = 4000; // relative error of a variance estimate ~ sqrt(2/N) = 2%
    constexpr double kSigmaM      = 0.02;
    constexpr double kPatchSideM  = 1.0;
    constexpr double kRelativeTol = 0.15;
    const double     sigma2_m2    = kSigmaM * kSigmaM;
    const double     in_plane_m2  = kPatchSideM * kPatchSideM / 12.0;

    std::mt19937                rng(kSeed);
    const Eigen::Vector3d       true_normal(0.3, -0.5, 0.8);
    const std::vector<MapPoint> points
            = make_plane_points(Eigen::Vector3d(5.0, 5.0, 5.0), true_normal, kNumPoints, kPatchSideM, kSigmaM, rng);

    const std::optional<Plane> plane = fit(points, 2.5 * sigma2_m2);

    ASSERT_TRUE(plane.has_value());
    EXPECT_TRUE(plane->is_plane);
    EXPECT_NEAR(plane->eigenvalues(0), sigma2_m2, kRelativeTol * sigma2_m2);
    EXPECT_NEAR(plane->eigenvalues(1), in_plane_m2, kRelativeTol * in_plane_m2);
    EXPECT_NEAR(plane->eigenvalues(2), in_plane_m2, kRelativeTol * in_plane_m2);
    EXPECT_LT(normal_mismatch(plane->eigenvectors.col(0), true_normal.normalized()), 1e-3); // ~ a few degrees at most

    // Same points, a stricter threshold than the actual noise: fitted, but not a plane.
    const std::optional<Plane> strict_plane = fit(points, 0.4 * sigma2_m2);
    ASSERT_TRUE(strict_plane.has_value());
    EXPECT_FALSE(strict_plane->is_plane);
}

// A solid cube of points is not a plane: all three variances are L²/12, so the smallest is far
// above any sensible planarity threshold. The fit itself still succeeds (the octree uses it).
TEST(FitPlaneTest, SolidBlobIsNotAPlane)
{
    constexpr int    kNumPoints   = 2000;
    constexpr double kSideM       = 1.0;
    constexpr double kThresholdM2 = 1e-2; // 10 cm of spread along the normal

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(-0.5 * kSideM, 0.5 * kSideM);
    std::vector<MapPoint>                  points;
    for (int i = 0; i < kNumPoints; ++i) points.push_back(make_point(uniform(rng), uniform(rng), uniform(rng)));

    const std::optional<Plane> plane = fit(points, kThresholdM2);

    ASSERT_TRUE(plane.has_value());
    EXPECT_FALSE(plane->is_plane);
    EXPECT_GT(plane->eigenvalues(0), kThresholdM2);
    EXPECT_NEAR(plane->eigenvalues(0), kSideM * kSideM / 12.0, 0.2 * kSideM * kSideM / 12.0);
}

// The same noisy plane, translated far from the origin, gives the same variances. A one-pass
// covariance E[ppᵀ] − c cᵀ subtracts numbers of ~1e10 here and loses ~1e-6 of absolute precision,
// 100x the variance of a 2 cm wall, so this test fails if the mean is not subtracted first.
TEST(FitPlaneTest, TranslationFarFromTheOriginDoesNotChangeTheFit)
{
    constexpr double kFarM = 1.0e5;

    std::mt19937                rng(kSeed);
    const std::vector<MapPoint> points
            = make_plane_points(Eigen::Vector3d::Zero(), Eigen::Vector3d(1.0, 2.0, 3.0), 500, 1.0, 0.02, rng);

    std::vector<MapPoint> far_points;
    for (const MapPoint& point : points)
        far_points.push_back(make_point(point.position + Eigen::Vector3d(kFarM, -kFarM, kFarM)));

    const std::optional<Plane> near_plane = fit(points, 1e-3);
    const std::optional<Plane> far_plane  = fit(far_points, 1e-3);

    ASSERT_TRUE(near_plane.has_value());
    ASSERT_TRUE(far_plane.has_value());
    EXPECT_LT((far_plane->eigenvalues - near_plane->eigenvalues).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT(normal_mismatch(far_plane->eigenvectors.col(0), near_plane->eigenvectors.col(0)), 1e-9);
    EXPECT_LT((far_plane->center - near_plane->center - Eigen::Vector3d(kFarM, -kFarM, kFarM)).norm(), 1e-9);
}

// The result must not depend on the order of the points.
TEST(FitPlaneTest, PointOrderDoesNotMatter)
{
    std::mt19937          rng(kSeed);
    std::vector<MapPoint> points
            = make_plane_points(Eigen::Vector3d(1.0, 2.0, 3.0), Eigen::Vector3d(0.0, 1.0, 1.0), 300, 1.0, 0.02, rng);

    const std::optional<Plane> original = fit(points, 1e-3);
    std::shuffle(points.begin(), points.end(), rng);
    const std::optional<Plane> shuffled = fit(points, 1e-3);

    ASSERT_TRUE(original.has_value());
    ASSERT_TRUE(shuffled.has_value());
    EXPECT_LT((original->eigenvalues - shuffled->eigenvalues).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT(normal_mismatch(original->eigenvectors.col(0), shuffled->eigenvectors.col(0)), 1e-12);
    EXPECT_LT((original->center - shuffled->center).norm(), 1e-12);
}

// Hand-computed. Plane z = 2 (normal ±z, center on it): a point at height 2.5 is 0.5 m away.
// The sign depends on the sign of the normal (arbitrary), so only the magnitude is checked, and
// the two sides of the plane must have opposite signs.
TEST(SignedDistanceTest, DistanceToAHorizontalPlane)
{
    const std::vector<MapPoint> points{
            make_point(1.0, 0.0, 2.0),
            make_point(-1.0, 0.0, 2.0),
            make_point(0.0, 1.0, 2.0),
            make_point(0.0, -1.0, 2.0),
            make_point(0.0, 0.0, 2.0)};
    const std::optional<Plane> plane = fit(points, 1e-6);
    ASSERT_TRUE(plane.has_value());

    const double above_m = signed_distance_to_plane(*plane, Eigen::Vector3d(7.0, -3.0, 2.5));
    const double below_m = signed_distance_to_plane(*plane, Eigen::Vector3d(7.0, -3.0, 1.0));

    EXPECT_NEAR(std::abs(above_m), 0.5, kTol);
    EXPECT_NEAR(std::abs(below_m), 1.0, kTol);
    EXPECT_LT(above_m * below_m, 0.0); // opposite sides
    EXPECT_NEAR(
            signed_distance_to_plane(*plane, Eigen::Vector3d(100.0, 50.0, 2.0)), 0.0, kTol); // anywhere on the plane
}

// The normal points to the side the sensor is on, whatever sign it had. Nothing else of the plane changes.
TEST(OrientTowardsTest, TheNormalPointsToTheSideOfTheSensor)
{
    std::mt19937               rng(kSeed);
    const std::optional<Plane> fitted
            = fit(make_plane_points(Eigen::Vector3d(3.0, -2.0, 0.0), Eigen::Vector3d::UnitZ(), 50, 1.0, 0.0, rng), 1e-2);
    ASSERT_TRUE(fitted.has_value());

    for (const double initial_sign : {1.0, -1.0}) {
        for (const double sensor_z : {2.0, -2.0}) {
            Plane plane               = *fitted;
            plane.eigenvectors.col(0) = initial_sign * fitted->eigenvectors.col(0);

            orient_towards(plane, Eigen::Vector3d(10.0, 10.0, sensor_z));

            EXPECT_NEAR(plane.eigenvectors.col(0).z(), sensor_z > 0.0 ? 1.0 : -1.0, kTol);
            EXPECT_EQ(plane.eigenvectors.rightCols<2>(), fitted->eigenvectors.rightCols<2>());
            EXPECT_EQ(plane.center, fitted->center);
            EXPECT_EQ(plane.eigenvalues, fitted->eigenvalues);
        }
    }
}

// Points on a LINE (with a little noise in the two perpendicular directions) are not a plane, even
// though the variance along "the normal" is tiny: the normal of a line is any perpendicular
// direction. Both small eigenvalues are ~sigma² (the noise), the third is L²/12 (the line).
//   - normal condition only (like PV-LIO's check) would accept it (wrong). Here it is also rejected with
//     min_in_plane = 0, by the eigenvalue-gap condition (λ_1 − λ_0 ≈ 0 for a line, below kMinEigenGapM2):
//     the gap is a second safety net, while min_in_plane is still needed for strips (next test);
//   - with the in-plane requirement: rejected too, and the decomposition is still returned.
TEST(FitPlaneTest, PointsOnALineAreNotAPlane)
{
    constexpr int    kNumPoints    = 500;
    constexpr double kLineLengthM  = 1.0;
    constexpr double kSigmaM       = 0.01;
    constexpr double kMaxNormalM2  = 1e-3; // 3 cm: a plane's normal variance would pass
    constexpr double kMinInPlaneM2 = 1e-2; // 10 cm of spread in both in-plane directions

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> along(-0.5 * kLineLengthM, 0.5 * kLineLengthM);
    std::normal_distribution<double>       noise(0.0, kSigmaM);
    const Eigen::Vector3d                  direction = Eigen::Vector3d(1.0, 2.0, 3.0).normalized();

    // Isotropic noise: a perturbation in all 3 axes (its component along the line is irrelevant).
    std::vector<MapPoint> points;
    for (int i = 0; i < kNumPoints; ++i)
        points.push_back(make_point(along(rng) * direction + Eigen::Vector3d(noise(rng), noise(rng), noise(rng))));

    const std::optional<Plane> normal_only = fit_plane(points, PlaneFitParams{kMaxNormalM2, 0.0});
    ASSERT_TRUE(normal_only.has_value());
    EXPECT_LT(normal_only->eigenvalues(0), kMaxNormalM2); // the normal condition alone holds...
    EXPECT_LT(normal_only->eigenvalues(1) - normal_only->eigenvalues(0), tiny_lio_core::map::kMinEigenGapM2);
    EXPECT_FALSE(normal_only->is_plane) << "...but the gap between the two small eigenvalues rejects the line";

    const std::optional<Plane> plane = fit_plane(points, PlaneFitParams{kMaxNormalM2, kMinInPlaneM2});
    ASSERT_TRUE(plane.has_value());
    EXPECT_FALSE(plane->is_plane);
    EXPECT_LT(plane->eigenvalues(0), kMaxNormalM2);  // still "thin" along the normal...
    EXPECT_LT(plane->eigenvalues(1), kMinInPlaneM2); // ...but no spread in the second direction
    EXPECT_NEAR(plane->eigenvalues(2), kLineLengthM * kLineLengthM / 12.0, 0.2 * kLineLengthM * kLineLengthM / 12.0);
}

// A thin box (uniform points) whose extent along the normal is not much smaller than its in-plane extent
// is not a plane even if BOTH threshold parameters are satisfied: the gap λ_1 − λ_0 must be at least
// kMinEigenGapM2, because that gap is what the covariance of the normal divides by.
// Box: 1 m long in x, 1.5 cm thick in z (the normal), 3 cm or 6 cm wide in y.
// Hand-computed variances (width²/12):  normal 1.5 cm -> 1.9e-5,  in-plane 3 cm -> 7.5e-5  => gap 5.6e-5 < 1e-4
// (rejected);  in-plane 6 cm -> 3e-4  => gap 2.8e-4 ≥ 1e-4 (accepted). The two parameters are far from active.
TEST(FitPlaneTest, GapBelowTheFloorIsNotAPlane)
{
    constexpr double kNormalWidthM = 0.015;
    constexpr double kMaxNormalM2  = 1e-2;
    constexpr double kMinInPlaneM2 = 1e-6;

    auto box = [&](double in_plane_width_m) {
        std::mt19937                           rng(kSeed);
        std::uniform_real_distribution<double> wide(-0.5 * 1.0, 0.5 * 1.0); // long in x: λ_2 is not involved
        std::uniform_real_distribution<double> narrow(-0.5 * in_plane_width_m, 0.5 * in_plane_width_m);
        std::uniform_real_distribution<double> thin(-0.5 * kNormalWidthM, 0.5 * kNormalWidthM);
        std::vector<MapPoint>                  points;
        for (int i = 0; i < 4000; ++i) points.push_back(make_point(wide(rng), narrow(rng), thin(rng)));
        return points;
    };

    const std::optional<Plane> too_thick = fit_plane(box(0.03), PlaneFitParams{kMaxNormalM2, kMinInPlaneM2});
    const std::optional<Plane> fine      = fit_plane(box(0.06), PlaneFitParams{kMaxNormalM2, kMinInPlaneM2});
    ASSERT_TRUE(too_thick.has_value());
    ASSERT_TRUE(fine.has_value());

    EXPECT_LT(too_thick->eigenvalues(0), kMaxNormalM2);
    EXPECT_GE(too_thick->eigenvalues(1), kMinInPlaneM2);
    EXPECT_FALSE(too_thick->is_plane); // only the gap rejects it
    EXPECT_TRUE(fine->is_plane);
}

// A thin strip is a plane only if it is wide enough: strip width w has in-plane variance w²/12 in
// its narrow direction. Same points, threshold just above and just below that variance.
TEST(FitPlaneTest, NarrowStripNeedsEnoughWidth)
{
    constexpr double kLengthM          = 1.0;
    constexpr double kWidthM           = 0.1; // narrow in-plane direction: 0.1²/12 = 8.3e-4 m²
    constexpr double kNarrowVarianceM2 = kWidthM * kWidthM / 12.0;

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> length(-0.5 * kLengthM, 0.5 * kLengthM);
    std::uniform_real_distribution<double> width(-0.5 * kWidthM, 0.5 * kWidthM);
    std::vector<MapPoint>                  points; // strip on z = 0, long in x, narrow in y
    for (int i = 0; i < 2000; ++i) points.push_back(make_point(length(rng), width(rng), 0.0));

    constexpr double           kMaxNormalM2 = 1e-3;
    const std::optional<Plane> wide_enough  = fit_plane(points, PlaneFitParams{kMaxNormalM2, 0.8 * kNarrowVarianceM2});
    const std::optional<Plane> too_narrow   = fit_plane(points, PlaneFitParams{kMaxNormalM2, 1.25 * kNarrowVarianceM2});

    ASSERT_TRUE(wide_enough.has_value());
    ASSERT_TRUE(too_narrow.has_value());
    EXPECT_TRUE(wide_enough->is_plane);
    EXPECT_FALSE(too_narrow->is_plane);
    EXPECT_LT(
            normal_mismatch(wide_enough->eigenvectors.col(0), Eigen::Vector3d::UnitZ()),
            kTol); // the normal itself is fine
}

// ---------------------------------------------------------------------------------------------
// is_wider_than_range_noise
// ---------------------------------------------------------------------------------------------

namespace {

constexpr double kRangeSigmaM         = 0.03; // noise along the beam, as in ntu_viral.yaml
constexpr double kMaxNormalVarianceM2 = 0.01; // same
constexpr int    kPointsPerPatch      = 50;
constexpr int    kNumPatches          = 100; // random patches per leaf size

// U = 1/N Σ u_i u_iᵀ, for points all seen from `sensor`.
Eigen::Matrix3d mean_beam_projector(const std::vector<MapPoint>& points, const Eigen::Vector3d& sensor)
{
    Eigen::Matrix3d sum = Eigen::Matrix3d::Zero();
    for (const MapPoint& point : points) {
        const Eigen::Vector3d beam = (point.position - sensor).normalized();
        sum += beam * beam.transpose();
    }
    return sum / static_cast<double>(points.size());
}

} // namespace

// One LiDAR ring on a vertical wall (normal x) 35 m away. The noise along the beam (x) turns the line into a horizontal
// strip, and fit_plane accepts it with a vertical normal, 90° away from the normal of the wall. It must be rejected in
// every leaf: in the smallest one the ring is shorter than the noise, so the beam is the WIDEST direction, not the
// middle.
TEST(IsWiderThanRangeNoiseTest, ARingOnAFarWallIsRejectedAtEveryLeafSize)
{
    constexpr double      kRangeM         = 35.0;
    constexpr double      kVerticalSigmaM = 0.005; // a ring is almost flat
    const Eigen::Vector3d sensor          = Eigen::Vector3d::Zero();

    std::mt19937                     rng(kSeed);
    std::normal_distribution<double> along_beam(kRangeM, kRangeSigmaM);
    std::normal_distribution<double> vertical(0.0, kVerticalSigmaM);

    for (const double leaf_m : {1.0, 0.5, 0.25, 0.125, 0.0625}) {
        SCOPED_TRACE(testing::Message() << "leaf of " << leaf_m << " m");
        std::uniform_real_distribution<double> along_ring(-0.5 * leaf_m, 0.5 * leaf_m);

        for (int patch = 0; patch < kNumPatches; ++patch) {
            std::vector<MapPoint> points;
            for (int i = 0; i < kPointsPerPatch; ++i)
                points.push_back(make_point(along_beam(rng), along_ring(rng), vertical(rng)));

            const std::optional<Plane> plane = fit(points, kMaxNormalVarianceM2);
            ASSERT_TRUE(plane.has_value());
            ASSERT_TRUE(plane->is_plane); // the fit alone does not notice
            ASSERT_LT(normal_mismatch(plane->eigenvectors.col(0), Eigen::Vector3d::UnitZ()), 0.1);

            ASSERT_FALSE(is_wider_than_range_noise(*plane, mean_beam_projector(points, sensor), kRangeSigmaM));
        }
    }
}

// The ground seen from 32 m above, with the same noise along the beam. The noise is along the normal, so it cannot make
// the patch look wider: it must be accepted, even in a leaf of 0.25 m, whose width (7 cm std) is below 3 σ_r = 9 cm.
// Smaller leaves are left out: there the noise is about as wide as the patch, or wider, and the normal is not reliable.
TEST(IsWiderThanRangeNoiseTest, TheGroundSeenFromAboveIsAccepted)
{
    const Eigen::Vector3d sensor(0.0, 0.0, 32.0);

    std::mt19937 rng(kSeed);
    for (const double leaf_m : {1.0, 0.5, 0.25}) {
        SCOPED_TRACE(testing::Message() << "leaf of " << leaf_m << " m");
        for (int patch = 0; patch < kNumPatches; ++patch) {
            const std::vector<MapPoint> points = make_plane_points(
                    Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitZ(), kPointsPerPatch, leaf_m, kRangeSigmaM, rng);

            const std::optional<Plane> plane = fit(points, kMaxNormalVarianceM2);
            ASSERT_TRUE(plane.has_value());
            ASSERT_TRUE(plane->is_plane);

            ASSERT_TRUE(is_wider_than_range_noise(*plane, mean_beam_projector(points, sensor), kRangeSigmaM));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// is_crossed_by_its_beams
// ---------------------------------------------------------------------------------------------

namespace {

constexpr double kDegToRad        = M_PI / 180.0;
constexpr double kMinBeamAngleRad = 2.0 * kDegToRad; // as in ntu_viral.yaml

} // namespace

// One LiDAR ring on a tree 57 m away: the points have real depth (0.7 m), far more than the range noise. The plane is the
// fan swept by the laser. is_wider_than_range_noise accepts it, so only this check can reject it.
TEST(IsCrossedByItsBeamsTest, TheFanOfOneRingIsRejected)
{
    constexpr double      kRangeM         = 57.0;
    constexpr double      kDepthM         = 0.7;
    constexpr double      kRingLengthM    = 0.7;
    constexpr double      kVerticalSigmaM = 0.005; // a ring is almost flat
    const Eigen::Vector3d sensor          = Eigen::Vector3d::Zero();

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> along_beam(kRangeM, kRangeM + kDepthM);
    std::uniform_real_distribution<double> along_ring(-0.5 * kRingLengthM, 0.5 * kRingLengthM);
    std::normal_distribution<double>       vertical(0.0, kVerticalSigmaM);

    for (int patch = 0; patch < kNumPatches; ++patch) {
        std::vector<MapPoint> points;
        for (int i = 0; i < kPointsPerPatch; ++i)
            points.push_back(make_point(along_beam(rng), along_ring(rng), vertical(rng)));

        const std::optional<Plane> plane = fit(points, kMaxNormalVarianceM2);
        ASSERT_TRUE(plane.has_value());
        ASSERT_TRUE(plane->is_plane); // premises: nothing else rejects it
        const Eigen::Matrix3d beams = mean_beam_projector(points, sensor);
        ASSERT_TRUE(is_wider_than_range_noise(*plane, beams, kRangeSigmaM));

        ASSERT_FALSE(is_crossed_by_its_beams(*plane, beams, kMinBeamAngleRad));
        ASSERT_TRUE(is_crossed_by_its_beams(*plane, beams, 0.0)); // 0: the check is off
    }
}

// The threshold is the angle between the beams and the surface: a small patch seen from 20 m at 1.5° is rejected and at
// 2.5° it is accepted, whatever the orientation of the patch and the side of the normal.
TEST(IsCrossedByItsBeamsTest, TheThresholdIsTheAngleOfTheBeams)
{
    constexpr double kRangeM     = 20.0;
    constexpr double kPatchSideM = 0.1; // small: all its beams have nearly the same angle

    std::mt19937 rng(kSeed);
    for (const Eigen::Vector3d& direction : {Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(0.3, -0.5, 0.8)}) {
        const Eigen::Vector3d       normal  = direction.normalized();
        const Eigen::Vector3d       tangent = normal.cross(Eigen::Vector3d::UnitX()).normalized();
        const std::vector<MapPoint> points
                = make_plane_points(Eigen::Vector3d(1.0, 2.0, 3.0), normal, kPointsPerPatch, kPatchSideM, 0.0, rng);
        Plane plane = fit(points, kMaxNormalVarianceM2).value();

        for (const double angle_deg : {1.5, 2.5, 90.0}) {
            SCOPED_TRACE(testing::Message() << angle_deg << " deg");
            const double          angle  = angle_deg * kDegToRad;
            const Eigen::Vector3d sensor = Eigen::Vector3d(1.0, 2.0, 3.0)
                                         + kRangeM * (std::cos(angle) * tangent + std::sin(angle) * normal);
            const Eigen::Matrix3d beams  = mean_beam_projector(points, sensor);

            EXPECT_EQ(is_crossed_by_its_beams(plane, beams, kMinBeamAngleRad), angle_deg > 2.0);
            plane.eigenvectors.col(0) = -plane.eigenvectors.col(0);
            EXPECT_EQ(is_crossed_by_its_beams(plane, beams, kMinBeamAngleRad), angle_deg > 2.0);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// plane_covariance
// ---------------------------------------------------------------------------------------------

namespace {

using tiny_lio_core::map::kMinEigenGapM2;
using tiny_lio_core::map::plane_covariance;

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

constexpr double kPointSigmaM = 0.005; // 5 mm of noise per coordinate on each point

// A noisy patch (each point carries its own random SPD covariance) and its fit.
struct Scene
{
    std::vector<MapPoint> points;
    Plane                 plane;
};

// Σ_p,i = σ² (B Bᵀ + 0.1 I): random, anisotropic, correlated, always SPD (eigenvalues ≥ 0.1 σ²).
void set_random_covariances(std::vector<MapPoint>& points, std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (MapPoint& point : points) {
        Eigen::Matrix3d b;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) b(r, c) = uniform(rng);
        point.covariance = kPointSigmaM * kPointSigmaM * (b * b.transpose() + 0.1 * Eigen::Matrix3d::Identity());
    }
}

// The same covariance σ²·I on every point (isotropic noise).
void set_isotropic_covariances(std::vector<MapPoint>& points)
{
    for (MapPoint& point : points) point.covariance = kPointSigmaM * kPointSigmaM * Eigen::Matrix3d::Identity();
}

Scene make_scene(int num_points, std::mt19937& rng)
{
    constexpr double kPatchSideM = 1.0;
    constexpr double kNoiseM     = 0.01;
    Scene            scene;
    scene.points = make_plane_points(
            Eigen::Vector3d(1.0, -2.0, 3.0), Eigen::Vector3d(0.3, -0.5, 0.8), num_points, kPatchSideM, kNoiseM, rng);
    set_random_covariances(scene.points, rng);
    scene.plane = fit(scene.points, 1e-2).value();
    return scene;
}

// (n, c) of the fit of `points`, with the sign of n chosen to agree with `reference_normal`
// (the solver may return either n or −n; a finite difference must not jump between them).
Vector6d fitted_parameters(const std::vector<MapPoint>& points, const Eigen::Vector3d& reference_normal)
{
    const Plane     plane = fit(points, 1.0).value();
    Eigen::Vector3d n     = plane.eigenvectors.col(0);
    if (n.dot(reference_normal) < 0.0)
        n = -n;
    Vector6d parameters;
    parameters << n, plane.center;
    return parameters;
}

double relative_error(const Eigen::MatrixXd& actual, const Eigen::MatrixXd& expected)
{
    return (actual - expected).norm() / expected.norm();
}

} // namespace

// What it checks: the analytic Jacobians against FINITE DIFFERENCES of fit_plane itself. For every
// point and every axis, move the point by ±h, refit, and difference (n, c): that is column `a` of
// J_i. Then Σ_plane = sum_i( J_i Σ_p,i J_iᵀ ) is built from those numerical Jacobians and compared with
// plane_covariance, block by block (the blocks differ in units and size by orders of magnitude).
TEST(PlaneCovarianceTest, MatchesFiniteDifferenceJacobians)
{
    constexpr int    kNumPoints = 30;
    constexpr double kStepM     = 1e-6;
    constexpr double kRelTol    = 1e-5;

    std::mt19937          rng(kSeed);
    const Scene           scene  = make_scene(kNumPoints, rng);
    const Eigen::Vector3d normal = scene.plane.eigenvectors.col(0);

    // The floor must not be active here, or the analytic result would differ from the true derivative.
    ASSERT_GT(scene.plane.eigenvalues(1) - scene.plane.eigenvalues(0), 10.0 * kMinEigenGapM2);

    Matrix6d expected = Matrix6d::Zero();
    for (int i = 0; i < kNumPoints; ++i) {
        Eigen::Matrix<double, 6, 3> jacobian;
        for (int axis = 0; axis < 3; ++axis) {
            std::vector<MapPoint> plus  = scene.points;
            std::vector<MapPoint> minus = scene.points;
            plus[i].position(axis) += kStepM;
            minus[i].position(axis) -= kStepM;
            jacobian.col(axis) = (fitted_parameters(plus, normal) - fitted_parameters(minus, normal)) / (2.0 * kStepM);
        }
        expected += jacobian * scene.points[i].covariance * jacobian.transpose();
    }

    const Matrix6d actual = plane_covariance(scene.plane, scene.points);

    EXPECT_LT(relative_error(actual.topLeftCorner<3, 3>(), expected.topLeftCorner<3, 3>()), kRelTol);         // Σ_nn
    EXPECT_LT(relative_error(actual.topRightCorner<3, 3>(), expected.topRightCorner<3, 3>()), kRelTol);       // Σ_nc
    EXPECT_LT(relative_error(actual.bottomRightCorner<3, 3>(), expected.bottomRightCorner<3, 3>()), kRelTol); // Σ_cc
}

// What it checks: the structural properties CLAUDE.md asks for, plus the one specific to a normal:
//   - symmetric;
//   - PSD (no eigenvalue below rounding noise);
//   - Σ_nn n = 0: the normal is a unit vector, it can only TILT, so its covariance has zero variance
//     along n itself (rank 2), but the two tilt directions do have variance (it is not all zeros).
TEST(PlaneCovarianceTest, IsSymmetricPsdAndTheNormalOnlyTilts)
{
    constexpr double kRoundingRel = 1e-12;

    std::mt19937   rng(kSeed);
    const Scene    scene = make_scene(40, rng);
    const Matrix6d cov   = plane_covariance(scene.plane, scene.points);

    EXPECT_LT((cov - cov.transpose()).norm(), kRoundingRel * cov.norm());

    const Eigen::SelfAdjointEigenSolver<Matrix6d> solver(cov);
    ASSERT_EQ(solver.info(), Eigen::Success);
    EXPECT_GE(solver.eigenvalues()(0), -kRoundingRel * solver.eigenvalues()(5));

    const Eigen::Matrix3d cov_nn = cov.topLeftCorner<3, 3>();
    EXPECT_LT((cov_nn * scene.plane.eigenvectors.col(0)).norm(), kRoundingRel * cov_nn.norm());

    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> nn_solver(cov_nn);
    ASSERT_EQ(nn_solver.info(), Eigen::Success);
    EXPECT_LT(std::abs(nn_solver.eigenvalues()(0)), kRoundingRel * nn_solver.eigenvalues()(2)); // zero: along n
    EXPECT_GT(nn_solver.eigenvalues()(1), 1e-3 * nn_solver.eigenvalues()(2));                   // two real tilts
}

// What it checks: the center block against its closed form. c is the mean of N independent points, so
// Σ_cc = (1/N²) sum_i( Σ_p,i ), with no dependence on the eigenvectors at all.
TEST(PlaneCovarianceTest, CenterBlockIsTheCovarianceOfAMean)
{
    constexpr int kNumPoints = 25;

    std::mt19937   rng(kSeed);
    const Scene    scene = make_scene(kNumPoints, rng);
    const Matrix6d cov   = plane_covariance(scene.plane, scene.points);

    Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
    for (const MapPoint& point : scene.points) expected += point.covariance;
    expected /= static_cast<double>(kNumPoints * kNumPoints);

    EXPECT_LT(relative_error(cov.bottomRightCorner<3, 3>(), expected), 1e-12);
}

// What it checks: the sign convention. Flipping n (same plane, the solver may return either sign) must
// leave Σ_nn and Σ_cc unchanged and flip Σ_nc (the covariance of n with c changes sign when n does).
TEST(PlaneCovarianceTest, FlippingTheNormalFlipsOnlyTheCrossBlock)
{
    std::mt19937   rng(kSeed);
    const Scene    scene = make_scene(30, rng);
    const Matrix6d cov   = plane_covariance(scene.plane, scene.points);

    Plane flipped               = scene.plane;
    flipped.eigenvectors.col(0) = -scene.plane.eigenvectors.col(0);
    const Matrix6d cov_flipped  = plane_covariance(flipped, scene.points);

    EXPECT_LT((cov_flipped.topLeftCorner<3, 3>() - cov.topLeftCorner<3, 3>()).norm(), 1e-12 * cov.norm());
    EXPECT_LT((cov_flipped.bottomRightCorner<3, 3>() - cov.bottomRightCorner<3, 3>()).norm(), 1e-12 * cov.norm());
    EXPECT_LT((cov_flipped.topRightCorner<3, 3>() + cov.topRightCorner<3, 3>()).norm(), 1e-12 * cov.norm());
}

// What it checks: the gap floor. Points on a perfect LINE have λ_0 = λ_1 = 0: the gap is exactly the thing
// that makes 1/(λ_m − λ_0) blow up. The result must stay finite, symmetric and PSD, and bounded by what the
// floor allows: every term of ∂n/∂p_i is at most 2|q_i|/(N·gap) per in-plane direction, so
//   |Σ_nn entry| ≤ N · (4 max|q| / (N kMinEigenGapM2))² · σ_max².
TEST(PlaneCovarianceTest, DegenerateGapStaysFiniteAndBounded)
{
    constexpr int    kNumPoints   = 10;
    constexpr double kLineLengthM = 1.0;

    std::vector<MapPoint> points; // a perfect line along z
    for (int i = 0; i < kNumPoints; ++i) points.push_back(make_point(0.0, 0.0, kLineLengthM * i / (kNumPoints - 1)));
    set_isotropic_covariances(points);

    const Plane plane = fit(points, 1.0).value();
    ASSERT_FALSE(plane.is_plane);
    ASSERT_LT(plane.eigenvalues(1) - plane.eigenvalues(0), kMinEigenGapM2); // the floor is the active branch

    const Matrix6d cov = plane_covariance(plane, points);

    EXPECT_TRUE(cov.allFinite());
    EXPECT_LT((cov - cov.transpose()).norm(), 1e-12 * cov.norm());
    const Eigen::SelfAdjointEigenSolver<Matrix6d> solver(cov);
    EXPECT_GE(solver.eigenvalues()(0), -1e-12 * solver.eigenvalues()(5));

    const double max_q_m  = 0.5 * kLineLengthM;
    const double j_bound  = 4.0 * max_q_m / (kNumPoints * kMinEigenGapM2);
    const double nn_bound = kNumPoints * j_bound * j_bound * kPointSigmaM * kPointSigmaM;
    const double largest_nn_entry
            = cov.topLeftCorner<3, 3>().cwiseAbs().maxCoeff(); // (a comma in <3, 3> splits a macro argument)
    EXPECT_LE(largest_nn_entry, nn_bound);
}

// What it checks: the formula against the real behaviour of the fit, not against its own derivative. Perturb
// every point with noise drawn from its Σ_p,i (here σ²·I, isotropic), refit, and measure the SAMPLE
// covariance of (n, c) about the noiseless fit. It must match plane_covariance up to the sampling error
// (≈ sqrt(2/S) per variance, 3 % for S = 2000 samples) plus second-order effects (tilts ~1e-3 rad: invisible).
// Blocks are compared separately, each relative to its own scale (they have different units).
TEST(PlaneCovarianceTest, MatchesMonteCarloOfTheFit)
{
    constexpr int    kNumPoints  = 100;
    constexpr int    kNumSamples = 2000;
    constexpr double kRelTol     = 0.15;

    std::mt19937 rng(kSeed);
    Scene        scene;
    scene.points = make_plane_points(
            Eigen::Vector3d(1.0, -2.0, 3.0), Eigen::Vector3d(0.3, -0.5, 0.8), kNumPoints, 1.0, 0.01, rng);
    set_isotropic_covariances(scene.points);
    scene.plane = fit(scene.points, 1e-2).value();

    const Eigen::Vector3d normal = scene.plane.eigenvectors.col(0);
    Vector6d              reference;
    reference << normal, scene.plane.center;

    std::normal_distribution<double> noise(0.0, kPointSigmaM);
    Matrix6d                         sample_cov = Matrix6d::Zero();
    std::vector<MapPoint>            noisy_points = scene.points;
    for (int s = 0; s < kNumSamples; ++s) {
        for (int i = 0; i < kNumPoints; ++i)
            noisy_points[i].position = scene.points[i].position + Eigen::Vector3d(noise(rng), noise(rng), noise(rng));
        const Vector6d error = fitted_parameters(noisy_points, normal) - reference;
        sample_cov += error * error.transpose();
    }
    sample_cov /= static_cast<double>(kNumSamples);

    const Matrix6d cov = plane_covariance(scene.plane, scene.points);

    EXPECT_LT(relative_error(sample_cov.topLeftCorner<3, 3>(), cov.topLeftCorner<3, 3>()), kRelTol);
    EXPECT_LT(relative_error(sample_cov.bottomRightCorner<3, 3>(), cov.bottomRightCorner<3, 3>()), kRelTol);
    // Σ_nc is ≈ 0 here (isotropic noise, symmetric patch): a relative error against its own norm would divide
    // by ~0. Judge it against the largest value a cross-covariance can have, sqrt(‖Σ_nn‖ ‖Σ_cc‖).
    const double cross_scale = std::sqrt(cov.topLeftCorner<3, 3>().norm() * cov.bottomRightCorner<3, 3>().norm());
    EXPECT_LT((sample_cov.topRightCorner<3, 3>() - cov.topRightCorner<3, 3>()).norm() / cross_scale, kRelTol);
}
