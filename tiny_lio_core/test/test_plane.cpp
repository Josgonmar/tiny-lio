#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "tiny_lio_core/plane.hpp"

using tiny_lio_core::fit_plane;
using tiny_lio_core::kMinPointsForPlaneFit;
using tiny_lio_core::Plane;
using tiny_lio_core::PlaneFitParams;
using tiny_lio_core::signed_distance_to_plane;

namespace {

constexpr double kTol = 1e-9;
constexpr unsigned kSeed = 42; // fixed: the tests are deterministic

// Every patch used here is at least 1 m wide (in-plane variance ~0.08 m²), far above this.
constexpr double kMinInPlaneVarianceM2 = 1e-4;

// fit_plane with the default in-plane requirement, so most tests only name the normal threshold.
std::optional<Plane> fit(const std::vector<Eigen::Vector3d>& points, double max_normal_variance_m2)
{
    return fit_plane(points, PlaneFitParams{max_normal_variance_m2, kMinInPlaneVarianceM2});
}

// Points on a square patch of side `patch_side_m`, centred at `center`, lying in the plane with
// unit normal `normal`, plus Gaussian noise of `noise_sigma_m` along the normal.
// For a uniform patch of side L the in-plane variance is L²/12 in every direction.
std::vector<Eigen::Vector3d> make_plane_points(
        const Eigen::Vector3d& center, const Eigen::Vector3d& normal, int num_points, double patch_side_m,
        double noise_sigma_m, std::mt19937& rng)
{
    // Orthonormal in-plane basis (u, v) from the normal: cross with the axis least aligned with it.
    const Eigen::Vector3d n    = normal.normalized();
    const Eigen::Vector3d axis = (std::abs(n.x()) < 0.9) ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d u    = n.cross(axis).normalized();
    const Eigen::Vector3d v    = n.cross(u);

    std::uniform_real_distribution<double> uniform(-0.5 * patch_side_m, 0.5 * patch_side_m);
    std::normal_distribution<double>       noise(0.0, noise_sigma_m > 0.0 ? noise_sigma_m : 1.0);

    std::vector<Eigen::Vector3d> points;
    points.reserve(num_points);
    for (int i = 0; i < num_points; ++i) {
        const double out_of_plane_m = noise_sigma_m > 0.0 ? noise(rng) : 0.0;
        points.push_back(center + uniform(rng) * u + uniform(rng) * v + out_of_plane_m * n);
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

    const std::vector<Eigen::Vector3d> points
            = make_plane_points(Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitZ(), kMinPointsForPlaneFit - 1, 1.0, 0.0, rng);
    EXPECT_FALSE(fit(points, 1.0).has_value());

    const std::vector<Eigen::Vector3d> enough_points
            = make_plane_points(Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitZ(), kMinPointsForPlaneFit, 1.0, 0.0, rng);
    EXPECT_TRUE(fit(enough_points, 1.0).has_value());
}

// Hand-computed. Five points on z = 0: (±1,0,0), (0,±1,0), (0,0,0).
//   mean = 0,  Σ x² = 2 (and Σ y² = 2),  N = 5   =>   S = diag(0.4, 0.4, 0)
//   eigenvalues (ascending) = (0, 0.4, 0.4),  normal = ±z,  center = origin
TEST(FitPlaneTest, HandComputedCross)
{
    const std::vector<Eigen::Vector3d> points{
        {1.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, -1.0, 0.0}, {0.0, 0.0, 0.0}};

    const std::optional<Plane> plane = fit(points, 1e-6);

    ASSERT_TRUE(plane.has_value());
    EXPECT_TRUE(plane->is_plane);
    EXPECT_LT(plane->center.norm(), kTol);
    EXPECT_NEAR(plane->eigenvalues(0), 0.0, kTol);
    EXPECT_NEAR(plane->eigenvalues(1), 0.4, kTol);
    EXPECT_NEAR(plane->eigenvalues(2), 0.4, kTol);
    EXPECT_LT(normal_mismatch(plane->normal, Eigen::Vector3d::UnitZ()), kTol);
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
        const std::vector<Eigen::Vector3d> points = make_plane_points(center, true_normal, 300, 1.0, 0.0, rng);

        const std::optional<Plane> plane = fit(points, 1e-6);

        ASSERT_TRUE(plane.has_value());
        EXPECT_TRUE(plane->is_plane);
        EXPECT_NEAR(plane->normal.norm(), 1.0, kTol);
        EXPECT_LT(normal_mismatch(plane->normal, true_normal.normalized()), kTol);
        EXPECT_NEAR(plane->eigenvalues(0), 0.0, kTol);
        EXPECT_LE(plane->eigenvalues(0), plane->eigenvalues(1));
        EXPECT_LE(plane->eigenvalues(1), plane->eigenvalues(2));

        // The mean of points on a plane is on the plane; every input point has distance ~0.
        EXPECT_NEAR(signed_distance_to_plane(*plane, center), 0.0, kTol);
        for (const Eigen::Vector3d& point : points)
            ASSERT_NEAR(signed_distance_to_plane(*plane, point), 0.0, kTol);
    }
}

// A plane with Gaussian noise sigma: the variance along the normal is sigma², and the in-plane
// variances are L²/12 for a uniform square patch of side L. The threshold decides is_plane:
// above sigma² it is a plane, below it is not.
TEST(FitPlaneTest, NoiseGivesVarianceAlongTheNormal)
{
    constexpr int    kNumPoints    = 4000; // relative error of a variance estimate ~ sqrt(2/N) = 2%
    constexpr double kSigmaM       = 0.02;
    constexpr double kPatchSideM   = 1.0;
    constexpr double kRelativeTol  = 0.15;
    const double     sigma2_m2     = kSigmaM * kSigmaM;
    const double     in_plane_m2   = kPatchSideM * kPatchSideM / 12.0;

    std::mt19937                       rng(kSeed);
    const Eigen::Vector3d              true_normal(0.3, -0.5, 0.8);
    const std::vector<Eigen::Vector3d> points
            = make_plane_points(Eigen::Vector3d(5.0, 5.0, 5.0), true_normal, kNumPoints, kPatchSideM, kSigmaM, rng);

    const std::optional<Plane> plane = fit(points, 2.5 * sigma2_m2);

    ASSERT_TRUE(plane.has_value());
    EXPECT_TRUE(plane->is_plane);
    EXPECT_NEAR(plane->eigenvalues(0), sigma2_m2, kRelativeTol * sigma2_m2);
    EXPECT_NEAR(plane->eigenvalues(1), in_plane_m2, kRelativeTol * in_plane_m2);
    EXPECT_NEAR(plane->eigenvalues(2), in_plane_m2, kRelativeTol * in_plane_m2);
    EXPECT_LT(normal_mismatch(plane->normal, true_normal.normalized()), 1e-3); // ~ a few degrees at most

    // Same points, a stricter threshold than the actual noise: fitted, but not a plane.
    const std::optional<Plane> strict_plane = fit(points, 0.4 * sigma2_m2);
    ASSERT_TRUE(strict_plane.has_value());
    EXPECT_FALSE(strict_plane->is_plane);
}

// A solid cube of points is not a plane: all three variances are L²/12, so the smallest is far
// above any sensible planarity threshold. The fit itself still succeeds (the octree uses it).
TEST(FitPlaneTest, SolidBlobIsNotAPlane)
{
    constexpr int    kNumPoints    = 2000;
    constexpr double kSideM        = 1.0;
    constexpr double kThresholdM2  = 1e-2; // 10 cm of spread along the normal

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> uniform(-0.5 * kSideM, 0.5 * kSideM);
    std::vector<Eigen::Vector3d>           points;
    for (int i = 0; i < kNumPoints; ++i)
        points.emplace_back(uniform(rng), uniform(rng), uniform(rng));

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

    std::mt19937                       rng(kSeed);
    const std::vector<Eigen::Vector3d> points
            = make_plane_points(Eigen::Vector3d::Zero(), Eigen::Vector3d(1.0, 2.0, 3.0), 500, 1.0, 0.02, rng);

    std::vector<Eigen::Vector3d> far_points;
    for (const Eigen::Vector3d& point : points)
        far_points.push_back(point + Eigen::Vector3d(kFarM, -kFarM, kFarM));

    const std::optional<Plane> near_plane = fit(points, 1e-3);
    const std::optional<Plane> far_plane  = fit(far_points, 1e-3);

    ASSERT_TRUE(near_plane.has_value());
    ASSERT_TRUE(far_plane.has_value());
    EXPECT_LT((far_plane->eigenvalues - near_plane->eigenvalues).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT(normal_mismatch(far_plane->normal, near_plane->normal), 1e-9);
    EXPECT_LT((far_plane->center - near_plane->center - Eigen::Vector3d(kFarM, -kFarM, kFarM)).norm(), 1e-9);
}

// The result must not depend on the order of the points.
TEST(FitPlaneTest, PointOrderDoesNotMatter)
{
    std::mt19937                 rng(kSeed);
    std::vector<Eigen::Vector3d> points
            = make_plane_points(Eigen::Vector3d(1.0, 2.0, 3.0), Eigen::Vector3d(0.0, 1.0, 1.0), 300, 1.0, 0.02, rng);

    const std::optional<Plane> original = fit(points, 1e-3);
    std::shuffle(points.begin(), points.end(), rng);
    const std::optional<Plane> shuffled = fit(points, 1e-3);

    ASSERT_TRUE(original.has_value());
    ASSERT_TRUE(shuffled.has_value());
    EXPECT_LT((original->eigenvalues - shuffled->eigenvalues).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT(normal_mismatch(original->normal, shuffled->normal), 1e-12);
    EXPECT_LT((original->center - shuffled->center).norm(), 1e-12);
}

// Hand-computed. Plane z = 2 (normal ±z, center on it): a point at height 2.5 is 0.5 m away.
// The sign depends on the sign of the normal (arbitrary), so only the magnitude is checked, and
// the two sides of the plane must have opposite signs.
TEST(SignedDistanceTest, DistanceToAHorizontalPlane)
{
    const std::vector<Eigen::Vector3d> points{
        {1.0, 0.0, 2.0}, {-1.0, 0.0, 2.0}, {0.0, 1.0, 2.0}, {0.0, -1.0, 2.0}, {0.0, 0.0, 2.0}};
    const std::optional<Plane> plane = fit(points, 1e-6);
    ASSERT_TRUE(plane.has_value());

    const double above_m = signed_distance_to_plane(*plane, Eigen::Vector3d(7.0, -3.0, 2.5));
    const double below_m = signed_distance_to_plane(*plane, Eigen::Vector3d(7.0, -3.0, 1.0));

    EXPECT_NEAR(std::abs(above_m), 0.5, kTol);
    EXPECT_NEAR(std::abs(below_m), 1.0, kTol);
    EXPECT_LT(above_m * below_m, 0.0); // opposite sides
    EXPECT_NEAR(signed_distance_to_plane(*plane, Eigen::Vector3d(100.0, 50.0, 2.0)), 0.0, kTol); // anywhere on the plane
}

// Points on a LINE (with a little noise in the two perpendicular directions) are not a plane, even
// though the variance along "the normal" is tiny: the normal of a line is any perpendicular
// direction. Both small eigenvalues are ~sigma² (the noise), the third is L²/12 (the line).
//   - normal condition only (min_in_plane = 0, like PV-LIO's check): accepted as a plane (wrong);
//   - with the in-plane requirement: rejected, but the decomposition is still returned.
TEST(FitPlaneTest, PointsOnALineAreNotAPlane)
{
    constexpr int    kNumPoints     = 500;
    constexpr double kLineLengthM   = 1.0;
    constexpr double kSigmaM        = 0.01;
    constexpr double kMaxNormalM2   = 1e-3;  // 3 cm: a plane's normal variance would pass
    constexpr double kMinInPlaneM2  = 1e-2;  // 10 cm of spread in both in-plane directions

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> along(-0.5 * kLineLengthM, 0.5 * kLineLengthM);
    std::normal_distribution<double>       noise(0.0, kSigmaM);
    const Eigen::Vector3d                  direction = Eigen::Vector3d(1.0, 2.0, 3.0).normalized();

    // Isotropic noise: a perturbation in all 3 axes (its component along the line is irrelevant).
    std::vector<Eigen::Vector3d> points;
    for (int i = 0; i < kNumPoints; ++i)
        points.push_back(along(rng) * direction + Eigen::Vector3d(noise(rng), noise(rng), noise(rng)));

    const std::optional<Plane> old_check = fit_plane(points, PlaneFitParams{kMaxNormalM2, 0.0});
    ASSERT_TRUE(old_check.has_value());
    EXPECT_TRUE(old_check->is_plane) << "without the in-plane condition a line passes as a plane";

    const std::optional<Plane> plane = fit_plane(points, PlaneFitParams{kMaxNormalM2, kMinInPlaneM2});
    ASSERT_TRUE(plane.has_value());
    EXPECT_FALSE(plane->is_plane);
    EXPECT_LT(plane->eigenvalues(0), kMaxNormalM2); // still "thin" along the normal...
    EXPECT_LT(plane->eigenvalues(1), kMinInPlaneM2); // ...but no spread in the second direction
    EXPECT_NEAR(plane->eigenvalues(2), kLineLengthM * kLineLengthM / 12.0, 0.2 * kLineLengthM * kLineLengthM / 12.0);
}

// A thin strip is a plane only if it is wide enough: strip width w has in-plane variance w²/12 in
// its narrow direction. Same points, threshold just above and just below that variance.
TEST(FitPlaneTest, NarrowStripNeedsEnoughWidth)
{
    constexpr double kLengthM = 1.0;
    constexpr double kWidthM  = 0.1;                         // narrow in-plane direction: 0.1²/12 = 8.3e-4 m²
    constexpr double kNarrowVarianceM2 = kWidthM * kWidthM / 12.0;

    std::mt19937                           rng(kSeed);
    std::uniform_real_distribution<double> length(-0.5 * kLengthM, 0.5 * kLengthM);
    std::uniform_real_distribution<double> width(-0.5 * kWidthM, 0.5 * kWidthM);
    std::vector<Eigen::Vector3d>           points; // strip on z = 0, long in x, narrow in y
    for (int i = 0; i < 2000; ++i)
        points.emplace_back(length(rng), width(rng), 0.0);

    constexpr double kMaxNormalM2 = 1e-3;
    const std::optional<Plane> wide_enough = fit_plane(points, PlaneFitParams{kMaxNormalM2, 0.8 * kNarrowVarianceM2});
    const std::optional<Plane> too_narrow  = fit_plane(points, PlaneFitParams{kMaxNormalM2, 1.25 * kNarrowVarianceM2});

    ASSERT_TRUE(wide_enough.has_value());
    ASSERT_TRUE(too_narrow.has_value());
    EXPECT_TRUE(wide_enough->is_plane);
    EXPECT_FALSE(too_narrow->is_plane);
    EXPECT_LT(normal_mismatch(wide_enough->normal, Eigen::Vector3d::UnitZ()), kTol); // the normal itself is fine
}
