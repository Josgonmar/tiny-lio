#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <random>

#include "tiny_lio_core/lidar/point_covariance.hpp"

using tiny_lio_core::lidar::point_covariance;
using tiny_lio_core::lidar::SensorSigmas;

namespace {

constexpr double kPi               = 3.14159265358979323846;
constexpr double kDegToRad         = kPi / 180.0;
constexpr double kRangeSigmaM      = 0.02;                 // σ_r: 2 cm, typical of a spinning LiDAR
constexpr double kBearingSigmaRad  = 0.1 * kDegToRad;      // σ_θ: 0.1°, order of PV-LIO's angle_cov
constexpr unsigned kSeed           = 42;                   // fixed: the tests must be reproducible
constexpr double kTightTol         = 1e-12;                // exact algebra, only rounding errors

const SensorSigmas kSigmas{kRangeSigmaM, kBearingSigmaRad};
const Eigen::Matrix3d kIdentity = Eigen::Matrix3d::Identity();

// Random rotation from a seeded generator (Eigen's UnitRandom uses std::rand: not reproducible).
Eigen::Matrix3d random_rotation(std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    Eigen::Vector3d axis(uniform(rng), uniform(rng), uniform(rng));
    axis.normalize();
    const double angle_rad = uniform(rng) * kPi;
    return Eigen::AngleAxisd(angle_rad, axis).toRotationMatrix();
}

Eigen::Vector3d random_point(std::mt19937& rng, double min_range_m, double max_range_m)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::uniform_real_distribution<double> range_dist(min_range_m, max_range_m);
    Eigen::Vector3d direction(uniform(rng), uniform(rng), uniform(rng));
    direction.normalize();
    return range_dist(rng) * direction;
}

} // namespace

// What it checks: a point 10 m ahead (+x) of an unrotated sensor, with numbers small enough to
// verify by hand:
//   σ_r² = 4e-4 m² along x,  (r σ_θ)² = (10 · 1e-3)² = 1e-4 m² along y and z, no correlations.
TEST(PointCovariance, HandComputedAlongAxis)
{
    const SensorSigmas sigmas{0.02, 0.001}; // 2 cm, 1 mrad
    const Eigen::Matrix3d cov = point_covariance(Eigen::Vector3d(10.0, 0.0, 0.0), sigmas, kIdentity);

    Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
    expected.diagonal() << 4e-4, 1e-4, 1e-4;
    EXPECT_LT((cov - expected).norm(), kTightTol);
}

// What it checks: the eigen-structure derived on paper. The eigenvalues are σ_r² (along the beam)
// and (r σ_θ)² twice (across it), and the eigenvector of σ_r² is the beam direction in the world
// frame u_W = W_R_L · p_L / |p_L|. Here σ_r ≠ r σ_θ, so the beam eigenvector is not degenerate.
TEST(PointCovariance, EigenstructureIsBeamAlignedEllipsoid)
{
    std::mt19937 rng(kSeed);
    const Eigen::Matrix3d W_R_L = random_rotation(rng);
    const Eigen::Vector3d p_L   = random_point(rng, 5.0, 50.0);
    const double          range = p_L.norm();

    const Eigen::Matrix3d cov = point_covariance(p_L, kSigmas, W_R_L);

    const double along_variance_m2  = kRangeSigmaM * kRangeSigmaM;
    const double across_variance_m2 = range * range * kBearingSigmaRad * kBearingSigmaRad;
    ASSERT_GT(std::abs(along_variance_m2 - across_variance_m2), 1e-6) << "test needs distinct eigenvalues";

    // Direct check of the eigenvector equations Σ u = σ_r² u and Σ a = (r σ_θ)² a, for any a ⟂ u.
    const Eigen::Vector3d u_W = W_R_L * p_L.normalized();
    EXPECT_LT((cov * u_W - along_variance_m2 * u_W).norm(), kTightTol);

    Eigen::Vector3d a = u_W.cross(Eigen::Vector3d::UnitX());
    if (a.norm() < 1e-3)
        a = u_W.cross(Eigen::Vector3d::UnitY());
    a.normalize();
    EXPECT_LT((cov * a - across_variance_m2 * a).norm(), kTightTol);

    // The same through a solver: sorted eigenvalues.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    ASSERT_EQ(solver.info(), Eigen::Success);
    const double smaller = std::min(along_variance_m2, across_variance_m2);
    const double larger  = std::max(along_variance_m2, across_variance_m2);
    const Eigen::Vector3d lambda = solver.eigenvalues(); // ascending
    if (along_variance_m2 < across_variance_m2) {
        EXPECT_NEAR(lambda(0), smaller, kTightTol);
        EXPECT_NEAR(lambda(1), larger, kTightTol);
        EXPECT_NEAR(lambda(2), larger, kTightTol);
    } else {
        EXPECT_NEAR(lambda(0), smaller, kTightTol);
        EXPECT_NEAR(lambda(1), smaller, kTightTol);
        EXPECT_NEAR(lambda(2), larger, kTightTol);
    }
}

// What it checks: the across-beam variance grows with the SQUARE of the range (the angular error
// is an arc length r·δθ), while the along-beam variance does not depend on the range at all.
// 1 m vs 50 m: the ratio of the across-beam variances must be 50² = 2500.
TEST(PointCovariance, CrossBeamVarianceGrowsWithRangeSquared)
{
    constexpr double kNearM = 1.0;
    constexpr double kFarM  = 50.0;

    const Eigen::Matrix3d near_cov = point_covariance(Eigen::Vector3d(kNearM, 0, 0), kSigmas, kIdentity);
    const Eigen::Matrix3d far_cov  = point_covariance(Eigen::Vector3d(kFarM, 0, 0), kSigmas, kIdentity);

    EXPECT_NEAR(near_cov(0, 0), far_cov(0, 0), kTightTol);                           // along x: same
    EXPECT_NEAR(far_cov(1, 1) / near_cov(1, 1), (kFarM / kNearM) * (kFarM / kNearM), 1e-9); // across: 2500×
    EXPECT_NEAR(far_cov(2, 2) / near_cov(2, 2), (kFarM / kNearM) * (kFarM / kNearM), 1e-9);
}

// What it checks: only the DIRECTION of the point and its range matter, not "how the point got
// there": scaling p_L by k scales the across-beam variance by k² and leaves the along-beam one
// untouched, and the beam axis stays the same.
TEST(PointCovariance, SameDirectionSameBeamAxis)
{
    const Eigen::Vector3d p_L(3.0, -4.0, 12.0); // |p| = 13 m
    constexpr double kScale = 2.0;

    const Eigen::Matrix3d cov_1 = point_covariance(p_L, kSigmas, kIdentity);
    const Eigen::Matrix3d cov_2 = point_covariance(kScale * p_L, kSigmas, kIdentity);

    // Σ(kp) − Σ(p) = (k² − 1) r² σ_θ² (I − u uᵀ): kills the u component, so it annihilates u.
    const Eigen::Vector3d u = p_L.normalized();
    EXPECT_LT(((cov_2 - cov_1) * u).norm(), kTightTol);
    const Eigen::Matrix3d projector_across = kIdentity - u * u.transpose();
    const double expected_gain = (kScale * kScale - 1.0) * p_L.squaredNorm() * kBearingSigmaRad * kBearingSigmaRad;
    EXPECT_LT((cov_2 - cov_1 - expected_gain * projector_across).norm(), kTightTol);
}

// What it checks: the world-frame covariance is Σ_W = R Σ_L Rᵀ. Σ_L is built here in an INDEPENDENT
// way (explicit orthonormal basis {u, a, b}, as in the derivation), then rotated with a random R.
// Also a rotation by 90° about z of a beam along +x must give a beam along +y.
TEST(PointCovariance, RotationAppliesAsRSigmaRT)
{
    std::mt19937 rng(kSeed);
    const Eigen::Vector3d p_L = random_point(rng, 2.0, 40.0);
    const double          r   = p_L.norm();

    const Eigen::Vector3d u = p_L / r;
    Eigen::Vector3d a = u.cross(Eigen::Vector3d::UnitZ());
    if (a.norm() < 1e-3)
        a = u.cross(Eigen::Vector3d::UnitX());
    a.normalize();
    const Eigen::Vector3d b = u.cross(a); // unit: u ⟂ a

    const double cross_std_m = r * kBearingSigmaRad;
    const Eigen::Matrix3d Sigma_L = kRangeSigmaM * kRangeSigmaM * u * u.transpose()
                                  + cross_std_m * cross_std_m * (a * a.transpose() + b * b.transpose());

    // Identity rotation: the world frame IS the LiDAR frame.
    EXPECT_LT((point_covariance(p_L, kSigmas, kIdentity) - Sigma_L).norm(), kTightTol);

    for (int k = 0; k < 20; ++k) {
        const Eigen::Matrix3d R = random_rotation(rng);
        EXPECT_LT((point_covariance(p_L, kSigmas, R) - R * Sigma_L * R.transpose()).norm(), kTightTol);
    }

    // Hand-checkable case: beam along +x, R = Rz(90°) turns it into +y.
    const SensorSigmas sigmas{0.02, 0.001};
    const Eigen::Matrix3d Rz90 = Eigen::AngleAxisd(0.5 * kPi, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Matrix3d cov  = point_covariance(Eigen::Vector3d(10.0, 0.0, 0.0), sigmas, Rz90);
    Eigen::Matrix3d expected = Eigen::Matrix3d::Zero();
    expected.diagonal() << 1e-4, 4e-4, 1e-4;
    EXPECT_LT((cov - expected).norm(), kTightTol);
}

// What it checks: CLAUDE.md requires covariances to be symmetric and PSD. Over many random
// ranges, directions and rotations (including a very small and a very large range), the matrix is
// exactly symmetric, its eigenvalues are ≥ 0, and its trace is σ_r² + 2 (r σ_θ)² (rotations do not
// change the trace).
TEST(PointCovariance, SymmetricPositiveSemiDefiniteForRandomInputs)
{
    constexpr int    kNumTrials  = 500;
    constexpr double kMinRangeM  = 0.1;
    constexpr double kMaxRangeM  = 200.0;
    constexpr double kEigenSlack = 1e-12; // rounding: eigenvalues can come out at −1e-17 and the like

    std::mt19937 rng(kSeed);
    for (int k = 0; k < kNumTrials; ++k) {
        const Eigen::Vector3d p_L = random_point(rng, kMinRangeM, kMaxRangeM);
        const Eigen::Matrix3d R   = random_rotation(rng);
        const Eigen::Matrix3d cov = point_covariance(p_L, kSigmas, R);

        EXPECT_LT((cov - cov.transpose()).norm(), kTightTol * (1.0 + cov.norm()));

        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
        ASSERT_EQ(solver.info(), Eigen::Success);
        EXPECT_GE(solver.eigenvalues()(0), -kEigenSlack);

        const double r = p_L.norm();
        const double expected_trace = kRangeSigmaM * kRangeSigmaM + 2.0 * r * r * kBearingSigmaRad * kBearingSigmaRad;
        EXPECT_NEAR(cov.trace(), expected_trace, 1e-9 * (1.0 + expected_trace));
    }
}

// What it checks: the formula against the SENSOR MODEL itself, not against its own algebra. We
// simulate the noisy sensor: a noisy range and a beam tilted by two independent angle errors, build
// the (nonlinear) noisy point, rotate it to the world frame and compute the SAMPLE covariance about
// the true point. It must match the first-order formula.
//
// Tolerance: the sample variance of N samples has a relative error ≈ sqrt(2/N) (0.3 % for
// N = 2e5), so 5 % of the largest eigenvalue is >10 standard deviations: the test cannot flake
// (the seed is fixed anyway), but it still fails if a factor like r² or σ_θ² is wrong. The
// second-order terms neglected by the formula are of relative size σ_θ² ≈ 3e-6: invisible here.
TEST(PointCovariance, MatchesMonteCarloSimulationOfTheSensor)
{
    constexpr int    kNumSamples       = 200000;
    constexpr double kRelativeTolerance = 0.05;

    std::mt19937 rng(kSeed);
    const Eigen::Matrix3d W_R_L = random_rotation(rng);
    const Eigen::Vector3d p_L   = random_point(rng, 20.0, 30.0);
    const double          range = p_L.norm();
    const Eigen::Vector3d u     = p_L / range;

    Eigen::Vector3d a = u.cross(Eigen::Vector3d::UnitZ());
    if (a.norm() < 1e-3)
        a = u.cross(Eigen::Vector3d::UnitX());
    a.normalize();
    const Eigen::Vector3d b = u.cross(a);

    std::normal_distribution<double> range_noise(0.0, kRangeSigmaM);
    std::normal_distribution<double> angle_noise(0.0, kBearingSigmaRad);

    const Eigen::Vector3d p_W_true = W_R_L * p_L;
    Eigen::Matrix3d sample_cov     = Eigen::Matrix3d::Zero();
    for (int k = 0; k < kNumSamples; ++k) {
        const double          noisy_range = range + range_noise(rng);
        const Eigen::Vector3d noisy_u     = (u + a * angle_noise(rng) + b * angle_noise(rng)).normalized();
        const Eigen::Vector3d error_W     = W_R_L * (noisy_range * noisy_u) - p_W_true;
        sample_cov += error_W * error_W.transpose();
    }
    sample_cov /= static_cast<double>(kNumSamples); // zero-mean noise: the true mean is known, no N−1

    const Eigen::Matrix3d cov     = point_covariance(p_L, kSigmas, W_R_L);
    const double          largest = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(cov).eigenvalues()(2);
    EXPECT_LT((sample_cov - cov).cwiseAbs().maxCoeff(), kRelativeTolerance * largest);
}
