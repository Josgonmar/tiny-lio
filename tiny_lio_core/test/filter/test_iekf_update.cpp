#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "tiny_lio_core/filter/gauss_newton_step.hpp"
#include "tiny_lio_core/filter/iekf_update.hpp"
#include "tiny_lio_core/filter/scan_linearization.hpp"
#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::iekf_update;
using tiny_lio_core::filter::IekfParams;
using tiny_lio_core::filter::IekfResult;
using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::OctoTreeParams;
using tiny_lio_core::map::VoxelMap;
using tiny_lio_core::state::State;

namespace {

using Idx = State::Idx;

constexpr unsigned kSeed = 71; // fixed: the tests are deterministic

constexpr double kMapSigmaM             = 0.01;  // claimed noise of every map point [m] (the points are exactly planar)
constexpr int    kMapPointsPerPlane     = 3000;
constexpr int    kScanPointsPerPlane    = 40;
constexpr double kSensorRangeSigmaM     = 0.02;  // σ_r [m]
constexpr double kSensorBearingSigmaRad = 0.002; // σ_θ [rad]
constexpr double kPlaneSizeM            = 3.0;
constexpr double kScanMarginM           = 0.2;
constexpr double kWallXM                = 3.5;
constexpr double kWallYM                = 3.5;
constexpr double kFloorZM               = 0.5; // mid-voxel (a plane on a voxel face is fragile, see test_scan_linearization)

// Prior standard deviations of a reasonable filter: loose compared with the LiDAR (centimetres), so the update is
// dominated by the measurements, but with every component strictly positive.
constexpr double kPriorSigmaRotationRad = 0.05;
constexpr double kPriorSigmaPositionM   = 0.2;
constexpr double kPriorSigmaVelocityMps = 0.1;
constexpr double kPriorSigmaGyroBias    = 1e-3;
constexpr double kPriorSigmaAccelBias   = 1e-2;
constexpr double kPriorSigmaGravity     = 1e-2;

constexpr double kPoseTol = 1e-4; // [rad, m] accuracy of the converged pose on exact data

MapPoint make_point(const Eigen::Vector3d& position)
{
    MapPoint point;
    point.position   = position;
    point.covariance = kMapSigmaM * kMapSigmaM * Eigen::Matrix3d::Identity();
    return point;
}

std::vector<MapPoint> make_patch(
        std::mt19937& rng, int count, const Eigen::Vector3d& origin, const Eigen::Vector3d& u, const Eigen::Vector3d& v,
        double size)
{
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<MapPoint>                  points;
    for (int i = 0; i < count; ++i) {
        points.push_back(make_point(origin + uniform(rng) * size * u + uniform(rng) * size * v));
    }
    return points;
}

State::Cov prior_covariance()
{
    State::Tangent sigma;
    sigma.segment<3>(Idx::R)  = Eigen::Vector3d::Constant(kPriorSigmaRotationRad);
    sigma.segment<3>(Idx::P)  = Eigen::Vector3d::Constant(kPriorSigmaPositionM);
    sigma.segment<3>(Idx::V)  = Eigen::Vector3d::Constant(kPriorSigmaVelocityMps);
    sigma.segment<3>(Idx::BG) = Eigen::Vector3d::Constant(kPriorSigmaGyroBias);
    sigma.segment<3>(Idx::BA) = Eigen::Vector3d::Constant(kPriorSigmaAccelBias);
    sigma.segment<3>(Idx::G)  = Eigen::Vector3d::Constant(kPriorSigmaGravity);
    return sigma.cwiseProduct(sigma).asDiagonal();
}

// Floor + two walls (three different normals, all six degrees of freedom constrained), the IMU at a known "true" pose,
// and a scan that is the exact LiDAR-frame image of points on the planes at that pose.
class IekfUpdateTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        std::mt19937 rng(kSeed);

        std::vector<MapPoint> map_points;
        const auto add_plane = [&](const Eigen::Vector3d& origin, const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
            const std::vector<MapPoint> patch = make_patch(rng, kMapPointsPerPlane, origin, u, v, kPlaneSizeM);
            map_points.insert(map_points.end(), patch.begin(), patch.end());
        };
        add_plane(Eigen::Vector3d(0.0, 0.0, kFloorZM), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY());
        add_plane(Eigen::Vector3d(kWallXM, 0.0, 0.0), Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ());
        add_plane(Eigen::Vector3d(0.0, kWallYM, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ());

        x_true_.R = manif::SO3d(Eigen::Quaterniond(
                Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitX())));
        x_true_.p = Eigen::Vector3d(1.5, 1.5, 1.0);
        I_T_L_    = Eigen::Isometry3d::Identity();
        I_T_L_.linear()      = Eigen::AngleAxisd(0.2, Eigen::Vector3d(1.0, 1.0, 0.0).normalized()).toRotationMatrix();
        I_T_L_.translation() = Eigen::Vector3d(0.1, -0.05, 0.2);

        // The map was seen from the same side as the scan: from the true pose of the LiDAR.
        const Eigen::Vector3d sensor_position = x_true_.R.rotation() * I_T_L_.translation() + x_true_.p;
        for (MapPoint& point : map_points) point.sensor_position = sensor_position;
        map_.insert_batch(map_points);

        std::uniform_real_distribution<double> uniform(kScanMarginM, kPlaneSizeM - kScanMarginM);
        for (int i = 0; i < kScanPointsPerPlane; ++i) {
            add_scan_point(Eigen::Vector3d(uniform(rng), uniform(rng), kFloorZM));
            add_scan_point(Eigen::Vector3d(kWallXM, uniform(rng), uniform(rng)));
            add_scan_point(Eigen::Vector3d(uniform(rng), kWallYM, uniform(rng)));
        }

        params_.linearization.sigmas.range_m     = kSensorRangeSigmaM;
        params_.linearization.sigmas.bearing_rad = kSensorBearingSigmaRad;
    }

    void add_scan_point(const Eigen::Vector3d& p_W)
    {
        const Eigen::Matrix3d R_true = x_true_.R.rotation();
        Point3D               point;
        point.xyz = I_T_L_.inverse() * (R_true.transpose() * (p_W - x_true_.p));
        scan_.points.push_back(point);
    }

    // x_true ⊞ (δθ, δp): the prior is a little off the true pose.
    State displaced(const Eigen::Vector3d& delta_theta, const Eigen::Vector3d& delta_p) const
    {
        State::Tangent delta            = State::Tangent::Zero();
        delta.segment<3>(Idx::R)        = delta_theta;
        delta.segment<3>(Idx::P)        = delta_p;
        return x_true_.boxplus(delta);
    }

    // Pose error (rotation, position) of x with respect to the true pose: the 6 first entries of x ⊟ x_true.
    double pose_error(const State& x) const { return x.boxminus(x_true_).head<6>().cwiseAbs().maxCoeff(); }

    IekfResult run(const State& x_prior, const State::Cov& P) const
    {
        return iekf_update(x_prior, P, I_T_L_, scan_, map_, params_);
    }

    VoxelMap          map_{OctoTreeParams{}};
    State             x_true_;
    Eigen::Isometry3d I_T_L_;
    PointCloud        scan_;
    IekfParams        params_;
};

// A prior that is off by a few centimetres / milliradians: the update recovers the true pose, with all the matches.
const Eigen::Vector3d kOffsetTheta(0.002, -0.003, 0.001); // [rad]
const Eigen::Vector3d kOffsetPosition(0.010, -0.015, 0.012); // [m]

} // namespace

TEST_F(IekfUpdateTest, RecoversTheTruePoseFromAPriorThatIsOff)
{
    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);
    ASSERT_GT(pose_error(x_prior), 1e-3); // premise: the prior really is off

    const IekfResult result = run(x_prior, prior_covariance());

    EXPECT_TRUE(result.ok);
    EXPECT_TRUE(result.converged);
    EXPECT_GE(result.iterations, 1);
    EXPECT_LE(result.iterations, params_.max_iterations);
    EXPECT_EQ(result.matches, static_cast<int>(scan_.points.size())); // every point matched at the last iterate
    EXPECT_LT(pose_error(result.state), kPoseTol);
}

// Already at the true pose: one step (to find out that there is nothing to correct) and the state does not move.
TEST_F(IekfUpdateTest, AtTheTruePoseItConvergesInOneStepWithoutMoving)
{
    const IekfResult result = run(x_true_, prior_covariance());

    EXPECT_TRUE(result.ok);
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(result.iterations, 1);
    EXPECT_LT(pose_error(result.state), 1e-9);
}

// With a tolerance that cannot be met the loop runs exactly max_iterations steps, reports converged = false but still
// ok = true, and every extra step brings the pose closer (never farther) to the truth.
TEST_F(IekfUpdateTest, WithoutConvergenceItStopsAtTheMaximumAndErrorDoesNotGrow)
{
    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);
    params_.rotation_tolerance_rad = 0.0; // strict "<": never satisfied
    params_.position_tolerance_m   = 0.0;

    double previous_error = pose_error(x_prior);
    for (int max_iterations = 1; max_iterations <= 4; ++max_iterations) {
        params_.max_iterations = max_iterations;
        const IekfResult result = run(x_prior, prior_covariance());

        EXPECT_TRUE(result.ok) << max_iterations;
        EXPECT_FALSE(result.converged) << max_iterations;
        EXPECT_EQ(result.iterations, max_iterations);

        const double error = pose_error(result.state);
        EXPECT_LE(error, previous_error + 1e-12) << max_iterations;
        previous_error = error;
    }
    EXPECT_LT(previous_error, kPoseTol); // and after four steps it is at the floor
}

// max_iterations = 0: nothing runs, nothing failed. The result is the prior, ok, not converged.
TEST_F(IekfUpdateTest, ZeroIterationsReturnsThePrior)
{
    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);
    params_.max_iterations = 0;

    const IekfResult result = run(x_prior, prior_covariance());

    EXPECT_TRUE(result.ok);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.iterations, 0);
    EXPECT_EQ(result.matches, 0);
    EXPECT_LT(result.state.boxminus(x_prior).cwiseAbs().maxCoeff(), 1e-15);
}

// The convergence test uses the ROTATION tolerance for the rotation step (≈ 3.7 mrad here) and the POSITION tolerance for
// the position step (≈ 22 mm here), not the other way around. Three tolerance pairs, each decided by a different block.
TEST_F(IekfUpdateTest, EachBlockOfTheStepIsComparedWithItsOwnTolerance)
{
    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);

    // Both steps are below their tolerance after the first step: converged at once.
    params_.rotation_tolerance_rad = 1e-2; // > 3.7 mrad
    params_.position_tolerance_m   = 1e-1; // > 22 mm
    EXPECT_EQ(run(x_prior, prior_covariance()).iterations, 1);

    // The rotation step (3.7 mrad) is above its tolerance: a second step is needed, although the position is fine.
    params_.rotation_tolerance_rad = 1e-3;
    params_.position_tolerance_m   = 1e-1;
    EXPECT_EQ(run(x_prior, prior_covariance()).iterations, 2);

    // The position step (22 mm) is above its tolerance: a second step is needed, although the rotation is fine.
    params_.rotation_tolerance_rad = 1e-2;
    params_.position_tolerance_m   = 1e-2;
    EXPECT_EQ(run(x_prior, prior_covariance()).iterations, 2);
}

// A very confident prior keeps the state where it was: the prior term really takes part in the loop (δ_k pulls back).
TEST_F(IekfUpdateTest, AVeryConfidentPriorBarelyMoves)
{
    constexpr double kTightVariance = 1e-12; // (1e-6 rad or m)²: far tighter than the LiDAR

    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);
    const State::Cov tight = kTightVariance * State::Cov::Identity();

    const IekfResult result = run(x_prior, tight);

    ASSERT_TRUE(result.ok);
    const double moved = result.state.boxminus(x_prior).head<6>().cwiseAbs().maxCoeff();
    EXPECT_LT(moved, 0.01 * pose_error(x_prior));
}

// The prior pulls back at EVERY iteration, not only the first one. With a prior about as informative as the scan (a
// compromise, not "measurements win"), the iteration has a fixed point, the MAP estimate: more iterations do not move it.
// If the prior were re-centred on each iterate (δ_k = 0 every time) it would fade away and the estimate would keep
// drifting towards the measurement-only solution, which is the true pose.
TEST_F(IekfUpdateTest, ThePriorKeepsPullingBackAtEveryIteration)
{
    constexpr double kTightSigma = 2e-3; // [rad, m]: comparable to what the scan can tell
    State::Tangent   sigma       = State::Tangent::Constant(kTightSigma);
    const State::Cov P           = sigma.cwiseProduct(sigma).asDiagonal();

    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);
    params_.rotation_tolerance_rad = 0.0; // never "converged": run exactly max_iterations steps
    params_.position_tolerance_m   = 0.0;

    params_.max_iterations = 4;
    const State four = run(x_prior, P).state;
    params_.max_iterations = 8;
    const State eight = run(x_prior, P).state;

    EXPECT_LT(eight.boxminus(four).head<6>().cwiseAbs().maxCoeff(), 1e-7); // a fixed point
    // ... that is a compromise: it moved away from the prior, but did not reach the truth.
    EXPECT_GT(eight.boxminus(x_prior).head<6>().cwiseAbs().maxCoeff(), 1e-3);
    EXPECT_GT(pose_error(eight), 1e-3);
    EXPECT_LT(pose_error(eight), pose_error(x_prior));
}

// No scan, no matches: the measurements say nothing, the update returns the prior (one step that does not move it).
TEST_F(IekfUpdateTest, WithoutMatchesTheResultIsThePrior)
{
    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);
    scan_.points.clear();

    const IekfResult result = run(x_prior, prior_covariance());

    EXPECT_TRUE(result.ok);
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(result.matches, 0);
    EXPECT_LT(result.state.boxminus(x_prior).cwiseAbs().maxCoeff(), 1e-12);
}

// A prior that is not positive definite is rejected before anything runs: ok = false, state = prior, no steps. The
// singular case (a zero variance) is the one a plain "not negative" check would let through.
TEST_F(IekfUpdateTest, ANonPositiveDefinitePriorIsRejected)
{
    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);

    State::Cov singular = prior_covariance();
    singular(Idx::V, Idx::V) = 0.0; // one component with no uncertainty at all
    State::Cov negative = -prior_covariance();
    State::Cov nan      = prior_covariance();
    nan(Idx::P, Idx::P) = std::numeric_limits<double>::quiet_NaN();

    for (const State::Cov& bad : {singular, negative, nan}) {
        const IekfResult result = run(x_prior, bad);
        EXPECT_FALSE(result.ok);
        EXPECT_FALSE(result.converged);
        EXPECT_EQ(result.iterations, 0);
        EXPECT_LT(result.state.boxminus(x_prior).cwiseAbs().maxCoeff(), 1e-15);
    }
}

// The information of the result is that of a real step: symmetric and positive definite, and (the prior being loose)
// dominated by the measurements in the pose block.
TEST_F(IekfUpdateTest, InformationIsSymmetricPositiveDefiniteAndPoseIsWellConstrained)
{
    const State x_prior = displaced(kOffsetTheta, kOffsetPosition);

    const IekfResult result = run(x_prior, prior_covariance());
    ASSERT_TRUE(result.ok);

    EXPECT_TRUE(result.information.isApprox(result.information.transpose(), 1e-12));
    const Eigen::SelfAdjointEigenSolver<State::Cov> solver(result.information);
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);

    // The pose block is much more informative than the prior alone (1/σ_prior²): a scan of 120 points at ~1 cm.
    const double prior_information_position = 1.0 / (kPriorSigmaPositionM * kPriorSigmaPositionM);
    EXPECT_GT(result.information(Idx::P, Idx::P), 100.0 * prior_information_position);
}

// ---------------------------------------------------------------------------------------------------------------------
// Posterior covariance (step 6d-iii)
// ---------------------------------------------------------------------------------------------------------------------

namespace {

// Right Jacobian of SE_2(3) (9×9, order δp, δθ, δv) from its series, written independently of manif:
//   J_r(ξ) = Σ_k (−ad(ξ))ᵏ / (k+1)!,     ad(ξ) = [[θ]× [ρ]× 0; 0 [θ]× 0; 0 [ν]× [θ]×]
Eigen::Matrix<double, 9, 9> right_jacobian_from_series(const Eigen::Matrix<double, 9, 1>& xi)
{
    using Mat9 = Eigen::Matrix<double, 9, 9>;
    constexpr int kTerms = 20; // far below rounding for the small steps of these tests

    Mat9 ad = Mat9::Zero();
    for (const int block : {Idx::P, Idx::R, Idx::V}) {
        ad.block<3, 3>(block, block) = manif::skew(xi.segment<3>(Idx::R));
    }
    ad.block<3, 3>(Idx::P, Idx::R) = manif::skew(xi.segment<3>(Idx::P));
    ad.block<3, 3>(Idx::V, Idx::R) = manif::skew(xi.segment<3>(Idx::V));

    Mat9 term = Mat9::Identity(); // (−ad)ᵏ / (k+1)!
    Mat9 sum  = term;
    for (int k = 1; k < kTerms; ++k) {
        term = (term * -ad / (k + 1.0)).eval();
        sum += term;
    }
    return sum;
}

} // namespace

// Basic properties of a covariance: symmetric, positive definite, and never larger than the prior (the update only
// gains information). The prior is diagonal, and the LiDAR says nothing about v, b_g, b_a, g, so P − P_post is positive
// semi-definite up to rounding.
TEST_F(IekfUpdateTest, CovarianceIsSymmetricPositiveDefiniteAndSmallerThanThePrior)
{
    const State      x_prior = displaced(kOffsetTheta, kOffsetPosition);
    const State::Cov P       = prior_covariance();

    const IekfResult result = run(x_prior, P);
    ASSERT_TRUE(result.ok);

    // EXACTLY symmetric (not just up to rounding): the update symmetrizes, and later factorizations rely on it.
    EXPECT_EQ((result.covariance - result.covariance.transpose()).cwiseAbs().maxCoeff(), 0.0);
    const Eigen::SelfAdjointEigenSolver<State::Cov> posterior(result.covariance);
    EXPECT_GT(posterior.eigenvalues().minCoeff(), 0.0);

    const Eigen::SelfAdjointEigenSolver<State::Cov> gain(P - result.covariance);
    const double scale = P.cwiseAbs().maxCoeff();
    EXPECT_GE(gain.eigenvalues().minCoeff(), -1e-12 * scale);

    // And the pose really did gain a lot: the 1 cm scan against a 20 cm prior.
    EXPECT_LT(result.covariance(Idx::P, Idx::P), 1e-2 * P(Idx::P, Idx::P));
    // Blocks the LiDAR cannot see gain nothing. The biases are untouched. The velocity error is written in the body axes, and the
    // update turned them by θ (here ≈ kOffsetTheta), so its covariance becomes σ² J_r(θ) J_r(θ)ᵀ: a second-order change, the
    // factor 1 − (θ_y² + θ_z²)/12 on the first component.
    const double turned = 1.0 - (std::pow(kOffsetTheta.y(), 2) + std::pow(kOffsetTheta.z(), 2)) / 12.0;
    EXPECT_NEAR(result.covariance(Idx::V, Idx::V), turned * P(Idx::V, Idx::V), 1e-8 * P(Idx::V, Idx::V));
    EXPECT_NEAR(result.covariance(Idx::BG, Idx::BG), P(Idx::BG, Idx::BG), 1e-15);
}

// With nothing updated the covariance is the input, untouched: the rejected prior, zero iterations.
TEST_F(IekfUpdateTest, WithoutAnUpdateTheCovarianceIsThePrior)
{
    const State      x_prior = displaced(kOffsetTheta, kOffsetPosition);
    const State::Cov P       = prior_covariance();

    params_.max_iterations = 0;
    EXPECT_TRUE(run(x_prior, P).covariance.isApprox(P, 0.0));

    State::Cov singular = P;
    singular(Idx::V, Idx::V) = 0.0;
    params_.max_iterations   = 4;
    EXPECT_TRUE(run(x_prior, singular).covariance.isApprox(singular, 0.0));
}

// The covariance is T A⁻¹ Tᵀ with T = blkdiag(J_r(s_X), I₉): checked after ONE step big enough for T to differ from the identity by
// ~5e-3, and an independent series of the SE_2(3) J_r (rjacinv or the identity would not pass).
TEST_F(IekfUpdateTest, CovarianceIsTheInformationInverseTransportedByTheRightJacobian)
{
    const State      x_prior = displaced(Eigen::Vector3d(0.006, -0.008, 0.004), Eigen::Vector3d(0.01, -0.01, 0.01));
    const State::Cov P       = prior_covariance();

    params_.max_iterations                       = 1;
    params_.rotation_tolerance_rad               = 0.0; // exactly one step
    params_.position_tolerance_m                 = 0.0;
    params_.linearization.gates.distance_gate_sigmas = 10.0; // keep every match despite the ~5 cm point displacement

    const IekfResult result = run(x_prior, P);
    ASSERT_TRUE(result.ok);
    ASSERT_EQ(result.iterations, 1);
    ASSERT_EQ(result.matches, static_cast<int>(scan_.points.size()));

    // The step that was taken, recomputed with the public pieces (first iteration: x_k = x_prior).
    tiny_lio_core::filter::MeasurementAccumulator acc;
    tiny_lio_core::filter::accumulate_scan_matches(x_prior, I_T_L_, scan_, map_, params_.linearization, acc);
    const auto step = tiny_lio_core::filter::gauss_newton_step(x_prior, P.inverse(), x_prior, acc);
    ASSERT_TRUE(step.ok);
    const Eigen::Vector3d step_rotation = step.step.segment<3>(Idx::R);
    ASSERT_GT(step_rotation.norm(), 5e-3); // premise: a rotation step big enough for T to matter

    State::Cov T = State::Cov::Identity();
    T.block<9, 9>(Idx::P, Idx::P) = right_jacobian_from_series(step.step.head<9>());
    const State::Cov A_inverse    = result.information.inverse();
    const State::Cov expected     = T * A_inverse * T.transpose();

    EXPECT_TRUE(result.information.isApprox(step.information, 1e-12));

    // Compared on the pose block with ITS scale (≈ 1e-8 for the rotation), not the global one (the velocity variance is
    // ≈ 1e-2 and would hide everything).
    const Eigen::Matrix<double, 6, 6> expected_pose  = expected.topLeftCorner<6, 6>();
    const Eigen::Matrix<double, 6, 6> actual_pose    = result.covariance.topLeftCorner<6, 6>();
    const Eigen::Matrix<double, 6, 6> untransported  = A_inverse.topLeftCorner<6, 6>();
    const double                      pose_scale     = expected_pose.cwiseAbs().maxCoeff();
    EXPECT_LT((actual_pose - expected_pose).cwiseAbs().maxCoeff(), 1e-9 * pose_scale);
    EXPECT_LT((result.covariance - expected).cwiseAbs().maxCoeff(), 1e-9 * expected.cwiseAbs().maxCoeff());
    // ... and T is not negligible here: without it the pose block would differ by ~5e-3 of its scale.
    EXPECT_GT((untransported - expected_pose).cwiseAbs().maxCoeff(), 1e-3 * pose_scale);
}

// Statistical consistency (Monte Carlo): with noise that follows the model (range σ_r along the beam, bearing σ_θ across
// it) and a prior that is really drawn from N(x_true, P), the pose error of the update is distributed as the posterior
// covariance says. NEES = eᵀ P_pose⁻¹ e has expectation 6 (the pose has six degrees of freedom).
TEST_F(IekfUpdateTest, CovarianceIsStatisticallyConsistentWithTheActualError)
{
    constexpr int    kTrials        = 400;
    constexpr double kExpectedNees  = 6.0;
    constexpr double kNeesBand      = 1.0; // chi²(6) averaged over 400 trials: std ≈ 0.17; this is ~6σ
    // A prior informative enough that it matters next to the scan, and small enough that nothing leaves the gates.
    constexpr double kSigmaRotationRad = 5e-3;
    constexpr double kSigmaPositionM   = 2e-2;

    State::Cov P = prior_covariance();
    P.block<3, 3>(Idx::R, Idx::R) = std::pow(kSigmaRotationRad, 2) * Eigen::Matrix3d::Identity();
    P.block<3, 3>(Idx::P, Idx::P) = std::pow(kSigmaPositionM, 2) * Eigen::Matrix3d::Identity();

    std::mt19937                     rng(kSeed);
    std::normal_distribution<double> normal(0.0, 1.0);
    const PointCloud                 exact_scan = scan_;

    double nees_sum = 0.0;
    int    counted  = 0;
    for (int trial = 0; trial < kTrials; ++trial) {
        // Noisy scan: p_L + u σ_r n + r σ_θ (g − (g·u) u), the model of point_covariance.
        scan_ = exact_scan;
        for (Point3D& point : scan_.points) {
            const double          range = point.xyz.norm();
            const Eigen::Vector3d u     = point.xyz / range;
            const Eigen::Vector3d g(normal(rng), normal(rng), normal(rng));
            point.xyz += u * (kSensorRangeSigmaM * normal(rng)) + range * kSensorBearingSigmaRad * (g - g.dot(u) * u);
        }

        // Prior drawn around the truth: x_prior = x_true ⊞ ε, ε ~ N(0, P) (diagonal P, so independent components).
        State::Tangent epsilon;
        for (int i = 0; i < State::DOF; ++i) {
            epsilon(i) = std::sqrt(P(i, i)) * normal(rng);
        }
        const State x_prior = x_true_.boxplus(epsilon);

        const IekfResult result = run(x_prior, P);
        ASSERT_TRUE(result.ok);
        if (!result.converged) {
            continue;
        }
        const Eigen::Matrix<double, 6, 1> error = x_true_.boxminus(result.state).head<6>();
        const Eigen::Matrix<double, 6, 6> pose_covariance = result.covariance.topLeftCorner<6, 6>();
        nees_sum += error.dot(pose_covariance.ldlt().solve(error));
        ++counted;
    }

    ASSERT_GT(counted, kTrials * 9 / 10); // nearly all trials converge
    EXPECT_NEAR(nees_sum / counted, kExpectedNees, kNeesBand);
}
