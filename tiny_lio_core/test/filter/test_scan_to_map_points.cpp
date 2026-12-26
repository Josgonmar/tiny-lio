#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

#include "tiny_lio_core/filter/measurement_model.hpp"
#include "tiny_lio_core/filter/scan_to_map_points.hpp"
#include "tiny_lio_core/lidar/point_covariance.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::lidar_point_to_world;
using tiny_lio_core::filter::LinearizationParams;
using tiny_lio_core::filter::scan_to_map_points;
using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::state::State;

namespace {

using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat36 = Eigen::Matrix<double, 3, 6>;

constexpr unsigned kSeed = 73;  // fixed: the tests are deterministic

constexpr int    kNumPoints          = 25;
constexpr double kMinPointRangeM     = 1.0;   // random test points are at least this far from the IMU frame origin
constexpr double kPointExtentM       = 20.0;  // random points in the cube [-20, 20]³
constexpr double kSensorRangeSigmaM  = 0.02;  // σ_r [m]
constexpr double kSensorBearingSigmaRad = 0.002; // σ_θ [rad]
constexpr double kMinRangeM          = 0.1;   // skip threshold [m]
constexpr double kPoseSigmaRotRad    = 2e-3;  // scale of the rotation block of the random pose covariance [rad]
constexpr double kPoseSigmaPosM      = 2e-2;  // scale of the position block [m]
constexpr double kFdStep             = 1e-6;  // central finite-difference step [rad, m]
constexpr double kRelTol             = 1e-6;  // relative tolerance of the finite-difference comparisons
constexpr double kExactTol           = 1e-12; // relative tolerance of closed-form comparisons

double max_abs(const Eigen::Matrix3d& m)
{
    return m.cwiseAbs().maxCoeff();
}

// ∂p_W/∂(δp, δθ) (3×6) by central finite differences of p_W(x ⊞ δ), with the library's own boxplus: it checks the
// right-perturbation convention and the column order (δp, δθ) of the 6×6 pose block at the same time.
Mat36 world_point_jacobian_by_fd(const State& x, const Eigen::Isometry3d& I_T_L, const Eigen::Vector3d& p_L)
{
    Mat36 jacobian;
    for (int k = 0; k < 6; ++k) {
        State::Tangent delta = State::Tangent::Zero();
        delta(k)             = kFdStep;  // k = 0..2: δp, k = 3..5: δθ (State::Idx::P = 0, State::Idx::R = 3)
        const Eigen::Vector3d plus  = lidar_point_to_world(x.boxplus(delta), I_T_L, p_L);
        const Eigen::Vector3d minus = lidar_point_to_world(x.boxplus(-delta), I_T_L, p_L);
        jacobian.col(k)             = (plus - minus) / (2.0 * kFdStep);
    }
    return jacobian;
}

Point3D make_point(const Eigen::Vector3d& xyz)
{
    Point3D point;
    point.xyz = xyz;
    return point;
}

class ScanToMapPointsTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        std::mt19937 rng(kSeed);

        // A non-trivial updated pose and extrinsics (rotation AND translation in both), so that a missing R, a missing
        // R_IL or a missing p_IL changes the result.
        x_.R = manif::SO3d(Eigen::Quaterniond(
                Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, -1.0).normalized()) * Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ())));
        x_.p = Eigen::Vector3d(10.0, -4.0, 2.5);

        I_T_L_               = Eigen::Isometry3d::Identity();
        I_T_L_.linear()      = Eigen::AngleAxisd(0.4, Eigen::Vector3d(0.0, 1.0, 1.0).normalized()).toRotationMatrix();
        I_T_L_.translation() = Eigen::Vector3d(0.1, -0.05, 0.2);

        std::uniform_real_distribution<double> uniform(-kPointExtentM, kPointExtentM);
        while (static_cast<int>(scan_.points.size()) < kNumPoints) {
            const Eigen::Vector3d xyz(uniform(rng), uniform(rng), uniform(rng));
            if (xyz.norm() > kMinPointRangeM) {
                scan_.points.push_back(make_point(xyz));
            }
        }

        params_.sigmas.range_m     = kSensorRangeSigmaM;
        params_.sigmas.bearing_rad = kSensorBearingSigmaRad;
        params_.min_range_m        = kMinRangeM;

        // A pose covariance with ALL its blocks non-zero (pp, θθ and the θ–p cross-covariance): D (B Bᵀ/6 + 0.1 I) D.
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        Mat6                                   B;
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                B(r, c) = unit(rng);
            }
        }
        Eigen::Matrix<double, 6, 1> scale;
        scale << kPoseSigmaPosM, kPoseSigmaPosM, kPoseSigmaPosM, kPoseSigmaRotRad, kPoseSigmaRotRad, kPoseSigmaRotRad;
        const Mat6 correlation = B * B.transpose() / 6.0 + 0.1 * Mat6::Identity();
        P_pose_                = scale.asDiagonal() * correlation * scale.asDiagonal();
    }

    std::vector<MapPoint> build(const Mat6& pose_covariance, const LinearizationParams& params) const
    {
        std::vector<MapPoint> out;
        scan_to_map_points(x_, pose_covariance, I_T_L_, scan_, params, out);
        return out;
    }

    LinearizationParams no_sensor_noise() const
    {
        LinearizationParams params = params_;
        params.sigmas.range_m      = 0.0;
        params.sigmas.bearing_rad  = 0.0;
        return params;
    }

    State               x_;
    Eigen::Isometry3d   I_T_L_;
    PointCloud          scan_;
    LinearizationParams params_;
    Mat6                P_pose_;
};

} // namespace

// p_W is the point carried to the world with the UPDATED state, computed here independently of the library:
// R (R_IL p_L + p_IL) + p. The order of the output is the order of the scan.
TEST_F(ScanToMapPointsTest, PositionsAreThePointsInTheWorldFrameInScanOrder)
{
    const std::vector<MapPoint> out = build(P_pose_, params_);

    ASSERT_EQ(out.size(), scan_.points.size());
    const Eigen::Matrix3d R = x_.R.rotation();
    for (std::size_t i = 0; i < out.size(); ++i) {
        const Eigen::Vector3d expected = R * (I_T_L_.linear() * scan_.points[i].xyz + I_T_L_.translation()) + x_.p;
        EXPECT_LT((out[i].position - expected).norm(), kExactTol * (1.0 + expected.norm())) << "point " << i;
    }
}

// With no pose uncertainty the map covariance is the sensor covariance of the ranging model, rotated with
// W_R_L = R R_IL (NOT with R alone: the LiDAR frame is not the IMU frame). Anisotropic noise (σ_r ≠ r σ_θ), so a
// wrong rotation changes the matrix.
TEST_F(ScanToMapPointsTest, WithoutPoseUncertaintyTheCovarianceIsTheSensorCovariance)
{
    const std::vector<MapPoint> out = build(Mat6::Zero(), params_);

    ASSERT_EQ(out.size(), scan_.points.size());
    const Eigen::Matrix3d W_R_L = x_.R.rotation() * I_T_L_.linear();
    for (std::size_t i = 0; i < out.size(); ++i) {
        const Eigen::Matrix3d sensor = tiny_lio_core::lidar::point_covariance(scan_.points[i].xyz, params_.sigmas, W_R_L);
        EXPECT_LT(max_abs(out[i].covariance - sensor), kExactTol * max_abs(sensor)) << "point " << i;
    }
}

// With a perfect sensor the map covariance is only the pose term, and it must be J P Jᵀ with J = ∂p_W/∂(δp, δθ)
// measured by finite differences through State::boxplus (independent of the formula R | −R[u]× and of its sign,
// of the left multiplication by R, and of the column order of the 6×6 block). P_pose has a full θ–p cross block.
TEST_F(ScanToMapPointsTest, PoseTermIsTheFiniteDifferenceJacobianSandwichingThePoseCovariance)
{
    const std::vector<MapPoint> out = build(P_pose_, no_sensor_noise());

    ASSERT_EQ(out.size(), scan_.points.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        const Mat36           J        = world_point_jacobian_by_fd(x_, I_T_L_, scan_.points[i].xyz);
        const Eigen::Matrix3d expected = J * P_pose_ * J.transpose();
        EXPECT_LT(max_abs(out[i].covariance - expected), kRelTol * max_abs(expected)) << "point " << i;
    }
}

// Premise of the test above: the θ–p cross-covariance really contributes (dropping it changes Σ_W by much more than
// the tolerance), so that test can tell a full 6×6 block from a block-diagonal one.
TEST_F(ScanToMapPointsTest, TheCrossCovarianceBetweenRotationAndPositionIsUsed)
{
    Mat6 block_diagonal = P_pose_;
    block_diagonal.topRightCorner<3, 3>().setZero();
    block_diagonal.bottomLeftCorner<3, 3>().setZero();

    const std::vector<MapPoint> full = build(P_pose_, no_sensor_noise());
    const std::vector<MapPoint> diag = build(block_diagonal, no_sensor_noise());

    ASSERT_EQ(full.size(), diag.size());
    for (std::size_t i = 0; i < full.size(); ++i) {
        EXPECT_GT(max_abs(full[i].covariance - diag[i].covariance), 1e-2 * max_abs(full[i].covariance)) << "point " << i;
    }
}

// Hand-computed case, R = Rz(90°), p_L = (1,0,0), extrinsics = identity. The world point is R p_L + p = (0,1,0) + p
// and u = (1,0,0). For P_pose = diag(σθ² I, σp² I):
//
//   G P Gᵀ = σθ² R [u]× [u]×ᵀ Rᵀ + σp² R Rᵀ = σθ² (|u|² I − u_W u_Wᵀ) + σp² I,   u_W = R u = (0,1,0)
//          = σθ² diag(1, 0, 1) + σp² I
//
// i.e. a rotation error moves the point perpendicular to its lever arm (x and z) and not along it (y). Without the
// R in front of [u]× the result would be diag(0,1,1): that is what this case distinguishes.
TEST(ScanToMapPointsHandCase, RotationErrorMovesThePointPerpendicularToTheLeverArm)
{
    constexpr double kSigmaRotRad = 0.01;
    constexpr double kSigmaPosM   = 0.05;

    State x;
    x.R = manif::SO3d(Eigen::Quaterniond(Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ())));
    x.p = Eigen::Vector3d(1.0, 2.0, 3.0);

    Mat6 P = Mat6::Zero();
    P.block<3, 3>(State::Idx::R, State::Idx::R).diagonal().setConstant(kSigmaRotRad * kSigmaRotRad);
    P.block<3, 3>(State::Idx::P, State::Idx::P).diagonal().setConstant(kSigmaPosM * kSigmaPosM);

    PointCloud scan;
    scan.points.push_back(make_point(Eigen::Vector3d(1.0, 0.0, 0.0)));

    LinearizationParams params;  // zero sensor noise
    params.min_range_m = kMinRangeM;

    std::vector<MapPoint> out;
    scan_to_map_points(x, P, Eigen::Isometry3d::Identity(), scan, params, out);

    ASSERT_EQ(out.size(), 1u);
    EXPECT_LT((out[0].position - Eigen::Vector3d(1.0, 3.0, 3.0)).norm(), kExactTol);

    const double          var_rot = kSigmaRotRad * kSigmaRotRad;
    const double          var_pos = kSigmaPosM * kSigmaPosM;
    const Eigen::Vector3d expected_diag(var_rot + var_pos, var_pos, var_rot + var_pos);
    EXPECT_LT((out[0].covariance - expected_diag.asDiagonal().toDenseMatrix()).cwiseAbs().maxCoeff(), kExactTol);
}

// Two closed forms for any point and any R, p, extrinsics (u = I_T_L p_L, the lever arm):
//   rotation-only uncertainty σθ² I:  tr(Σ_W) = 2 σθ² |u|²   (the error grows with the SQUARE of the lever arm: far
//                                                              points are placed less accurately than near ones)
//   position-only uncertainty σp² I:  Σ_W = σp² I             (a translation error moves every point the same)
TEST_F(ScanToMapPointsTest, RotationUncertaintyGrowsWithTheLeverArmAndPositionUncertaintyDoesNot)
{
    constexpr double kSigmaRotRad = 0.003;
    constexpr double kSigmaPosM   = 0.04;

    Mat6 P_rot = Mat6::Zero();
    P_rot.block<3, 3>(State::Idx::R, State::Idx::R).diagonal().setConstant(kSigmaRotRad * kSigmaRotRad);
    Mat6 P_pos = Mat6::Zero();
    P_pos.block<3, 3>(State::Idx::P, State::Idx::P).diagonal().setConstant(kSigmaPosM * kSigmaPosM);

    const std::vector<MapPoint> rot = build(P_rot, no_sensor_noise());
    const std::vector<MapPoint> pos = build(P_pos, no_sensor_noise());

    ASSERT_EQ(rot.size(), scan_.points.size());
    ASSERT_EQ(pos.size(), scan_.points.size());
    for (std::size_t i = 0; i < rot.size(); ++i) {
        const Eigen::Vector3d u        = I_T_L_ * scan_.points[i].xyz;
        const double          expected = 2.0 * kSigmaRotRad * kSigmaRotRad * u.squaredNorm();
        EXPECT_NEAR(rot[i].covariance.trace(), expected, kExactTol * expected) << "point " << i;

        const Eigen::Matrix3d expected_pos = kSigmaPosM * kSigmaPosM * Eigen::Matrix3d::Identity();
        EXPECT_LT(max_abs(pos[i].covariance - expected_pos), kExactTol * kSigmaPosM * kSigmaPosM) << "point " << i;
    }
}

// The sum of the sensor term and the pose term: the full covariance equals the two separate results added. (Each term
// is checked on its own above; this checks that none of them is lost or counted twice when they are combined.)
TEST_F(ScanToMapPointsTest, TheCovarianceIsTheSensorTermPlusThePoseTerm)
{
    const std::vector<MapPoint> total  = build(P_pose_, params_);
    const std::vector<MapPoint> sensor = build(Mat6::Zero(), params_);
    const std::vector<MapPoint> pose   = build(P_pose_, no_sensor_noise());

    ASSERT_EQ(total.size(), sensor.size());
    ASSERT_EQ(total.size(), pose.size());
    for (std::size_t i = 0; i < total.size(); ++i) {
        const Eigen::Matrix3d sum = sensor[i].covariance + pose[i].covariance;
        EXPECT_LT(max_abs(total[i].covariance - sum), kExactTol * max_abs(sum)) << "point " << i;
    }
}

// Σ_W is what the map's plane fit will treat as a covariance: exactly symmetric (no rounding asymmetry) and positive
// definite (sensor part PD for σ > 0, pose part PSD).
TEST_F(ScanToMapPointsTest, CovariancesAreExactlySymmetricAndPositiveDefinite)
{
    const std::vector<MapPoint> out = build(P_pose_, params_);

    ASSERT_EQ(out.size(), scan_.points.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_EQ(max_abs(out[i].covariance - out[i].covariance.transpose()), 0.0) << "point " << i;

        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(out[i].covariance);
        EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0) << "point " << i;
    }
}

// With a rank-deficient P_pose the pose term is only PSD, not PD: G P Gᵀ is still PSD (the argument from L Lᵀ does not
// need P PD), with no negative eigenvalue beyond rounding, and its rank is the rank of P_pose.
TEST_F(ScanToMapPointsTest, PoseTermWithASingularPoseCovarianceIsPositiveSemiDefinite)
{
    // Only the rotation about the third body axis is uncertain: rank 1, a single direction of motion per point.
    Mat6 P = Mat6::Zero();
    P(State::Idx::R + 2, State::Idx::R + 2) = kPoseSigmaRotRad * kPoseSigmaRotRad;

    const std::vector<MapPoint> out = build(P, no_sensor_noise());

    ASSERT_EQ(out.size(), scan_.points.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(out[i].covariance);
        EXPECT_GE(solver.eigenvalues().minCoeff(), -kExactTol * max_abs(out[i].covariance)) << "point " << i;
        // rank 1: the other two eigenvalues vanish (only one direction of motion).
        EXPECT_LT(solver.eigenvalues()(1), 1e-9 * solver.eigenvalues()(2)) << "point " << i;
    }
}

// The same skip rule as the linearization: non-finite points and points closer than min_range_m are not inserted (the map
// must not hold points that the filter never used); the valid ones keep their order and their own values.
TEST_F(ScanToMapPointsTest, SkipsNonFinitePointsAndPointsTooCloseToTheSensor)
{
    constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    constexpr double kInf = std::numeric_limits<double>::infinity();

    PointCloud scan;
    scan.points.push_back(scan_.points[0]);                                  // valid
    scan.points.push_back(make_point(Eigen::Vector3d(kNaN, 1.0, 1.0)));      // NaN
    scan.points.push_back(scan_.points[1]);                                  // valid
    scan.points.push_back(make_point(Eigen::Vector3d(0.05, 0.0, 0.0)));      // closer than min_range_m
    scan.points.push_back(make_point(Eigen::Vector3d(1.0, kInf, 1.0)));      // inf
    scan.points.push_back(make_point(Eigen::Vector3d::Zero()));              // at the sensor
    scan.points.push_back(scan_.points[2]);                                  // valid

    std::vector<MapPoint> out;
    scan_to_map_points(x_, P_pose_, I_T_L_, scan, params_, out);

    ASSERT_EQ(out.size(), 3u);
    for (std::size_t k = 0; k < 3; ++k) {
        const Eigen::Vector3d expected = lidar_point_to_world(x_, I_T_L_, scan_.points[k].xyz);
        EXPECT_LT((out[k].position - expected).norm(), kExactTol * (1.0 + expected.norm())) << "output " << k;
        EXPECT_TRUE(out[k].covariance.allFinite()) << "output " << k;
    }
}

// The min range is the one of the parameters (not a constant of the function).
TEST_F(ScanToMapPointsTest, TheMinimumRangeOfTheCallerIsUsed)
{
    PointCloud scan;
    scan.points.push_back(make_point(Eigen::Vector3d(0.5, 0.0, 0.0)));
    scan.points.push_back(make_point(Eigen::Vector3d(0.0, 2.0, 0.0)));

    LinearizationParams params = params_;
    std::vector<MapPoint> out;

    params.min_range_m = 0.1;
    scan_to_map_points(x_, P_pose_, I_T_L_, scan, params, out);
    EXPECT_EQ(out.size(), 2u);

    params.min_range_m = 1.0;  // now the 0.5 m point is too close
    scan_to_map_points(x_, P_pose_, I_T_L_, scan, params, out);
    EXPECT_EQ(out.size(), 1u);
}

// The output is replaced, not appended to, and a vector that is already big enough is reused without reallocating
// (the caller keeps one vector for the whole run).
TEST_F(ScanToMapPointsTest, TheOutputIsClearedAndItsStorageIsReused)
{
    std::vector<MapPoint> out(1000);  // leftovers from a previous scan, and a big capacity
    const MapPoint* const storage = out.data();

    scan_to_map_points(x_, P_pose_, I_T_L_, scan_, params_, out);

    EXPECT_EQ(out.size(), scan_.points.size());  // not 1000 + n
    EXPECT_EQ(out.data(), storage);              // no reallocation: capacity was enough
    EXPECT_GE(out.capacity(), scan_.points.size());
}

TEST_F(ScanToMapPointsTest, AnEmptyScanGivesAnEmptyOutput)
{
    std::vector<MapPoint> out(5);
    const PointCloud      empty;

    scan_to_map_points(x_, P_pose_, I_T_L_, empty, params_, out);

    EXPECT_TRUE(out.empty());
}

// Every point carries the origin of the LiDAR in the world: R p_IL + p.
TEST_F(ScanToMapPointsTest, EveryPointCarriesTheLidarPosition)
{
    std::vector<MapPoint> out;
    scan_to_map_points(x_, P_pose_, I_T_L_, scan_, params_, out);

    const Eigen::Vector3d expected = x_.R.rotation() * I_T_L_.translation() + x_.p;
    ASSERT_FALSE(out.empty());
    for (const MapPoint& point : out) {
        EXPECT_LT((point.sensor_position - expected).norm(), kExactTol * (1.0 + expected.norm()));
    }
}
