#include <gtest/gtest.h>
#include <tbb/task_arena.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "tiny_lio_core/filter/measurement_model.hpp"
#include "tiny_lio_core/filter/scan_linearization.hpp"
#include "tiny_lio_core/lidar/point_covariance.hpp"
#include "tiny_lio_core/map/correspondence.hpp"
#include "tiny_lio_core/map/map_point.hpp"
#include "tiny_lio_core/map/octree.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::accumulate_scan_matches;
using tiny_lio_core::filter::LinearizationParams;
using tiny_lio_core::filter::MeasurementAccumulator;
using tiny_lio_core::filter::point_plane_jacobian;
using tiny_lio_core::lidar::Point3D;
using tiny_lio_core::lidar::PointCloud;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::OctoTreeParams;
using tiny_lio_core::map::VoxelMap;
using tiny_lio_core::state::State;

namespace {

using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

constexpr unsigned kSeed = 61; // fixed: the tests are deterministic

constexpr double kMapSigmaM     = 0.01;  // claimed noise of every map point [m] (the points are exactly planar)
constexpr int    kMapPointsPerPlane = 3000; // ≈ 330 per 1 m voxel, below max_points_per_node
constexpr int    kScanPointsPerPlane = 40;
constexpr double kSensorRangeSigmaM  = 0.02;  // σ_r: along the beam [m]
constexpr double kSensorBearingSigmaRad = 0.002; // σ_θ: across the beam [rad]
constexpr double kMinRangeM      = 0.1;
constexpr double kPlaneSizeM     = 3.0;  // each plane is a 3 m × 3 m patch (nine 1 m voxels)
constexpr double kScanMarginM    = 0.2;  // scan points stay this far from the patch border
constexpr double kWallXM         = 3.5;  // wall x = 3.5 (voxels i = 3), normal x
constexpr double kWallYM         = 3.5;  // wall y = 3.5 (voxels j = 3), normal y
constexpr double kFloorZM        = 0.5;  // floor z = 0.5 over [0,3)²: MID-voxel. A plane exactly on a voxel face (z = 0)
                                         // would let rounding (1e-16) of the p_L -> p_W round trip move a point into the
                                         // empty voxel below it.

MapPoint make_point(const Eigen::Vector3d& position)
{
    MapPoint point;
    point.position   = position;
    point.covariance = kMapSigmaM * kMapSigmaM * Eigen::Matrix3d::Identity();
    return point;
}

// `count` random points of the rectangle origin + a·u + b·v, a, b ∈ [0, size). Exactly planar.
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

// A scene: floor (normal z), wall x = 3.5 (normal x) and wall y = 3.5 (normal y), the IMU at a known "true" pose, and a
// scan whose points are the exact LiDAR-frame images of points ON these planes at the true pose. At the true pose
// every residual is therefore zero, and the three normals constrain all six degrees of freedom.
class ScanLinearizationTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        std::mt19937 rng(kSeed);

        // Map.
        std::vector<MapPoint> map_points;
        const auto            add_plane = [&](const Eigen::Vector3d& origin, const Eigen::Vector3d& u, const Eigen::Vector3d& v) {
            const std::vector<MapPoint> patch = make_patch(rng, kMapPointsPerPlane, origin, u, v, kPlaneSizeM);
            map_points.insert(map_points.end(), patch.begin(), patch.end());
        };
        add_plane(Eigen::Vector3d(0.0, 0.0, kFloorZM), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY()); // floor
        add_plane(Eigen::Vector3d(kWallXM, 0.0, 0.0), Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ()); // wall x
        add_plane(Eigen::Vector3d(0.0, kWallYM, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ()); // wall y

        // True pose of the IMU and extrinsics (both with a non-trivial rotation, so a wrong frame cannot go unnoticed).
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

        // Scan: random points on the three planes, seen from the true pose.
        std::uniform_real_distribution<double> uniform(kScanMarginM, kPlaneSizeM - kScanMarginM);
        for (int i = 0; i < kScanPointsPerPlane; ++i) {
            add_scan_point(Eigen::Vector3d(uniform(rng), uniform(rng), kFloorZM));
            add_scan_point(Eigen::Vector3d(kWallXM, uniform(rng), uniform(rng)));
            add_scan_point(Eigen::Vector3d(uniform(rng), kWallYM, uniform(rng)));
        }

        params_.sigmas.range_m     = kSensorRangeSigmaM;
        params_.sigmas.bearing_rad = kSensorBearingSigmaRad;
        params_.min_range_m        = kMinRangeM;
    }

    // p_L such that the point lands on `p_W` at the true pose: p_L = I_T_L⁻¹ R_trueᵀ (p_W − p_true).
    Eigen::Vector3d lidar_point_for(const Eigen::Vector3d& p_W) const
    {
        const Eigen::Matrix3d R_true = x_true_.R.rotation();
        return I_T_L_.inverse() * (R_true.transpose() * (p_W - x_true_.p));
    }

    void add_scan_point(const Eigen::Vector3d& p_W)
    {
        Point3D point;
        point.xyz = lidar_point_for(p_W);
        scan_.points.push_back(point);
    }

    MeasurementAccumulator linearize(const State& x, const PointCloud& scan, const LinearizationParams& params) const
    {
        MeasurementAccumulator acc;
        accumulate_scan_matches(x, I_T_L_, scan, map_, params, acc);
        return acc;
    }

    // x_true ⊞ (δθ, δp): a small pose error, so that all the matches stay in place but the residuals are not zero.
    State displaced(const Eigen::Vector3d& delta_theta, const Eigen::Vector3d& delta_p) const
    {
        State::Tangent delta                    = State::Tangent::Zero();
        delta.segment<3>(State::Idx::R) = delta_theta;
        delta.segment<3>(State::Idx::P) = delta_p;
        return x_true_.boxplus(delta);
    }

    VoxelMap            map_{OctoTreeParams{}};
    State               x_true_;
    Eigen::Isometry3d   I_T_L_;
    PointCloud          scan_;
    LinearizationParams params_;
};

} // namespace

// At the true pose every point lies on its plane: all of them match, the innovations are zero (no gradient) and the
// three orthogonal planes constrain the six degrees of freedom (the information is positive definite).
TEST_F(ScanLinearizationTest, AtTheTruePoseEveryPointMatchesWithZeroInnovation)
{
    constexpr double kGradientTol = 1e-6; // exact data, so only rounding (information entries are ~1e5)

    const MeasurementAccumulator acc = linearize(x_true_, scan_, params_);

    EXPECT_EQ(acc.count, static_cast<int>(scan_.points.size()));
    EXPECT_LT(acc.gradient.cwiseAbs().maxCoeff(), kGradientTol);

    const Eigen::SelfAdjointEigenSolver<Mat6> solver(acc.information);
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
}

// End to end: starting from a pose that is a little off, with exact data, the normal equations of the matches alone
// (no prior) give the correction back: (x_k ⊞ s) ≈ x_true. The weights σ² cancel in a consistent problem, so this checks
// p_W, the matches, the Jacobian h, its normal and the sign of the innovation, all together. It does NOT check σ².
TEST_F(ScanLinearizationTest, TheStepFromAnIterateThatIsOffGoesBackToTheTruePose)
{
    constexpr double kRecoveryTol = 1e-4; // [rad, m]: second order terms of a 5 mm / 3 mrad error at ~5 m range

    const Eigen::Vector3d delta_theta(0.002, -0.003, 0.001); // [rad]
    const Eigen::Vector3d delta_p(0.004, -0.002, 0.003);     // [m]
    const State           x_k = displaced(delta_theta, delta_p);

    const MeasurementAccumulator acc = linearize(x_k, scan_, params_);
    ASSERT_EQ(acc.count, static_cast<int>(scan_.points.size()));
    ASSERT_GT(acc.gradient.norm(), 1.0); // premise: the iterate really is off (not a trivial zero)

    const Vec6 s = acc.information.ldlt().solve(acc.gradient);

    State::Tangent s_full           = State::Tangent::Zero();
    s_full.head<6>()                = s;
    const State::Tangent remaining  = x_k.boxplus(s_full).boxminus(x_true_);
    EXPECT_LT(remaining.head<6>().cwiseAbs().maxCoeff(), kRecoveryTol);
    // ... and it is a real correction, much smaller than the starting error.
    EXPECT_LT(remaining.head<6>().norm(), 0.1 * x_k.boxminus(x_true_).head<6>().norm());
}

// The wiring of one point, checked against the pieces it is made of (each tested on its own): p_W at x_k, Σ_W with
// W_R_L = R_k R_IL, the correspondence, h with p_L and the SAME normal, and the accumulator update. The pose error has a
// rotation, and the sensor noise is anisotropic, so that a wrong rotation in Σ_W changes σ².
TEST_F(ScanLinearizationTest, EachPointContributesWhatItsPiecesGive)
{
    const State x_k = displaced(Eigen::Vector3d(0.003, 0.002, -0.004), Eigen::Vector3d(0.002, -0.003, 0.001));

    for (std::size_t index : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) { // one point of each plane
        PointCloud single;
        single.points.push_back(scan_.points[index]);
        const MeasurementAccumulator acc = linearize(x_k, single, params_);
        ASSERT_EQ(acc.count, 1) << "point " << index;

        // Reference, step by step.
        const Eigen::Vector3d p_L = single.points[0].xyz;
        const Eigen::Vector3d p_W = x_k.R.rotation() * (I_T_L_ * p_L) + x_k.p;
        const Eigen::Matrix3d W_R_L = x_k.R.rotation() * I_T_L_.linear();
        MapPoint              query;
        query.position   = p_W;
        query.covariance = tiny_lio_core::lidar::point_covariance(p_L, params_.sigmas, W_R_L);
        query.sensor_position = x_k.R.rotation() * I_T_L_.translation() + x_k.p;
        const auto match = tiny_lio_core::map::find_correspondence(map_, query, params_.gates);
        ASSERT_TRUE(match.has_value());

        const Eigen::Matrix<double, 1, 6> h = point_plane_jacobian(x_k, I_T_L_, p_L, match->plane_normal);
        const double                      inverse_variance = 1.0 / match->residual.variance_m2;
        const Mat6                        expected_information = h.transpose() * h * inverse_variance;
        const Vec6                        expected_gradient    = h.transpose() * (-match->residual.value_m) * inverse_variance;

        EXPECT_TRUE(acc.information.isApprox(expected_information, 1e-12)) << "point " << index;
        EXPECT_TRUE(acc.gradient.isApprox(expected_gradient, 1e-12)) << "point " << index;
    }
}

// The accumulator is RESET on every call: whatever it held (a previous iterate) is gone, and calling twice gives the
// same result as calling once.
TEST_F(ScanLinearizationTest, ResetsTheAccumulatorOnEveryCall)
{
    const State x_k = displaced(Eigen::Vector3d(0.002, -0.001, 0.003), Eigen::Vector3d(0.003, 0.001, -0.002));
    const MeasurementAccumulator fresh = linearize(x_k, scan_, params_);

    MeasurementAccumulator reused;
    reused.add(Eigen::Matrix<double, 1, 6>::Ones(), 1.0, 0.01); // junk from a "previous iterate"
    accumulate_scan_matches(x_k, I_T_L_, scan_, map_, params_, reused);
    accumulate_scan_matches(x_k, I_T_L_, scan_, map_, params_, reused); // twice

    EXPECT_EQ(reused.count, fresh.count);
    EXPECT_TRUE(reused.information.isApprox(fresh.information, 1e-12));
    EXPECT_TRUE(reused.gradient.isApprox(fresh.gradient, 1e-12));
}

// Invalid and degenerate points are skipped and change nothing: NaN, inf, the sensor origin and a point below the
// minimum range. The result is bit-identical to the one of the clean scan.
TEST_F(ScanLinearizationTest, InvalidAndTooCloseReturnsAreIgnored)
{
    constexpr double kTooCloseM = 0.05; // below kMinRangeM
    const double     nan        = std::numeric_limits<double>::quiet_NaN();
    const double     inf        = std::numeric_limits<double>::infinity();

    const State                  x_k      = displaced(Eigen::Vector3d(0.002, 0.0, 0.0), Eigen::Vector3d(0.0, 0.003, 0.0));
    const MeasurementAccumulator baseline = linearize(x_k, scan_, params_);

    PointCloud dirty = scan_;
    const auto insert_bad = [&](const Eigen::Vector3d& xyz) {
        Point3D bad;
        bad.xyz = xyz;
        dirty.points.insert(dirty.points.begin() + 5, bad); // inside the scan, not only at the end
    };
    insert_bad(Eigen::Vector3d(nan, nan, nan));
    insert_bad(Eigen::Vector3d(nan, 1.0, 2.0));
    insert_bad(Eigen::Vector3d(inf, 0.0, 0.0));
    insert_bad(Eigen::Vector3d::Zero());
    insert_bad(Eigen::Vector3d(kTooCloseM, 0.0, 0.0));

    const MeasurementAccumulator result = linearize(x_k, dirty, params_);

    EXPECT_EQ(result.count, baseline.count);
    EXPECT_TRUE(result.information.isApprox(baseline.information, 1e-12));
    EXPECT_TRUE(result.gradient.isApprox(baseline.gradient, 1e-12));
    EXPECT_TRUE(result.information.allFinite());
    EXPECT_TRUE(result.gradient.allFinite());
}

// min_range_m is honored: with a threshold in the middle of the scan's ranges the closer points are dropped, and the
// result equals the one of a scan that never had them.
TEST_F(ScanLinearizationTest, PointsBelowTheMinimumRangeAreDropped)
{
    // Threshold = median range of the scan, so both sides are populated whatever the geometry.
    std::vector<double> ranges;
    for (const Point3D& point : scan_.points) {
        ranges.push_back(point.xyz.norm());
    }
    std::vector<double> sorted = ranges;
    std::sort(sorted.begin(), sorted.end());
    const double median_range_m = sorted[sorted.size() / 2];

    PointCloud far_only;
    for (const Point3D& point : scan_.points) {
        if (point.xyz.norm() >= median_range_m) {
            far_only.points.push_back(point);
        }
    }
    ASSERT_GT(far_only.points.size(), 0u); // premises: the threshold splits the scan
    ASSERT_LT(far_only.points.size(), scan_.points.size());

    const State x_k = displaced(Eigen::Vector3d(0.002, 0.0, 0.0), Eigen::Vector3d(0.0, 0.003, 0.0));

    LinearizationParams strict = params_;
    strict.min_range_m         = median_range_m;
    const MeasurementAccumulator with_threshold = linearize(x_k, scan_, strict);
    const MeasurementAccumulator reference      = linearize(x_k, far_only, params_);

    EXPECT_EQ(with_threshold.count, reference.count);
    EXPECT_EQ(with_threshold.count, static_cast<int>(far_only.points.size()));
    EXPECT_TRUE(with_threshold.information.isApprox(reference.information, 1e-12));
    EXPECT_TRUE(with_threshold.gradient.isApprox(reference.gradient, 1e-12));
}

// Points that have no plane in the map (far outside it) are skipped: they do not count and do not disturb the sums.
TEST_F(ScanLinearizationTest, PointsWithoutAPlaneAreSkipped)
{
    constexpr double kFarAwayM = 500.0;

    const State                  x_k      = displaced(Eigen::Vector3d(0.0, 0.002, 0.0), Eigen::Vector3d(0.003, 0.0, 0.0));
    const MeasurementAccumulator baseline = linearize(x_k, scan_, params_);

    PointCloud with_outliers = scan_;
    Point3D    outlier;
    outlier.xyz = Eigen::Vector3d(kFarAwayM, 0.0, 0.0);
    with_outliers.points.push_back(outlier);
    outlier.xyz = Eigen::Vector3d(0.0, -kFarAwayM, kFarAwayM);
    with_outliers.points.push_back(outlier);

    const MeasurementAccumulator result = linearize(x_k, with_outliers, params_);

    EXPECT_EQ(result.count, baseline.count);
    EXPECT_TRUE(result.information.isApprox(baseline.information, 1e-12));
    EXPECT_TRUE(result.gradient.isApprox(baseline.gradient, 1e-12));
}

// An outlier far from its plane (30 cm above the floor, inside the same voxel) is rejected by the gates the function
// forwards, and does not disturb the sums. Without the gates it would be matched and ruin the estimate.
TEST_F(ScanLinearizationTest, OutliersFarFromThePlaneAreRejectedByTheGates)
{
    constexpr double kOutlierHeightM = 0.3; // ≫ 3σ of the match (a few cm)

    const State                  x_k      = displaced(Eigen::Vector3d(0.0, 0.002, 0.0), Eigen::Vector3d(0.003, 0.0, 0.0));
    const MeasurementAccumulator baseline = linearize(x_k, scan_, params_);

    PointCloud with_outlier = scan_;
    Point3D    outlier;
    outlier.xyz = lidar_point_for(Eigen::Vector3d(1.5, 1.5, kFloorZM + kOutlierHeightM));
    with_outlier.points.push_back(outlier);

    const MeasurementAccumulator result = linearize(x_k, with_outlier, params_);

    EXPECT_EQ(result.count, baseline.count);
    EXPECT_TRUE(result.information.isApprox(baseline.information, 1e-12));
    EXPECT_TRUE(result.gradient.isApprox(baseline.gradient, 1e-12));
}

// The gate parameters are the ones of `params`: with an absurdly tight distance gate nothing passes (every residual is
// a few mm, and 1e-6 σ is far below).
TEST_F(ScanLinearizationTest, TheGateParametersOfTheCallerAreUsed)
{
    constexpr double kTightSigmas = 1e-6;

    LinearizationParams tight = params_;
    tight.gates.distance_gate_sigmas = kTightSigmas;

    const State x_k = displaced(Eigen::Vector3d(0.002, 0.0, 0.0), Eigen::Vector3d(0.0, 0.003, 0.0));

    EXPECT_GT(linearize(x_k, scan_, params_).count, 0); // premise: with the loose gates it does match
    EXPECT_EQ(linearize(x_k, scan_, tight).count, 0);
}

// An empty scan gives an empty accumulator (and resets a dirty one).
TEST_F(ScanLinearizationTest, EmptyScanGivesAnEmptyAccumulator)
{
    MeasurementAccumulator acc;
    acc.add(Eigen::Matrix<double, 1, 6>::Ones(), 1.0, 0.01);

    accumulate_scan_matches(x_true_, I_T_L_, PointCloud{}, map_, params_, acc);

    EXPECT_EQ(acc.count, 0);
    EXPECT_TRUE(acc.information.isZero(0.0));
    EXPECT_TRUE(acc.gradient.isZero(0.0));
}

// The sums are EXACTLY the same (not only up to rounding) whatever the number of threads: the filter is reproducible.
TEST_F(ScanLinearizationTest, TheResultDoesNotDependOnTheNumberOfThreads)
{
    const State x_k = displaced(Eigen::Vector3d(0.002, 0.0, 0.0), Eigen::Vector3d(0.0, 0.003, 0.0));

    PointCloud big_scan; // many parallel tasks
    for (int copy = 0; copy < 20; ++copy) {
        big_scan.points.insert(big_scan.points.end(), scan_.points.begin(), scan_.points.end());
    }

    const auto linearize_with = [&](int num_threads) {
        tbb::task_arena arena(num_threads);
        return arena.execute([&] { return linearize(x_k, big_scan, params_); });
    };
    const MeasurementAccumulator serial = linearize_with(1);
    ASSERT_GT(serial.count, 0);

    for (const int num_threads : {2, 4, 8}) {
        const MeasurementAccumulator parallel = linearize_with(num_threads);
        EXPECT_EQ(parallel.count, serial.count);
        EXPECT_EQ(parallel.information, serial.information);
        EXPECT_EQ(parallel.gradient, serial.gradient);
    }
}
