#include "tiny_lio_core/map/plane_moments.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {

using tiny_lio_core::map::center_moments;
using tiny_lio_core::map::CenteredMoments;
using tiny_lio_core::map::fit_plane;
using tiny_lio_core::map::kMinPointsForPlaneFit;
using tiny_lio_core::map::MapPoint;
using tiny_lio_core::map::pack_symmetric;
using tiny_lio_core::map::PackedSym3;
using tiny_lio_core::map::Plane;
using tiny_lio_core::map::plane_covariance;
using tiny_lio_core::map::PlaneFitParams;
using tiny_lio_core::map::PlaneMoments;
using tiny_lio_core::map::StoredPoint;
using tiny_lio_core::map::to_stored_point;
using tiny_lio_core::map::unpack_symmetric;

constexpr int    kNumPoints   = 200;
constexpr double kRelativeTol = 1e-10; // the sums are exact: only rounding is allowed

// Looser for the plane covariance: Σ_nc adds terms of both signs that nearly cancel, which amplifies the rounding of the
// positions (~1e-14 m at 100 m from the world origin). Measured: up to ~4e-9 for the thinnest patches.
constexpr double kPlaneCovarianceRelativeTol = 1e-8;

// Center of the node, ~100 m from the world origin: the case where sums about the world origin lose precision.
const Eigen::Vector3d kNodeCenter(100.5, -80.5, 3.5);

// Points in a 1 m node, all on one side of its center (so the mean is far from the origin of the sums and every term of
// the shift matters), each one with a different, full covariance.
std::vector<MapPoint> make_points()
{
    std::mt19937                           generator(42);
    std::uniform_real_distribution<double> coordinate_m(0.1, 0.5);
    std::normal_distribution<double>       noise_m(0.0, 0.02);

    std::vector<MapPoint> points(kNumPoints);
    for (MapPoint& point : points) {
        Eigen::Vector3d offset;
        Eigen::Matrix3d factor;
        for (int i = 0; i < 3; ++i) offset(i) = coordinate_m(generator);
        for (int i = 0; i < 9; ++i) factor(i) = noise_m(generator);
        point.position   = kNodeCenter + offset;
        point.covariance = factor * factor.transpose(); // symmetric PSD
    }
    return points;
}

PlaneMoments accumulate(const std::vector<MapPoint>& points)
{
    PlaneMoments moments;
    for (const MapPoint& point : points) {
        moments.add(point.position - kNodeCenter, pack_symmetric(point.covariance));
    }
    return moments;
}

Eigen::Vector3d mean_of(const std::vector<MapPoint>& points)
{
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const MapPoint& point : points) mean += point.position;
    return mean / static_cast<double>(points.size());
}

// ‖actual − expected‖ ≤ relative_tol ‖expected‖
template <typename Matrix>
void expect_close(const Matrix& actual, const Matrix& expected, double relative_tol = kRelativeTol)
{
    EXPECT_LE((actual - expected).norm(), relative_tol * expected.norm())
            << "actual:\n" << actual << "\nexpected:\n" << expected;
}

TEST(PlaneMoments, PackingOrderAndRoundTrip)
{
    Eigen::Matrix3d matrix;
    matrix << 1.0, 4.0, 5.0, //
            4.0, 2.0, 6.0,   //
            5.0, 6.0, 3.0;
    PackedSym3 expected;
    expected << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;

    EXPECT_EQ(pack_symmetric(matrix), expected);
    EXPECT_EQ(unpack_symmetric(expected), matrix);
}

TEST(PlaneMoments, MeanAndScatterMatchDirectLoops)
{
    const std::vector<MapPoint> points = make_points();
    const Eigen::Vector3d       mean   = mean_of(points);

    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for (const MapPoint& point : points) {
        const Eigen::Vector3d q = point.position - mean;
        scatter += q * q.transpose();
    }
    scatter /= static_cast<double>(points.size());

    const PlaneMoments    moments  = accumulate(points);
    const CenteredMoments centered = center_moments(moments);

    EXPECT_EQ(moments.num_points, static_cast<double>(points.size()));
    expect_close<Eigen::Vector3d>(kNodeCenter + centered.mean_offset, mean);
    expect_close(centered.scatter, scatter);
}

TEST(PlaneMoments, CovarianceSumsMatchDirectLoops)
{
    const std::vector<MapPoint> points   = make_points();
    const Eigen::Vector3d       mean     = mean_of(points);
    const PlaneMoments          moments  = accumulate(points);
    const CenteredMoments       centered = center_moments(moments);

    Eigen::Matrix3d sum_cov = Eigen::Matrix3d::Zero(); // Σ C_i
    for (const MapPoint& point : points) sum_cov += point.covariance;
    expect_close(unpack_symmetric(moments.sum_cov), sum_cov);

    for (int x = 0; x < 3; ++x) {
        SCOPED_TRACE("x = " + std::to_string(x));
        Eigen::Matrix3d sum_q_cov = Eigen::Matrix3d::Zero(); // Σ q_x C_i
        for (const MapPoint& point : points) sum_q_cov += (point.position - mean)(x) * point.covariance;
        expect_close(unpack_symmetric(centered.sum_q_cov.row(x)), sum_q_cov);
    }

    // The pairs (x, y) in the packed order, written by hand: the test must not reuse the table of the implementation.
    const int pairs[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
    for (int k = 0; k < 6; ++k) {
        SCOPED_TRACE("pair " + std::to_string(k));
        Eigen::Matrix3d sum_qq_cov = Eigen::Matrix3d::Zero(); // Σ q_x q_y C_i
        for (const MapPoint& point : points) {
            const Eigen::Vector3d q = point.position - mean;
            sum_qq_cov += q(pairs[k][0]) * q(pairs[k][1]) * point.covariance;
        }
        expect_close(unpack_symmetric(centered.sum_qq_cov.row(k)), sum_qq_cov);
    }
}

// One point: it is its own mean, so everything about the mean is zero.
TEST(PlaneMoments, SinglePointHasNoSpread)
{
    const std::vector<MapPoint> points(1, make_points().front());
    const CenteredMoments       centered = center_moments(accumulate(points));

    constexpr double kZeroTol = 1e-15;
    EXPECT_LE(centered.scatter.norm(), kZeroTol);
    EXPECT_LE(centered.sum_q_cov.norm(), kZeroTol);
    EXPECT_LE(centered.sum_qq_cov.norm(), kZeroTol);
}

// A patch of width_m × length_m with Gaussian noise along its normal, inside the node but not at its center.
std::vector<MapPoint> make_patch(double width_m, double length_m, double thickness_sigma_m)
{
    // Tilted about no particular axis, so that every component of n, v_1 and v_2 is far from zero.
    const Eigen::Matrix3d W_R_patch = Eigen::Quaterniond(0.8, 0.3, -0.4, 0.33).normalized().toRotationMatrix();

    std::mt19937                           generator(7);
    std::uniform_real_distribution<double> unit(-0.5, 0.5);
    std::normal_distribution<double>       normal(0.0, 1.0);

    std::vector<MapPoint> points = make_points(); // keeps the covariances, replaces the positions
    for (MapPoint& point : points) {
        const Eigen::Vector3d on_patch(
                width_m * unit(generator), length_m * unit(generator), thickness_sigma_m * normal(generator));
        point.position = kNodeCenter + Eigen::Vector3d(0.2, -0.1, 0.15) + W_R_patch * on_patch;
    }
    return points;
}

// The covariance from the sums must be the one from the points, block by block (they have different units and sizes: an
// error in a small block would be hidden in the norm of the full matrix).
void expect_same_plane_covariance(double width_m, double length_m, double thickness_sigma_m)
{
    const std::vector<MapPoint> points = make_patch(width_m, length_m, thickness_sigma_m);

    // One fit for both versions: the sign of n is arbitrary and Σ_nc follows it.
    const std::optional<Plane> plane = fit_plane(points, PlaneFitParams{1e-2, 1e-4});
    ASSERT_TRUE(plane.has_value());

    const Eigen::Matrix<double, 6, 6> expected = plane_covariance(*plane, points);
    const Eigen::Matrix<double, 6, 6> actual   = plane_covariance(*plane, accumulate(points));

    const char* const names[2] = {"n", "c"};
    for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 2; ++col) {
            SCOPED_TRACE(std::string("block ") + names[row] + names[col]);
            expect_close<Eigen::Matrix3d>(
                    actual.block<3, 3>(3 * row, 3 * col), expected.block<3, 3>(3 * row, 3 * col),
                    kPlaneCovarianceRelativeTol);
        }
    }
}

TEST(PlaneMoments, PlaneCovarianceMatchesPointVersion)
{
    expect_same_plane_covariance(1.0, 0.5, 0.02);
}

// Points on a line: λ_1 − λ_0 is below kMinEigenGapM2, so both versions must apply the same floor.
TEST(PlaneMoments, PlaneCovarianceMatchesPointVersionWithFlooredGap)
{
    expect_same_plane_covariance(1.0, 0.005, 0.001);
}

TEST(PlaneMoments, FitMatchesPointVersion)
{
    const PlaneFitParams params{1e-2, 1e-3};
    struct Patch
    {
        double width_m, length_m, thickness_sigma_m;
        bool   is_plane;
    };
    // One plane, and one rejection per condition of is_plane that these sizes can trigger.
    const Patch patches[] = {
            {1.0, 0.5, 0.02, true},   // a plane
            {1.0, 0.5, 0.2, false},   // too thick along the normal
            {1.0, 0.05, 0.001, false} // too narrow in one in-plane direction
    };
    for (const Patch& patch : patches) {
        SCOPED_TRACE("thickness " + std::to_string(patch.thickness_sigma_m));
        const std::vector<MapPoint> points = make_patch(patch.width_m, patch.length_m, patch.thickness_sigma_m);

        const std::optional<Plane> expected = fit_plane(points, params);
        const std::optional<Plane> actual   = fit_plane(accumulate(points), kNodeCenter, params);
        ASSERT_TRUE(expected.has_value());
        ASSERT_TRUE(actual.has_value());

        EXPECT_EQ(expected->is_plane, patch.is_plane);
        EXPECT_EQ(actual->is_plane, expected->is_plane);
        expect_close(actual->center, expected->center);
        expect_close(actual->eigenvalues, expected->eigenvalues);
        for (int k = 0; k < 3; ++k) { // the sign of each eigenvector is arbitrary
            EXPECT_NEAR(std::abs(actual->eigenvectors.col(k).dot(expected->eigenvectors.col(k))), 1.0, kRelativeTol);
        }
    }
}

TEST(PlaneMoments, FitNeedsEnoughPoints)
{
    const PlaneFitParams  params{1e-2, 1e-3};
    std::vector<MapPoint> points = make_patch(1.0, 0.5, 0.02);

    EXPECT_FALSE(fit_plane(PlaneMoments{}, kNodeCenter, params).has_value());
    points.resize(kMinPointsForPlaneFit - 1);
    EXPECT_FALSE(fit_plane(accumulate(points), kNodeCenter, params).has_value());
}

// ---------------------------------------------------------------- to_stored_point

// Far from the world origin (~2 km), where consecutive floats are ~1.2e-4 m apart: a world position in float cannot meet
// kOffsetTolM, the offset from the center can.
const Eigen::Vector3d kFarNodeCenter(1000.5, -2000.5, 10.5);
constexpr double      kOffsetTolM         = 1e-6;
constexpr double      kSensorPositionTolM = 2e-4; // stored in the world frame: only the float spacing above is allowed

MapPoint make_far_point()
{
    MapPoint point;
    point.position = kFarNodeCenter + Eigen::Vector3d(0.123456, -0.234567, 0.345678);
    point.covariance << 1.0e-4, 4.0e-5, 5.0e-5, //
            4.0e-5, 2.0e-4, 6.0e-5,             //
            5.0e-5, 6.0e-5, 3.0e-4;
    point.sensor_position = Eigen::Vector3d(990.123, -1985.456, 11.789);
    return point;
}

TEST(StoredPoint, OffsetGivesBackThePositionFarFromTheOrigin)
{
    const MapPoint    point  = make_far_point();
    const StoredPoint stored = to_stored_point(point, kFarNodeCenter);

    const Eigen::Vector3d position = kFarNodeCenter + stored.offset_center.cast<double>();
    EXPECT_LE((position - point.position).norm(), kOffsetTolM);
}

TEST(StoredPoint, CovarianceIsPackedInOrder)
{
    const MapPoint    point  = make_far_point();
    const StoredPoint stored = to_stored_point(point, kFarNodeCenter);

    Eigen::Matrix<float, 6, 1> expected; // 00, 11, 22, 01, 02, 12
    expected << 1.0e-4F, 2.0e-4F, 3.0e-4F, 4.0e-5F, 5.0e-5F, 6.0e-5F;
    EXPECT_EQ(stored.packed_cov, expected);
}

TEST(StoredPoint, SensorPositionStaysInTheWorldFrame)
{
    const MapPoint    point  = make_far_point();
    const StoredPoint stored = to_stored_point(point, kFarNodeCenter);

    EXPECT_LE((stored.sensor_position.cast<double>() - point.sensor_position).norm(), kSensorPositionTolM);
}

} // namespace
