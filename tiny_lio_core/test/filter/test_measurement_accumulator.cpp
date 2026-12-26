#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "tiny_lio_core/filter/measurement_accumulator.hpp"

using tiny_lio_core::filter::MeasurementAccumulator;

namespace {

using Row6 = Eigen::Matrix<double, 1, 6>;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

constexpr double   kTol  = 1e-12;
constexpr unsigned kSeed = 23; // fixed: the tests are deterministic

constexpr int    kManyMatches   = 200;  // a realistic scan has hundreds of matches
constexpr double kMinVarianceM2 = 1e-4; // (1 cm)²
constexpr double kMaxVarianceM2 = 1e-2; // (10 cm)²
constexpr double kMaxResidualM  = 0.3;  // a few sigma at most
constexpr double kPsdTol        = 1e-9; // eigenvalues of a PSD matrix may be slightly negative from rounding

struct Match {
    Row6   h;
    double r_m;
    double variance_m2;
};

// Random match: random Jacobian row (the real one is [nᵀR, −nᵀR[u]×], any row is valid for the accumulator),
// residual in ±kMaxResidualM and variance in [kMinVarianceM2, kMaxVarianceM2].
std::vector<Match> random_matches(int count, std::mt19937& rng)
{
    std::uniform_real_distribution<double> entry(-3.0, 3.0);
    std::uniform_real_distribution<double> residual(-kMaxResidualM, kMaxResidualM);
    std::uniform_real_distribution<double> variance(kMinVarianceM2, kMaxVarianceM2);

    std::vector<Match> matches;
    matches.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        Match m;
        for (int c = 0; c < 6; ++c) {
            m.h(c) = entry(rng);
        }
        m.r_m         = residual(rng);
        m.variance_m2 = variance(rng);
        matches.push_back(m);
    }
    return matches;
}

MeasurementAccumulator accumulate(const std::vector<Match>& matches)
{
    MeasurementAccumulator acc;
    for (const Match& m : matches) {
        acc.add(m.h, m.r_m, m.variance_m2);
    }
    return acc;
}

} // namespace

TEST(MeasurementAccumulatorTest, StartsEmpty)
{
    const MeasurementAccumulator acc;
    EXPECT_EQ(acc.count, 0);
    EXPECT_TRUE(acc.information.isZero(0.0));
    EXPECT_TRUE(acc.gradient.isZero(0.0));
}

// One match by hand. h = [1, 2, 0, 0, 0, 3], r = 0.5 m, σ² = 0.25 m²  ->  1/σ² = 4.
//   information = 4 hᵀh : entries 4·h_i·h_j, e.g. (0,0) = 4, (0,1) = 8, (1,1) = 16, (0,5) = 12, (1,5) = 24, (5,5) = 36
//   gradient    = hᵀ z / σ², z = −r = −0.5  ->  −2 h = [-2, -4, 0, 0, 0, -6]
TEST(MeasurementAccumulatorTest, SingleMatchHandComputed)
{
    Row6 h;
    h << 1.0, 2.0, 0.0, 0.0, 0.0, 3.0;

    MeasurementAccumulator acc;
    acc.add(h, 0.5, 0.25);

    // clang-format off
    Mat6 expected_information;
    expected_information <<
         4.0,  8.0, 0.0, 0.0, 0.0, 12.0,
         8.0, 16.0, 0.0, 0.0, 0.0, 24.0,
         0.0,  0.0, 0.0, 0.0, 0.0,  0.0,
         0.0,  0.0, 0.0, 0.0, 0.0,  0.0,
         0.0,  0.0, 0.0, 0.0, 0.0,  0.0,
        12.0, 24.0, 0.0, 0.0, 0.0, 36.0;
    // clang-format on
    Vec6 expected_gradient;
    expected_gradient << -2.0, -4.0, 0.0, 0.0, 0.0, -6.0;

    EXPECT_EQ(acc.count, 1);
    EXPECT_TRUE(acc.information.isApprox(expected_information, kTol));
    EXPECT_TRUE(acc.gradient.isApprox(expected_gradient, kTol));
}

// Two matches add up (the sums are not overwritten): same h twice doubles the single-match result.
TEST(MeasurementAccumulatorTest, MatchesAreSummed)
{
    Row6 h;
    h << 1.0, 2.0, 0.0, 0.0, 0.0, 3.0;

    MeasurementAccumulator once;
    once.add(h, 0.5, 0.25);
    MeasurementAccumulator twice;
    twice.add(h, 0.5, 0.25);
    twice.add(h, 0.5, 0.25);

    EXPECT_EQ(twice.count, 2);
    EXPECT_TRUE(twice.information.isApprox(2.0 * once.information, kTol));
    EXPECT_TRUE(twice.gradient.isApprox(2.0 * once.gradient, kTol));
}

// Weighting: a match with 4x the variance weighs 1/4 as much, in BOTH sums.
TEST(MeasurementAccumulatorTest, WeightIsTheInverseVariance)
{
    Row6 h;
    h << 0.3, -1.0, 2.0, 0.5, 0.0, -0.7;
    constexpr double kVarianceM2 = 0.01;
    constexpr double kFactor     = 4.0;

    MeasurementAccumulator precise;
    precise.add(h, 0.1, kVarianceM2);
    MeasurementAccumulator uncertain;
    uncertain.add(h, 0.1, kFactor * kVarianceM2);

    EXPECT_TRUE(uncertain.information.isApprox(precise.information / kFactor, kTol));
    EXPECT_TRUE(uncertain.gradient.isApprox(precise.gradient / kFactor, kTol));
}

// The sign of the innovation z = −r: a point on the +n side of its plane (r > 0) must produce a correction that
// moves the pose by −r n. Three orthogonal planes (h_p = e_x, e_y, e_z, no rotation): the position block of the
// normal equations is diagonal, and solving it gives δp = −r_k for plane k.
TEST(MeasurementAccumulatorTest, PositivePointResidualPushesThePoseTheOtherWay)
{
    const double residuals_m[3] = {0.10, -0.05, 0.02};
    constexpr double kVarianceM2 = 0.01;

    MeasurementAccumulator acc;
    for (int axis = 0; axis < 3; ++axis) {
        Row6 h = Row6::Zero();
        h(axis)     = 1.0; // ∂r/∂δp = nᵀ R = e_axis (R = I)
        acc.add(h, residuals_m[axis], kVarianceM2);
    }

    const Eigen::Matrix3d information_pp = acc.information.topLeftCorner<3, 3>();
    const Eigen::Vector3d gradient_p     = acc.gradient.head<3>();
    const Eigen::Vector3d delta_p        = information_pp.ldlt().solve(gradient_p);

    EXPECT_NEAR(delta_p(0), -0.10, kTol);
    EXPECT_NEAR(delta_p(1), 0.05, kTol);
    EXPECT_NEAR(delta_p(2), -0.02, kTol);
}

// Reference: the DENSE stacked form with the full N×18 H (zeros in the 12 unused columns) and R = diag(σ²).
// The accumulator must give the top-left 6×6 / first 6 entries of HᵀR⁻¹H and HᵀR⁻¹z, and the rest of the
// dense result must be zero (that is what justifies storing only 6×6).
TEST(MeasurementAccumulatorTest, MatchesTheDenseStackedForm)
{
    std::mt19937             rng(kSeed);
    const std::vector<Match> matches = random_matches(kManyMatches, rng);
    const int                n       = static_cast<int>(matches.size());

    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, 18);
    Eigen::VectorXd z(n);
    Eigen::VectorXd r_inverse_diagonal(n);
    for (int j = 0; j < n; ++j) {
        const Match& m           = matches[static_cast<std::size_t>(j)];
        H.block(j, 0, 1, 6)      = m.h;
        z(j)                     = -m.r_m;
        r_inverse_diagonal(j)    = 1.0 / m.variance_m2;
    }
    const Eigen::MatrixXd dense_information = H.transpose() * r_inverse_diagonal.asDiagonal() * H;
    const Eigen::VectorXd dense_gradient    = H.transpose() * r_inverse_diagonal.asDiagonal() * z;

    const MeasurementAccumulator acc = accumulate(matches);

    const double information_scale = dense_information.cwiseAbs().maxCoeff();
    const double gradient_scale    = dense_gradient.cwiseAbs().maxCoeff();
    EXPECT_EQ(acc.count, n);
    EXPECT_LT((acc.information - dense_information.topLeftCorner<6, 6>()).cwiseAbs().maxCoeff(),
              1e-12 * information_scale);
    EXPECT_LT((acc.gradient - dense_gradient.head<6>()).cwiseAbs().maxCoeff(), 1e-12 * gradient_scale);

    // Everything outside the (δp, δθ) block is exactly zero in the dense result.
    const Eigen::MatrixXd unused_columns = dense_information.topRightCorner(6, 12);
    const Eigen::MatrixXd unused_rows    = dense_information.bottomRows(12);
    const Eigen::VectorXd unused_entries = dense_gradient.tail(12);
    EXPECT_TRUE(unused_columns.isZero(0.0));
    EXPECT_TRUE(unused_rows.isZero(0.0));
    EXPECT_TRUE(unused_entries.isZero(0.0));
}

// End to end linear toy: z_j = h_j δx* exactly (no noise), so the normal equations with NO prior must recover
// δx*, whatever the weights. This checks the sign of z and the pairing of the two sums at once.
TEST(MeasurementAccumulatorTest, NormalEquationsRecoverTheTrueCorrection)
{
    std::mt19937                     rng(kSeed);
    std::vector<Match>               matches = random_matches(kManyMatches, rng);
    std::uniform_real_distribution<> uniform(-0.1, 0.1);
    Vec6                             true_delta;
    for (int c = 0; c < 6; ++c) {
        true_delta(c) = uniform(rng);
    }
    for (Match& m : matches) {
        const double innovation_m = m.h * true_delta; // z = y − h(x̂) = h δx*
        m.r_m                     = -innovation_m;    // the search reports r = −z
    }

    const MeasurementAccumulator acc   = accumulate(matches);
    const Vec6                   delta = acc.information.ldlt().solve(acc.gradient);

    EXPECT_TRUE(delta.isApprox(true_delta, 1e-9));
}

// information is symmetric and PSD (sum of a aᵀ/σ², σ² > 0), for a realistic random scan.
TEST(MeasurementAccumulatorTest, InformationIsSymmetricAndPositiveSemiDefinite)
{
    std::mt19937 rng(kSeed);
    const MeasurementAccumulator acc = accumulate(random_matches(kManyMatches, rng));

    EXPECT_TRUE(acc.information.isApprox(acc.information.transpose(), kTol));

    const Eigen::SelfAdjointEigenSolver<Mat6> solver(acc.information);
    const double                              scale = solver.eigenvalues().cwiseAbs().maxCoeff();
    EXPECT_GE(solver.eigenvalues().minCoeff(), -kPsdTol * scale);
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0); // with 200 generic matches it is even positive definite
}

// With k < 6 generic matches the information has rank k: the unconstrained directions are exactly the ones the
// prior P⁻¹ has to cover (e.g. a single plane constrains one direction only).
TEST(MeasurementAccumulatorTest, RankEqualsTheNumberOfGenericMatches)
{
    constexpr double kRankTol = 1e-9; // relative to the largest eigenvalue

    for (int k = 1; k <= 6; ++k) {
        std::mt19937                 rng(kSeed);
        const MeasurementAccumulator acc = accumulate(random_matches(k, rng));

        const Eigen::SelfAdjointEigenSolver<Mat6> solver(acc.information);
        const double                              largest = solver.eigenvalues().maxCoeff();
        int                                       rank    = 0;
        for (int i = 0; i < 6; ++i) {
            if (solver.eigenvalues()(i) > kRankTol * largest) {
                ++rank;
            }
        }
        EXPECT_EQ(rank, k) << "k = " << k;
    }
}

// The sums do not depend on the order of the matches (up to rounding).
TEST(MeasurementAccumulatorTest, OrderDoesNotMatter)
{
    std::mt19937       rng(kSeed);
    std::vector<Match> matches = random_matches(kManyMatches, rng);

    const MeasurementAccumulator forward = accumulate(matches);
    std::reverse(matches.begin(), matches.end());
    const MeasurementAccumulator backward = accumulate(matches);

    EXPECT_TRUE(forward.information.isApprox(backward.information, 1e-10));
    EXPECT_TRUE(forward.gradient.isApprox(backward.gradient, 1e-10));
    EXPECT_EQ(forward.count, backward.count);
}

// reset() leaves NOTHING behind: the next accumulation equals a fresh one (the IEKF resets before every iterate,
// because the matches are recomputed).
TEST(MeasurementAccumulatorTest, ResetClearsEverything)
{
    std::mt19937 rng(kSeed);

    MeasurementAccumulator acc = accumulate(random_matches(kManyMatches, rng));
    ASSERT_GT(acc.count, 0);
    ASSERT_FALSE(acc.information.isZero(0.0));
    ASSERT_FALSE(acc.gradient.isZero(0.0));

    acc.reset();
    EXPECT_EQ(acc.count, 0);
    EXPECT_TRUE(acc.information.isZero(0.0));
    EXPECT_TRUE(acc.gradient.isZero(0.0));

    // Reuse after reset == fresh object.
    const std::vector<Match>     next  = random_matches(10, rng);
    const MeasurementAccumulator fresh = accumulate(next);
    for (const Match& m : next) {
        acc.add(m.h, m.r_m, m.variance_m2);
    }
    EXPECT_EQ(acc.count, fresh.count);
    EXPECT_TRUE(acc.information.isApprox(fresh.information, kTol));
    EXPECT_TRUE(acc.gradient.isApprox(fresh.gradient, kTol));
}

// A zero residual adds information but no gradient: the match already agrees with the plane.
TEST(MeasurementAccumulatorTest, ZeroResidualGivesNoGradient)
{
    Row6 h;
    h << 0.3, -1.0, 2.0, 0.5, 0.0, -0.7;

    MeasurementAccumulator acc;
    acc.add(h, 0.0, 0.01);

    EXPECT_TRUE(acc.gradient.isZero(0.0));
    EXPECT_FALSE(acc.information.isZero(0.0));
}

// Splitting the matches in two accumulators and merging them gives the sums of a single one (what the threads do).
TEST(MeasurementAccumulatorTest, MergeEqualsAddingAllTheMatchesToOne)
{
    std::mt19937             rng(kSeed);
    const std::vector<Match> matches = random_matches(kManyMatches, rng);

    MeasurementAccumulator all, first, second;
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const Match& match = matches[i];
        all.add(match.h, match.r_m, match.variance_m2);
        (i % 3 == 0 ? first : second).add(match.h, match.r_m, match.variance_m2);
    }
    first.merge(second);

    EXPECT_EQ(first.count, all.count);
    EXPECT_TRUE(first.information.isApprox(all.information, kTol));
    EXPECT_TRUE(first.gradient.isApprox(all.gradient, kTol));
}
