#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "tiny_lio_core/filter/measurement_model.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::lidar_point_to_world;
using tiny_lio_core::filter::point_plane_jacobian;
using tiny_lio_core::state::State;

namespace {

constexpr double   kTol  = 1e-12;
constexpr unsigned kSeed = 17; // fixed: the tests are deterministic

constexpr double kFiniteDiffStep  = 1e-6; // size of the numerical perturbation [rad or m]
constexpr double kJacobianTol     = 1e-7; // central differences: error ~ step² · third derivative, plus rounding
constexpr double kMaxPointRangeM  = 50.0; // typical LiDAR ranges: the lever arm makes the rotation block large
constexpr double kHalfPi          = 1.5707963267948966;

// Random state: random orientation and position (the other blocks are not used by the model).
State random_state(std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    State                                  state;
    state.R = manif::SO3d(Eigen::Quaterniond::UnitRandom());
    state.p = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 10.0;
    state.v = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng));
    return state;
}

Eigen::Isometry3d random_extrinsics(std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform(-0.3, 0.3);
    Eigen::Isometry3d                      I_T_L = Eigen::Isometry3d::Identity();
    I_T_L.linear()                               = Eigen::Quaterniond::UnitRandom().toRotationMatrix();
    I_T_L.translation()                          = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng));
    return I_T_L;
}

Eigen::Vector3d random_unit_vector(std::mt19937& rng)
{
    std::normal_distribution<double> normal(0.0, 1.0);
    return Eigen::Vector3d(normal(rng), normal(rng), normal(rng)).normalized();
}

Eigen::Vector3d random_point(std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform(-kMaxPointRangeM, kMaxPointRangeM);
    return Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng));
}

// State with only the rotation / position / other block perturbed, through the real boxplus (right
// perturbation on R).
State perturbed(const State& state, const State::Tangent& delta)
{
    return state.boxplus(delta);
}

// r(x) = nᵀ (p_W(x) − c), the residual as a function of the state, with n, c and p_L fixed.
double residual(
        const State&             state,
        const Eigen::Isometry3d& I_T_L,
        const Eigen::Vector3d&   lidar_point,
        const Eigen::Vector3d&   normal,
        const Eigen::Vector3d&   center)
{
    return normal.dot(lidar_point_to_world(state, I_T_L, lidar_point) - center);
}

} // namespace

// What it checks: lidar_point_to_world on cases small enough to do by hand.
//   identity state and extrinsics: p_W = p_L.
//   state R = Rz(90°), p = (1, 2, 3); extrinsics R_IL = Rx(90°), p_IL = (0.1, 0, 0.2); p_L = (0, 1, 0):
//     Rx(90°) (0,1,0) = (0,0,1);  + p_IL -> u = (0.1, 0, 1.2) (the point in the IMU frame);
//     Rz(90°) (x,y,z) = (−y, x, z) -> (0, 0.1, 1.2);  + p -> (1, 2.1, 4.2).
TEST(MeasurementModelTest, LidarPointToWorldHandComputed)
{
    const State             identity_state;
    const Eigen::Isometry3d identity_extrinsics = Eigen::Isometry3d::Identity();
    const Eigen::Vector3d   point(0.3, -0.7, 2.0);
    EXPECT_LT((lidar_point_to_world(identity_state, identity_extrinsics, point) - point).norm(), kTol);

    State state;
    state.R = manif::SO3d(Eigen::Quaterniond(Eigen::AngleAxisd(kHalfPi, Eigen::Vector3d::UnitZ())));
    state.p = Eigen::Vector3d(1.0, 2.0, 3.0);

    Eigen::Isometry3d I_T_L = Eigen::Isometry3d::Identity();
    I_T_L.linear()          = Eigen::AngleAxisd(kHalfPi, Eigen::Vector3d::UnitX()).toRotationMatrix();
    I_T_L.translation()     = Eigen::Vector3d(0.1, 0.0, 0.2);

    const Eigen::Vector3d expected(1.0, 2.1, 4.2);
    EXPECT_LT((lidar_point_to_world(state, I_T_L, Eigen::Vector3d(0.0, 1.0, 0.0)) - expected).norm(), kTol);
}

// What it checks: the Jacobian on hand-computed cases (identity extrinsics, p_L = u = (1, 0, 0)).
//   R = I, n = z:  H_θ = −nᵀ R [u]× = −(0,1,0)... row 3 of [u]× is (0, 1, 0), so H_θ = (0, −1, 0)
//      (rotating about y by δ moves (1,0,0) to z = −δ);   H_p = (0, 0, 1).
//   R = Rz(90°), n = x:  nᵀ R = (0, −1, 0), times [u]× gives (0, 0, 1), so H_θ = (0, 0, −1)
//      (a BODY rotation about z by δ moves u to (1, δ, 0), which the world sees as (−δ, 1, 0): r changes by −δ);
//      H_p = (1, 0, 0).
// The second case has R ≠ I, so it catches a missing or misplaced R in the rotation block.
TEST(MeasurementModelTest, JacobianHandComputed)
{
    const Eigen::Isometry3d identity_extrinsics = Eigen::Isometry3d::Identity();
    const Eigen::Vector3d   point(1.0, 0.0, 0.0);

    const State                       identity_state;
    const Eigen::Matrix<double, 1, 6> h1 =
            point_plane_jacobian(identity_state, identity_extrinsics, point, Eigen::Vector3d::UnitZ());
    EXPECT_NEAR(h1(0), 0.0, kTol);
    EXPECT_NEAR(h1(1), -1.0, kTol);
    EXPECT_NEAR(h1(2), 0.0, kTol);
    EXPECT_NEAR(h1(3), 0.0, kTol);
    EXPECT_NEAR(h1(4), 0.0, kTol);
    EXPECT_NEAR(h1(5), 1.0, kTol);

    State rotated;
    rotated.R = manif::SO3d(Eigen::Quaterniond(Eigen::AngleAxisd(kHalfPi, Eigen::Vector3d::UnitZ())));
    const Eigen::Matrix<double, 1, 6> h2 =
            point_plane_jacobian(rotated, identity_extrinsics, point, Eigen::Vector3d::UnitX());
    EXPECT_NEAR(h2(0), 0.0, kTol);
    EXPECT_NEAR(h2(1), 0.0, kTol);
    EXPECT_NEAR(h2(2), -1.0, kTol);
    EXPECT_NEAR(h2(3), 1.0, kTol);
    EXPECT_NEAR(h2(4), 0.0, kTol);
    EXPECT_NEAR(h2(5), 0.0, kTol);
}

// What it checks: the Jacobian against central finite differences of the real residual, column by column,
// with a random state, a random extrinsic, a random point (up to 50 m, so the rotation block is large) and a
// random plane, for 50 trials. The perturbation goes through State::boxplus (RIGHT perturbation on R, additive on
// p), the same one the filter uses. Validates the sign, where R goes, the extrinsics and the column order.
TEST(MeasurementModelTest, JacobianMatchesFiniteDifferences)
{
    std::mt19937 rng(kSeed);

    for (int trial = 0; trial < 50; ++trial)
    {
        const State             state       = random_state(rng);
        const Eigen::Isometry3d I_T_L       = random_extrinsics(rng);
        const Eigen::Vector3d   lidar_point = random_point(rng);
        const Eigen::Vector3d   normal      = random_unit_vector(rng);
        const Eigen::Vector3d   center      = random_point(rng);

        const Eigen::Matrix<double, 1, 6> analytic = point_plane_jacobian(state, I_T_L, lidar_point, normal);

        for (int column = 0; column < 6; ++column)
        {
            State::Tangent delta = State::Tangent::Zero();
            // Column 0..2 is δθ at State::Idx::R .. , column 3..5 is δp at State::Idx::P ..
            const int index = (column < 3) ? State::Idx::R + column : State::Idx::P + (column - 3);
            delta(index)    = kFiniteDiffStep;

            const double plus  = residual(perturbed(state, delta), I_T_L, lidar_point, normal, center);
            const double minus = residual(perturbed(state, -delta), I_T_L, lidar_point, normal, center);
            const double numeric = (plus - minus) / (2.0 * kFiniteDiffStep);

            // The values are up to ~50, so the tolerance is relative.
            EXPECT_NEAR(analytic(column), numeric, kJacobianTol * (1.0 + std::abs(numeric)))
                    << "trial " << trial << ", column " << column;
        }
    }
}

// What it checks: the residual does not depend on v, b_g, b_a, g: perturbing those blocks leaves r exactly
// unchanged. This is what justifies returning only the (δθ, δp) 1×6 block (the other 12 columns are zero).
TEST(MeasurementModelTest, ResidualDoesNotDependOnTheOtherBlocks)
{
    std::mt19937            rng(kSeed);
    const State             state       = random_state(rng);
    const Eigen::Isometry3d I_T_L       = random_extrinsics(rng);
    const Eigen::Vector3d   lidar_point = random_point(rng);
    const Eigen::Vector3d   normal      = random_unit_vector(rng);
    const Eigen::Vector3d   center      = random_point(rng);

    const double base = residual(state, I_T_L, lidar_point, normal, center);

    for (const int block : {State::Idx::V, State::Idx::BG, State::Idx::BA, State::Idx::G})
        for (int axis = 0; axis < 3; ++axis)
        {
            State::Tangent delta = State::Tangent::Zero();
            delta(block + axis)  = 0.5;
            EXPECT_DOUBLE_EQ(residual(perturbed(state, delta), I_T_L, lidar_point, normal, center), base)
                    << "block " << block << ", axis " << axis;
        }
}

// What it checks: n and −n give r and −r, and H and −H (the sign of the normal is arbitrary; the Jacobian must
// follow the same sign as the residual the match reports).
TEST(MeasurementModelTest, FlippingTheNormalFlipsTheJacobian)
{
    std::mt19937            rng(kSeed);
    const State             state       = random_state(rng);
    const Eigen::Isometry3d I_T_L       = random_extrinsics(rng);
    const Eigen::Vector3d   lidar_point = random_point(rng);
    const Eigen::Vector3d   normal      = random_unit_vector(rng);

    const Eigen::Matrix<double, 1, 6> h  = point_plane_jacobian(state, I_T_L, lidar_point, normal);
    const Eigen::Matrix<double, 1, 6> hf = point_plane_jacobian(state, I_T_L, lidar_point, -normal);
    EXPECT_LT((h + hf).norm(), kTol * (1.0 + h.norm()));
    EXPECT_GT(h.norm(), 0.0); // not trivially zero
}

// What it checks: the structure of the two blocks. The position block is the normal itself, whatever the rotation or
// the extrinsics. The rotation block annihilates u = R_IL p_L + p_IL (the point in the IMU frame): a body rotation
// about the axis u does not move the point, so it cannot change r: H_θ · u = 0.
TEST(MeasurementModelTest, StructureOfTheBlocks)
{
    std::mt19937            rng(kSeed);
    const State             state       = random_state(rng);
    const Eigen::Isometry3d I_T_L       = random_extrinsics(rng);
    const Eigen::Vector3d   lidar_point = random_point(rng);
    const Eigen::Vector3d   normal      = random_unit_vector(rng);

    const Eigen::Matrix<double, 1, 6> h = point_plane_jacobian(state, I_T_L, lidar_point, normal);

    EXPECT_LT((h.rightCols<3>().transpose() - normal).norm(), kTol);

    const Eigen::Vector3d u       = I_T_L * lidar_point;
    const double          along_u = h.leftCols<3>().dot(u); // −nᵀ R [u]× u = −nᵀ R (u × u) = 0
    EXPECT_NEAR(along_u, 0.0, kTol * (1.0 + u.norm() * kMaxPointRangeM));
}
