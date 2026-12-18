#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "tiny_lio_core/filter/prior_jacobian.hpp"
#include "tiny_lio_core/state/so3_utils.hpp"
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::prior_jacobian;
using tiny_lio_core::state::State;
using tiny_lio_core::state::so3_utils::skew;

namespace {

using Idx = State::Idx;

constexpr double   kTol  = 1e-12;
constexpr unsigned kSeed = 31; // fixed: the tests are deterministic

constexpr double kFiniteDiffStep = 1e-6; // size of the numerical perturbation [rad or unit of the block]
constexpr double kJacobianTol    = 1e-7; // central differences: error ~ step² · third derivative, plus rounding
constexpr double kQuarterPi      = 0.7853981633974483;
constexpr double kHalfPi         = 1.5707963267948966;

// Rotation errors θ_k [rad] between x_k and x_prior: from almost zero to near π, where J_r⁻¹ differs most from I.
constexpr double kAngles[] = {1e-4, 0.1, 0.5, 1.5, 2.5};

State random_state(std::mt19937& rng)
{
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    State                                  state;
    state.R  = manif::SO3d(Eigen::Quaterniond::UnitRandom());
    state.p  = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 10.0;
    state.v  = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng));
    state.bg = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 0.01;
    state.ba = Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 0.1;
    state.g  = Eigen::Vector3d(0.0, 0.0, -9.81) + Eigen::Vector3d(uniform(rng), uniform(rng), uniform(rng)) * 0.01;
    return state;
}

// x_k = x_prior ⊞ δ with a rotation error of `angle_rad` about a random axis and a random error in the other blocks.
State iterate_away_from(const State& x_prior, double angle_rad, std::mt19937& rng)
{
    std::normal_distribution<double>       normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);

    State::Tangent delta;
    delta.setZero();
    const Eigen::Vector3d axis(normal(rng), normal(rng), normal(rng));
    delta.segment<3>(Idx::R) = axis.normalized() * angle_rad;
    for (int i = Idx::P; i < State::DOF; ++i) {
        delta(i) = 0.1 * uniform(rng);
    }
    return x_prior.boxplus(delta);
}

} // namespace

// x_k = x_prior (δ_k = 0): nothing to transport, J = I.
TEST(PriorJacobianTest, IsIdentityWhenTheIterateIsThePrior)
{
    const State::Cov J = prior_jacobian(State::Tangent::Zero());
    EXPECT_TRUE(J.isApprox(State::Cov::Identity(), kTol));
}

// Hand case. A rotation error of π/2 about z. J_r⁻¹(θ a) = I + ½θ[a]× + (1 − (θ/2)cot(θ/2)) [a]×²
// and with θ = π/2: cot(π/4) = 1, [z]× = [[0,-1,0],[1,0,0],[0,0,0]], [z]×² = diag(-1,-1,0):
//   J_r⁻¹ = [[ π/4, -π/4, 0],
//            [ π/4,  π/4, 0],
//            [   0,    0, 1]]
// (the sign of the off-diagonal terms is what distinguishes the right Jacobian from the left one).
TEST(PriorJacobianTest, RotationBlockHandComputedForAQuarterTurnAboutZ)
{
    State::Tangent delta_k = State::Tangent::Zero();
    delta_k(Idx::R + 2)    = kHalfPi;

    const State::Cov J = prior_jacobian(delta_k);

    Eigen::Matrix3d expected;
    // clang-format off
    expected <<  kQuarterPi, -kQuarterPi, 0.0,
                 kQuarterPi,  kQuarterPi, 0.0,
                 0.0,         0.0,        1.0;
    // clang-format on
    const Eigen::Matrix3d J_rotation = J.block<3, 3>(Idx::R, Idx::R);
    EXPECT_TRUE(J_rotation.isApprox(expected, kTol));
}

// J = blkdiag(J_r⁻¹, I₁₅): the rotation block does not mix with the other blocks, and the other blocks are the identity.
TEST(PriorJacobianTest, IsBlockDiagonalWithIdentityForTheVectorBlocks)
{
    std::mt19937 rng(kSeed);
    for (const double angle_rad : kAngles) {
        const State x_prior = random_state(rng);
        const State x_k     = iterate_away_from(x_prior, angle_rad, rng);

        const State::Cov J = prior_jacobian(x_k.boxminus(x_prior));

        const Eigen::MatrixXd rotation_to_others = J.block(Idx::R, Idx::P, 3, State::DOF - Idx::P);
        const Eigen::MatrixXd others_to_rotation = J.block(Idx::P, Idx::R, State::DOF - Idx::P, 3);
        const Eigen::MatrixXd others             = J.block(Idx::P, Idx::P, State::DOF - Idx::P, State::DOF - Idx::P);
        EXPECT_TRUE(rotation_to_others.isZero(0.0)) << "angle = " << angle_rad;
        EXPECT_TRUE(others_to_rotation.isZero(0.0)) << "angle = " << angle_rad;
        EXPECT_TRUE(others.isApprox(Eigen::MatrixXd::Identity(State::DOF - Idx::P, State::DOF - Idx::P), kTol));
    }
}

// The reason J exists: it is the derivative of the prior residual, δ(s) = (x_k ⊞ s) ⊟ x_prior, with respect to s at 0.
// Central finite differences through the REAL boxplus / boxminus, for small and large rotation errors.
TEST(PriorJacobianTest, MatchesFiniteDifferencesOfThePriorResidual)
{
    std::mt19937 rng(kSeed);
    for (const double angle_rad : kAngles) {
        for (int trial = 0; trial < 10; ++trial) {
            const State x_prior = random_state(rng);
            const State x_k     = iterate_away_from(x_prior, angle_rad, rng);

            const State::Cov J = prior_jacobian(x_k.boxminus(x_prior));

            State::Cov numerical;
            for (int i = 0; i < State::DOF; ++i) {
                State::Tangent step = State::Tangent::Zero();
                step(i)             = kFiniteDiffStep;
                const State::Tangent plus  = x_k.boxplus(step).boxminus(x_prior);
                const State::Tangent minus = x_k.boxplus(-step).boxminus(x_prior);
                numerical.col(i)           = (plus - minus) / (2.0 * kFiniteDiffStep);
            }
            EXPECT_LT((J - numerical).cwiseAbs().maxCoeff(), kJacobianTol)
                << "angle = " << angle_rad << ", trial = " << trial;
        }
    }
}

// For a small rotation error J_r⁻¹ ≈ I + ½ [θ]× (error O(θ²)).
TEST(PriorJacobianTest, RotationBlockIsCloseToIdentityPlusHalfSkewForSmallAngles)
{
    constexpr double kSmallAngleRad = 1e-3;
    constexpr double kSecondOrderTol = 1e-6; // the neglected term is ~θ²/12 ≈ 1e-7

    const Eigen::Vector3d theta(0.4, -0.3, 0.8);
    State::Tangent        delta_k = State::Tangent::Zero();
    delta_k.segment<3>(Idx::R)    = theta.normalized() * kSmallAngleRad;

    const State::Cov      J          = prior_jacobian(delta_k);
    const Eigen::Matrix3d J_rotation = J.block<3, 3>(Idx::R, Idx::R);
    const Eigen::Matrix3d approx     = Eigen::Matrix3d::Identity() + 0.5 * skew(delta_k.segment<3>(Idx::R));

    EXPECT_LT((J_rotation - approx).cwiseAbs().maxCoeff(), kSecondOrderTol);
    // ... and the half-skew term is really there (not just the identity).
    EXPECT_GT((J_rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 0.1 * kSmallAngleRad);
}

// Only the rotation block of δ_k enters J: the position, velocity, bias and gravity errors do not.
TEST(PriorJacobianTest, OnlyTheRotationBlockOfDeltaMatters)
{
    State::Tangent only_rotation = State::Tangent::Zero();
    only_rotation.segment<3>(Idx::R) = Eigen::Vector3d(0.3, -0.2, 0.5);

    State::Tangent with_others = only_rotation;
    for (int i = Idx::P; i < State::DOF; ++i) {
        with_others(i) = 1.0 + 0.1 * i;
    }

    EXPECT_TRUE(prior_jacobian(with_others).isApprox(prior_jacobian(only_rotation), kTol));
}

// J_r⁻¹ is NOT symmetric: a rotation vector and its opposite give transposed blocks, J_r⁻¹(−θ) = J_r⁻¹(θ)ᵀ.
// This separates the right Jacobian from a symmetric look-alike and from a wrong sign.
TEST(PriorJacobianTest, OppositeRotationGivesTheTransposedBlock)
{
    State::Tangent delta_k = State::Tangent::Zero();
    delta_k.segment<3>(Idx::R) = Eigen::Vector3d(0.7, -0.4, 0.9);

    const Eigen::Matrix3d plus  = prior_jacobian(delta_k).block<3, 3>(Idx::R, Idx::R);
    const Eigen::Matrix3d minus = prior_jacobian(-delta_k).block<3, 3>(Idx::R, Idx::R);

    EXPECT_TRUE(minus.isApprox(plus.transpose(), kTol));
    EXPECT_FALSE(plus.isApprox(plus.transpose(), 1e-3)); // premise: the block is really asymmetric
}
