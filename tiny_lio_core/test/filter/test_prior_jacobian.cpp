#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "tiny_lio_core/filter/prior_jacobian.hpp"
#include <manif/manif.h>
#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::filter::prior_jacobian;
using tiny_lio_core::state::State;
using manif::skew;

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
    for (int i = 0; i < State::DOF; ++i) {
        delta(i) = 0.1 * uniform(rng);
    }
    const Eigen::Vector3d axis(normal(rng), normal(rng), normal(rng));
    delta.segment<3>(Idx::R) = axis.normalized() * angle_rad; // after the loop: it overwrites the random rotation
    return x_prior.boxplus(delta);
}

// ad(ξ) of SE_2(3) (9×9) in the order (δp, δθ, δv), written by hand: ad(ξ) = [[θ]× [ρ]× 0; 0 [θ]× 0; 0 [ν]× [θ]×].
Eigen::Matrix<double, 9, 9> small_adjoint(const State::Tangent& delta)
{
    Eigen::Matrix<double, 9, 9> ad = Eigen::Matrix<double, 9, 9>::Zero();
    for (const int block : {Idx::P, Idx::R, Idx::V}) {
        ad.block<3, 3>(block, block) = skew(delta.segment<3>(Idx::R));
    }
    ad.block<3, 3>(Idx::P, Idx::R) = skew(delta.segment<3>(Idx::P));
    ad.block<3, 3>(Idx::V, Idx::R) = skew(delta.segment<3>(Idx::V));
    return ad;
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

// The structure of J, block by block. Extended pose: J_r(θ)⁻¹ on the three diagonal blocks, and a coupling with the rotation
// step in the position and velocity rows (a step that only rotates changes δp and δv). Everything else is zero: rotation does
// not depend on the other steps, position and velocity do not mix, and the biases and gravity are the identity.
TEST(PriorJacobianTest, HasTheBlockStructureOfTheExtendedPose)
{
    std::mt19937 rng(kSeed);
    for (const double angle_rad : kAngles) {
        const State x_prior = random_state(rng);
        const State x_k     = iterate_away_from(x_prior, angle_rad, rng);

        const State::Cov J = prior_jacobian(x_k.boxminus(x_prior));
        const auto       block = [&J](int row, int col) -> Eigen::Matrix3d { return J.block<3, 3>(row, col); };

        EXPECT_TRUE(block(Idx::P, Idx::P).isApprox(block(Idx::R, Idx::R), kTol)) << "angle = " << angle_rad;
        EXPECT_TRUE(block(Idx::V, Idx::V).isApprox(block(Idx::R, Idx::R), kTol)) << "angle = " << angle_rad;

        EXPECT_GT(block(Idx::P, Idx::R).norm(), 1e-3) << "angle = " << angle_rad; // the coupling is there
        EXPECT_GT(block(Idx::V, Idx::R).norm(), 1e-3) << "angle = " << angle_rad;

        EXPECT_TRUE(block(Idx::R, Idx::P).isZero(0.0)) << "angle = " << angle_rad;
        EXPECT_TRUE(block(Idx::R, Idx::V).isZero(0.0)) << "angle = " << angle_rad;
        EXPECT_TRUE(block(Idx::P, Idx::V).isZero(0.0)) << "angle = " << angle_rad;
        EXPECT_TRUE(block(Idx::V, Idx::P).isZero(0.0)) << "angle = " << angle_rad;

        constexpr int kPoseDof   = Idx::BG;               // the extended pose: entries 0..8
        constexpr int kVectorDof = State::DOF - kPoseDof; // b_g, b_a, g
        const Eigen::MatrixXd pose_to_vectors = J.topRightCorner(kPoseDof, kVectorDof);
        const Eigen::MatrixXd vectors_to_pose = J.bottomLeftCorner(kVectorDof, kPoseDof);
        const Eigen::MatrixXd vectors         = J.bottomRightCorner(kVectorDof, kVectorDof);
        EXPECT_TRUE(pose_to_vectors.isZero(0.0)) << "angle = " << angle_rad;
        EXPECT_TRUE(vectors_to_pose.isZero(0.0)) << "angle = " << angle_rad;
        EXPECT_TRUE(vectors.isApprox(Eigen::MatrixXd::Identity(kVectorDof, kVectorDof), kTol));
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

// For a small error, J_r(ξ)⁻¹ ≈ I + ½ ad(ξ) (the neglected term is ad²/12), with ad(ξ) written by hand: it checks the sign and
// the place of the coupling blocks independently of manif.
TEST(PriorJacobianTest, ExtendedPoseBlockIsCloseToIdentityPlusHalfAdjointForSmallErrors)
{
    constexpr double kSmallError     = 1e-3; // [rad, m, m/s]
    constexpr double kSecondOrderTol = 1e-6;

    State::Tangent delta_k = State::Tangent::Zero();
    delta_k.segment<3>(Idx::P) = Eigen::Vector3d(-0.6, 0.2, 0.7).normalized() * kSmallError;
    delta_k.segment<3>(Idx::R) = Eigen::Vector3d(0.4, -0.3, 0.8).normalized() * kSmallError;
    delta_k.segment<3>(Idx::V) = Eigen::Vector3d(0.1, 0.9, -0.5).normalized() * kSmallError;

    using Mat9 = Eigen::Matrix<double, 9, 9>;
    const Mat9 J_pose = prior_jacobian(delta_k).block<9, 9>(Idx::P, Idx::P);
    const Mat9 approx = Mat9::Identity() + 0.5 * small_adjoint(delta_k);

    EXPECT_LT((J_pose - approx).cwiseAbs().maxCoeff(), kSecondOrderTol);
    // ... and the half-adjoint term is really there (not just the identity).
    EXPECT_GT((J_pose - Mat9::Identity()).cwiseAbs().maxCoeff(), 0.1 * kSmallError);
}

// Only the extended-pose block of δ_k enters J: the bias and gravity errors do not (they are additive).
TEST(PriorJacobianTest, BiasAndGravityErrorsDoNotMatter)
{
    State::Tangent only_pose = State::Tangent::Zero();
    only_pose.head<9>() << 0.4, 0.1, -0.2, 0.3, -0.2, 0.5, -0.1, 0.6, 0.2;

    State::Tangent with_others = only_pose;
    for (int i = Idx::BG; i < State::DOF; ++i) {
        with_others(i) = 1.0 + 0.1 * i;
    }

    EXPECT_TRUE(prior_jacobian(with_others).isApprox(prior_jacobian(only_pose), kTol));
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
