#include <gtest/gtest.h>

#include <cstdlib>

#include "tiny_lio_core/state/state.hpp"

using tiny_lio_core::state::State;

namespace {

constexpr double kTol = 1e-9;

// Random state. Eigen/manif Random() use std::rand, so seeding makes it reproducible.
State random_state()
{
    State s;
    s.R  = manif::SO3d::Random();
    s.p  = Eigen::Vector3d::Random();
    s.v  = Eigen::Vector3d::Random();
    s.bg = Eigen::Vector3d::Random();
    s.ba = Eigen::Vector3d::Random();
    s.g  = Eigen::Vector3d::Random();
    return s;
}

// Component-wise comparison that does not rely on boxminus (it is under test).
void expect_state_near(const State& a, const State& b)
{
    EXPECT_TRUE(a.R.isApprox(b.R, kTol));
    EXPECT_TRUE(a.p.isApprox(b.p, kTol));
    EXPECT_TRUE(a.v.isApprox(b.v, kTol));
    EXPECT_TRUE(a.bg.isApprox(b.bg, kTol));
    EXPECT_TRUE(a.ba.isApprox(b.ba, kTol));
    EXPECT_TRUE(a.g.isApprox(b.g, kTol));
}

} // namespace

class StateTest : public ::testing::Test
{
  protected:
    void SetUp() override { std::srand(42); }
};

// (y ⊞ dx) ⊟ y == dx. Rotation block of dx has norm < pi (Random() is in [-1,1]^3,
// so at most sqrt(3) ~ 1.73), otherwise Log() wraps and we would get a different vector.
TEST_F(StateTest, MinusUndoesPlus)
{
    for (int i = 0; i < 100; ++i) {
        const State          y  = random_state();
        const State::Tangent dx = State::Tangent::Random();

        const State::Tangent dx_back = y.boxplus(dx).boxminus(y);

        EXPECT_TRUE(dx_back.isApprox(dx, kTol));
    }
}

// y ⊞ (x ⊟ y) == x. Compared component-wise, not through boxminus.
TEST_F(StateTest, PlusUndoesMinus)
{
    for (int i = 0; i < 100; ++i) {
        const State x = random_state();
        const State y = random_state();

        expect_state_near(y.boxplus(x.boxminus(y)), x);
    }
}

// x ⊞ 0 == x and x ⊟ x == 0.
TEST_F(StateTest, IdentityElements)
{
    const State x = random_state();

    expect_state_near(x.boxplus(State::Tangent::Zero()), x);
    EXPECT_TRUE(x.boxminus(x).isMuchSmallerThan(1.0, kTol));
}

// The two round trips above also pass for a LEFT perturbation, as long as plus and minus
// are consistent. This test pins the convention to the one in the header: R ⊞ δθ = R·Exp(δθ),
// with an independent reference computed with Eigen's AngleAxis.
TEST_F(StateTest, RotationPerturbationIsRight)
{
    const State y = random_state();

    const Eigen::Vector3d dtheta(0.3, -0.2, 0.5);
    State::Tangent        dx     = State::Tangent::Zero();
    dx.segment<3>(State::Idx::R) = dtheta;

    const Eigen::Matrix3d R_expected
            = y.R.rotation() * Eigen::AngleAxisd(dtheta.norm(), dtheta.normalized()).toRotationMatrix();

    EXPECT_TRUE(y.boxplus(dx).R.rotation().isApprox(R_expected, kTol));
}

// Every block lands in the right slot of the 18-vector, and with the right convention. With δθ = 0, J_l(δθ) = I, so the
// position and velocity errors are only rotated from the body to the world frame: p_new = p + R δρ, v_new = v + R δν.
// Biases and gravity are plain addition.
TEST_F(StateTest, BlocksAreInOrderWithBodyFramePositionAndVelocity)
{
    const State y = random_state();

    State::Tangent dx             = State::Tangent::Zero();
    dx.segment<3>(State::Idx::P)  = Eigen::Vector3d(1, 2, 3);
    dx.segment<3>(State::Idx::V)  = Eigen::Vector3d(4, 5, 6);
    dx.segment<3>(State::Idx::BG) = Eigen::Vector3d(7, 8, 9);
    dx.segment<3>(State::Idx::BA) = Eigen::Vector3d(10, 11, 12);
    dx.segment<3>(State::Idx::G)  = Eigen::Vector3d(13, 14, 15);

    const State           z = y.boxplus(dx);
    const Eigen::Matrix3d R = y.R.rotation(); // body -> world

    EXPECT_TRUE(z.R.isApprox(y.R, kTol)); // zero rotation block: R untouched
    EXPECT_TRUE(z.p.isApprox(y.p + R * Eigen::Vector3d(1, 2, 3), kTol));
    EXPECT_TRUE(z.v.isApprox(y.v + R * Eigen::Vector3d(4, 5, 6), kTol));
    EXPECT_TRUE(z.bg.isApprox(y.bg + Eigen::Vector3d(7, 8, 9), kTol));
    EXPECT_TRUE(z.ba.isApprox(y.ba + Eigen::Vector3d(10, 11, 12), kTol));
    EXPECT_TRUE(z.g.isApprox(y.g + Eigen::Vector3d(13, 14, 15), kTol));
}

// Hand-computed case for the frame of δρ and δν. The IMU has a yaw of +90°, so its x axis (forward) points along world
// y and its y axis (left) along world −x. World +x is therefore on its RIGHT, which is body −y:
//   p moves +1 m along world x    ->  δρ = Rᵀ (1, 0, 0) = (0, −1, 0)
//   v grows +2 m/s along world y  ->  δν = Rᵀ (0, 2, 0) = (2, 0, 0)   (forward)
TEST_F(StateTest, PositionAndVelocityErrorsAreInTheBodyFrame)
{
    State y = random_state();
    y.R     = manif::SO3d(Eigen::Quaterniond(Eigen::AngleAxisd(EIGEN_PI / 2.0, Eigen::Vector3d::UnitZ())));

    State x = y;
    x.p += Eigen::Vector3d(1, 0, 0); // [m],   world frame
    x.v += Eigen::Vector3d(0, 2, 0); // [m/s], world frame

    State::Tangent expected            = State::Tangent::Zero(); // every other block: same value, no error
    expected.segment<3>(State::Idx::P) = Eigen::Vector3d(0, -1, 0);
    expected.segment<3>(State::Idx::V) = Eigen::Vector3d(2, 0, 0);

    EXPECT_TRUE(x.boxminus(y).isApprox(expected, kTol));
}
