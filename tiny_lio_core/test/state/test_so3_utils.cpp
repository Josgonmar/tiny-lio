#include <gtest/gtest.h>

#include <cstdlib>

#include "tiny_lio_core/state/so3_utils.hpp"

using tiny_lio_core::state::so3_utils::skew;

namespace {

constexpr double kTol = 1e-12;

} // namespace

class So3UtilsTest : public ::testing::Test
{
  protected:
    void SetUp() override { std::srand(42); }
};

// [a]× b == a × b. Eigen's cross() is the independent reference. Random vectors catch a
// transposed matrix (which would give b × a, the opposite sign).
TEST_F(So3UtilsTest, SkewTimesVectorIsCrossProduct)
{
    for (int i = 0; i < 100; ++i) {
        const Eigen::Vector3d a = Eigen::Vector3d::Random();
        const Eigen::Vector3d b = Eigen::Vector3d::Random();

        const Eigen::Vector3d product = skew(a) * b;

        EXPECT_LT((product - a.cross(b)).norm(), kTol);
    }
}

// A skew matrix is antisymmetric: [a]×ᵀ == −[a]×. This also forces a zero diagonal.
TEST_F(So3UtilsTest, SkewIsAntisymmetric)
{
    const Eigen::Vector3d a = Eigen::Vector3d::Random();

    const Eigen::Matrix3d skew_a = skew(a);

    EXPECT_LT((skew_a + skew_a.transpose()).norm(), kTol);
}

// [a]× a == 0 (a × a = 0): the axis of the rotation is in the null space.
TEST_F(So3UtilsTest, SkewAnnihilatesItsOwnVector)
{
    const Eigen::Vector3d a = Eigen::Vector3d::Random();

    EXPECT_LT((skew(a) * a).norm(), kTol);
}
