#include <gtest/gtest.h>
#include "statcpp/special_functions.hpp"
#include "statcpp/continuous_distributions.hpp"
#include "statcpp/discrete_distributions.hpp"
#include <cmath>
#include <limits>

// ============================================================================
// Gamma Function Tests
// ============================================================================

/**
 * @brief Tests log-gamma function for positive integers
 * @test Verifies that lgamma produces correct values for positive integer arguments
 */
TEST(LgammaTest, PositiveIntegers) {
    // lgamma(n) = log((n-1)!)
    EXPECT_NEAR(statcpp::lgamma(1.0), 0.0, 1e-10);           // log(0!) = 0
    EXPECT_NEAR(statcpp::lgamma(2.0), 0.0, 1e-10);           // log(1!) = 0
    EXPECT_NEAR(statcpp::lgamma(3.0), std::log(2.0), 1e-10); // log(2!) = log(2)
    EXPECT_NEAR(statcpp::lgamma(4.0), std::log(6.0), 1e-10); // log(3!) = log(6)
    EXPECT_NEAR(statcpp::lgamma(5.0), std::log(24.0), 1e-10); // log(4!) = log(24)
}

/**
 * @brief Tests log-gamma function for half-integer values
 * @test Verifies that lgamma produces correct values for half-integer arguments
 */
TEST(LgammaTest, HalfIntegers) {
    // Γ(1/2) = √π
    EXPECT_NEAR(statcpp::lgamma(0.5), std::log(std::sqrt(statcpp::pi)), 1e-10);
    // Γ(3/2) = √π/2
    EXPECT_NEAR(statcpp::lgamma(1.5), std::log(std::sqrt(statcpp::pi) / 2.0), 1e-10);
}

/**
 * @brief Tests gamma function for positive integers
 * @test Verifies that tgamma produces correct factorial values for positive integer arguments
 */
TEST(TgammaTest, PositiveIntegers) {
    EXPECT_NEAR(statcpp::tgamma(1.0), 1.0, 1e-10);
    EXPECT_NEAR(statcpp::tgamma(2.0), 1.0, 1e-10);
    EXPECT_NEAR(statcpp::tgamma(3.0), 2.0, 1e-10);
    EXPECT_NEAR(statcpp::tgamma(4.0), 6.0, 1e-10);
    EXPECT_NEAR(statcpp::tgamma(5.0), 24.0, 1e-10);
}

/**
 * @brief Tests gamma function for half-integer values
 * @test Verifies that tgamma produces correct values for half-integer arguments
 */
TEST(TgammaTest, HalfIntegers) {
    EXPECT_NEAR(statcpp::tgamma(0.5), std::sqrt(statcpp::pi), 1e-10);
}

/**
 * @brief Tests gamma function error handling for invalid arguments
 * @test Verifies that gamma functions throw std::domain_error for non-positive integer arguments
 */
TEST(GammaTest, ThrowsOnNonPositiveInteger) {
    EXPECT_THROW(statcpp::lgamma(0.0), std::domain_error);
    EXPECT_THROW(statcpp::lgamma(-1.0), std::domain_error);
    EXPECT_THROW(statcpp::tgamma(0.0), std::domain_error);
    EXPECT_THROW(statcpp::tgamma(-2.0), std::domain_error);
}

// ============================================================================
// Beta Function Tests
// ============================================================================

/**
 * @brief Tests beta function for basic values
 * @test Verifies that beta function produces correct values for known argument pairs
 */
TEST(BetaTest, BasicValues) {
    // B(a, b) = Γ(a)Γ(b) / Γ(a+b)
    EXPECT_NEAR(statcpp::beta(1.0, 1.0), 1.0, 1e-10);
    EXPECT_NEAR(statcpp::beta(2.0, 2.0), 1.0/6.0, 1e-10);
    EXPECT_NEAR(statcpp::beta(1.0, 2.0), 0.5, 1e-10);
    EXPECT_NEAR(statcpp::beta(3.0, 2.0), 1.0/12.0, 1e-10);
}

/**
 * @brief Tests beta function symmetry property
 * @test Verifies that beta function is symmetric, i.e., B(a,b) = B(b,a)
 */
TEST(BetaTest, Symmetry) {
    EXPECT_NEAR(statcpp::beta(2.0, 3.0), statcpp::beta(3.0, 2.0), 1e-10);
    EXPECT_NEAR(statcpp::beta(0.5, 1.5), statcpp::beta(1.5, 0.5), 1e-10);
}

/**
 * @brief Tests beta function error handling for invalid arguments
 * @test Verifies that beta function throws std::domain_error for non-positive arguments
 */
TEST(BetaTest, ThrowsOnInvalidInput) {
    EXPECT_THROW(statcpp::beta(0.0, 1.0), std::domain_error);
    EXPECT_THROW(statcpp::beta(1.0, 0.0), std::domain_error);
    EXPECT_THROW(statcpp::beta(-1.0, 1.0), std::domain_error);
}

// ============================================================================
// Incomplete Beta Function Tests
// ============================================================================

/**
 * @brief Tests incomplete beta function at boundary values
 * @test Verifies that incomplete beta function returns 0 at x=0 and 1 at x=1
 */
TEST(BetaincTest, BoundaryValues) {
    EXPECT_DOUBLE_EQ(statcpp::betainc(2.0, 3.0, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::betainc(2.0, 3.0, 1.0), 1.0);
}

/**
 * @brief Tests incomplete beta function symmetry relation
 * @test Verifies that I_x(a,b) = 1 - I_{1-x}(b,a)
 */
TEST(BetaincTest, SymmetryRelation) {
    // I_x(a, b) = 1 - I_{1-x}(b, a)
    double a = 2.0, b = 3.0, x = 0.3;
    EXPECT_NEAR(statcpp::betainc(a, b, x), 1.0 - statcpp::betainc(b, a, 1.0 - x), 1e-10);
}

/**
 * @brief Tests incomplete beta function for known values
 * @test Verifies that I_x(1,1) = x for uniform distribution
 */
TEST(BetaincTest, KnownValues) {
    // For a=b=1, I_x(1,1) = x (uniform distribution)
    EXPECT_NEAR(statcpp::betainc(1.0, 1.0, 0.5), 0.5, 1e-10);
    EXPECT_NEAR(statcpp::betainc(1.0, 1.0, 0.3), 0.3, 1e-10);
}

/**
 * @brief Tests inverse incomplete beta function
 * @test Verifies that betaincinv is the inverse of betainc
 */
TEST(BetaincinvTest, InverseProperty) {
    double a = 2.0, b = 3.0;
    double p = 0.4;
    double x = statcpp::betaincinv(a, b, p);
    EXPECT_NEAR(statcpp::betainc(a, b, x), p, 1e-8);
}

/**
 * @brief Tests betaincinv to full relative precision over a range of shapes (v0.7.0, R17)
 * @test Round trip I_x(a, b) = p for small and large shapes and tail probabilities. Before
 *       v0.7.0 the inversion stopped on an absolute tolerance of 1e-10, so a probability
 *       of 1e-20 was returned as anything below about 1e-10.
 */
TEST(BetaincinvV070Test, RelativeRoundTrip) {
    const double shapes[] = {0.1, 0.5, 2.0, 30.0};
    const double probs[] = {1e-20, 1e-6, 0.01, 0.3};
    for (double a : shapes) {
        for (double b : shapes) {
            for (double p : probs) {
                const double x = statcpp::betaincinv(a, b, p);
                ASSERT_GT(x, 0.0) << "a=" << a << " b=" << b << " p=" << p;
                EXPECT_NEAR(statcpp::betainc(a, b, x) / p, 1.0, 1e-11)
                    << "a=" << a << " b=" << b << " p=" << p;
            }
        }
    }
}

/**
 * @brief Tests the reflection I_x(a, b) = 1 - I_{1-x}(b, a) of the inverse (v0.7.0, R17)
 * @test betaincinv(a, b, p) + betaincinv(b, a, 1 - p) = 1, in the upper tail included.
 */
TEST(BetaincinvV070Test, Reflection) {
    const double cases[][3] = {{2.0, 0.1, 0.99}, {0.5, 3.0, 0.2}, {5.0, 5.0, 0.999}};
    for (const auto& c : cases) {
        const double sum = statcpp::betaincinv(c[0], c[1], c[2]) + statcpp::betaincinv(c[1], c[0], 1.0 - c[2]);
        EXPECT_NEAR(sum, 1.0, 1e-14);
    }
}

/**
 * @brief Tests that a quantile below the smallest positive double is returned as 0 (v0.7.0, R17)
 * @test With a = 0.001 the quantile of 1e-10 is about (1e-10)^1000, which underflows.
 */
TEST(BetaincinvV070Test, UnderflowReturnsZero) {
    EXPECT_EQ(statcpp::betaincinv(0.001, 1.0, 1e-10), 0.0);
}

/**
 * @brief Tests that a NaN argument gives NaN (v0.7.0, R17)
 * @test R's qbeta() returns NaN; the bracketed iteration must not be entered.
 */
TEST(BetaincinvV070Test, NaNArgument) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::betaincinv(nan, 2.0, 0.5)));
    EXPECT_TRUE(std::isnan(statcpp::betaincinv(2.0, nan, 0.5)));
    EXPECT_TRUE(std::isnan(statcpp::betaincinv(2.0, 2.0, nan)));
}

// ============================================================================
// Error Function Tests
// ============================================================================

/**
 * @brief Tests error function for known values
 * @test Verifies that error function produces correct values for known arguments
 */
TEST(ErfTest, KnownValues) {
    EXPECT_NEAR(statcpp::erf(0.0), 0.0, 1e-8);
    EXPECT_NEAR(statcpp::erf(1.0), 0.8427007929, 1e-5);
    EXPECT_NEAR(statcpp::erf(2.0), 0.9953222650, 1e-5);
}

/**
 * @brief Tests error function symmetry property
 * @test Verifies that erf(-x) = -erf(x)
 */
TEST(ErfTest, Symmetry) {
    EXPECT_NEAR(statcpp::erf(-1.0), -statcpp::erf(1.0), 1e-10);
    EXPECT_NEAR(statcpp::erf(-0.5), -statcpp::erf(0.5), 1e-10);
}

/**
 * @brief Tests complementary error function relation to erf
 * @test Verifies that erfc(x) = 1 - erf(x)
 */
TEST(ErfcTest, ComplementRelation) {
    EXPECT_NEAR(statcpp::erfc(1.0), 1.0 - statcpp::erf(1.0), 1e-10);
    EXPECT_NEAR(statcpp::erfc(0.5), 1.0 - statcpp::erf(0.5), 1e-10);
}

// ============================================================================
// Normal CDF and Quantile Tests
// ============================================================================

/**
 * @brief Tests normal cumulative distribution function for standard values
 * @test Verifies that normal CDF produces correct probabilities for known z-scores
 */
TEST(NormCdfTest, StandardValues) {
    EXPECT_NEAR(statcpp::norm_cdf(0.0), 0.5, 1e-8);
    EXPECT_NEAR(statcpp::norm_cdf(1.0), 0.8413447, 1e-5);
    EXPECT_NEAR(statcpp::norm_cdf(-1.0), 0.1586553, 1e-5);
    EXPECT_NEAR(statcpp::norm_cdf(1.96), 0.975, 1e-3);
}

/**
 * @brief Tests normal quantile function for standard values
 * @test Verifies that normal quantile produces correct z-scores for known probabilities
 */
TEST(NormQuantileTest, StandardValues) {
    EXPECT_NEAR(statcpp::norm_quantile(0.5), 0.0, 1e-10);
    EXPECT_NEAR(statcpp::norm_quantile(0.975), 1.96, 1e-2);
    EXPECT_NEAR(statcpp::norm_quantile(0.025), -1.96, 1e-2);
}

/**
 * @brief Tests that normal quantile is inverse of normal CDF
 * @test Verifies that norm_quantile is the inverse function of norm_cdf
 */
TEST(NormQuantileTest, InverseProperty) {
    double p = 0.7;
    double x = statcpp::norm_quantile(p);
    EXPECT_NEAR(statcpp::norm_cdf(x), p, 1e-6);
}

/**
 * @brief Tests normal quantile function at extreme probability values
 * @test Verifies that normal quantile returns infinity at p=0 and p=1
 */
TEST(NormQuantileTest, ExtremeValues) {
    EXPECT_EQ(statcpp::norm_quantile(0.0), -std::numeric_limits<double>::infinity());
    EXPECT_EQ(statcpp::norm_quantile(1.0), std::numeric_limits<double>::infinity());
}

// ============================================================================
// Incomplete Gamma Function Tests
// ============================================================================

/**
 * @brief Tests lower incomplete gamma function at boundary values
 * @test Verifies that lower incomplete gamma function returns 0 at x=0
 */
TEST(GammaincLowerTest, BoundaryValues) {
    EXPECT_DOUBLE_EQ(statcpp::gammainc_lower(2.0, 0.0), 0.0);
}

/**
 * @brief Tests lower incomplete gamma function for known values
 * @test Verifies that P(1,x) = 1 - e^(-x) for integer shape parameter
 */
TEST(GammaincLowerTest, KnownValues) {
    // For integer a, P(a, x) has known closed forms
    // P(1, x) = 1 - e^(-x)
    EXPECT_NEAR(statcpp::gammainc_lower(1.0, 1.0), 1.0 - std::exp(-1.0), 1e-10);
    EXPECT_NEAR(statcpp::gammainc_lower(1.0, 2.0), 1.0 - std::exp(-2.0), 1e-10);
}

/**
 * @brief Tests complement relation between lower and upper incomplete gamma
 * @test Verifies that P(a,x) + Q(a,x) = 1
 */
TEST(GammaincLowerTest, ComplementRelation) {
    double a = 2.0, x = 1.5;
    EXPECT_NEAR(statcpp::gammainc_lower(a, x) + statcpp::gammainc_upper(a, x), 1.0, 1e-10);
}

/**
 * @brief Tests the upper incomplete gamma function far in the tail (v0.7.0, R18)
 * @test Q(1, x) = e^(-x) and Q(2, x) = e^(-x) (1 + x). Before v0.7.0 Q was 1 - P(a, x),
 *       which is 0 for both at x = 50.
 */
TEST(GammaincUpperV070Test, FarTail) {
    EXPECT_NEAR(statcpp::gammainc_upper(1.0, 50.0) / std::exp(-50.0), 1.0, 1e-13);
    EXPECT_NEAR(statcpp::gammainc_upper(2.0, 50.0) / (std::exp(-50.0) * 51.0), 1.0, 1e-13);
}

/**
 * @brief Tests the upper incomplete gamma function at x = 0 and with invalid arguments (v0.7.0, R18)
 * @test Q(a, 0) = 1; a <= 0 and x < 0 throw std::domain_error, as gammainc_lower does.
 */
TEST(GammaincUpperV070Test, BoundaryAndInvalid) {
    EXPECT_DOUBLE_EQ(statcpp::gammainc_upper(2.0, 0.0), 1.0);
    EXPECT_THROW(statcpp::gammainc_upper(0.0, 1.0), std::domain_error);
    EXPECT_THROW(statcpp::gammainc_upper(1.0, -1.0), std::domain_error);
}

/**
 * @brief Tests inverse lower incomplete gamma function
 * @test Verifies that gammainc_lower_inv is the inverse of gammainc_lower
 */
TEST(GammaincLowerInvTest, InverseProperty) {
    double a = 3.0, p = 0.6;
    double x = statcpp::gammainc_lower_inv(a, p);
    EXPECT_NEAR(statcpp::gammainc_lower(a, x), p, 1e-8);
}

/**
 * @brief Tests P(a, a) for large shapes against its asymptotic expansion (v0.7.0, R16)
 * @test P(a, a) = 1/2 + 1/(3 sqrt(2 pi a)) + O(a^(-3/2)). Before v0.7.0 the series stopped
 *       after 200 terms and returned 0.479 for a = 1e4 and 0.080 for a = 1e6.
 */
TEST(GammaincV070Test, LargeShapeAtCentre) {
    const double shapes[] = {1e4, 1e6, 1e8};
    for (double a : shapes) {
        const double expected = 0.5 + 1.0 / (3.0 * std::sqrt(2.0 * statcpp::pi * a));
        // The omitted term is about 0.1 * a^(-3/2)
        EXPECT_NEAR(statcpp::gammainc_lower(a, a), expected, 1.0 / (a * std::sqrt(a))) << "a=" << a;
    }
}

/**
 * @brief Tests that an expansion that cannot converge throws (v0.7.0, R16)
 * @test For a = 1e13 the series needs more than 2e7 terms near the centre, above the cap of
 *       1e7. Before v0.7.0 the partial sum was returned as if it were the probability.
 */
TEST(GammaincV070Test, NonConvergenceThrows) {
    EXPECT_THROW(statcpp::gammainc_lower(1e13, 1e13), std::runtime_error);
    // One standard deviation below the centre, still on the series side
    EXPECT_THROW(statcpp::gammainc_lower(1e13, 1e13 - std::sqrt(1e13)), std::runtime_error);
}

/**
 * @brief Tests the inverse against the closed form for a = 1 (v0.7.0, R16)
 * @test P(1, x) = 1 - e^(-x), so x = -log(1 - p). Before v0.7.0 the inversion stopped on an
 *       absolute tolerance of 1e-10 and returned anything below about 1e-10 for p = 1e-12.
 */
TEST(GammaincLowerInvV070Test, ExponentialClosedForm) {
    const double probs[] = {1e-300, 1e-12, 0.5, 1.0 - 1e-12};
    for (double p : probs) {
        const double expected = -std::log1p(-p);
        EXPECT_NEAR(statcpp::gammainc_lower_inv(1.0, p) / expected, 1.0, 1e-13) << "p=" << p;
    }
}

/**
 * @brief Tests the inverse to full relative precision in both tails (v0.7.0, R16)
 * @test Round trip of the tail that carries the probability, for small and large shapes.
 */
TEST(GammaincLowerInvV070Test, RelativeRoundTrip) {
    const double shapes[] = {0.5, 2.0, 30.0, 100.0};
    // 1e-150: for a = 0.5 the quantile of 1e-300 is about 1e-600, below the double range
    const double lower_probs[] = {1e-150, 1e-12, 1e-3, 0.3};
    const double upper_probs[] = {1e-3, 1e-12};
    for (double a : shapes) {
        for (double p : lower_probs) {
            const double x = statcpp::gammainc_lower_inv(a, p);
            ASSERT_GT(x, 0.0) << "a=" << a << " p=" << p;
            EXPECT_NEAR(statcpp::gammainc_lower(a, x) / p, 1.0, 1e-11) << "a=" << a << " p=" << p;
        }
        for (double q : upper_probs) {
            // 1 - (1 - q) is not q in double; the exact upper tail of p is 1 - p
            const double p = 1.0 - q;
            const double x = statcpp::gammainc_lower_inv(a, p);
            EXPECT_NEAR(statcpp::detail::gammainc_tails(a, x).second / (1.0 - p), 1.0, 1e-11)
                << "a=" << a << " q=" << q;
        }
    }
}

/**
 * @brief Tests that a quantile below the smallest positive double is returned as 0 (v0.7.0, R16)
 * @test With a = 0.001 the quantile of 1e-10 is about (1e-10)^1000, which underflows.
 */
TEST(GammaincLowerInvV070Test, UnderflowReturnsZero) {
    EXPECT_EQ(statcpp::gammainc_lower_inv(0.001, 1e-10), 0.0);
}

/**
 * @brief Tests that a NaN argument gives NaN (v0.7.0, R16)
 * @test R's qgamma() returns NaN; the bracketed iteration must not be entered.
 */
TEST(GammaincLowerInvV070Test, NaNArgument) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::gammainc_lower_inv(nan, 0.5)));
    EXPECT_TRUE(std::isnan(statcpp::gammainc_lower_inv(2.0, nan)));
}

// ============================================================================
// erf 高精度テスト (NIST 参照値)
// ============================================================================

/**
 * @brief erf(x) の高精度テスト: x = 0.0
 * @test NIST 参照値との一致を絶対誤差 1e-14 で検証する
 */
TEST(ErfPrecisionTest, ZeroExact) {
    EXPECT_NEAR(statcpp::erf(0.0), 0.0, 1e-14);
}

/**
 * @brief erf(x) の高精度テスト: 小さい x (0 付近の値)
 * @test NIST 参照値との一致を絶対誤差 1e-14 で検証する
 */
TEST(ErfPrecisionTest, SmallArguments) {
    // erf(0.1) - NIST 参照値
    EXPECT_NEAR(statcpp::erf(0.1), 0.1124629160182848984, 1e-14);
    // erf(0.5) - NIST 参照値
    EXPECT_NEAR(statcpp::erf(0.5), 0.5204998778130465377, 1e-14);
}

/**
 * @brief erf(x) の高精度テスト: 1 に近い値を返す引数
 * @test NIST 参照値との相対誤差が 1e-14 未満であることを検証する
 */
TEST(ErfPrecisionTest, LargeArguments) {
    auto check_relative = [](double result, double ref, const char* label) {
        double rel_err = std::abs(result - ref) / std::abs(ref);
        EXPECT_LT(rel_err, 1e-14) << label << ": relative error = " << rel_err;
    };

    // erf(1.0) - NIST 参照値
    check_relative(statcpp::erf(1.0), 0.8427007929497148693, "erf(1.0)");
    // erf(2.0) - NIST 参照値
    check_relative(statcpp::erf(2.0), 0.9953222650189527342, "erf(2.0)");
    // erf(3.0) - NIST 参照値
    check_relative(statcpp::erf(3.0), 0.9999779095030014146, "erf(3.0)");
    // erf(5.0) - NIST 参照値
    check_relative(statcpp::erf(5.0), 0.9999999999984625402, "erf(5.0)");
}

// ============================================================================
// erfc 高精度テスト (NIST 参照値)
// ============================================================================

/**
 * @brief erfc(x) の高精度テスト: 中程度の x
 * @test NIST 参照値との相対誤差が 1e-13 未満であることを検証する
 */
TEST(ErfcPrecisionTest, ModerateArguments) {
    auto check_relative = [](double result, double ref, const char* label) {
        double rel_err = std::abs(result - ref) / std::abs(ref);
        EXPECT_LT(rel_err, 1e-13) << label << ": relative error = " << rel_err;
    };

    // erfc(0.1) - NIST 参照値
    check_relative(statcpp::erfc(0.1), 0.8875370839817151016, "erfc(0.1)");
    // erfc(1.0) - NIST 参照値
    check_relative(statcpp::erfc(1.0), 0.1572992070502851307, "erfc(1.0)");
}

/**
 * @brief erfc(x) の高精度テスト: 大きい x (裾の極小値)
 * @test NIST 参照値との相対誤差が 1e-13 未満であることを検証する.
 *       裾では値が非常に小さくなるため,相対誤差で評価する.
 */
TEST(ErfcPrecisionTest, TailArguments) {
    auto check_relative = [](double result, double ref, const char* label) {
        double rel_err = std::abs(result - ref) / std::abs(ref);
        // tail域では参照値の有効桁数が限られるため,1e-12 に緩和
        EXPECT_LT(rel_err, 1e-12) << label << ": relative error = " << rel_err;
    };

    // erfc(3.0) - NIST 参照値
    check_relative(statcpp::erfc(3.0), 2.209049699858544e-05, "erfc(3.0)");
    // erfc(4.0) - NIST 参照値
    check_relative(statcpp::erfc(4.0), 1.541725790028002e-08, "erfc(4.0)");
    // erfc(5.0) - NIST 参照値
    check_relative(statcpp::erfc(5.0), 1.537459794428e-12, "erfc(5.0)");
    // erfc(6.0) - NIST 参照値
    check_relative(statcpp::erfc(6.0), 2.151973671249e-17, "erfc(6.0)");
    // erfc(8.0) - NIST 参照値
    check_relative(statcpp::erfc(8.0), 1.1224297172983e-29, "erfc(8.0)");
}

// ============================================================================
// v0.8.0: iteration budget of the incomplete beta function (review R30)
// ============================================================================

/**
 * @brief Tests the incomplete beta function at large shapes
 * @test The continued fraction stopped after 200 iterations and returned the partial result:
 *       betainc(1e6, 1e6, 0.5) was 0.500313 instead of 0.5 (by symmetry)
 */
TEST(BetaincV080Test, LargeShapes) {
    EXPECT_NEAR(statcpp::betainc(1e6, 1e6, 0.5), 0.5, 1e-8);
    EXPECT_NEAR(statcpp::betainc(1e7, 1e7, 0.5), 0.5, 1e-6);
}

/**
 * @brief Tests that a NaN argument still gives NaN rather than exhausting the iteration budget
 */
TEST(BetaincV080Test, NaNArgumentPropagates) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::betainc_impl(nan, 2.0, 0.3, 0)));
}

// ============================================================================
// v0.8.0: incomplete gamma for shapes of 2^53 or more (review R28)
// ============================================================================

/**
 * @brief Tests that the broken-down continued fraction throws instead of returning NaN
 * @test For a >= 2^53, a + 1 rounds to a and at x = a the continued fraction starts from b = 0;
 *       gammainc_upper(a, a) returned NaN without an exception for a = 1e16 to 1e18
 */
TEST(GammaincV080Test, HugeShapeAtMeanThrows) {
    for (double a : {9007199254740992.0, 1e16, 1e17, 1e18, 1e19}) {
        EXPECT_THROW(statcpp::gammainc_upper(a, a), std::runtime_error) << "a = " << a;
        EXPECT_THROW(statcpp::gammainc_lower(a, a), std::runtime_error) << "a = " << a;
        EXPECT_THROW(statcpp::gamma_cdf(a, a, 1.0), std::runtime_error) << "a = " << a;
    }
    // The Poisson quantile near the mean evaluates the same function
    EXPECT_THROW(statcpp::poisson_quantile(0.5, 1.2e19), std::runtime_error);
    // Away from x = a the result stays a probability; one standard deviation above the mean it is
    // Phi(-1) up to O(1 / sqrt(a))
    const double q = statcpp::gammainc_upper(1e17, 1e17 + std::sqrt(1e17));
    EXPECT_FALSE(std::isnan(q));
    EXPECT_NEAR(q, statcpp::norm_sf(1.0), 1e-6);
}
