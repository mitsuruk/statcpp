#include <gtest/gtest.h>
#include "statcpp/continuous_distributions.hpp"
#include <cmath>
#include <limits>
#include <vector>
#include <numeric>

// ============================================================================
// Uniform Distribution Tests
// ============================================================================

/**
 * @brief Test uniform PDF with standard uniform distribution (0, 1).
 * @test Verifies PDF values at boundary and outside the range.
 */
TEST(UniformPdfTest, StandardUniform) {
    EXPECT_DOUBLE_EQ(statcpp::uniform_pdf(0.5), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::uniform_pdf(0.0), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::uniform_pdf(1.0), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::uniform_pdf(-0.1), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::uniform_pdf(1.1), 0.0);
}

/**
 * @brief Test uniform PDF with custom range.
 * @test Verifies PDF value for a custom range [0, 10].
 */
TEST(UniformPdfTest, CustomRange) {
    EXPECT_DOUBLE_EQ(statcpp::uniform_pdf(5.0, 0.0, 10.0), 0.1);
    EXPECT_DOUBLE_EQ(statcpp::uniform_pdf(-1.0, 0.0, 10.0), 0.0);
}

/**
 * @brief Test uniform CDF with standard uniform distribution.
 * @test Verifies CDF values at key points (0.0, 0.5, 1.0).
 */
TEST(UniformCdfTest, StandardUniform) {
    EXPECT_DOUBLE_EQ(statcpp::uniform_cdf(0.0), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::uniform_cdf(0.5), 0.5);
    EXPECT_DOUBLE_EQ(statcpp::uniform_cdf(1.0), 1.0);
}

/**
 * @brief Test uniform quantile function with standard uniform distribution.
 * @test Verifies quantile values at key probabilities.
 */
TEST(UniformQuantileTest, StandardUniform) {
    EXPECT_DOUBLE_EQ(statcpp::uniform_quantile(0.0), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::uniform_quantile(0.5), 0.5);
    EXPECT_DOUBLE_EQ(statcpp::uniform_quantile(1.0), 1.0);
}

/**
 * @brief Test inverse relationship between uniform CDF and quantile.
 * @test Verifies that quantile(cdf(x)) = x.
 */
TEST(UniformQuantileTest, InverseProperty) {
    double x = 0.3;
    EXPECT_NEAR(statcpp::uniform_quantile(statcpp::uniform_cdf(x)), x, 1e-10);
}

/**
 * @brief Test uniform random number generator.
 * @test Verifies that generated random numbers are within the expected range.
 */
TEST(UniformRandTest, InRange) {
    statcpp::set_seed(42);
    for (int i = 0; i < 100; ++i) {
        double r = statcpp::uniform_rand(0.0, 1.0);
        EXPECT_GE(r, 0.0);
        EXPECT_LE(r, 1.0);
    }
}

// ============================================================================
// Normal Distribution Tests
// ============================================================================

/**
 * @brief Test normal PDF with standard normal distribution.
 * @test Verifies PDF value at mean and symmetry property.
 */
TEST(NormalPdfTest, StandardNormal) {
    // PDF at mean should be 1/sqrt(2*pi)
    EXPECT_NEAR(statcpp::normal_pdf(0.0), 1.0 / statcpp::sqrt_2_pi, 1e-10);
    // Symmetry
    EXPECT_NEAR(statcpp::normal_pdf(1.0), statcpp::normal_pdf(-1.0), 1e-10);
}

/**
 * @brief Test normal PDF with custom parameters.
 * @test Verifies PDF value at mean with custom mu and sigma.
 */
TEST(NormalPdfTest, CustomParameters) {
    // PDF at mean should be 1/(sigma * sqrt(2*pi))
    double mu = 5.0, sigma = 2.0;
    EXPECT_NEAR(statcpp::normal_pdf(mu, mu, sigma), 1.0 / (sigma * statcpp::sqrt_2_pi), 1e-10);
}

/**
 * @brief Test normal CDF with standard normal distribution.
 * @test Verifies CDF values at key points (0.0, 1.96, -1.96).
 */
TEST(NormalCdfTest, StandardNormal) {
    EXPECT_NEAR(statcpp::normal_cdf(0.0), 0.5, 1e-8);
    EXPECT_NEAR(statcpp::normal_cdf(1.96), 0.975, 1e-2);
    EXPECT_NEAR(statcpp::normal_cdf(-1.96), 0.025, 1e-2);
}

/**
 * @brief Test normal quantile function with standard normal distribution.
 * @test Verifies quantile values at key probabilities.
 */
TEST(NormalQuantileTest, StandardNormal) {
    EXPECT_NEAR(statcpp::normal_quantile(0.5), 0.0, 1e-10);
    EXPECT_NEAR(statcpp::normal_quantile(0.975), 1.96, 1e-2);
}

/**
 * @brief Test inverse relationship between normal CDF and quantile.
 * @test Verifies that quantile(cdf(x)) = x.
 */
TEST(NormalQuantileTest, InverseProperty) {
    double x = 1.5;
    EXPECT_NEAR(statcpp::normal_quantile(statcpp::normal_cdf(x)), x, 1e-6);
}

/**
 * @brief Test normal random number generator.
 * @test Verifies that sample mean converges to expected mean.
 */
TEST(NormalRandTest, MeanAndVariance) {
    statcpp::set_seed(42);
    std::vector<double> samples(10000);
    for (auto& s : samples) {
        s = statcpp::normal_rand(0.0, 1.0);
    }
    double mean_val = std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
    EXPECT_NEAR(mean_val, 0.0, 0.1);
}

// ============================================================================
// Exponential Distribution Tests
// ============================================================================

/**
 * @brief Test exponential PDF with basic values.
 * @test Verifies PDF values at x=0, x=1, and negative x.
 */
TEST(ExponentialPdfTest, BasicValues) {
    EXPECT_NEAR(statcpp::exponential_pdf(0.0, 1.0), 1.0, 1e-10);
    EXPECT_NEAR(statcpp::exponential_pdf(1.0, 1.0), std::exp(-1.0), 1e-10);
    EXPECT_DOUBLE_EQ(statcpp::exponential_pdf(-1.0, 1.0), 0.0);
}

/**
 * @brief Test exponential CDF with basic values.
 * @test Verifies CDF values at x=0 and x=1.
 */
TEST(ExponentialCdfTest, BasicValues) {
    EXPECT_DOUBLE_EQ(statcpp::exponential_cdf(0.0, 1.0), 0.0);
    EXPECT_NEAR(statcpp::exponential_cdf(1.0, 1.0), 1.0 - std::exp(-1.0), 1e-10);
}

/**
 * @brief Test inverse relationship between exponential CDF and quantile.
 * @test Verifies that quantile(cdf(x)) = x.
 */
TEST(ExponentialQuantileTest, InverseProperty) {
    double x = 2.0;
    double lambda = 1.5;
    EXPECT_NEAR(statcpp::exponential_quantile(statcpp::exponential_cdf(x, lambda), lambda), x, 1e-10);
}

// ============================================================================
// Gamma Distribution Tests
// ============================================================================

/**
 * @brief Test gamma PDF special case: Gamma(1, rate) = Exponential(rate).
 * @test Verifies that gamma PDF matches exponential PDF when shape=1.
 */
TEST(GammaPdfTest, ExponentialSpecialCase) {
    // Gamma(1, rate) = Exponential(rate)
    double rate = 2.0;
    double x = 1.5;
    EXPECT_NEAR(statcpp::gamma_pdf(x, 1.0, rate), statcpp::exponential_pdf(x, rate), 1e-10);
}

/**
 * @brief Test gamma CDF special case: Gamma(1, rate) = Exponential(rate).
 * @test Verifies that gamma CDF matches exponential CDF when shape=1.
 */
TEST(GammaCdfTest, ExponentialSpecialCase) {
    double rate = 2.0;
    double x = 1.5;
    EXPECT_NEAR(statcpp::gamma_cdf(x, 1.0, rate), statcpp::exponential_cdf(x, rate), 1e-10);
}

/**
 * @brief Test inverse relationship between gamma CDF and quantile.
 * @test Verifies that cdf(quantile(p)) = p.
 */
TEST(GammaQuantileTest, InverseProperty) {
    double shape = 3.0, rate = 2.0;
    double p = 0.7;
    double x = statcpp::gamma_quantile(p, shape, rate);
    EXPECT_NEAR(statcpp::gamma_cdf(x, shape, rate), p, 1e-8);
}

// ============================================================================
// Beta Distribution Tests
// ============================================================================

/**
 * @brief Test beta PDF special case: Beta(1, 1) = Uniform(0, 1).
 * @test Verifies that beta PDF equals 1.0 when alpha=beta=1.
 */
TEST(BetaPdfTest, UniformSpecialCase) {
    // Beta(1, 1) = Uniform(0, 1)
    EXPECT_NEAR(statcpp::beta_pdf(0.5, 1.0, 1.0), 1.0, 1e-10);
    EXPECT_NEAR(statcpp::beta_pdf(0.3, 1.0, 1.0), 1.0, 1e-10);
}

/**
 * @brief Test beta CDF special case: Beta(1, 1) = Uniform(0, 1).
 * @test Verifies that beta CDF equals x when alpha=beta=1.
 */
TEST(BetaCdfTest, UniformSpecialCase) {
    // Beta(1, 1) CDF = x
    EXPECT_NEAR(statcpp::beta_cdf(0.5, 1.0, 1.0), 0.5, 1e-10);
    EXPECT_NEAR(statcpp::beta_cdf(0.3, 1.0, 1.0), 0.3, 1e-10);
}

/**
 * @brief Test inverse relationship between beta CDF and quantile.
 * @test Verifies that cdf(quantile(p)) = p.
 */
TEST(BetaQuantileTest, InverseProperty) {
    double alpha = 2.0, beta_param = 3.0;
    double p = 0.6;
    double x = statcpp::beta_quantile(p, alpha, beta_param);
    EXPECT_NEAR(statcpp::beta_cdf(x, alpha, beta_param), p, 1e-8);
}

/**
 * @brief Test beta random number generator.
 * @test Verifies that generated random numbers are within (0, 1).
 */
TEST(BetaRandTest, InRange) {
    statcpp::set_seed(42);
    for (int i = 0; i < 100; ++i) {
        double r = statcpp::beta_rand(2.0, 3.0);
        EXPECT_GT(r, 0.0);
        EXPECT_LT(r, 1.0);
    }
}

// ============================================================================
// Chi-Square Distribution Tests
// ============================================================================

/**
 * @brief Test chi-square PDF relation to gamma distribution.
 * @test Verifies that chi-square(df) = Gamma(df/2, 1/2).
 */
TEST(ChisqPdfTest, GammaRelation) {
    // Chi-square(df) = Gamma(df/2, 1/2)
    double df = 5.0;
    double x = 3.0;
    EXPECT_NEAR(statcpp::chisq_pdf(x, df), statcpp::gamma_pdf(x, df/2.0, 0.5), 1e-10);
}

/**
 * @brief Test chi-square CDF with known critical values.
 * @test Verifies CDF values against known chi-square critical values.
 */
TEST(ChisqCdfTest, KnownValues) {
    // Chi-square critical values
    EXPECT_NEAR(statcpp::chisq_cdf(3.841, 1.0), 0.95, 1e-2);
    EXPECT_NEAR(statcpp::chisq_cdf(5.991, 2.0), 0.95, 1e-2);
}

/**
 * @brief Test inverse relationship between chi-square CDF and quantile.
 * @test Verifies that cdf(quantile(p)) = p.
 */
TEST(ChisqQuantileTest, InverseProperty) {
    double df = 10.0;
    double p = 0.95;
    double x = statcpp::chisq_quantile(p, df);
    EXPECT_NEAR(statcpp::chisq_cdf(x, df), p, 1e-8);
}

// ============================================================================
// Student's t-Distribution Tests
// ============================================================================

/**
 * @brief Test t-distribution PDF symmetry.
 * @test Verifies that PDF is symmetric around zero.
 */
TEST(TPdfTest, Symmetry) {
    double df = 5.0;
    EXPECT_NEAR(statcpp::t_pdf(1.0, df), statcpp::t_pdf(-1.0, df), 1e-10);
}

/**
 * @brief Test t-distribution convergence to normal as df increases.
 * @test Verifies that t-distribution approaches normal distribution for large df.
 */
TEST(TPdfTest, NormalLimit) {
    // As df -> infinity, t approaches normal
    double x = 1.0;
    double t_pdf_large_df = statcpp::t_pdf(x, 1000.0);
    double normal_pdf_val = statcpp::normal_pdf(x);
    EXPECT_NEAR(t_pdf_large_df, normal_pdf_val, 1e-3);
}

/**
 * @brief Test t-distribution CDF symmetry.
 * @test Verifies that CDF(x) + CDF(-x) = 1.
 */
TEST(TCdfTest, Symmetry) {
    double df = 5.0;
    EXPECT_NEAR(statcpp::t_cdf(1.0, df) + statcpp::t_cdf(-1.0, df), 1.0, 1e-10);
}

/**
 * @brief Test t-distribution CDF with known critical values.
 * @test Verifies CDF values against known t-distribution critical values.
 */
TEST(TCdfTest, KnownValues) {
    // t critical values (two-tailed 95%)
    EXPECT_NEAR(statcpp::t_cdf(2.776, 4.0), 0.975, 1e-2);
    EXPECT_NEAR(statcpp::t_cdf(2.228, 10.0), 0.975, 1e-2);
}

/**
 * @brief Test inverse relationship between t-distribution CDF and quantile.
 * @test Verifies that cdf(quantile(p)) = p.
 */
TEST(TQuantileTest, InverseProperty) {
    double df = 10.0;
    double p = 0.975;
    double x = statcpp::t_quantile(p, df);
    EXPECT_NEAR(statcpp::t_cdf(x, df), p, 1e-8);
}

// ============================================================================
// F-Distribution Tests
// ============================================================================

/**
 * @brief Test F-distribution PDF support on positive values only.
 * @test Verifies that PDF is zero for non-positive values.
 */
TEST(FPdfTest, PositiveOnly) {
    EXPECT_DOUBLE_EQ(statcpp::f_pdf(0.0, 5.0, 10.0), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::f_pdf(-1.0, 5.0, 10.0), 0.0);
    EXPECT_GT(statcpp::f_pdf(1.0, 5.0, 10.0), 0.0);
}

/**
 * @brief Test F-distribution CDF with known critical values.
 * @test Verifies CDF values against known F-distribution critical values.
 */
TEST(FCdfTest, KnownValues) {
    // F critical values
    EXPECT_NEAR(statcpp::f_cdf(4.26, 3.0, 10.0), 0.95, 2e-2);
    EXPECT_NEAR(statcpp::f_cdf(3.89, 2.0, 20.0), 0.95, 2e-2);
}

/**
 * @brief Test inverse relationship between F-distribution CDF and quantile.
 * @test Verifies that cdf(quantile(p)) = p.
 */
TEST(FQuantileTest, InverseProperty) {
    double df1 = 5.0, df2 = 10.0;
    double p = 0.95;
    double x = statcpp::f_quantile(p, df1, df2);
    EXPECT_NEAR(statcpp::f_cdf(x, df1, df2), p, 1e-6);
}

/**
 * @brief Test F-distribution quantile boundary values.
 * @test Verifies quantile values at p=0 and p=1.
 */
TEST(FQuantileTest, BoundaryValues) {
    EXPECT_DOUBLE_EQ(statcpp::f_quantile(0.0, 5.0, 10.0), 0.0);
    EXPECT_EQ(statcpp::f_quantile(1.0, 5.0, 10.0), std::numeric_limits<double>::infinity());
}

// ============================================================================
// Weibull Distribution Tests
// ============================================================================

/**
 * @brief Test Weibull PDF at x=0 boundary for shape < 1.
 * @test Verifies that PDF returns infinity when shape < 1 and x = 0.
 */
TEST(WeibullPdfTest, BoundaryXZeroShapeLessThan1) {
    // shape < 1: PDF(0) = +infinity
    double result = statcpp::weibull_pdf(0.0, 0.5, 1.0);
    EXPECT_EQ(result, std::numeric_limits<double>::infinity());
}

/**
 * @brief Test Weibull PDF at x=0 boundary for shape = 1.
 * @test Verifies that PDF returns 1/scale when shape = 1 and x = 0 (exponential case).
 */
TEST(WeibullPdfTest, BoundaryXZeroShapeEqual1) {
    // shape = 1: PDF(0) = 1/scale (exponential distribution)
    double scale = 2.0;
    double result = statcpp::weibull_pdf(0.0, 1.0, scale);
    EXPECT_DOUBLE_EQ(result, 1.0 / scale);
}

/**
 * @brief Test Weibull PDF at x=0 boundary for shape > 1.
 * @test Verifies that PDF returns 0 when shape > 1 and x = 0.
 */
TEST(WeibullPdfTest, BoundaryXZeroShapeGreaterThan1) {
    // shape > 1: PDF(0) = 0
    double result = statcpp::weibull_pdf(0.0, 2.0, 1.0);
    EXPECT_DOUBLE_EQ(result, 0.0);
}

/**
 * @brief Test Weibull PDF at positive x values.
 * @test Verifies that PDF returns positive values for positive x.
 */
TEST(WeibullPdfTest, PositiveX) {
    double result = statcpp::weibull_pdf(1.0, 2.0, 1.0);
    EXPECT_GT(result, 0.0);
}

// ============================================================================
// Invalid Input Tests
// ============================================================================

/**
 * @brief Test exception handling for invalid distribution parameters.
 * @test Verifies that appropriate exceptions are thrown for invalid parameters.
 */
TEST(DistributionExceptionTest, InvalidParameters) {
    // Uniform: a >= b
    EXPECT_THROW(statcpp::uniform_pdf(0.5, 1.0, 0.0), std::invalid_argument);

    // Normal: sigma <= 0
    EXPECT_THROW(statcpp::normal_pdf(0.0, 0.0, 0.0), std::invalid_argument);
    EXPECT_THROW(statcpp::normal_pdf(0.0, 0.0, -1.0), std::invalid_argument);

    // Exponential: lambda <= 0
    EXPECT_THROW(statcpp::exponential_pdf(1.0, 0.0), std::invalid_argument);

    // Gamma: shape <= 0 or rate <= 0
    EXPECT_THROW(statcpp::gamma_pdf(1.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(statcpp::gamma_pdf(1.0, 1.0, 0.0), std::invalid_argument);

    // Beta: alpha <= 0 or beta <= 0
    EXPECT_THROW(statcpp::beta_pdf(0.5, 0.0, 1.0), std::invalid_argument);

    // Chi-square: df <= 0
    EXPECT_THROW(statcpp::chisq_pdf(1.0, 0.0), std::invalid_argument);

    // t: df <= 0
    EXPECT_THROW(statcpp::t_pdf(0.0, 0.0), std::invalid_argument);

    // F: df1 <= 0 or df2 <= 0
    EXPECT_THROW(statcpp::f_pdf(1.0, 0.0, 10.0), std::invalid_argument);
    EXPECT_THROW(statcpp::f_pdf(1.0, 10.0, 0.0), std::invalid_argument);
}

// ============================================================================
// Studentized Range Distribution Tests
// ============================================================================

/**
 * @brief Test studentized range CDF against R ptukey values.
 * @test Validates CDF output against R's ptukey() for various (q, k, df) combinations.
 */
TEST(StudentizedRangeCdfTest, AgainstR) {
    // R: ptukey(3.0, 2, 10)
    EXPECT_NEAR(statcpp::studentized_range_cdf(3.0, 2, 10), 0.940109675612279, 1e-4);
    // R: ptukey(3.0, 3, 10)
    EXPECT_NEAR(statcpp::studentized_range_cdf(3.0, 3, 10), 0.865016584810091, 1e-4);
    // R: ptukey(3.53, 3, 12)
    EXPECT_NEAR(statcpp::studentized_range_cdf(3.53, 3, 12), 0.932524585775835, 1e-4);
    // R: ptukey(4.20, 4, 20)
    EXPECT_NEAR(statcpp::studentized_range_cdf(4.20, 4, 20), 0.964911490330727, 1e-4);
    // R: ptukey(3.77, 3, 30)
    EXPECT_NEAR(statcpp::studentized_range_cdf(3.77, 3, 30), 0.968081290679369, 1e-4);
    // R: ptukey(5.0, 5, 60)
    EXPECT_NEAR(statcpp::studentized_range_cdf(5.0, 5, 60), 0.993166417135187, 1e-4);
}

/**
 * @brief Test studentized range CDF special case k=2.
 * @test For k=2, CDF should equal 2*t_cdf(q/sqrt(2), df) - 1.
 */
TEST(StudentizedRangeCdfTest, K2SpecialCase) {
    double q = 3.0;
    double df = 10.0;
    double expected = 2.0 * statcpp::t_cdf(q / std::sqrt(2.0), df) - 1.0;
    EXPECT_NEAR(statcpp::studentized_range_cdf(q, 2, df), expected, 1e-10);
}

/**
 * @brief Test studentized range CDF with large df (asymptotic branch).
 * @test Validates that the asymptotic branch (df > 25000) gives correct results.
 */
TEST(StudentizedRangeCdfTest, LargeDf) {
    // R: ptukey(4.0, 3, 100000)
    EXPECT_NEAR(statcpp::studentized_range_cdf(4.0, 3, 100000), 0.987012338626815, 1e-4);
}

/**
 * @brief Test studentized range CDF boundary values.
 * @test q <= 0 should return 0, very large q should return ~1.
 */
TEST(StudentizedRangeCdfTest, BoundaryValues) {
    EXPECT_DOUBLE_EQ(statcpp::studentized_range_cdf(0.0, 3, 10), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::studentized_range_cdf(-1.0, 3, 10), 0.0);
    EXPECT_NEAR(statcpp::studentized_range_cdf(20.0, 3, 10), 1.0, 1e-6);
}

/**
 * @brief Test studentized range CDF parameter validation.
 * @test k < 2 or df <= 0 should throw std::invalid_argument.
 */
TEST(StudentizedRangeCdfTest, InvalidParameters) {
    EXPECT_THROW(statcpp::studentized_range_cdf(3.0, 1, 10), std::invalid_argument);
    EXPECT_THROW(statcpp::studentized_range_cdf(3.0, 3, 0), std::invalid_argument);
    EXPECT_THROW(statcpp::studentized_range_cdf(3.0, 3, -1), std::invalid_argument);
}

/**
 * @brief Test studentized range quantile against R qtukey values.
 * @test Validates quantile output against R's qtukey() for various (p, k, df) combinations.
 */
TEST(StudentizedRangeQuantileTest, AgainstR) {
    // R: qtukey(0.95, 3, 12)
    EXPECT_NEAR(statcpp::studentized_range_quantile(0.95, 3, 12), 3.772928959408349, 0.01);
    // R: qtukey(0.95, 4, 20)
    EXPECT_NEAR(statcpp::studentized_range_quantile(0.95, 4, 20), 3.958293461450393, 0.01);
    // R: qtukey(0.95, 5, 30)
    EXPECT_NEAR(statcpp::studentized_range_quantile(0.95, 5, 30), 4.102079019621741, 0.01);
    // R: qtukey(0.99, 3, 10)
    EXPECT_NEAR(statcpp::studentized_range_quantile(0.99, 3, 10), 5.270161537033280, 0.01);
}

/**
 * @brief Test CDF(quantile(p)) = p inverse relationship.
 * @test Validates that applying CDF to a quantile result returns the original probability.
 */
TEST(StudentizedRangeQuantileTest, InverseRelationship) {
    double p = 0.95;
    double k = 4;
    double df = 20;
    double q = statcpp::studentized_range_quantile(p, k, df);
    double p_back = statcpp::studentized_range_cdf(q, k, df);
    EXPECT_NEAR(p_back, p, 1e-6);
}

/**
 * @brief Regression guard for beta_rand with extremely small shapes (review #6).
 * @test With alpha = beta = 0.001 both gamma variates can underflow to 0, giving
 *       0/0 = NaN. The re-draw loop must yield finite values in [0, 1] every time.
 */
TEST(BetaRandTest, ExtremeSmallShapeNoNaN) {
    for (int i = 0; i < 5000; ++i) {
        double v = statcpp::beta_rand(0.001, 0.001);
        ASSERT_FALSE(std::isnan(v)) << "NaN at iteration " << i;
        ASSERT_GE(v, 0.0);
        ASSERT_LE(v, 1.0);
    }
}

// ============================================================================
// NaN Handling (v0.5.0, docs/NAN_POLICY.md)
// ============================================================================

/**
 * @brief Tests that random generation with a NaN parameter returns NaN
 * @test Verifies R's behaviour (rgamma(1, NaN) is NaN) for every parameter, instead of hanging in the standard library
 */
TEST(ContinuousRandNanTest, NaNParameterReturnsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::gamma_rand(nan)));
    EXPECT_TRUE(std::isnan(statcpp::gamma_rand(2.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::beta_rand(nan, 2.0)));
    EXPECT_TRUE(std::isnan(statcpp::beta_rand(2.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::chisq_rand(nan)));
    EXPECT_TRUE(std::isnan(statcpp::t_rand(nan)));
    EXPECT_TRUE(std::isnan(statcpp::f_rand(nan, 5.0)));
    EXPECT_TRUE(std::isnan(statcpp::f_rand(5.0, nan)));
}

/**
 * @brief Tests that distribution functions return NaN for a NaN argument
 * @test Verifies R's behaviour (dunif(NaN), qt(0.5, NaN), qf(0.5, 5, NaN), pweibull(1, NaN), ptukey(2, 3, NaN) are NaN);
 *       these used to return finite values such as 1 or -0.5244
 */
TEST(ContinuousNanTest, EvaluationReturnsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::uniform_pdf(nan)));
    EXPECT_TRUE(std::isnan(statcpp::uniform_pdf(0.5, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::uniform_pdf(0.5, 0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::t_quantile(nan, 5.0)));
    EXPECT_TRUE(std::isnan(statcpp::t_quantile(0.5, nan)));
    EXPECT_TRUE(std::isnan(statcpp::f_quantile(nan, 5.0, 10.0)));
    EXPECT_TRUE(std::isnan(statcpp::f_quantile(0.5, nan, 10.0)));
    EXPECT_TRUE(std::isnan(statcpp::f_quantile(0.5, 5.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::weibull_cdf(nan, 2.0, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::weibull_cdf(1.0, nan, 1.0)));  // x == scale used to give 1 - exp(-1)
    EXPECT_TRUE(std::isnan(statcpp::weibull_cdf(1.0, 2.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::studentized_range_cdf(nan, 3.0, 10.0)));
    EXPECT_TRUE(std::isnan(statcpp::studentized_range_cdf(2.0, nan, 10.0)));
    EXPECT_TRUE(std::isnan(statcpp::studentized_range_cdf(2.0, 3.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::studentized_range_quantile(nan, 3.0, 10.0)));
    EXPECT_TRUE(std::isnan(statcpp::studentized_range_quantile(0.5, nan, 10.0)));
    EXPECT_TRUE(std::isnan(statcpp::studentized_range_quantile(0.5, 3.0, nan)));
}

/**
 * @brief Tests that the remaining continuous random generators return NaN for a NaN parameter
 * @test Verifies R's behaviour (rnorm(1, NaN) is NaN) without passing NaN to std::*_distribution
 */
TEST(ContinuousRandNanTest, RemainingGeneratorsReturnNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::normal_rand(nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::normal_rand(0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::uniform_rand(nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::uniform_rand(0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::exponential_rand(nan)));
    EXPECT_TRUE(std::isnan(statcpp::lognormal_rand(nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::lognormal_rand(0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::weibull_rand(nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::weibull_rand(2.0, nan)));
}

// ============================================================================
// Beta random numbers with extremely small shapes (v0.5.1)
// ============================================================================

/**
 * @brief Tests that beta_rand terminates for shapes whose gamma variates underflow to 0
 * @test Verifies results lie in [0, 1]; v0.5.0 re-drew forever with shapes such as 1e-300
 */
TEST(BetaRandTinyShapeTest, TerminatesInUnitInterval) {
    std::mt19937_64 engine(12345);
    for (double shape : {1e-300, 1e-310, 4.9e-324}) {
        for (int i = 0; i < 100; ++i) {
            double x = statcpp::beta_rand(shape, shape, engine);
            EXPECT_GE(x, 0.0);
            EXPECT_LE(x, 1.0);
        }
    }
}

/**
 * @brief Tests the two-point limit of beta_rand for tiny shapes
 * @test Verifies P(X > 0.5) is near alpha / (alpha + beta), as R's rbeta gives
 *       (rbeta(10000, 1e-300, 1e-300) has 4918 zeros and 5082 ones)
 */
TEST(BetaRandTinyShapeTest, TwoPointLimit) {
    std::mt19937_64 engine(2026);
    constexpr int kDraws = 10000;
    auto share_above_half = [&](double a, double b) {
        int count = 0;
        for (int i = 0; i < kDraws; ++i) {
            if (statcpp::beta_rand(a, b, engine) > 0.5) {
                ++count;
            }
        }
        return static_cast<double>(count) / kDraws;
    };
    EXPECT_NEAR(share_above_half(1e-300, 1e-300), 0.5, 0.03);
    EXPECT_NEAR(share_above_half(2e-300, 1e-300), 2.0 / 3.0, 0.03);
}

/**
 * @brief Tests that beta_rand stays reproducible with a fixed seed
 * @test Verifies equal seeds give equal sequences, for ordinary and tiny shapes
 */
TEST(BetaRandTinyShapeTest, ReproducibleWithSeed) {
    for (double shape : {2.0, 1e-300}) {
        std::mt19937_64 engine1(7);
        std::mt19937_64 engine2(7);
        for (int i = 0; i < 20; ++i) {
            EXPECT_EQ(statcpp::beta_rand(shape, shape, engine1), statcpp::beta_rand(shape, shape, engine2));
        }
    }
}

// ============================================================================
// Survival functions (v0.7.0, R18)
// ============================================================================

/**
 * @brief Tests the survival functions against closed forms far in the tails (v0.7.0, R18)
 * @test chisq(2) is exponential with rate 1/2, t(1) is Cauchy, F(2, 2) has CDF x / (1 + x)
 *       and gamma(1) is exponential. Before v0.7.0 these upper tails were only available as
 *       1 - CDF, which is 0 at every point used here.
 */
TEST(SurvivalFunctionV070Test, ClosedFormTails) {
    EXPECT_NEAR(statcpp::chisq_sf(200.0, 2.0) / std::exp(-100.0), 1.0, 1e-13);
    EXPECT_NEAR(statcpp::gamma_sf(50.0, 1.0) / std::exp(-50.0), 1.0, 1e-13);
    EXPECT_NEAR(statcpp::gamma_sf(25.0, 1.0, 2.0) / std::exp(-50.0), 1.0, 1e-13);
    // Cauchy: P(T > x) = atan(1 / x) / pi
    EXPECT_NEAR(statcpp::t_sf(1e8, 1.0) / (std::atan(1e-8) / statcpp::pi), 1.0, 1e-13);
    EXPECT_NEAR(statcpp::f_sf(1e20, 2.0, 2.0) / (1.0 / (1.0 + 1e20)), 1.0, 1e-13);
}

/**
 * @brief Tests that each survival function complements its CDF (v0.7.0, R18)
 * @test cdf + sf = 1 in the body of each distribution, and t_sf(-x) = t_cdf(x).
 */
TEST(SurvivalFunctionV070Test, ComplementsCdf) {
    const double xs[] = {0.1, 0.8, 2.0, 5.0};
    for (double x : xs) {
        EXPECT_NEAR(statcpp::t_cdf(x, 4.0) + statcpp::t_sf(x, 4.0), 1.0, 1e-14) << "x=" << x;
        EXPECT_NEAR(statcpp::t_sf(-x, 4.0), statcpp::t_cdf(x, 4.0), 1e-15) << "x=" << x;
        EXPECT_NEAR(statcpp::f_cdf(x, 3.0, 7.0) + statcpp::f_sf(x, 3.0, 7.0), 1.0, 1e-14) << "x=" << x;
        EXPECT_NEAR(statcpp::chisq_cdf(x, 3.0) + statcpp::chisq_sf(x, 3.0), 1.0, 1e-14) << "x=" << x;
        EXPECT_NEAR(statcpp::gamma_cdf(x, 2.5, 1.5) + statcpp::gamma_sf(x, 2.5, 1.5), 1.0, 1e-14) << "x=" << x;
    }
}

/**
 * @brief Tests the survival functions at and below the lower end of the support (v0.7.0, R18)
 * @test The whole mass lies above 0 for F, chi-square and gamma, and t is symmetric about 0.
 */
TEST(SurvivalFunctionV070Test, BoundaryValues) {
    EXPECT_DOUBLE_EQ(statcpp::t_sf(0.0, 5.0), 0.5);
    EXPECT_DOUBLE_EQ(statcpp::f_sf(0.0, 2.0, 3.0), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::chisq_sf(0.0, 3.0), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::gamma_sf(-1.0, 2.0), 1.0);
}

/**
 * @brief Tests that the survival functions reject invalid parameters (v0.7.0, R18)
 * @test The same checks as the corresponding CDFs.
 */
TEST(SurvivalFunctionV070Test, InvalidParameters) {
    EXPECT_THROW(statcpp::t_sf(1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(statcpp::f_sf(1.0, 0.0, 1.0), std::invalid_argument);
    EXPECT_THROW(statcpp::f_sf(1.0, 1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(statcpp::chisq_sf(1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(statcpp::gamma_sf(1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(statcpp::gamma_sf(1.0, 1.0, 0.0), std::invalid_argument);
}

/**
 * @brief Tests that a NaN argument gives NaN (v0.7.0, R18)
 * @test The survival functions follow their CDFs (docs/NAN_POLICY.md).
 */
TEST(SurvivalFunctionV070Test, NaNArgument) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::t_sf(nan, 3.0)));
    EXPECT_TRUE(std::isnan(statcpp::f_sf(nan, 2.0, 3.0)));
    EXPECT_TRUE(std::isnan(statcpp::chisq_sf(nan, 3.0)));
    EXPECT_TRUE(std::isnan(statcpp::gamma_sf(nan, 2.0)));
}

// ============================================================================
// v0.8.0: studentized range quantile for large k and df (review R31)
// ============================================================================

/**
 * @brief Tests that the studentized range quantile inverts the CDF for large k and df
 * @test Newton's method stopped on a zero derivative: (0.95, 20, 1000) gave 26.67 instead of
 *       5.025 (R's qtukey), (0.95, 50, 1000) 1148.4 instead of 5.665, (0.5, 10, 30) 85.5 instead of 3.062
 */
TEST(StudentizedRangeV080Test, QuantileInvertsCdfForLargeK) {
    const double cases[][3] = {{0.95, 20, 1000}, {0.95, 50, 1000}, {0.99, 100, 1000}, {0.5, 10, 30},
                               {0.95, 100, 1e5}, {0.05, 20, 100}};
    for (const auto& c : cases) {
        const double q = statcpp::studentized_range_quantile(c[0], c[1], c[2]);
        EXPECT_NEAR(statcpp::studentized_range_cdf(q, c[1], c[2]), c[0], 1e-10)
            << "p = " << c[0] << ", k = " << c[1] << ", df = " << c[2];
    }
    EXPECT_NEAR(statcpp::studentized_range_quantile(0.95, 20, 1000), 5.0253, 1e-3);
}

/**
 * @brief Tests beta and F distribution functions at large shapes (review R30)
 * @test beta_cdf(0.5, 1e8, 1e8) was 1.31 and f_cdf(1, 9999999, 9999999) was 0.528; both are 0.5
 */
TEST(BetaincV080Test, DistributionsAtLargeShapes) {
    EXPECT_NEAR(statcpp::beta_cdf(0.5, 1e7, 1e7), 0.5, 1e-6);
    EXPECT_NEAR(statcpp::beta_cdf(0.5, 1e8, 1e8), 0.5, 1e-6);
    EXPECT_NEAR(statcpp::f_cdf(1.0, 9999999.0, 9999999.0), 0.5, 1e-6);
    EXPECT_NEAR(statcpp::f_sf(1.0, 9999999.0, 9999999.0), 0.5, 1e-6);
}

// ============================================================================
// v0.8.0: NaN parameters outside the support (review R72)
// ============================================================================

/**
 * @brief Tests that a NaN parameter gives NaN even where a shortcut returned a fixed value
 * @test x outside the support returned 0, 1 or Inf before the parameters were looked at, so
 *       exponential_cdf(-1, NaN) was 0 and gamma_sf(0, NaN, 1) was 1; R returns NaN for any NaN argument
 */
TEST(DistributionsV080Test, NaNParameterOutsideSupport) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(statcpp::uniform_cdf(2.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::uniform_cdf(-1.0, 0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::normal_quantile(0.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::normal_quantile(1.0, 0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::exponential_pdf(-1.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::exponential_cdf(-inf, nan)));
    EXPECT_TRUE(std::isnan(statcpp::exponential_quantile(1.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::gamma_pdf(0.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::gamma_cdf(-1.0, 2.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::gamma_sf(0.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::gamma_quantile(0.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::beta_pdf(2.0, nan, 3.0)));
    EXPECT_TRUE(std::isnan(statcpp::beta_cdf(inf, 2.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::beta_quantile(1.0, nan, 3.0)));
    EXPECT_TRUE(std::isnan(statcpp::chisq_pdf(-1.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::chisq_cdf(0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::chisq_sf(-inf, nan)));
    EXPECT_TRUE(std::isnan(statcpp::chisq_quantile(1.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::f_pdf(0.0, nan, 4.0)));
    EXPECT_TRUE(std::isnan(statcpp::f_cdf(-1.0, 3.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::f_sf(0.0, nan, 4.0)));
    EXPECT_TRUE(std::isnan(statcpp::lognormal_pdf(0.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::lognormal_cdf(-1.0, 0.0, nan)));
    EXPECT_TRUE(std::isnan(statcpp::lognormal_quantile(1.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::weibull_pdf(-1.0, nan, 1.0)));
    EXPECT_TRUE(std::isnan(statcpp::weibull_quantile(0.0, 2.0, nan)));
    // Valid parameters keep the fixed values outside the support
    EXPECT_EQ(statcpp::exponential_cdf(-1.0, 1.0), 0.0);
    EXPECT_EQ(statcpp::gamma_sf(0.0, 2.0, 1.0), 1.0);
    EXPECT_EQ(statcpp::normal_quantile(1.0, 0.0, 1.0), inf);
}
