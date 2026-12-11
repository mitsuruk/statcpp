#include <gtest/gtest.h>
#include "statcpp/discrete_distributions.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

// ============================================================================
// Binomial Coefficient Tests
// ============================================================================

/**
 * @brief Test binomial coefficient with known values.
 * @test Verifies binomial coefficient calculation for known combinations.
 */
TEST(BinomialCoefTest, KnownValues) {
    EXPECT_NEAR(statcpp::binomial_coef(5, 0), 1.0, 1e-10);
    EXPECT_NEAR(statcpp::binomial_coef(5, 5), 1.0, 1e-10);
    EXPECT_NEAR(statcpp::binomial_coef(5, 2), 10.0, 1e-10);
    EXPECT_NEAR(statcpp::binomial_coef(10, 3), 120.0, 1e-10);
}

/**
 * @brief Test binomial coefficient with out-of-range values.
 * @test Verifies that binomial coefficient returns 0 when k > n.
 */
TEST(BinomialCoefTest, OutOfRange) {
    EXPECT_DOUBLE_EQ(statcpp::binomial_coef(5, 6), 0.0);
}

// ============================================================================
// Binomial Distribution Tests
// ============================================================================

/**
 * @brief Test binomial PMF with basic values.
 * @test Verifies PMF calculation and that sum of all PMF values equals 1.
 */
TEST(BinomialPmfTest, BasicValues) {
    // Fair coin, 10 flips
    std::uint64_t n = 10;
    double p = 0.5;

    // P(X=5) should be maximum for symmetric binomial
    EXPECT_NEAR(statcpp::binomial_pmf(5, n, p), 0.2461, 1e-3);
    // Sum of all PMF should be 1
    double sum = 0.0;
    for (std::uint64_t k = 0; k <= n; ++k) {
        sum += statcpp::binomial_pmf(k, n, p);
    }
    EXPECT_NEAR(sum, 1.0, 1e-10);
}

/**
 * @brief Test binomial PMF edge cases.
 * @test Verifies PMF behavior at boundary values (p=0, p=1, k>n).
 */
TEST(BinomialPmfTest, EdgeCases) {
    EXPECT_DOUBLE_EQ(statcpp::binomial_pmf(0, 10, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::binomial_pmf(10, 10, 1.0), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::binomial_pmf(5, 10, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::binomial_pmf(11, 10, 0.5), 0.0);
}

/**
 * @brief Test binomial CDF with basic values.
 * @test Verifies CDF calculation and that CDF at maximum equals 1.
 */
TEST(BinomialCdfTest, BasicValues) {
    std::uint64_t n = 10;
    double p = 0.5;

    EXPECT_NEAR(statcpp::binomial_cdf(4, n, p), 0.377, 1e-2);
    EXPECT_DOUBLE_EQ(statcpp::binomial_cdf(10, n, p), 1.0);
}

/**
 * @brief Test inverse relationship between binomial CDF and quantile.
 * @test Verifies that cdf(quantile(p)) >= p and cdf(quantile(p)-1) < p.
 */
TEST(BinomialQuantileTest, InverseProperty) {
    std::uint64_t n = 20;
    double p = 0.3;
    double prob = 0.7;

    std::uint64_t k = statcpp::binomial_quantile(prob, n, p);
    EXPECT_GE(statcpp::binomial_cdf(k, n, p), prob);
    if (k > 0) {
        EXPECT_LT(statcpp::binomial_cdf(k - 1, n, p), prob);
    }
}

/**
 * @brief Test binomial random number generator.
 * @test Verifies that generated random numbers are within valid range [0, n].
 */
TEST(BinomialRandTest, InRange) {
    statcpp::set_seed(42);
    std::uint64_t n = 10;
    double p = 0.3;
    for (int i = 0; i < 100; ++i) {
        std::uint64_t r = statcpp::binomial_rand(n, p);
        EXPECT_LE(r, n);
    }
}

// ============================================================================
// Poisson Distribution Tests
// ============================================================================

/**
 * @brief Test Poisson PMF with basic values.
 * @test Verifies PMF calculation and that sum of PMF values converges to 1.
 */
TEST(PoissonPmfTest, BasicValues) {
    double lambda = 3.0;

    // Sum of PMF should be approximately 1
    double sum = 0.0;
    for (std::uint64_t k = 0; k <= 30; ++k) {
        sum += statcpp::poisson_pmf(k, lambda);
    }
    EXPECT_NEAR(sum, 1.0, 1e-10);

    // Known value
    EXPECT_NEAR(statcpp::poisson_pmf(3, lambda), std::exp(-3.0) * 27.0 / 6.0, 1e-10);
}

/**
 * @brief Test Poisson PMF with lambda=0.
 * @test Verifies PMF behavior when lambda=0 (all mass at k=0).
 */
TEST(PoissonPmfTest, ZeroLambda) {
    EXPECT_DOUBLE_EQ(statcpp::poisson_pmf(0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::poisson_pmf(1, 0.0), 0.0);
}

/**
 * @brief Test Poisson CDF with basic values.
 * @test Verifies that CDF is monotonically increasing.
 */
TEST(PoissonCdfTest, BasicValues) {
    double lambda = 5.0;

    // CDF should be monotonically increasing
    double prev = 0.0;
    for (std::uint64_t k = 0; k <= 20; ++k) {
        double curr = statcpp::poisson_cdf(k, lambda);
        EXPECT_GE(curr, prev);
        prev = curr;
    }
}

/**
 * @brief Tests Poisson lower tails far below machine epsilon (v0.7.0, R18)
 * @test P(X <= 0) = e^(-lambda) and P(X <= 1) = e^(-lambda) (1 + lambda). Before v0.7.0 the
 *       CDF was 1 - P(k + 1, lambda) and returned 0 for both.
 */
TEST(PoissonCdfV070Test, LowerTailFarBelowEpsilon) {
    EXPECT_NEAR(statcpp::poisson_cdf(0, 50.0) / std::exp(-50.0), 1.0, 1e-13);
    EXPECT_NEAR(statcpp::poisson_cdf(1, 100.0) / (std::exp(-100.0) * 101.0), 1.0, 1e-13);
}

/**
 * @brief Test inverse relationship between Poisson CDF and quantile.
 * @test Verifies that cdf(quantile(p)) >= p and cdf(quantile(p)-1) < p.
 */
TEST(PoissonQuantileTest, InverseProperty) {
    double lambda = 4.0;
    double p = 0.8;

    std::uint64_t k = statcpp::poisson_quantile(p, lambda);
    EXPECT_GE(statcpp::poisson_cdf(k, lambda), p);
    if (k > 0) {
        EXPECT_LT(statcpp::poisson_cdf(k - 1, lambda), p);
    }
}

// ============================================================================
// Geometric Distribution Tests
// ============================================================================

/**
 * @brief Test geometric PMF with basic values.
 * @test Verifies PMF calculation and that sum converges to 1.
 */
TEST(GeometricPmfTest, BasicValues) {
    double p = 0.3;

    // P(X=0) = p
    EXPECT_NEAR(statcpp::geometric_pmf(0, p), p, 1e-10);
    // P(X=1) = (1-p)*p
    EXPECT_NEAR(statcpp::geometric_pmf(1, p), (1.0 - p) * p, 1e-10);

    // Sum should converge to 1
    double sum = 0.0;
    for (std::uint64_t k = 0; k <= 50; ++k) {
        sum += statcpp::geometric_pmf(k, p);
    }
    EXPECT_NEAR(sum, 1.0, 1e-6);
}

/**
 * @brief Test geometric CDF formula.
 * @test Verifies CDF using closed-form formula: CDF = 1 - (1-p)^(k+1).
 */
TEST(GeometricCdfTest, Formula) {
    double p = 0.4;
    std::uint64_t k = 3;

    // CDF = 1 - (1-p)^(k+1)
    double expected = 1.0 - std::pow(1.0 - p, k + 1);
    EXPECT_NEAR(statcpp::geometric_cdf(k, p), expected, 1e-10);
}

/**
 * @brief Test inverse relationship between geometric CDF and quantile.
 * @test Verifies that cdf(quantile(p)) >= p.
 */
TEST(GeometricQuantileTest, InverseProperty) {
    double p = 0.25;
    double prob = 0.9;

    std::uint64_t k = statcpp::geometric_quantile(prob, p);
    EXPECT_GE(statcpp::geometric_cdf(k, p), prob);
}

// ============================================================================
// Negative Binomial Distribution Tests
// ============================================================================

/**
 * @brief Test negative binomial PMF special case: NB(r=1) = Geometric.
 * @test Verifies that negative binomial reduces to geometric when r=1.
 */
TEST(NbinomPmfTest, GeometricSpecialCase) {
    // Negative binomial with r=1 is geometric
    double p = 0.3;
    for (std::uint64_t k = 0; k <= 10; ++k) {
        EXPECT_NEAR(statcpp::nbinom_pmf(k, 1.0, p), statcpp::geometric_pmf(k, p), 1e-10);
    }
}

/**
 * @brief Test negative binomial PMF sum.
 * @test Verifies that sum of PMF values converges to 1.
 */
TEST(NbinomPmfTest, SumToOne) {
    double r = 3.0, p = 0.4;
    double sum = 0.0;
    for (std::uint64_t k = 0; k <= 100; ++k) {
        sum += statcpp::nbinom_pmf(k, r, p);
    }
    EXPECT_NEAR(sum, 1.0, 1e-6);
}

/**
 * @brief Test negative binomial CDF special case: NB(r=1) = Geometric.
 * @test Verifies that negative binomial CDF reduces to geometric CDF when r=1.
 */
TEST(NbinomCdfTest, GeometricSpecialCase) {
    double p = 0.3;
    for (std::uint64_t k = 0; k <= 10; ++k) {
        EXPECT_NEAR(statcpp::nbinom_cdf(k, 1.0, p), statcpp::geometric_cdf(k, p), 1e-10);
    }
}

/**
 * @brief Test inverse relationship between negative binomial CDF and quantile.
 * @test Verifies that cdf(quantile(p)) >= p and cdf(quantile(p)-1) < p.
 */
TEST(NbinomQuantileTest, InverseProperty) {
    double r = 5.0, p = 0.4;
    double prob = 0.75;

    std::uint64_t k = statcpp::nbinom_quantile(prob, r, p);
    EXPECT_GE(statcpp::nbinom_cdf(k, r, p), prob);
    if (k > 0) {
        EXPECT_LT(statcpp::nbinom_cdf(k - 1, r, p), prob);
    }
}

// ============================================================================
// Hypergeometric Distribution Tests
// ============================================================================

/**
 * @brief Test hypergeometric PMF with basic values.
 * @test Verifies PMF calculation and that sum of all PMF values equals 1.
 */
TEST(HypergeomPmfTest, BasicValues) {
    // Urn with 20 balls, 7 white, draw 12
    std::uint64_t N = 20, K = 7, n = 12;

    // Sum of PMF should be 1
    double sum = 0.0;
    for (std::uint64_t k = 0; k <= std::min(n, K); ++k) {
        sum += statcpp::hypergeom_pmf(k, N, K, n);
    }
    EXPECT_NEAR(sum, 1.0, 1e-10);
}

/**
 * @brief Test hypergeometric PMF boundary cases.
 * @test Verifies PMF behavior when all or no successes are in population.
 */
TEST(HypergeomPmfTest, BoundaryCase) {
    // All successes: N=K
    EXPECT_DOUBLE_EQ(statcpp::hypergeom_pmf(5, 10, 10, 5), 1.0);
    // No successes: K=0
    EXPECT_DOUBLE_EQ(statcpp::hypergeom_pmf(0, 10, 0, 5), 1.0);
    EXPECT_DOUBLE_EQ(statcpp::hypergeom_pmf(1, 10, 0, 5), 0.0);
}

/**
 * @brief Test hypergeometric CDF monotonicity.
 * @test Verifies that CDF is monotonically increasing and reaches 1.
 */
TEST(HypergeomCdfTest, Monotonicity) {
    std::uint64_t N = 50, K = 20, n = 15;

    double prev = 0.0;
    for (std::uint64_t k = 0; k <= std::min(n, K); ++k) {
        double curr = statcpp::hypergeom_cdf(k, N, K, n);
        EXPECT_GE(curr, prev);
        prev = curr;
    }
    EXPECT_DOUBLE_EQ(statcpp::hypergeom_cdf(std::min(n, K), N, K, n), 1.0);
}

/**
 * @brief Test inverse relationship between hypergeometric CDF and quantile.
 * @test Verifies that cdf(quantile(p)) >= p.
 */
TEST(HypergeomQuantileTest, InverseProperty) {
    std::uint64_t N = 30, K = 10, n = 8;
    double p = 0.6;

    std::uint64_t k = statcpp::hypergeom_quantile(p, N, K, n);
    EXPECT_GE(statcpp::hypergeom_cdf(k, N, K, n), p);
}

/**
 * @brief Test hypergeometric random number generator.
 * @test Verifies that generated random numbers are within valid range.
 */
TEST(HypergeomRandTest, InRange) {
    statcpp::set_seed(42);
    std::uint64_t N = 100, K = 30, n = 20;

    for (int i = 0; i < 100; ++i) {
        std::uint64_t r = statcpp::hypergeom_rand(N, K, n);
        EXPECT_LE(r, std::min(n, K));
        EXPECT_GE(r, (n > N - K) ? n - (N - K) : 0);
    }
}

// ============================================================================
// Invalid Input Tests
// ============================================================================

/**
 * @brief Test exception handling for invalid discrete distribution parameters.
 * @test Verifies that appropriate exceptions are thrown for invalid parameters.
 */
TEST(DiscreteDistributionExceptionTest, InvalidParameters) {
    // Binomial: p out of range
    EXPECT_THROW(statcpp::binomial_pmf(5, 10, -0.1), std::invalid_argument);
    EXPECT_THROW(statcpp::binomial_pmf(5, 10, 1.1), std::invalid_argument);

    // Poisson: negative lambda
    EXPECT_THROW(statcpp::poisson_pmf(5, -1.0), std::invalid_argument);

    // Geometric: p <= 0 or p > 1
    EXPECT_THROW(statcpp::geometric_pmf(5, 0.0), std::invalid_argument);
    EXPECT_THROW(statcpp::geometric_pmf(5, 1.1), std::invalid_argument);

    // Negative binomial: r <= 0 or p out of range
    EXPECT_THROW(statcpp::nbinom_pmf(5, 0.0, 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_pmf(5, 3.0, 0.0), std::invalid_argument);

    // Hypergeometric: K > N or n > N
    EXPECT_THROW(statcpp::hypergeom_pmf(5, 10, 15, 5), std::invalid_argument);
    EXPECT_THROW(statcpp::hypergeom_pmf(5, 10, 5, 15), std::invalid_argument);
}

// ============================================================================
// Quantile prob == 1.0 boundary (review #2): must not cast +inf to uint64 (UB).
// Infinite-support distributions return the maximum representable value.
// ============================================================================

/// @brief 正常系境界: poisson_quantile(1.0) は uint64 最大値を返す(UB回避)
TEST(PoissonQuantileTest, ProbOneReturnsMax) {
    EXPECT_EQ(statcpp::poisson_quantile(1.0, 5.0),
              std::numeric_limits<std::uint64_t>::max());
}

/// @brief 正常系境界: geometric_quantile(1.0) は uint64 最大値を返す(UB回避)
TEST(GeometricQuantileTest, ProbOneReturnsMax) {
    EXPECT_EQ(statcpp::geometric_quantile(1.0, 0.5),
              std::numeric_limits<std::uint64_t>::max());
}

/// @brief 正常系境界: nbinom_quantile(1.0) は uint64 最大値を返す(UB回避)
TEST(NbinomQuantileTest, ProbOneReturnsMax) {
    EXPECT_EQ(statcpp::nbinom_quantile(1.0, 3.0, 0.4),
              std::numeric_limits<std::uint64_t>::max());
}

// ============================================================================
// NaN Handling (v0.5.0, docs/NAN_POLICY.md)
// ============================================================================

/**
 * @brief Tests that integer-valued random generation rejects a NaN parameter
 * @test Verifies that a NaN parameter throws, since a std::uint64_t result cannot represent NA (NAN_POLICY section 5)
 */
TEST(DiscreteRandNanTest, NaNParameterThrows) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(statcpp::poisson_rand(nan), std::invalid_argument);
    EXPECT_THROW(statcpp::geometric_rand(nan), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_rand(nan, 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_rand(3.0, nan), std::invalid_argument);
}

/**
 * @brief Tests that discrete_uniform_quantile rejects a NaN probability
 * @test Verifies it throws, since an integer quantile cannot represent NA (it was undefined behaviour)
 */
TEST(DiscreteQuantileNanTest, DiscreteUniformThrows) {
    EXPECT_THROW(statcpp::discrete_uniform_quantile(std::numeric_limits<double>::quiet_NaN(), 1, 6),
                 std::invalid_argument);
}

/**
 * @brief Tests that the integer-valued quantiles and generators reject NaN
 * @test Verifies they throw, since an integer result cannot represent NA (they used to return arbitrary integers)
 */
TEST(DiscreteQuantileNanTest, IntegerResultsThrow) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(statcpp::binomial_quantile(nan, 10, 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::binomial_quantile(0.5, 10, nan), std::invalid_argument);
    EXPECT_THROW(statcpp::poisson_quantile(nan, 3.0), std::invalid_argument);
    EXPECT_THROW(statcpp::poisson_quantile(0.5, nan), std::invalid_argument);
    EXPECT_THROW(statcpp::geometric_quantile(nan, 0.3), std::invalid_argument);
    EXPECT_THROW(statcpp::geometric_quantile(0.5, nan), std::invalid_argument);
    EXPECT_THROW(statcpp::hypergeom_quantile(nan, 20, 7, 12), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_quantile(nan, 3.0, 0.4), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_quantile(0.5, nan, 0.4), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_quantile(0.5, 3.0, nan), std::invalid_argument);
    EXPECT_THROW(statcpp::bernoulli_quantile(nan, 0.3), std::invalid_argument);
    EXPECT_THROW(statcpp::bernoulli_quantile(0.5, nan), std::invalid_argument);
    EXPECT_THROW(statcpp::binomial_rand(10, nan), std::invalid_argument);
    EXPECT_THROW(statcpp::bernoulli_rand(nan), std::invalid_argument);
}

// ============================================================================
// Integer range checks (v0.5.1)
// ============================================================================

/**
 * @brief Tests that quantiles beyond std::uint64_t throw
 * @test Verifies an exception for a huge or infinite mean; v0.5.0 cast 1e30 to uint64 (undefined behaviour)
 */
TEST(DiscreteQuantileRangeTest, TooLargeThrows) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(statcpp::poisson_quantile(0.5, 1e30), std::invalid_argument);
    EXPECT_THROW(statcpp::poisson_quantile(0.5, inf), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_quantile(0.5, 1e10, 1e-10), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_quantile(0.5, inf, 0.5), std::invalid_argument);
}

/**
 * @brief Tests ordinary quantiles are unchanged
 * @test Verifies qpois(0.5, 3) = 3 and qnbinom(0.5, 3, 0.4) = 4 (R)
 */
TEST(DiscreteQuantileRangeTest, OrdinaryValuesUnchanged) {
    EXPECT_EQ(statcpp::poisson_quantile(0.5, 3.0), 3u);
    EXPECT_EQ(statcpp::nbinom_quantile(0.5, 3.0, 0.4), 4u);
}

/**
 * @brief Tests the discrete uniform distribution over the full int64 range
 * @test Verifies results without signed overflow; v0.5.0 computed b - a + 1 in int64 (undefined behaviour)
 */
TEST(DiscreteUniformRangeTest, FullInt64Range) {
    const std::int64_t lo = std::numeric_limits<std::int64_t>::min();
    const std::int64_t hi = std::numeric_limits<std::int64_t>::max();
    EXPECT_DOUBLE_EQ(statcpp::discrete_uniform_pmf(0, lo, hi), std::ldexp(1.0, -64));
    EXPECT_DOUBLE_EQ(statcpp::discrete_uniform_cdf(-1, lo, hi), 0.5);
    EXPECT_EQ(statcpp::discrete_uniform_quantile(0.0, lo, hi), lo);
    EXPECT_EQ(statcpp::discrete_uniform_quantile(1.0, lo, hi), hi);
    // The exact answer is -1; above 2^53 the quantile is accurate only to double precision
    const std::int64_t median = statcpp::discrete_uniform_quantile(0.5, lo, hi);
    EXPECT_GE(median, -1);
    EXPECT_LE(median, 0);
}

/**
 * @brief Tests that ordinary discrete uniform results are unchanged
 * @test Verifies a die (1..6) and a range around zero
 */
TEST(DiscreteUniformRangeTest, OrdinaryValuesUnchanged) {
    EXPECT_DOUBLE_EQ(statcpp::discrete_uniform_pmf(3, 1, 6), 1.0 / 6.0);
    EXPECT_DOUBLE_EQ(statcpp::discrete_uniform_cdf(2, 1, 6), 2.0 / 6.0);
    EXPECT_EQ(statcpp::discrete_uniform_quantile(0.5, 1, 6), 3);
    EXPECT_EQ(statcpp::discrete_uniform_quantile(0.0, -5, 5), -5);
    EXPECT_EQ(statcpp::discrete_uniform_quantile(1.0, -5, 5), 5);
    EXPECT_EQ(statcpp::discrete_uniform_quantile(0.5, -5, 5), 0);
}

// ============================================================================
// v0.8.0: random generators with parameters that hang or overflow (review R38)
// ============================================================================

/**
 * @brief Tests that parameters which made the generators hang now throw
 * @test nbinom_rand(Inf, 0.5) and binomial_rand(UINT64_MAX, 0.5) never returned (libc++)
 */
TEST(DiscreteRandV080Test, HangingParametersThrow) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(statcpp::nbinom_rand(inf, 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::binomial_rand(std::numeric_limits<std::uint64_t>::max(), 0.5),
                 std::invalid_argument);
}

/**
 * @brief Tests that results which cannot be represented throw instead of saturating
 * @test poisson_rand(1e20), poisson_rand(Inf), geometric_rand(1e-300) and nbinom_rand(1, 1e-320)
 *       returned UINT64_MAX silently; R returns NA with a warning
 */
TEST(DiscreteRandV080Test, UnrepresentableResultsThrow) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(statcpp::poisson_rand(1e20), std::invalid_argument);
    EXPECT_THROW(statcpp::poisson_rand(inf), std::invalid_argument);
    EXPECT_THROW(statcpp::geometric_rand(1e-300), std::invalid_argument);
    EXPECT_THROW(statcpp::nbinom_rand(1.0, 1e-320), std::invalid_argument);
}

/**
 * @brief Tests the degenerate success probabilities p = 0 and p = 1
 * @test They violated the preconditions of std::geometric_distribution and std::gamma_distribution
 */
TEST(DiscreteRandV080Test, DegenerateProbabilities) {
    statcpp::set_seed(1);
    EXPECT_EQ(statcpp::binomial_rand(10, 0.0), 0u);
    EXPECT_EQ(statcpp::binomial_rand(10, 1.0), 10u);
    EXPECT_EQ(statcpp::geometric_rand(1.0), 0u);
    EXPECT_EQ(statcpp::nbinom_rand(2.0, 1.0), 0u);
}

// ============================================================================
// v0.8.1: geometric_rand for tiny p under libstdc++
// ============================================================================

/**
 * @brief Draws n values of geometric_rand(p) and returns their mean and variance relative to the
 *        theoretical (1 - p) / p and (1 - p) / p^2
 * @param p Success probability
 * @param n Number of draws
 * @return {mean / theoretical mean, variance / theoretical variance}
 */
static std::pair<double, double> geometric_moment_ratios(double p, int n)
{
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = static_cast<double>(statcpp::geometric_rand(p));
        sum += v;
        sum_sq += v * v;
    }
    const double mean = sum / n;
    const double var = (sum_sq - n * mean * mean) / (n - 1);
    return {mean / ((1.0 - p) / p), var / ((1.0 - p) / (p * p))};
}

/**
 * @brief Tests the moments of geometric_rand for p below the double epsilon
 * @test libstdc++'s std::geometric_distribution computes log(1.0 - p), which is 0 for p = 2.2e-18, so
 *       every draw was undefined behaviour (all 0 on arm64; values above INT64_MAX on x86-64), and for
 *       p = 1e-16 the rounding of 1 - p gave a mean 0.90 and a variance 0.80 of the theoretical ones.
 *       With 20000 draws the relative standard error is about 0.7% for the mean and 2% for the variance.
 */
TEST(DiscreteRandV081Test, GeometricTinyProbabilityMoments) {
    statcpp::set_seed(42);
    for (double p : {2.2e-18, 1e-16}) {
        const auto [mean_ratio, var_ratio] = geometric_moment_ratios(p, 20000);
        EXPECT_NEAR(mean_ratio, 1.0, 0.04) << "p = " << p;
        EXPECT_NEAR(var_ratio, 1.0, 0.1) << "p = " << p;
    }
}

/**
 * @brief Tests the moments of geometric_rand for an ordinary p
 * @test Guards the inversion algorithm that replaced std::geometric_distribution
 */
TEST(DiscreteRandV081Test, GeometricOrdinaryProbabilityMoments) {
    statcpp::set_seed(42);
    const auto [mean_ratio, var_ratio] = geometric_moment_ratios(0.3, 20000);
    EXPECT_NEAR(mean_ratio, 1.0, 0.04);
    EXPECT_NEAR(var_ratio, 1.0, 0.1);
}

/**
 * @brief Tests that a seeded geometric_rand gives the same draws under every standard library
 * @test std::geometric_distribution is implementation-defined, so libstdc++ and libc++ gave
 *       different draws for the same seed (0 0 1 0 1 6 and 0 0 1 3 2 2). The inversion uses only
 *       std::mt19937_64 and std::uniform_real_distribution, which gave the same draws under both;
 *       the CI runs this test on GCC and Clang.
 */
TEST(DiscreteRandV081Test, GeometricSeededDrawsArePortable) {
    statcpp::set_seed(1);
    const std::vector<std::uint64_t> expected = {5, 5, 2, 10, 2, 0};
    std::vector<std::uint64_t> actual;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        actual.push_back(statcpp::geometric_rand(0.3));
    }
    EXPECT_EQ(actual, expected);
}

/**
 * @brief Tests nbinom_rand when the gamma draw exceeds the representable range
 * @test For r = 1 and p = 1.0869565217391304e-19 the mean is just below 2^63, and the gamma draw
 *       that is the Poisson mean is 2^64 or more with probability 13%. libstdc++'s
 *       std::poisson_distribution then never returned, and libc++ saturated at UINT64_MAX. A
 *       draw of 2^63 or more (probability 37%) now throws, as poisson_rand() does
 */
TEST(DiscreteRandV081Test, NbinomHugeGammaDrawThrows) {
    statcpp::set_seed(42);
    int thrown = 0;
    int returned = 0;
    for (int i = 0; i < 200; ++i) {
        try {
            const std::uint64_t v = statcpp::nbinom_rand(1.0, 1.0869565217391304e-19);
            EXPECT_LT(v, std::numeric_limits<std::uint64_t>::max());
            ++returned;
        } catch (const std::invalid_argument&) {
            ++thrown;
        }
    }
    EXPECT_GT(thrown, 0);
    EXPECT_GT(returned, 0);
}

// ============================================================================
// v0.8.0: quantiles at exact CDF steps (review R33)
// ============================================================================

/**
 * @brief Tests binomial quantiles at probabilities that are exact steps of Bin(n, 0.5)
 * @test The CDF came out a few ulp below the step, so the next value was returned:
 *       binomial_quantile(0.5, 7, 0.5) gave 4 instead of 3, and 38 of the 51 odd n up to 101
 *       had a wrong median. The steps of Bin(n, 0.5) are dyadic and exactly representable
 */
TEST(DiscreteQuantileV080Test, BinomialExactSteps) {
    EXPECT_EQ(statcpp::binomial_quantile(0.75, 2, 0.5), 1u);
    EXPECT_EQ(statcpp::binomial_quantile(0.875, 3, 0.5), 2u);
    EXPECT_EQ(statcpp::binomial_quantile(0.0625, 4, 0.5), 0u);
    for (std::uint64_t n = 1; n <= 101; n += 2) {
        ASSERT_EQ(statcpp::binomial_quantile(0.5, n, 0.5), (n - 1) / 2) << "n = " << n;
    }
    // Every step of Bin(n, 0.5) for n <= 50: P(X <= k) = sum_{j<=k} C(n, j) / 2^n
    for (std::uint64_t n = 1; n <= 50; ++n) {
        double c = 1.0;
        double acc = 0.0;
        for (std::uint64_t k = 0; k < n; ++k) {
            acc += c;
            ASSERT_EQ(statcpp::binomial_quantile(std::ldexp(acc, -static_cast<int>(n)), n, 0.5), k)
                << "n = " << n << ", k = " << k;
            c = c * static_cast<double>(n - k) / static_cast<double>(k + 1);
        }
    }
}

/**
 * @brief Tests the other discrete quantiles at exact steps
 * @test geometric_quantile(1 - 0.75^3, 0.25) gave 3 (R: 2); poisson_quantile(exp(-1), 1) gave 1 (R: 0);
 *       hypergeom_quantile(1 - 1/210, 10, 4, 4) gave 4 (R: 3)
 */
TEST(DiscreteQuantileV080Test, OtherDistributionsExactSteps) {
    EXPECT_EQ(statcpp::geometric_quantile(0.578125, 0.25), 2u);
    EXPECT_EQ(statcpp::poisson_quantile(std::exp(-1.0), 1.0), 0u);
    EXPECT_EQ(statcpp::hypergeom_quantile(1.0 - 1.0 / 210.0, 10, 4, 4), 3u);
    EXPECT_EQ(statcpp::hypergeom_quantile(1.0 / 210.0, 10, 4, 4), 0u);
    for (std::uint64_t k = 0; k < 40; ++k) {
        const double c = statcpp::geometric_cdf(k, 0.05);
        if (c > 0.99) break;
        ASSERT_EQ(statcpp::geometric_quantile(c, 0.05), k) << "k = " << k;
    }
    for (std::uint64_t k = 0; k < 30; ++k) {
        ASSERT_EQ(statcpp::nbinom_quantile(statcpp::nbinom_cdf(k, 3.0, 0.4), 3.0, 0.4), k) << "k = " << k;
        ASSERT_EQ(statcpp::poisson_quantile(statcpp::poisson_cdf(k, 7.5), 7.5), k) << "k = " << k;
    }
}

/**
 * @brief Tests that hypergeom_cdf keeps the steps near 1
 * @test Summing from below gave P(X <= 3) of (10, 4, 4) a few ulp away from 1 - 1/210
 */
TEST(DiscreteQuantileV080Test, HypergeomUpperTailCdf) {
    EXPECT_NEAR(statcpp::hypergeom_cdf(3, 10, 4, 4), 1.0 - 1.0 / 210.0, 1e-16);
    EXPECT_EQ(statcpp::hypergeom_quantile(statcpp::hypergeom_cdf(3, 10, 4, 4), 10, 4, 4), 3u);
}

/**
 * @brief Tests the binomial CDF at a large number of trials (review R30)
 * @test binomial_cdf(5e6, 1e7, 0.5) was 0.47255; R's pbinom gives 0.50012615
 */
TEST(BetaincV080Test, BinomialCdfLargeN) {
    EXPECT_NEAR(statcpp::binomial_cdf(5000000, 10000000, 0.5), 0.50012615, 1e-6);
}

// ============================================================================
// v0.8.0: NaN parameters outside the support (review R72)
// ============================================================================

/**
 * @brief Tests that a NaN probability gives NaN even outside the support
 * @test binomial_cdf(7, 5, NaN) returned 1 and bernoulli_cdf(1, NaN) returned 1; R's pbinom gives NaN
 */
TEST(DiscreteDistributionsV080Test, NaNParameterOutsideSupport) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(std::isnan(statcpp::binomial_pmf(7, 5, nan)));
    EXPECT_TRUE(std::isnan(statcpp::binomial_cdf(7, 5, nan)));
    EXPECT_TRUE(std::isnan(statcpp::bernoulli_pmf(2, nan)));
    EXPECT_TRUE(std::isnan(statcpp::bernoulli_cdf(1, nan)));
    EXPECT_EQ(statcpp::binomial_cdf(7, 5, 0.3), 1.0);
}

// ============================================================================
// v0.8.0: negative binomial quantile search (review R42)
// ============================================================================

/**
 * @brief Tests that nbinom_quantile returns the smallest k with cdf(k) >= prob
 * @test The search of single steps stopped after 1e6 steps; the quantile is now bracketed and
 *       bisected. Checked against the CDF over a grid that includes quantiles of 0 and of order 1e7
 */
TEST(NbinomQuantileV080Test, SmallestKReachingProb) {
    for (double r : {0.001, 0.5, 3.0, 10.0}) {
        for (double p : {1e-6, 1e-3, 0.3, 0.9, 0.999}) {
            for (double prob : {1e-9, 0.01, 0.37, 0.5, 0.95, 0.9999}) {
                const std::uint64_t k = statcpp::nbinom_quantile(prob, r, p);
                EXPECT_GE(statcpp::nbinom_cdf(k, r, p), prob * (1.0 - 1e-12))
                    << "r = " << r << ", p = " << p << ", prob = " << prob;
                if (k > 0) {
                    EXPECT_LT(statcpp::nbinom_cdf(k - 1, r, p), prob)
                        << "r = " << r << ", p = " << p << ", prob = " << prob;
                }
            }
        }
    }
}
