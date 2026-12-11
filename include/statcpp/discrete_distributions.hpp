/**
 * @file discrete_distributions.hpp
 * @brief Discrete probability distribution functions
 *
 * This file provides probability mass functions (PMF), cumulative distribution functions (CDF),
 * quantile functions, and random number generation for discrete probability distributions
 * (binomial, Poisson, geometric, etc.).
 */

#pragma once

#include "statcpp/special_functions.hpp"
#include "statcpp/random_engine.hpp"
#include "statcpp/nan_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

namespace statcpp {

namespace detail {

/**
 * @brief Probability used by the discrete quantile searches
 *
 * The CDFs come out a little below an exact step (binomial_cdf(3, 7, 0.5) is
 * 0.49999999999999867), so comparing them with the exact probability returned the next value:
 * the median of Bin(7, 0.5) was 4 instead of 3 (review R33). The probability is lowered by
 * 1024 eps min(prob, 1 - prob), a left-continuity fuzz in the spirit of R's qbinom() but wider,
 * because binomial_cdf() can be off by about 300 eps relative. Scaling by min(prob, 1 - prob)
 * keeps the fuzz relative in the lower tail and keeps it from swallowing upper-tail quantiles
 * close to 1. A probability that lies within the fuzz above a step returns that step.
 *
 * @param prob Probability in (0, 1)
 * @return prob - 1024 eps min(prob, 1 - prob), minus another 4 eps above 0.5
 */
inline double discrete_quantile_target(double prob)
{
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    // Above 0.5 a CDF of the form 1 - Q also carries an absolute rounding error of a few eps
    const double absolute = prob > 0.5 ? 4.0 * kEps : 0.0;
    return prob - 1024.0 * kEps * std::min(prob, 1.0 - prob) - absolute;
}

} // namespace detail

// ============================================================================
// Helper: Log factorial and binomial coefficient
// ============================================================================

/**
 * @brief Calculate log factorial
 *
 * @param n Non-negative integer
 * @return Value of log(n!)
 */
inline double log_factorial(std::uint64_t n)
{
    if (n <= 1) return 0.0;
    return lgamma(static_cast<double>(n + 1));
}

/**
 * @brief Calculate log binomial coefficient
 *
 * Calculates log(C(n, k)) = log(n! / (k! * (n-k)!))
 *
 * @param n Total number of elements
 * @param k Number of elements to choose
 * @return Value of log(C(n, k))
 */
inline double log_binomial_coef(std::uint64_t n, std::uint64_t k)
{
    if (k > n) return -std::numeric_limits<double>::infinity();
    if (k == 0 || k == n) return 0.0;
    return log_factorial(n) - log_factorial(k) - log_factorial(n - k);
}

/**
 * @brief Calculate binomial coefficient
 *
 * Calculates C(n, k) = n! / (k! * (n-k)!)
 *
 * @param n Total number of elements
 * @param k Number of elements to choose
 * @return Value of C(n, k)
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double binomial_coef(std::uint64_t n, std::uint64_t k)
{
    if (k > n) return 0.0;
    return std::exp(log_binomial_coef(n, k));
}

// ============================================================================
// Binomial Distribution
// ============================================================================

/**
 * @brief Binomial distribution probability mass function (PMF)
 *
 * P(X = k) = C(n, k) * p^k * (1-p)^(n-k)
 *
 * @param k Number of successes
 * @param n Number of trials
 * @param p Probability of success in each trial
 * @return Probability P(X = k)
 * @throw std::invalid_argument If p is outside [0, 1]
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double binomial_pmf(std::uint64_t k, std::uint64_t n, double p)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_pmf: p must be in [0, 1]");
    }
    if (k > n) return 0.0;

    if (p == 0.0) return (k == 0) ? 1.0 : 0.0;
    if (p == 1.0) return (k == n) ? 1.0 : 0.0;

    double log_pmf = log_binomial_coef(n, k) + k * std::log(p) + (n - k) * std::log(1.0 - p);
    return std::exp(log_pmf);
}

/**
 * @brief Binomial distribution cumulative distribution function (CDF)
 *
 * Calculates P(X <= k).
 *
 * @param k Upper bound of number of successes
 * @param n Number of trials
 * @param p Probability of success in each trial
 * @return Cumulative probability P(X <= k)
 * @throw std::invalid_argument If p is outside [0, 1]
 */
inline double binomial_cdf(std::uint64_t k, std::uint64_t n, double p)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_cdf: p must be in [0, 1]");
    }
    if (k >= n) return 1.0;

    // Use regularized incomplete beta function
    // P(X <= k) = I_{1-p}(n-k, k+1)
    return betainc(static_cast<double>(n - k), static_cast<double>(k + 1), 1.0 - p);
}

/**
 * @brief Binomial distribution quantile function
 *
 * Returns the smallest k such that P(X <= k) >= prob.
 *
 * @param prob Probability value
 * @param n Number of trials
 * @param p Probability of success in each trial
 * @return Quantile
 * @throws std::invalid_argument If p or prob is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If prob or p is in an invalid range
 * @note A probability that is exactly a CDF step returns that value (since v0.8.0): the search
 *       compares the CDF with prob lowered by the fuzz of detail::discrete_quantile_target, because
 *       the CDF can be about 300 eps below an exact step. R's qbinom() uses a narrower fuzz and returns
 *       the next value for some steps (the median of Bin(n, 0.5) for 8 of the odd n up to 101).
 */
inline std::uint64_t binomial_quantile(double prob, std::uint64_t n, double p)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(prob, "binomial_quantile", "prob");
    detail::require_param_not_nan(p, "binomial_quantile", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_quantile: p must be in [0, 1]");
    }
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::binomial_quantile: prob must be in [0, 1]");
    }
    if (prob == 0.0) return 0;
    if (prob == 1.0) return n;

    // Binary search
    const double target = detail::discrete_quantile_target(prob);
    std::uint64_t lo = 0;
    std::uint64_t hi = n;

    while (lo < hi) {
        std::uint64_t mid = lo + (hi - lo) / 2;
        if (binomial_cdf(mid, n, p) < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    return lo;
}

namespace detail {

/// Largest mean accepted by the count generators: a draw near 2^63 still fits in uint64
inline constexpr double kRandResultLimit = 9223372036854775808.0;

} // namespace detail

/**
 * @brief Binomial distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param n Number of trials
 * @param p Probability of success in each trial
 * @param engine Random engine
 * @return Generated random number
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If p is outside [0, 1]
 * @throws std::invalid_argument If n exceeds 2^53
 */
template <typename Engine = default_random_engine>
std::uint64_t binomial_rand(std::uint64_t n, double p, Engine& engine)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(p, "binomial_rand", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_rand: p must be in [0, 1]");
    }
    // libc++ never returns for n = UINT64_MAX; beyond 2^53 the trial count is not even exactly
    // representable as the double mean n p (review R38)
    if (n > (std::uint64_t{1} << 53)) {
        throw std::invalid_argument("statcpp::binomial_rand: n must not exceed 2^53");
    }
    if (p == 0.0) return 0;
    if (p == 1.0) return n;
    std::binomial_distribution<std::uint64_t> dist(n, p);
    return dist(engine);
}

/**
 * @brief Binomial distribution random number generation (using default engine)
 *
 * @param n Number of trials
 * @param p Probability of success in each trial
 * @return Generated random number
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throws std::invalid_argument If n exceeds 2^53
 */
inline std::uint64_t binomial_rand(std::uint64_t n, double p)
{
    return binomial_rand(n, p, get_random_engine());
}

// ============================================================================
// Poisson Distribution
// ============================================================================

/**
 * @brief Poisson distribution probability mass function (PMF)
 *
 * P(X = k) = (lambda^k * e^(-lambda)) / k!
 *
 * @param k Number of event occurrences
 * @param lambda Mean rate (lambda > 0)
 * @return Probability P(X = k)
 * @throw std::invalid_argument If lambda is negative
 */
inline double poisson_pmf(std::uint64_t k, double lambda)
{
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_pmf: lambda must be non-negative");
    }
    if (lambda == 0.0) return (k == 0) ? 1.0 : 0.0;

    double log_pmf = k * std::log(lambda) - lambda - log_factorial(k);
    return std::exp(log_pmf);
}

/**
 * @brief Poisson distribution cumulative distribution function (CDF)
 *
 * Calculates P(X <= k).
 *
 * @param k Upper bound of number of event occurrences
 * @param lambda Mean rate
 * @return Cumulative probability P(X <= k)
 * @throw std::invalid_argument If lambda is negative
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 */
inline double poisson_cdf(std::uint64_t k, double lambda)
{
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_cdf: lambda must be non-negative");
    }
    if (lambda == 0.0) return 1.0;

    // P(X <= k) = Q(k+1, lambda) = 1 - P(k+1, lambda) (upper regularized incomplete gamma)
    return gammainc_upper(static_cast<double>(k + 1), lambda);
}

/**
 * @brief Poisson distribution quantile function
 *
 * @param p Probability value
 * @param lambda Mean rate
 * @return Quantile
 * @throws std::invalid_argument If lambda or p is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If lambda is negative or p is in an invalid range
 * @throws std::invalid_argument If lambda is infinite, or the quantile does not fit in std::uint64_t
 * @note A probability that is exactly a CDF step returns that value (since v0.8.0), through the
 *       fuzz of detail::discrete_quantile_target. Within a few eps of 1 the steps cannot be resolved.
 */
inline std::uint64_t poisson_quantile(double p, double lambda)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(p, "poisson_quantile", "p");
    detail::require_param_not_nan(lambda, "poisson_quantile", "lambda");
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_quantile: lambda must be non-negative");
    }
    // An infinite mean has no integer quantile (R's qpois gives NaN)
    detail::require_param_finite(lambda, "poisson_quantile", "lambda");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::poisson_quantile: p must be in [0, 1]");
    }
    if (p == 0.0) return 0;
    // Infinite support: prob == 1.0 has no finite quantile. Return the maximum
    // representable value instead of casting +inf to uint64 (undefined behavior).
    if (p == 1.0) return std::numeric_limits<std::uint64_t>::max();
    if (lambda == 0.0) return 0;

    // Start with Gaussian approximation
    double z = norm_quantile(p);
    double guess = lambda + z * std::sqrt(lambda);
    // A huge lambda puts the quantile beyond std::uint64_t; a plain cast would be undefined behaviour
    std::uint64_t k = detail::checked_unsigned_cast<std::uint64_t>(std::max(0.0, guess), "poisson_quantile");

    // Adjust up or down
    constexpr std::uint64_t kMaxIter = 1000000;
    std::uint64_t iter = 0;
    const double target = detail::discrete_quantile_target(p);
    while (k > 0 && poisson_cdf(k - 1, lambda) >= target) {
        --k;
        if (++iter >= kMaxIter) return k;
    }
    while (poisson_cdf(k, lambda) < target) {
        // The maximum value is reserved for p == 1, and ++k must not wrap around
        if (k >= std::numeric_limits<std::uint64_t>::max() - 1) {
            throw std::invalid_argument("statcpp::poisson_quantile: result is too large to represent");
        }
        ++k;
        if (++iter >= kMaxIter) return k;
    }

    return k;
}

/**
 * @brief Poisson distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param lambda Mean rate
 * @param engine Random engine
 * @return Generated random number
 * @throws std::invalid_argument If lambda is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If lambda is negative
 * @throws std::invalid_argument If lambda is 2^63 or more (the result cannot be represented)
 */
template <typename Engine = default_random_engine>
std::uint64_t poisson_rand(double lambda, Engine& engine)
{
    // std::uint64_t cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(lambda, "poisson_rand", "lambda");
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_rand: lambda must be non-negative");
    }
    // An infinite or huge lambda saturated silently at UINT64_MAX (review R38)
    if (lambda >= detail::kRandResultLimit) {
        throw std::invalid_argument("statcpp::poisson_rand: result is too large to represent");
    }
    std::poisson_distribution<std::uint64_t> dist(lambda);
    return dist(engine);
}

/**
 * @brief Poisson distribution random number generation (using default engine)
 *
 * @param lambda Mean rate
 * @return Generated random number
 * @throws std::invalid_argument If lambda is NaN (docs/NAN_POLICY.md section 5)
 * @throws std::invalid_argument If lambda is 2^63 or more (the result cannot be represented)
 */
inline std::uint64_t poisson_rand(double lambda)
{
    return poisson_rand(lambda, get_random_engine());
}

// ============================================================================
// Geometric Distribution
// ============================================================================

/**
 * @brief Geometric distribution probability mass function (PMF)
 *
 * P(X = k) = (1-p)^k * p
 * X = Number of failures before first success (support: k = 0, 1, 2, ...)
 *
 * @param k Number of failures
 * @param p Probability of success in each trial
 * @return Probability P(X = k)
 * @throw std::invalid_argument If p is outside (0, 1]
 */
inline double geometric_pmf(std::uint64_t k, double p)
{
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_pmf: p must be in (0, 1]");
    }
    if (p == 1.0) return (k == 0) ? 1.0 : 0.0;

    return std::pow(1.0 - p, static_cast<double>(k)) * p;
}

/**
 * @brief Geometric distribution cumulative distribution function (CDF)
 *
 * P(X <= k) = 1 - (1-p)^(k+1)
 *
 * @param k Upper bound of number of failures
 * @param p Probability of success in each trial
 * @return Cumulative probability P(X <= k)
 * @throw std::invalid_argument If p is outside (0, 1]
 */
inline double geometric_cdf(std::uint64_t k, double p)
{
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_cdf: p must be in (0, 1]");
    }
    if (p == 1.0) return 1.0;

    // -expm1((k + 1) log1p(-p)) keeps the accuracy for small p, and k + 1 in double cannot wrap
    return -std::expm1((static_cast<double>(k) + 1.0) * std::log1p(-p));
}

/**
 * @brief Geometric distribution quantile function (inverse CDF)
 *
 * @param prob Cumulative probability
 * @param p Probability of success in each trial
 * @return Smallest k such that P(X <= k) >= prob
 * @throws std::invalid_argument If p or prob is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If prob is outside [0, 1] or p is outside (0, 1]
 * @note Computed as ceil(log1p(-prob) / log1p(-p) - 1 - 1e-12), as R's qgeom() does (since v0.8.0),
 *       so a probability that is exactly a CDF step returns that value. Near 1 the rounding of prob
 *       itself limits the accuracy, and quantile(cdf(k)) can be k + 1 when cdf(k) > 0.9999.
 */
inline std::uint64_t geometric_quantile(double prob, double p)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(prob, "geometric_quantile", "prob");
    detail::require_param_not_nan(p, "geometric_quantile", "p");
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_quantile: p must be in (0, 1]");
    }
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::geometric_quantile: prob must be in [0, 1]");
    }
    if (prob == 0.0) return 0;
    // Infinite support: prob == 1.0 has no finite quantile. Return the maximum
    // representable value instead of casting +inf to uint64 (undefined behavior).
    if (prob == 1.0) return std::numeric_limits<std::uint64_t>::max();
    if (p == 1.0) return 0;

    // Q(prob) = ceil(log1p(-prob) / log1p(-p) - 1 - 1e-12), as R's qgeom() computes it: log1p keeps
    // the accuracy for small p, and the fuzz 1e-12 keeps a probability that lies exactly on a step
    // (1 - 0.75^3 for p = 0.25) from rounding up to the next value (review R33)
    const double k_real = std::ceil(std::log1p(-prob) / std::log1p(-p) - 1.0 - 1e-12);
    return detail::checked_unsigned_cast<std::uint64_t>(std::max(0.0, k_real), "geometric_quantile");
}

/**
 * @brief Geometric distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param p Probability of success in each trial
 * @param engine Random engine
 * @return Generated random number
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If p is outside (0, 1]
 * @throws std::invalid_argument If p is below 40 / 2^64 (the result cannot be represented)
 */
template <typename Engine = default_random_engine>
std::uint64_t geometric_rand(double p, Engine& engine)
{
    // std::uint64_t cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(p, "geometric_rand", "p");
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_rand: p must be in (0, 1]");
    }
    // For p below 40 / 2^64 a draw exceeds UINT64_MAX with probability above exp(-40) and
    // saturated silently; p = 1 violated the precondition of std::geometric_distribution
    // (review R38)
    if (p < 40.0 / 18446744073709551616.0) {
        throw std::invalid_argument("statcpp::geometric_rand: result is too large to represent");
    }
    if (p == 1.0) return 0;

    // Inversion: X = floor(log(U) / log(1 - p)) for U uniform on (0, 1]. std::geometric_distribution
    // is not used because libstdc++ computes log(1.0 - p), which is 0 for p below the double epsilon
    // (about 1.1e-16): every draw became -inf / 0 cast to an integer, undefined behaviour that gave 0
    // on arm64 and values above INT64_MAX on x86-64. For p near 1e-16 the rounding of 1 - p biased
    // the mean by up to 11%. log1p(-p) keeps the accuracy for small p, and the same algorithm makes
    // the draws identical under libstdc++ and libc++.
    const double log_q = std::log1p(-p);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    double draw = 0.0;
    do {
        double u = 0.0;
        do {
            u = unif(engine);
        } while (u <= 0.0);  // log(0) is -inf
        draw = std::floor(std::log(u) / log_q);
        // A draw of 2^64 or more needs U below about 2^-64 when p is near the 40 / 2^64 bound;
        // reject it, as libstdc++ does, rather than convert an unrepresentable value
    } while (draw >= 18446744073709551616.0);
    return static_cast<std::uint64_t>(draw);
}

/**
 * @brief Geometric distribution random number generation (using default engine)
 *
 * @param p Probability of success in each trial
 * @return Generated random number
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throws std::invalid_argument If p is below 40 / 2^64 (the result cannot be represented)
 */
inline std::uint64_t geometric_rand(double p)
{
    return geometric_rand(p, get_random_engine());
}

// ============================================================================
// Hypergeometric Distribution
// ============================================================================

/**
 * @brief Hypergeometric distribution probability mass function (PMF)
 *
 * P(X = k) = C(K, k) * C(N-K, n-k) / C(N, n)
 *
 * @param k Number of success draws
 * @param N Population size
 * @param K Number of success states in population
 * @param n Number of draws
 * @return Probability P(X = k)
 * @throw std::invalid_argument If parameters are invalid (K > N or n > N)
 */
inline double hypergeom_pmf(std::uint64_t k, std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_pmf: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_pmf: n must be <= N");
    }

    // k must be in valid range
    std::uint64_t k_min = (n > N - K) ? n - (N - K) : 0;
    std::uint64_t k_max = std::min(n, K);

    if (k < k_min || k > k_max) return 0.0;

    double log_pmf = log_binomial_coef(K, k) + log_binomial_coef(N - K, n - k) - log_binomial_coef(N, n);
    return std::exp(log_pmf);
}

/**
 * @brief Hypergeometric distribution cumulative distribution function (CDF)
 *
 * Calculates P(X <= k).
 *
 * @param k Upper bound of success draws
 * @param N Population size
 * @param K Number of success states in population
 * @param n Number of draws
 * @return Cumulative probability P(X <= k)
 * @throw std::invalid_argument If parameters are invalid
 */
inline double hypergeom_cdf(std::uint64_t k, std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_cdf: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_cdf: n must be <= N");
    }

    std::uint64_t k_min = (n > N - K) ? n - (N - K) : 0;
    std::uint64_t k_max = std::min(n, K);

    if (k >= k_max) return 1.0;

    // Above the mean, 1 - P(X > k) keeps the steps near 1 that a sum from below loses, and agrees
    // with hypergeom_quantile(), which searches the upper tail there (review R33)
    const double mean = static_cast<double>(n) * static_cast<double>(K) / static_cast<double>(N);
    if (static_cast<double>(k) >= mean) {
        double upper = 0.0;
        for (std::uint64_t i = k_max; i > k; --i) {
            upper += hypergeom_pmf(i, N, K, n);
        }
        return std::max(0.0, 1.0 - upper);
    }

    double sum = 0.0;
    for (std::uint64_t i = k_min; i <= k; ++i) {
        sum += hypergeom_pmf(i, N, K, n);
    }
    return std::min(1.0, sum);
}

/**
 * @brief Hypergeometric distribution quantile function (inverse CDF)
 *
 * @param p Cumulative probability
 * @param N Population size
 * @param K Number of success states in population
 * @param n Number of draws
 * @return Smallest k such that P(X <= k) >= p
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If parameters are outside valid range
 * @note A probability that is exactly a CDF step returns that value (since v0.8.0). Above 0.5 the
 *       upper tail is summed from the top and compared with 1 - prob, so steps near 1 are kept.
 */
inline std::uint64_t hypergeom_quantile(double p, std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(p, "hypergeom_quantile", "p");
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_quantile: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_quantile: n must be <= N");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::hypergeom_quantile: p must be in [0, 1]");
    }

    std::uint64_t k_min = (n > N - K) ? n - (N - K) : 0;
    std::uint64_t k_max = std::min(n, K);

    if (p == 0.0) return k_min;
    if (p == 1.0) return k_max;

    if (p <= 0.5) {
        const double target = detail::discrete_quantile_target(p);
        double cum = 0.0;
        for (std::uint64_t k = k_min; k <= k_max; ++k) {
            cum += hypergeom_pmf(k, N, K, n);
            if (cum >= target) return k;
        }
        return k_max;
    }

    // Above 0.5 the upper tail P(X > k) is summed from k_max downward and compared with 1 - p
    // (exact for p > 0.5): summing the probabilities from below lost the upper steps, for example
    // P(X <= 3) = 1 - 1/210 of (N, K, n) = (10, 4, 4) returned 4 (review R33)
    const double q = 1.0 - p;
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    // p itself is rounded near 1, so 1 - p is only accurate to a few eps absolute
    const double upper_target = q + 1024.0 * kEps * q + 4.0 * kEps;
    double upper = 0.0;  // P(X > k)
    std::uint64_t k = k_max;
    while (k > k_min) {
        const double next = upper + hypergeom_pmf(k, N, K, n);  // P(X > k - 1)
        if (next > upper_target) break;
        upper = next;
        --k;
    }
    return k;
}

/**
 * @brief Hypergeometric distribution random number generation
 *
 * Uses direct sampling method (suitable for moderate n).
 *
 * @tparam Engine Random engine type
 * @param N Population size
 * @param K Number of success states in population
 * @param n Number of draws
 * @param engine Random engine
 * @return Generated random number
 * @throw std::invalid_argument If parameters are invalid
 */
template <typename Engine = default_random_engine>
std::uint64_t hypergeom_rand(std::uint64_t N, std::uint64_t K, std::uint64_t n, Engine& engine)
{
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_rand: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_rand: n must be <= N");
    }

    // Direct sampling (for moderate n)
    std::uint64_t successes = 0;
    std::uint64_t population = N;
    std::uint64_t success_states = K;

    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    for (std::uint64_t i = 0; i < n; ++i) {
        double p = static_cast<double>(success_states) / static_cast<double>(population);
        if (uniform(engine) < p) {
            ++successes;
            --success_states;
        }
        --population;
    }

    return successes;
}

/**
 * @brief Hypergeometric distribution random number generation (using default engine)
 *
 * @param N Population size
 * @param K Number of success states in population
 * @param n Number of draws
 * @return Generated random number
 */
inline std::uint64_t hypergeom_rand(std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    return hypergeom_rand(N, K, n, get_random_engine());
}

// ============================================================================
// Negative Binomial Distribution
// ============================================================================

/**
 * @brief Negative binomial distribution probability mass function (PMF)
 *
 * P(X = k) = C(k+r-1, k) * p^r * (1-p)^k
 * X = Number of failures before r successes (support: k = 0, 1, 2, ...)
 *
 * @param k Number of failures
 * @param r Number of successes required (dispersion parameter, > 0, can be non-integer)
 * @param p Probability of success
 * @return Probability P(X = k)
 * @throw std::invalid_argument If r <= 0 or p is outside (0, 1]
 *
 * @note About parameterization:
 *       There are multiple parameterizations for the negative binomial distribution.
 *       This implementation uses the "number of failures" form (X = number of failures
 *       before r successes).
 *
 *       - R's dnbinom(x, size, prob): size=r, prob=p (same, counts failures)
 *       - Python scipy.stats.nbinom(k, n, p): n=r, p=p (same, counts failures)
 *       - Some textbooks: "number of trials until r successes" = X + r
 *
 *       There is also a "mean-dispersion" parameterization:
 *       - Mean μ = r(1-p)/p
 *       - Variance σ² = r(1-p)/p² = μ + μ²/r
 *       This form is commonly used for modeling overdispersed data (GLM, etc.).
 */
inline double nbinom_pmf(std::uint64_t k, double r, double p)
{
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_pmf: r must be positive");
    }
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_pmf: p must be in (0, 1]");
    }
    if (p == 1.0) return (k == 0) ? 1.0 : 0.0;

    double log_pmf = lgamma(k + r) - log_factorial(k) - lgamma(r)
                   + r * std::log(p) + k * std::log(1.0 - p);
    return std::exp(log_pmf);
}

/**
 * @brief Negative binomial distribution cumulative distribution function (CDF)
 *
 * P(X <= k) = I_p(r, k+1) (using incomplete beta function)
 *
 * @param k Upper bound of failures
 * @param r Number of successes required
 * @param p Probability of success
 * @return Cumulative probability P(X <= k)
 * @throw std::invalid_argument If r <= 0 or p is outside (0, 1]
 */
inline double nbinom_cdf(std::uint64_t k, double r, double p)
{
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_cdf: r must be positive");
    }
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_cdf: p must be in (0, 1]");
    }
    if (p == 1.0) return 1.0;

    return betainc(r, static_cast<double>(k + 1), p);
}

/**
 * @brief Negative binomial distribution quantile function (inverse CDF)
 *
 * @param prob Cumulative probability
 * @param r Number of successes required
 * @param p Probability of success
 * @return Smallest k such that P(X <= k) >= prob
 * @throws std::invalid_argument If p or prob or r is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If parameters are outside valid range
 * @throws std::invalid_argument If r is infinite, or the quantile does not fit in std::uint64_t
 * @note A probability that is exactly a CDF step returns that value (since v0.8.0), through the
 *       fuzz of detail::discrete_quantile_target. Within a few eps of 1 (cdf above 1 - 2e-15) the
 *       steps cannot be resolved and the result may be one lower, as with R's qnbinom().
 * @note The quantile is bracketed with doubling steps from a normal approximation and then bisected
 *       (since v0.8.0), so any quantile is found in O(log k) CDF evaluations. Before v0.8.0 a search
 *       of single steps stopped after 1e6 steps and returned an unconverged value.
 * @note For quantiles of order 1e9 and more the result is limited by nbinom_cdf, whose incomplete beta
 *       prefactor loses relative accuracy for a large second parameter (about 1e-6 at k = 5e9, p = 1e-9;
 *       review R41): qnbinom(0.9, 3, 1e-9) is 5322320334 in R and 5322324842 here.
 */
inline std::uint64_t nbinom_quantile(double prob, double r, double p)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(prob, "nbinom_quantile", "prob");
    detail::require_param_not_nan(r, "nbinom_quantile", "r");
    detail::require_param_not_nan(p, "nbinom_quantile", "p");
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_quantile: r must be positive");
    }
    detail::require_param_finite(r, "nbinom_quantile", "r");
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_quantile: p must be in (0, 1]");
    }
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_quantile: prob must be in [0, 1]");
    }
    if (prob == 0.0) return 0;
    // Infinite support: prob == 1.0 has no finite quantile. Return the maximum
    // representable value instead of casting +inf to uint64 (undefined behavior).
    if (prob == 1.0) return std::numeric_limits<std::uint64_t>::max();
    if (p == 1.0) return 0;

    // Start with Gaussian approximation
    double mean_val = r * (1.0 - p) / p;
    double var_val = r * (1.0 - p) / (p * p);
    double z = norm_quantile(prob);
    double guess = mean_val + z * std::sqrt(var_val);
    // A huge mean puts the quantile beyond std::uint64_t; a plain cast would be undefined behaviour
    std::uint64_t k = detail::checked_unsigned_cast<std::uint64_t>(std::max(0.0, guess), "nbinom_quantile");

    // Bracket the quantile with doubling steps from the guess, then bisect: O(log) CDF evaluations.
    // The former one-step search stopped after 1e6 steps and returned an unconverged value
    // (review R42: (0.001, 10, 10 / (10 + 1e7)) gave 1227822, R 2960517)
    const double target = detail::discrete_quantile_target(prob);
    auto reaches = [&](std::uint64_t j) { return nbinom_cdf(j, r, p) >= target; };
    // The maximum value is reserved for prob == 1
    constexpr std::uint64_t kLimit = std::numeric_limits<std::uint64_t>::max() - 1;
    std::uint64_t lo = 0;  // cdf(lo) < target once found
    std::uint64_t hi = k;  // cdf(hi) >= target once found
    std::uint64_t step = 1;
    if (reaches(k)) {
        // Step down with doubling steps until the CDF falls below the target
        for (;;) {
            if (hi == 0) {
                return 0;
            }
            lo = hi > step ? hi - step : 0;
            if (!reaches(lo)) {
                break;
            }
            hi = lo;
            step = step > kLimit / 2 ? kLimit : 2 * step;  // saturates instead of wrapping to 0
        }
    } else {
        lo = k;
        for (;;) {
            if (lo >= kLimit) {
                throw std::invalid_argument("statcpp::nbinom_quantile: result is too large to represent");
            }
            hi = lo < kLimit - step ? lo + step : kLimit;
            if (reaches(hi)) {
                break;
            }
            lo = hi;
            step = step > kLimit / 2 ? kLimit : 2 * step;  // saturates instead of wrapping to 0
        }
    }
    // Bisection keeps cdf(lo) < target <= cdf(hi)
    while (hi - lo > 1) {
        const std::uint64_t mid = lo + (hi - lo) / 2;
        if (reaches(mid)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

/**
 * @brief Negative binomial distribution random number generation
 *
 * Generated as a Poisson-Gamma mixture.
 *
 * @tparam Engine Random engine type
 * @param r Number of successes required
 * @param p Probability of success
 * @param engine Random engine
 * @return Generated random number
 * @throws std::invalid_argument If p or r is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If parameters are outside valid range
 * @throws std::invalid_argument If r is infinite or the mean r (1 - p) / p is 2^63 or more
 * @throws std::invalid_argument If the gamma draw that is the Poisson mean is 2^63 or more (the
 *         result cannot be represented; it happens only when the mean is near 2^63)
 */
template <typename Engine = default_random_engine>
std::uint64_t nbinom_rand(double r, double p, Engine& engine)
{
    // std::uint64_t cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(r, "nbinom_rand", "r");
    detail::require_param_not_nan(p, "nbinom_rand", "p");
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_rand: r must be positive");
    }
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_rand: p must be in (0, 1]");
    }
    // r = Inf made std::gamma_distribution loop forever, a huge mean saturated silently, and
    // p = 1 gave a gamma scale of 0, which violates its precondition (review R38)
    detail::require_param_finite(r, "nbinom_rand", "r");
    if (p == 1.0) return 0;
    if (!(r * ((1.0 - p) / p) < detail::kRandResultLimit)) {
        throw std::invalid_argument("statcpp::nbinom_rand: result is too large to represent");
    }

    // Negative binomial as Poisson-Gamma mixture
    // X ~ NB(r, p) can be generated as Poisson(Y) where Y ~ Gamma(r, p/(1-p))
    std::gamma_distribution<double> gamma_dist(r, (1.0 - p) / p);
    const double y = gamma_dist(engine);
    // The mean limit above does not bound the gamma draw: for r = 1 it exceeds 2^64 with probability
    // exp(-2^64 / mean), 13% at a mean just below 2^63. libstdc++'s std::poisson_distribution then
    // rejected every candidate and never returned, and libc++ saturated at UINT64_MAX. Apply the
    // limit of poisson_rand() to the draw
    if (!(y < detail::kRandResultLimit)) {
        throw std::invalid_argument("statcpp::nbinom_rand: result is too large to represent");
    }
    std::poisson_distribution<std::uint64_t> poisson_dist(y);
    return poisson_dist(engine);
}

/**
 * @brief Negative binomial distribution random number generation (using default engine)
 *
 * @param r Number of successes required
 * @param p Probability of success
 * @return Generated random number
 * @throws std::invalid_argument If p or r is NaN (docs/NAN_POLICY.md section 5)
 * @throws std::invalid_argument If r is infinite or the mean r (1 - p) / p is 2^63 or more
 * @throws std::invalid_argument If the gamma draw that is the Poisson mean is 2^63 or more (the
 *         result cannot be represented; it happens only when the mean is near 2^63)
 */
inline std::uint64_t nbinom_rand(double r, double p)
{
    return nbinom_rand(r, p, get_random_engine());
}

// ============================================================================
// Bernoulli Distribution
// ============================================================================

/**
 * @brief Bernoulli distribution probability mass function (PMF)
 *
 * P(X = k) = p^k * (1-p)^(1-k) for k ∈ {0, 1}
 *
 * @param k Outcome (0 or 1)
 * @param p Probability of success
 * @return Probability P(X = k)
 * @throw std::invalid_argument If p is outside [0, 1]
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double bernoulli_pmf(std::uint64_t k, double p)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_pmf: p must be in [0, 1]");
    }
    if (k == 0) {
        return 1.0 - p;
    } else if (k == 1) {
        return p;
    } else {
        return 0.0;
    }
}

/**
 * @brief Bernoulli distribution cumulative distribution function (CDF)
 *
 * @param k Upper bound
 * @param p Probability of success
 * @return Cumulative probability P(X <= k)
 * @throw std::invalid_argument If p is outside [0, 1]
 */
inline double bernoulli_cdf(std::uint64_t k, double p)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_cdf: p must be in [0, 1]");
    }
    if (k == 0) {
        return 1.0 - p;
    } else {
        return 1.0;
    }
}

/**
 * @brief Bernoulli distribution quantile function
 *
 * @param prob Cumulative probability
 * @param p Probability of success
 * @return Smallest k such that P(X <= k) >= prob
 * @throws std::invalid_argument If p or prob is NaN (docs/NAN_POLICY.md section 5)
 */
inline std::uint64_t bernoulli_quantile(double prob, double p)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(prob, "bernoulli_quantile", "prob");
    detail::require_param_not_nan(p, "bernoulli_quantile", "p");
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_quantile: prob must be in [0, 1]");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_quantile: p must be in [0, 1]");
    }
    if (prob <= 1.0 - p) return 0;
    return 1;
}

/**
 * @brief Bernoulli distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param p Probability of success
 * @param engine Random engine
 * @return Generated random number (0 or 1)
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If p is outside [0, 1]
 */
template <typename Engine = default_random_engine>
std::uint64_t bernoulli_rand(double p, Engine& engine)
{
    // An integer result cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(p, "bernoulli_rand", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_rand: p must be in [0, 1]");
    }
    std::bernoulli_distribution dist(p);
    return dist(engine) ? 1 : 0;
}

/**
 * @brief Bernoulli distribution random number generation (using default engine)
 *
 * @param p Probability of success
 * @return Generated random number (0 or 1)
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 */
inline std::uint64_t bernoulli_rand(double p)
{
    return bernoulli_rand(p, get_random_engine());
}

// ============================================================================
// Discrete Uniform Distribution
// ============================================================================

namespace detail {

/**
 * @brief Number of integers in [a, b] as a double, without signed overflow
 *
 * b - a + 1 overflows std::int64_t when the range is wider than INT64_MAX (for example
 * a = INT64_MIN, b = INT64_MAX), which is undefined behaviour. The difference is taken
 * in std::uint64_t, where it is exact because a <= b. For every range that did not
 * overflow, the result equals static_cast<double>(b - a + 1).
 *
 * @param a Lower bound (inclusive)
 * @param b Upper bound (inclusive, a <= b)
 * @return b - a + 1 as a double (2^64 for the full std::int64_t range)
 */
inline double discrete_uniform_count(std::int64_t a, std::int64_t b)
{
    const std::uint64_t count = static_cast<std::uint64_t>(b) - static_cast<std::uint64_t>(a) + 1;
    // count wraps to 0 only for the full range, which holds 2^64 values
    return (count == 0) ? std::ldexp(1.0, 64) : static_cast<double>(count);
}

}  // namespace detail

/**
 * @brief Discrete uniform distribution probability mass function (PMF)
 *
 * P(X = k) = 1 / (b - a + 1) for a <= k <= b
 *
 * @param k Value
 * @param a Lower bound (inclusive)
 * @param b Upper bound (inclusive)
 * @return Probability P(X = k)
 * @throw std::invalid_argument If a > b
 */
inline double discrete_uniform_pmf(std::int64_t k, std::int64_t a, std::int64_t b)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_pmf: a must be <= b");
    }
    if (k < a || k > b) {
        return 0.0;
    }
    return 1.0 / detail::discrete_uniform_count(a, b);
}

/**
 * @brief Discrete uniform distribution cumulative distribution function (CDF)
 *
 * @param k Upper bound
 * @param a Lower bound (inclusive)
 * @param b Upper bound (inclusive)
 * @return Cumulative probability P(X <= k)
 * @throw std::invalid_argument If a > b
 */
inline double discrete_uniform_cdf(std::int64_t k, std::int64_t a, std::int64_t b)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_cdf: a must be <= b");
    }
    if (k < a) {
        return 0.0;
    }
    if (k >= b) {
        return 1.0;
    }
    // a <= k < b here, so the count of [a, k] is below 2^64 and never wraps around
    return detail::discrete_uniform_count(a, k) / detail::discrete_uniform_count(a, b);
}

/**
 * @brief Discrete uniform distribution quantile function
 *
 * @param p Cumulative probability
 * @param a Lower bound (inclusive)
 * @param b Upper bound (inclusive)
 * @return Smallest k such that P(X <= k) >= p
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument If a > b or p is outside [0, 1]
 */
inline std::int64_t discrete_uniform_quantile(double p, std::int64_t a, std::int64_t b)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_quantile: a must be <= b");
    }
    // An integer quantile cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_param_not_nan(p, "discrete_uniform_quantile", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::discrete_uniform_quantile: p must be in [0, 1]");
    }
    // Work with the offset from a in std::uint64_t: b - a + 1 overflowed std::int64_t for a
    // range wider than INT64_MAX (undefined behaviour). Ranges above 2^53 are not exact in
    // double, so the quantile there is accurate only to the precision of double.
    const std::uint64_t max_offset = static_cast<std::uint64_t>(b) - static_cast<std::uint64_t>(a);
    const double offset = std::ceil(p * detail::discrete_uniform_count(a, b) - 1.0);
    std::uint64_t k_offset = 0;
    if (offset >= static_cast<double>(max_offset)) {
        k_offset = max_offset;
    } else if (offset > 0.0) {
        // 0 < offset < max_offset < 2^64, so the cast is in range
        k_offset = static_cast<std::uint64_t>(offset);
    }
    // a + k_offset lies in [a, b]. The conversion back to std::int64_t is modular on
    // GCC and Clang (implementation-defined before C++20, defined from C++20)
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) + k_offset);
}

/**
 * @brief Discrete uniform distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param a Lower bound (inclusive)
 * @param b Upper bound (inclusive)
 * @param engine Random engine
 * @return Generated random number
 * @throw std::invalid_argument If a > b
 */
template <typename Engine = default_random_engine>
std::int64_t discrete_uniform_rand(std::int64_t a, std::int64_t b, Engine& engine)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_rand: a must be <= b");
    }
    std::uniform_int_distribution<std::int64_t> dist(a, b);
    return dist(engine);
}

/**
 * @brief Discrete uniform distribution random number generation (using default engine)
 *
 * @param a Lower bound (inclusive)
 * @param b Upper bound (inclusive)
 * @return Generated random number
 */
inline std::int64_t discrete_uniform_rand(std::int64_t a, std::int64_t b)
{
    return discrete_uniform_rand(a, b, get_random_engine());
}

} // namespace statcpp