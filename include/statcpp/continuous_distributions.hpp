/**
 * @file continuous_distributions.hpp
 * @brief Continuous distribution functions
 *
 * Provides PDF, CDF, quantile, and random number generation functions for
 * uniform, normal, exponential, gamma, beta, chi-square, t, F,
 * log-normal, and Weibull distributions.
 */

#pragma once

#include "statcpp/special_functions.hpp"
#include "statcpp/random_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace statcpp {

// ============================================================================
// Uniform Distribution
// ============================================================================

/**
 * @brief Uniform distribution probability density function (PDF)
 *
 * f(x) = 1 / (b - a) for a <= x <= b
 *
 * @param x Random variable value
 * @param a Lower bound (default: 0.0)
 * @param b Upper bound (default: 1.0)
 * @return Probability density
 * @throws std::invalid_argument If a >= b
 *
 * @note Returns NaN if the input contains NaN, as R does (docs/NAN_POLICY.md).
 */
inline double uniform_pdf(double x, double a = 0.0, double b = 1.0)
{
    // A NaN argument gives NaN, as R's dunif() does (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a >= b) {
        throw std::invalid_argument("statcpp::uniform_pdf: a must be less than b");
    }
    if (x < a || x > b) {
        return 0.0;
    }
    return 1.0 / (b - a);
}

/**
 * @brief Uniform distribution cumulative distribution function (CDF)
 *
 * F(x) = (x - a) / (b - a)
 *
 * @param x Random variable value
 * @param a Lower bound (default: 0.0)
 * @param b Upper bound (default: 1.0)
 * @return Cumulative probability
 * @throws std::invalid_argument If a >= b
 */
inline double uniform_cdf(double x, double a = 0.0, double b = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a >= b) {
        throw std::invalid_argument("statcpp::uniform_cdf: a must be less than b");
    }
    if (x < a) return 0.0;
    if (x > b) return 1.0;
    return (x - a) / (b - a);
}

/**
 * @brief Uniform distribution quantile function (inverse CDF)
 *
 * Q(p) = a + p * (b - a)
 *
 * @param p Probability (0 <= p <= 1)
 * @param a Lower bound (default: 0.0)
 * @param b Upper bound (default: 1.0)
 * @return Quantile
 * @throws std::invalid_argument If a >= b or p is outside [0, 1]
 */
inline double uniform_quantile(double p, double a = 0.0, double b = 1.0)
{
    if (a >= b) {
        throw std::invalid_argument("statcpp::uniform_quantile: a must be less than b");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::uniform_quantile: p must be in [0, 1]");
    }
    return a + p * (b - a);
}

/**
 * @brief Uniform distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param a Lower bound
 * @param b Upper bound
 * @param engine Random engine
 * @return Random number following uniform distribution
 * @throws std::invalid_argument If a >= b
 *
 * @note Returns NaN if a parameter is NaN, as R's runif() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double uniform_rand(double a, double b, Engine& engine)
{
    // A NaN parameter gives NaN, as R's runif() does; std::*_distribution must never see NaN
    if (std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a >= b) {
        throw std::invalid_argument("statcpp::uniform_rand: a must be less than b");
    }
    std::uniform_real_distribution<double> dist(a, b);
    return dist(engine);
}

/**
 * @brief Uniform distribution random number generation (using default engine)
 *
 * @param a Lower bound (default: 0.0)
 * @param b Upper bound (default: 1.0)
 * @return Random number following uniform distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's runif() does (docs/NAN_POLICY.md).
 */
inline double uniform_rand(double a = 0.0, double b = 1.0)
{
    return uniform_rand(a, b, get_random_engine());
}

// ============================================================================
// Normal Distribution
// ============================================================================

/**
 * @brief Normal distribution probability density function (PDF)
 *
 * f(x) = (1 / (sigma * sqrt(2 * pi))) * exp(-(x-mu)^2/(2*sigma^2))
 *
 * @param x Random variable value
 * @param mu Mean (default: 0.0)
 * @param sigma Standard deviation (default: 1.0)
 * @return Probability density
 * @throws std::invalid_argument If sigma <= 0
 */
inline double normal_pdf(double x, double mu = 0.0, double sigma = 1.0)
{
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::normal_pdf: sigma must be positive");
    }
    double z = (x - mu) / sigma;
    return std::exp(-0.5 * z * z) / (sigma * sqrt_2_pi);
}

/**
 * @brief Normal distribution cumulative distribution function (CDF)
 *
 * F(x) = Phi((x - mu) / sigma)
 *
 * @param x Random variable value
 * @param mu Mean (default: 0.0)
 * @param sigma Standard deviation (default: 1.0)
 * @return Cumulative probability
 * @throws std::invalid_argument If sigma <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double normal_cdf(double x, double mu = 0.0, double sigma = 1.0)
{
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::normal_cdf: sigma must be positive");
    }
    return norm_cdf((x - mu) / sigma);
}

/**
 * @brief Normal distribution quantile function (inverse CDF, percent point function)
 *
 * Returns the quantile (percentile value) corresponding to probability p.
 * Q(p) = mu + sigma * Phi^(-1)(p)
 *
 * where Phi^(-1)(p) is the inverse cumulative distribution function of the
 * standard normal distribution (probit function).
 * Example: Q(0.975) is approximately mu + 1.96*sigma (upper bound of 95% confidence interval)
 *
 * @param p Probability (0 < p < 1)
 * @param mu Mean (default: 0.0)
 * @param sigma Standard deviation (default: 1.0)
 * @return Quantile
 * @throws std::invalid_argument If sigma <= 0 or p is outside (0, 1)
 *
 * @note Boundary value handling: returns -infinity for p = 0, +infinity for p = 1.
 */
inline double normal_quantile(double p, double mu = 0.0, double sigma = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(mu) || std::isnan(sigma)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::normal_quantile: sigma must be positive");
    }
    if (p <= 0.0 || p >= 1.0) {
        if (p == 0.0) return -std::numeric_limits<double>::infinity();
        if (p == 1.0) return std::numeric_limits<double>::infinity();
        throw std::invalid_argument("statcpp::normal_quantile: p must be in (0, 1)");
    }
    return mu + sigma * norm_quantile(p);
}

/**
 * @brief Normal distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param mu Mean
 * @param sigma Standard deviation
 * @param engine Random engine
 * @return Random number following normal distribution
 * @throws std::invalid_argument If sigma <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rnorm() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double normal_rand(double mu, double sigma, Engine& engine)
{
    // A NaN parameter gives NaN, as R's rnorm() does; std::*_distribution must never see NaN
    if (std::isnan(mu) || std::isnan(sigma)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::normal_rand: sigma must be positive");
    }
    std::normal_distribution<double> dist(mu, sigma);
    return dist(engine);
}

/**
 * @brief Normal distribution random number generation (using default engine)
 *
 * @param mu Mean (default: 0.0)
 * @param sigma Standard deviation (default: 1.0)
 * @return Random number following normal distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rnorm() does (docs/NAN_POLICY.md).
 */
inline double normal_rand(double mu = 0.0, double sigma = 1.0)
{
    return normal_rand(mu, sigma, get_random_engine());
}

// ============================================================================
// Exponential Distribution
// ============================================================================

/**
 * @brief Exponential distribution probability density function (PDF)
 *
 * f(x) = lambda * exp(-lambda*x) for x >= 0
 *
 * @param x Random variable value
 * @param lambda Rate parameter (default: 1.0)
 * @return Probability density
 * @throws std::invalid_argument If lambda <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double exponential_pdf(double x, double lambda = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(lambda)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (lambda <= 0.0) {
        throw std::invalid_argument("statcpp::exponential_pdf: lambda must be positive");
    }
    if (x < 0.0) return 0.0;
    return lambda * std::exp(-lambda * x);
}

/**
 * @brief Exponential distribution cumulative distribution function (CDF)
 *
 * F(x) = 1 - exp(-lambda*x)
 *
 * @param x Random variable value
 * @param lambda Rate parameter (default: 1.0)
 * @return Cumulative probability
 * @throws std::invalid_argument If lambda <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double exponential_cdf(double x, double lambda = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(lambda)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (lambda <= 0.0) {
        throw std::invalid_argument("statcpp::exponential_cdf: lambda must be positive");
    }
    if (x < 0.0) return 0.0;
    return -std::expm1(-lambda * x);
}

/**
 * @brief Exponential distribution quantile function
 *
 * Q(p) = -ln(1-p) / lambda
 *
 * @param p Probability (0 <= p < 1)
 * @param lambda Rate parameter (default: 1.0)
 * @return Quantile
 * @throws std::invalid_argument If lambda <= 0 or p is outside [0, 1)
 */
inline double exponential_quantile(double p, double lambda = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(lambda)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (lambda <= 0.0) {
        throw std::invalid_argument("statcpp::exponential_quantile: lambda must be positive");
    }
    if (p < 0.0 || p >= 1.0) {
        if (p == 1.0) return std::numeric_limits<double>::infinity();
        throw std::invalid_argument("statcpp::exponential_quantile: p must be in [0, 1)");
    }
    return -std::log(1.0 - p) / lambda;
}

/**
 * @brief Exponential distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param lambda Rate parameter
 * @param engine Random engine
 * @return Random number following exponential distribution
 * @throws std::invalid_argument If lambda <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rexp() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double exponential_rand(double lambda, Engine& engine)
{
    // A NaN parameter gives NaN, as R's rexp() does; std::*_distribution must never see NaN
    if (std::isnan(lambda)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (lambda <= 0.0) {
        throw std::invalid_argument("statcpp::exponential_rand: lambda must be positive");
    }
    std::exponential_distribution<double> dist(lambda);
    return dist(engine);
}

/**
 * @brief Exponential distribution random number generation (using default engine)
 *
 * @param lambda Rate parameter (default: 1.0)
 * @return Random number following exponential distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rexp() does (docs/NAN_POLICY.md).
 */
inline double exponential_rand(double lambda = 1.0)
{
    return exponential_rand(lambda, get_random_engine());
}

// ============================================================================
// Gamma Distribution
// ============================================================================

/**
 * @brief Gamma distribution probability density function (PDF)
 *
 * f(x) = (beta^alpha / Gamma(alpha)) * x^(alpha-1) * exp(-beta*x) for x > 0
 * Parameters: shape = alpha (k), rate = beta (1/theta)
 *
 * @param x Random variable value
 * @param shape Shape parameter alpha
 * @param rate Rate parameter beta (default: 1.0)
 * @return Probability density
 * @throws std::invalid_argument If shape <= 0 or rate <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double gamma_pdf(double x, double shape, double rate = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(shape) || std::isnan(rate)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_pdf: shape must be positive");
    }
    if (rate <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_pdf: rate must be positive");
    }
    if (x < 0.0) return 0.0;
    if (x == 0.0) {
        if (shape < 1.0) return std::numeric_limits<double>::infinity();
        if (shape == 1.0) return rate;  // Exponential distribution PDF at x=0
        return 0.0;  // shape > 1
    }

    return std::exp(shape * std::log(rate) + (shape - 1.0) * std::log(x) - rate * x - lgamma(shape));
}

/**
 * @brief Gamma distribution cumulative distribution function (CDF)
 *
 * F(x) = P(alpha, beta*x) (regularized lower incomplete gamma function)
 *
 * @param x Random variable value
 * @param shape Shape parameter alpha
 * @param rate Rate parameter beta (default: 1.0)
 * @return Cumulative probability
 * @throws std::invalid_argument If shape <= 0 or rate <= 0
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double gamma_cdf(double x, double shape, double rate = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(shape) || std::isnan(rate)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_cdf: shape must be positive");
    }
    if (rate <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_cdf: rate must be positive");
    }
    if (x <= 0.0) return 0.0;

    return gammainc_lower(shape, rate * x);
}

/**
 * @brief Gamma distribution survival function (upper tail probability)
 *
 * S(x) = P(X > x) = Q(alpha, beta x), the regularized upper incomplete gamma function.
 * Computed directly, so it keeps its relative precision where 1 - gamma_cdf(x) cancels to 0.
 *
 * @param x Random variable value
 * @param shape Shape parameter alpha
 * @param rate Rate parameter beta (default: 1.0)
 * @return Upper tail probability P(X > x)
 * @throws std::invalid_argument If shape <= 0 or rate <= 0
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double gamma_sf(double x, double shape, double rate = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(shape) || std::isnan(rate)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_sf: shape must be positive");
    }
    if (rate <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_sf: rate must be positive");
    }
    if (x <= 0.0) return 1.0;

    return gammainc_upper(shape, rate * x);
}

/**
 * @brief Gamma distribution quantile function
 *
 * @param p Probability (0 <= p <= 1)
 * @param shape Shape parameter alpha
 * @param rate Rate parameter beta (default: 1.0)
 * @return Quantile
 * @throws std::invalid_argument If shape <= 0, rate <= 0, or p is outside [0, 1]
 * @throws std::runtime_error If the inversion does not converge
 */
inline double gamma_quantile(double p, double shape, double rate = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(shape) || std::isnan(rate)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_quantile: shape must be positive");
    }
    if (rate <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_quantile: rate must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::gamma_quantile: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return std::numeric_limits<double>::infinity();

    return gammainc_lower_inv(shape, p) / rate;
}

/**
 * @brief Gamma distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param shape Shape parameter alpha
 * @param rate Rate parameter beta
 * @param engine Random engine
 * @return Random number following gamma distribution
 * @throws std::invalid_argument If shape <= 0 or rate <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rgamma() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double gamma_rand(double shape, double rate, Engine& engine)
{
    if (std::isnan(shape) || std::isnan(rate)) {
        // A NaN parameter gives NaN, as R's rgamma does; std::*_distribution must never see NaN
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_rand: shape must be positive");
    }
    if (rate <= 0.0) {
        throw std::invalid_argument("statcpp::gamma_rand: rate must be positive");
    }
    // std::gamma_distribution uses shape and scale (1/rate)
    std::gamma_distribution<double> dist(shape, 1.0 / rate);
    return dist(engine);
}

/**
 * @brief Gamma distribution random number generation (using default engine)
 *
 * @param shape Shape parameter alpha
 * @param rate Rate parameter beta (default: 1.0)
 * @return Random number following gamma distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rgamma() does (docs/NAN_POLICY.md).
 */
inline double gamma_rand(double shape, double rate = 1.0)
{
    return gamma_rand(shape, rate, get_random_engine());
}

// ============================================================================
// Beta Distribution
// ============================================================================

/**
 * @brief Beta distribution probability density function (PDF)
 *
 * f(x) = x^(alpha-1) * (1-x)^(beta-1) / B(alpha, beta) for 0 < x < 1
 *
 * @param x Random variable value
 * @param alpha Shape parameter alpha
 * @param beta_param Shape parameter beta
 * @return Probability density
 * @throws std::invalid_argument If alpha <= 0 or beta_param <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double beta_pdf(double x, double alpha, double beta_param)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(alpha) || std::isnan(beta_param)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (alpha <= 0.0) {
        throw std::invalid_argument("statcpp::beta_pdf: alpha must be positive");
    }
    if (beta_param <= 0.0) {
        throw std::invalid_argument("statcpp::beta_pdf: beta must be positive");
    }
    if (x < 0.0 || x > 1.0) return 0.0;
    if (x == 0.0) {
        if (alpha < 1.0) return std::numeric_limits<double>::infinity();
        if (alpha == 1.0) return beta_param;  // Beta(1, beta) PDF at x=0
        return 0.0;  // alpha > 1
    }
    if (x == 1.0) {
        if (beta_param < 1.0) return std::numeric_limits<double>::infinity();
        if (beta_param == 1.0) return alpha;  // Beta(alpha, 1) PDF at x=1
        return 0.0;  // beta > 1
    }

    return std::exp((alpha - 1.0) * std::log(x) + (beta_param - 1.0) * std::log(1.0 - x) - lbeta(alpha, beta_param));
}

/**
 * @brief Beta distribution cumulative distribution function (CDF)
 *
 * F(x) = I_x(alpha, beta) (regularized incomplete beta function)
 *
 * @param x Random variable value
 * @param alpha Shape parameter alpha
 * @param beta_param Shape parameter beta
 * @return Cumulative probability
 * @throws std::invalid_argument If alpha <= 0 or beta_param <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double beta_cdf(double x, double alpha, double beta_param)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(alpha) || std::isnan(beta_param)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (alpha <= 0.0) {
        throw std::invalid_argument("statcpp::beta_cdf: alpha must be positive");
    }
    if (beta_param <= 0.0) {
        throw std::invalid_argument("statcpp::beta_cdf: beta must be positive");
    }
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;

    return betainc(alpha, beta_param, x);
}

/**
 * @brief Beta distribution quantile function
 *
 * @param p Probability (0 <= p <= 1)
 * @param alpha Shape parameter alpha
 * @param beta_param Shape parameter beta
 * @return Quantile
 * @throws std::invalid_argument If alpha <= 0, beta_param <= 0, or p is outside [0, 1]
 * @throws std::runtime_error If the iteration does not converge (see betaincinv)
 */
inline double beta_quantile(double p, double alpha, double beta_param)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(alpha) || std::isnan(beta_param)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (alpha <= 0.0) {
        throw std::invalid_argument("statcpp::beta_quantile: alpha must be positive");
    }
    if (beta_param <= 0.0) {
        throw std::invalid_argument("statcpp::beta_quantile: beta must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::beta_quantile: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return 1.0;

    return betaincinv(alpha, beta_param, p);
}

namespace detail {

/**
 * @brief The two parts of the log of a Gamma(shape, 1) variate
 *
 * Gamma(a) has the same distribution as Gamma(a + 1) * U^(1/a) with
 * U ~ Uniform(0, 1] (Marsaglia and Tsang, 2000). Keeping the log of each
 * factor represents variates that underflow to 0 when drawn directly.
 */
struct log_gamma_parts {
    double log_g;  ///< log of the Gamma(a + 1, 1) draw (finite)
    double log_u;  ///< log of the Uniform(0, 1] draw (finite, <= 0)
};

/**
 * @brief Draw the parts of the log of a Gamma(shape, 1) variate
 *
 * @tparam Engine Random engine type
 * @param shape Shape parameter (> 0)
 * @param engine Random engine
 * @return log_gamma_parts; the log of the variate is log_g + log_u / shape
 */
template <typename Engine>
log_gamma_parts draw_log_gamma_parts(double shape, Engine& engine)
{
    std::gamma_distribution<double> dist_g(shape + 1.0, 1.0);
    std::uniform_real_distribution<double> dist_u(0.0, 1.0);
    const double g = dist_g(engine);
    // uniform_real_distribution draws from [0, 1); 1 - u lies in (0, 1], so its log is finite
    const double u = 1.0 - dist_u(engine);
    return {std::log(g), std::log(u)};
}

}  // namespace detail

/**
 * @brief Beta distribution random number generation (using gamma variates)
 *
 * Draws X ~ Gamma(alpha) and Y ~ Gamma(beta_param) and returns X / (X + Y).
 *
 * @tparam Engine Random engine type
 * @param alpha Shape parameter alpha
 * @param beta_param Shape parameter beta
 * @param engine Random engine
 * @return Random number following beta distribution
 * @throws std::invalid_argument If alpha <= 0 or beta_param <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rbeta() does (docs/NAN_POLICY.md).
 * @note With extremely small shapes (such as 1e-300) both gamma variates underflow
 *       to 0. The ratio is then computed from their logs instead, so the result is
 *       0 or 1 (or close to them) with probabilities near alpha / (alpha + beta_param),
 *       as R's rbeta() gives. Earlier versions re-drew in a loop that never ended.
 */
template <typename Engine = default_random_engine>
double beta_rand(double alpha, double beta_param, Engine& engine)
{
    if (std::isnan(alpha) || std::isnan(beta_param)) {
        // A NaN parameter gives NaN, as R's rbeta does; std::*_distribution must never see NaN
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (alpha <= 0.0) {
        throw std::invalid_argument("statcpp::beta_rand: alpha must be positive");
    }
    if (beta_param <= 0.0) {
        throw std::invalid_argument("statcpp::beta_rand: beta must be positive");
    }

    std::gamma_distribution<double> dist_a(alpha, 1.0);
    std::gamma_distribution<double> dist_b(beta_param, 1.0);

    const double x = dist_a(engine);
    const double y = dist_b(engine);
    if (x + y > 0.0) {
        return x / (x + y);
    }

    // Extremely small shapes underflow both gamma variates to 0, and 0 / 0 is NaN.
    // Redrawing does not help: with a shape of 1e-300 every draw is 0. Work in logs:
    // X / (X + Y) = 1 / (1 + exp(log Y - log X)).
    const auto parts_x = detail::draw_log_gamma_parts(alpha, engine);
    const auto parts_y = detail::draw_log_gamma_parts(beta_param, engine);
    const double log_x = parts_x.log_g + parts_x.log_u / alpha;
    const double log_y = parts_y.log_g + parts_y.log_u / beta_param;
    const double log_ratio = log_y - log_x;
    if (std::isnan(log_ratio)) {
        // Both logs are -inf (subnormal shapes). log_u / shape decides the larger
        // variate; compare log_u_x / alpha with log_u_y / beta_param without dividing.
        return (parts_x.log_u * beta_param > parts_y.log_u * alpha) ? 1.0 : 0.0;
    }
    return 1.0 / (1.0 + std::exp(log_ratio));
}

/**
 * @brief Beta distribution random number generation (using default engine)
 *
 * @param alpha Shape parameter alpha
 * @param beta_param Shape parameter beta
 * @return Random number following beta distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rbeta() does (docs/NAN_POLICY.md).
 */
inline double beta_rand(double alpha, double beta_param)
{
    return beta_rand(alpha, beta_param, get_random_engine());
}

// ============================================================================
// Chi-Square Distribution
// ============================================================================

/**
 * @brief Chi-square distribution probability density function (PDF)
 *
 * Special case of gamma distribution (shape = df/2, rate = 1/2)
 *
 * @param x Random variable value
 * @param df Degrees of freedom
 * @return Probability density
 * @throws std::invalid_argument If df <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double chisq_pdf(double x, double df)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(df)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::chisq_pdf: df must be positive");
    }
    return gamma_pdf(x, df / 2.0, 0.5);
}

/**
 * @brief Chi-square distribution cumulative distribution function (CDF)
 *
 * Chi-square distribution is a special case of gamma distribution: chi^2(df) = Gamma(df/2, 1/2)
 * This implementation uses the regularized incomplete gamma function:
 * F(x; df) = gamma(df/2, x/2) / Gamma(df/2) = P(df/2, x/2)
 *
 * @param x Random variable value
 * @param df Degrees of freedom
 * @return Cumulative probability
 * @throws std::invalid_argument If df <= 0
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double chisq_cdf(double x, double df)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(df)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::chisq_cdf: df must be positive");
    }
    return gamma_cdf(x, df / 2.0, 0.5);
}

/**
 * @brief Chi-square distribution survival function (upper tail probability)
 *
 * S(x) = P(X > x), computed directly as the upper tail of the gamma distribution with
 * shape df / 2 and rate 1 / 2. Use it for p-values: 1 - chisq_cdf(x, df) cancels to 0
 * in the far tail (x = 200 with df = 2 gives 3.7e-44).
 *
 * @param x Random variable value
 * @param df Degrees of freedom
 * @return Upper tail probability P(X > x)
 * @throws std::invalid_argument If df <= 0
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double chisq_sf(double x, double df)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(df)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::chisq_sf: df must be positive");
    }
    return gamma_sf(x, df / 2.0, 0.5);
}

/**
 * @brief Chi-square distribution quantile function
 *
 * @param p Probability (0 <= p <= 1)
 * @param df Degrees of freedom
 * @return Quantile
 * @throws std::invalid_argument If df <= 0 or p is outside [0, 1]
 * @throws std::runtime_error If the inversion does not converge
 */
inline double chisq_quantile(double p, double df)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(df)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::chisq_quantile: df must be positive");
    }
    return gamma_quantile(p, df / 2.0, 0.5);
}

/**
 * @brief Chi-square distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param df Degrees of freedom
 * @param engine Random engine
 * @return Random number following chi-square distribution
 * @throws std::invalid_argument If df <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rchisq() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double chisq_rand(double df, Engine& engine)
{
    if (std::isnan(df)) {
        // A NaN parameter gives NaN, as R's rchisq does; std::*_distribution must never see NaN
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::chisq_rand: df must be positive");
    }
    return gamma_rand(df / 2.0, 0.5, engine);
}

/**
 * @brief Chi-square distribution random number generation (using default engine)
 *
 * @param df Degrees of freedom
 * @return Random number following chi-square distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rchisq() does (docs/NAN_POLICY.md).
 */
inline double chisq_rand(double df)
{
    return chisq_rand(df, get_random_engine());
}

// ============================================================================
// Student's t-Distribution
// ============================================================================

/**
 * @brief t-distribution probability density function (PDF)
 *
 * f(x) = Gamma((nu+1)/2) / (sqrt(nu*pi) * Gamma(nu/2)) * (1 + x^2/nu)^(-(nu+1)/2)
 *
 * @param x Random variable value
 * @param df Degrees of freedom
 * @return Probability density
 * @throws std::invalid_argument If df <= 0
 */
inline double t_pdf(double x, double df)
{
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::t_pdf: df must be positive");
    }

    double coef = std::exp(lgamma((df + 1.0) / 2.0) - lgamma(df / 2.0)) / std::sqrt(df * pi);
    return coef * std::pow(1.0 + x * x / df, -(df + 1.0) / 2.0);
}

/**
 * @brief t-distribution cumulative distribution function (CDF)
 *
 * Computed using the regularized incomplete beta function.
 * The CDF of t-distribution is expressed as:
 *
 * F(x; nu) = 1 - 0.5 * I_{nu/(nu+x^2)}(nu/2, 1/2)  (for x >= 0)
 * F(x; nu) = 0.5 * I_{nu/(nu+x^2)}(nu/2, 1/2)      (for x < 0)
 *
 * where I_z(a,b) is the regularized incomplete beta function and nu is degrees of freedom.
 * This transformation enables efficient computation of t-distribution CDF via beta distribution CDF.
 *
 * @param x Random variable value
 * @param df Degrees of freedom nu
 * @return Cumulative probability
 * @throws std::invalid_argument If df <= 0
 */
inline double t_cdf(double x, double df)
{
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::t_cdf: df must be positive");
    }

    double t2 = x * x;
    double p = betainc(df / 2.0, 0.5, df / (df + t2));

    if (x >= 0.0) {
        return 1.0 - 0.5 * p;
    } else {
        return 0.5 * p;
    }
}

/**
 * @brief t-distribution survival function (upper tail probability)
 *
 * S(x) = P(T > x) = F(-x) by symmetry; for x >= 0 this is 0.5 * I_{nu/(nu+x^2)}(nu/2, 1/2),
 * evaluated without the subtraction 1 - F(x). Use it for p-values: 1 - t_cdf(40, 10) has
 * a relative error of 7e-6, and 1 - t_cdf(x, df) cancels to 0 further out.
 *
 * @param x Random variable value
 * @param df Degrees of freedom nu
 * @return Upper tail probability P(T > x)
 * @throws std::invalid_argument If df <= 0
 */
inline double t_sf(double x, double df)
{
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::t_sf: df must be positive");
    }
    return t_cdf(-x, df);
}

/**
 * @brief t-distribution quantile function
 *
 * @param p Probability (0 < p < 1)
 * @param df Degrees of freedom
 * @return Quantile; -infinity for p = 0 and +infinity for p = 1
 * @throws std::invalid_argument If df <= 0 or p is outside [0, 1]
 * @throws std::runtime_error If the inversion of the incomplete beta function does not converge
 *
 * @note Inverts the smaller tail through the incomplete beta function,
 *       P(T <= -t) = I_x(df / 2, 1 / 2) / 2 with x = df / (df + t^2), solved for {x, 1 - x}
 *       (as f_quantile does). Both tails have full relative precision down to the smallest
 *       probabilities. Before v0.8.0 Newton's method on the CDF stopped at an absolute error of
 *       1e-10: t_quantile(1e-12, 10) was -26.33 (R: -40.53).
 *
 * @note Returns NaN if the input contains NaN, as R does (docs/NAN_POLICY.md).
 */
inline double t_quantile(double p, double df)
{
    // A NaN argument gives NaN, as R's qt() does (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(df)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::t_quantile: df must be positive");
    }
    if (p <= 0.0 || p >= 1.0) {
        if (p == 0.0) return -std::numeric_limits<double>::infinity();
        if (p == 1.0) return std::numeric_limits<double>::infinity();
        throw std::invalid_argument("statcpp::t_quantile: p must be in (0, 1)");
    }

    if (p == 0.5) {
        return 0.0;
    }
    // The smaller tail; 1 - p is exact for p > 0.5
    const bool upper_tail = p > 0.5;
    const double tail = upper_tail ? 1.0 - p : p;
    // P(T <= -t) = I_x(df / 2, 1 / 2) / 2 with x = df / (df + t^2), so t^2 = df (1 - x) / x.
    // Solving for the pair {x, 1 - x} keeps 1 - x accurate near the centre, and the tail is solved to
    // full relative precision (review R40: Newton's method on the CDF stopped at an absolute error of
    // 1e-10, so t_quantile(1e-12, 10) was -26.33 instead of -40.53)
    const std::pair<double, double> z = detail::betaincinv_pair(df / 2.0, 0.5, 2.0 * tail);
    double t = 0.0;
    if (z.first >= std::numeric_limits<double>::min()) {
        t = std::sqrt(df) * std::sqrt(z.second / z.first);
    } else {
        // x is subnormal or 0 (df < 2, far tail): the leading term I_x(a, 1/2) ~ x^a / (a B(a, 1/2))
        // is exact to O(x), so t = sqrt(df / x) is taken from it in log space
        const double a = df / 2.0;
        const double log_t = 0.5 * std::log(df) - (std::log(2.0 * tail) + std::log(a) + lbeta(a, 0.5)) / df;
        t = std::exp(log_t);
    }
    return upper_tail ? t : -t;
}

/**
 * @brief t-distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param df Degrees of freedom
 * @param engine Random engine
 * @return Random number following t-distribution
 * @throws std::invalid_argument If df <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rt() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double t_rand(double df, Engine& engine)
{
    if (std::isnan(df)) {
        // A NaN parameter gives NaN, as R's rt does; std::*_distribution must never see NaN
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::t_rand: df must be positive");
    }
    std::student_t_distribution<double> dist(df);
    return dist(engine);
}

/**
 * @brief t-distribution random number generation (using default engine)
 *
 * @param df Degrees of freedom
 * @return Random number following t-distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rt() does (docs/NAN_POLICY.md).
 */
inline double t_rand(double df)
{
    return t_rand(df, get_random_engine());
}

// ============================================================================
// F-Distribution
// ============================================================================

/**
 * @brief F-distribution probability density function (PDF)
 *
 * f(x) = sqrt((d1*x)^d1 * d2^d2 / (d1*x + d2)^(d1+d2)) / (x * B(d1/2, d2/2))
 *
 * @param x Random variable value
 * @param df1 First degrees of freedom
 * @param df2 Second degrees of freedom
 * @return Probability density
 * @throws std::invalid_argument If df1 <= 0 or df2 <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double f_pdf(double x, double df1, double df2)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(df1) || std::isnan(df2)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df1 <= 0.0) {
        throw std::invalid_argument("statcpp::f_pdf: df1 must be positive");
    }
    if (df2 <= 0.0) {
        throw std::invalid_argument("statcpp::f_pdf: df2 must be positive");
    }
    if (x <= 0.0) return 0.0;

    double log_pdf = (df1 / 2.0) * std::log(df1) + (df2 / 2.0) * std::log(df2)
                   + (df1 / 2.0 - 1.0) * std::log(x)
                   - ((df1 + df2) / 2.0) * std::log(df1 * x + df2)
                   - lbeta(df1 / 2.0, df2 / 2.0);

    return std::exp(log_pdf);
}

/**
 * @brief F-distribution cumulative distribution function (CDF)
 *
 * Computed using the incomplete beta function.
 * F(x) = I_{d1*x/(d1*x + d2)}(d1/2, d2/2)
 *
 * @param x Random variable value
 * @param df1 First degrees of freedom
 * @param df2 Second degrees of freedom
 * @return Cumulative probability
 * @throws std::invalid_argument If df1 <= 0 or df2 <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double f_cdf(double x, double df1, double df2)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(df1) || std::isnan(df2)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df1 <= 0.0) {
        throw std::invalid_argument("statcpp::f_cdf: df1 must be positive");
    }
    if (df2 <= 0.0) {
        throw std::invalid_argument("statcpp::f_cdf: df2 must be positive");
    }
    if (x <= 0.0) return 0.0;

    double z = df1 * x / (df1 * x + df2);
    return betainc(df1 / 2.0, df2 / 2.0, z);
}

/**
 * @brief F-distribution survival function (upper tail probability)
 *
 * S(x) = P(F > x) = I_{d2/(d1*x + d2)}(d2/2, d1/2), the complementary incomplete beta
 * function evaluated directly. Use it for p-values: 1 - f_cdf(1e4, 3, 20) cancels to 0,
 * while the upper tail is 6.4e-32.
 *
 * @param x Random variable value
 * @param df1 First degrees of freedom
 * @param df2 Second degrees of freedom
 * @return Upper tail probability P(F > x)
 * @throws std::invalid_argument If df1 <= 0 or df2 <= 0
 */
inline double f_sf(double x, double df1, double df2)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(df1) || std::isnan(df2)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df1 <= 0.0) {
        throw std::invalid_argument("statcpp::f_sf: df1 must be positive");
    }
    if (df2 <= 0.0) {
        throw std::invalid_argument("statcpp::f_sf: df2 must be positive");
    }
    if (x <= 0.0) return 1.0;

    double w = df2 / (df1 * x + df2);
    return betainc(df2 / 2.0, df1 / 2.0, w);
}

/**
 * @brief F-distribution quantile function
 *
 * @param p Probability (0 <= p <= 1)
 * @param df1 First degrees of freedom
 * @param df2 Second degrees of freedom
 * @return Quantile (0 for p = 0, +infinity for p = 1)
 * @throws std::invalid_argument If df1 <= 0, df2 <= 0, or p is outside [0, 1]
 * @throws std::runtime_error If the beta quantile iteration does not converge
 *
 * @note Computed from the beta quantile through X = (df2 / df1) Z / (1 - Z),
 *       Z ~ Beta(df1 / 2, df2 / 2), with Z and 1 - Z both obtained to full
 *       relative precision (see betaincinv). This holds in both tails and for
 *       small degrees of freedom, where the quantile can exceed 1e38.
 *
 * @note Returns NaN if the input contains NaN, as R does (docs/NAN_POLICY.md).
 */
inline double f_quantile(double p, double df1, double df2)
{
    // A NaN argument gives NaN, as R's qf() does (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(df1) || std::isnan(df2)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df1 <= 0.0) {
        throw std::invalid_argument("statcpp::f_quantile: df1 must be positive");
    }
    if (df2 <= 0.0) {
        throw std::invalid_argument("statcpp::f_quantile: df2 must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::f_quantile: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return std::numeric_limits<double>::infinity();

    // X = (df2 / df1) * Z / (1 - Z) with Z ~ Beta(df1 / 2, df2 / 2). The pair
    // keeps 1 - Z accurate when Z is close to 1 (the upper tail), where the
    // quantile can be as large as 1e38 and cannot be recovered from Z alone.
    const std::pair<double, double> z = detail::betaincinv_pair(df1 / 2.0, df2 / 2.0, p);
    return df2 * z.first / (df1 * z.second);
}

/**
 * @brief F-distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param df1 First degrees of freedom
 * @param df2 Second degrees of freedom
 * @param engine Random engine
 * @return Random number following F-distribution
 * @throws std::invalid_argument If df1 <= 0 or df2 <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rf() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double f_rand(double df1, double df2, Engine& engine)
{
    if (std::isnan(df1) || std::isnan(df2)) {
        // A NaN parameter gives NaN, as R's rf does; std::*_distribution must never see NaN
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (df1 <= 0.0) {
        throw std::invalid_argument("statcpp::f_rand: df1 must be positive");
    }
    if (df2 <= 0.0) {
        throw std::invalid_argument("statcpp::f_rand: df2 must be positive");
    }
    std::fisher_f_distribution<double> dist(df1, df2);
    return dist(engine);
}

/**
 * @brief F-distribution random number generation (using default engine)
 *
 * @param df1 First degrees of freedom
 * @param df2 Second degrees of freedom
 * @return Random number following F-distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rf() does (docs/NAN_POLICY.md).
 */
inline double f_rand(double df1, double df2)
{
    return f_rand(df1, df2, get_random_engine());
}

// ============================================================================
// Log-normal Distribution
// ============================================================================

/**
 * @brief Log-normal distribution probability density function (PDF)
 *
 * f(x) = (1 / (x * sigma * sqrt(2*pi))) * exp(-(ln(x) - mu)^2 / (2*sigma^2))
 *
 * @param x Random variable value
 * @param mu Log-mean (default: 0.0)
 * @param sigma Log-standard deviation (default: 1.0)
 * @return Probability density
 * @throws std::invalid_argument If sigma <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double lognormal_pdf(double x, double mu = 0.0, double sigma = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(mu) || std::isnan(sigma)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::lognormal_pdf: sigma must be positive");
    }
    if (x <= 0.0) {
        return 0.0;
    }
    double log_x = std::log(x);
    double z = (log_x - mu) / sigma;
    return std::exp(-0.5 * z * z) / (x * sigma * sqrt_2_pi);
}

/**
 * @brief Log-normal distribution cumulative distribution function (CDF)
 *
 * F(x) = Phi((ln(x) - mu) / sigma)
 *
 * @param x Random variable value
 * @param mu Log-mean (default: 0.0)
 * @param sigma Log-standard deviation (default: 1.0)
 * @return Cumulative probability
 * @throws std::invalid_argument If sigma <= 0
 * @note Returns NaN if an argument is NaN, as R does (docs/NAN_POLICY.md).
 */
inline double lognormal_cdf(double x, double mu = 0.0, double sigma = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(mu) || std::isnan(sigma)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::lognormal_cdf: sigma must be positive");
    }
    if (x <= 0.0) {
        return 0.0;
    }
    double log_x = std::log(x);
    return norm_cdf((log_x - mu) / sigma);
}

/**
 * @brief Log-normal distribution quantile function
 *
 * Q(p) = exp(mu + sigma * Phi^(-1)(p))
 *
 * @param p Probability (0 < p < 1)
 * @param mu Log-mean (default: 0.0)
 * @param sigma Log-standard deviation (default: 1.0)
 * @return Quantile
 * @throws std::invalid_argument If sigma <= 0 or p is outside (0, 1)
 */
inline double lognormal_quantile(double p, double mu = 0.0, double sigma = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(mu) || std::isnan(sigma)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::lognormal_quantile: sigma must be positive");
    }
    if (p <= 0.0 || p >= 1.0) {
        if (p == 0.0) return 0.0;
        if (p == 1.0) return std::numeric_limits<double>::infinity();
        throw std::invalid_argument("statcpp::lognormal_quantile: p must be in (0, 1)");
    }
    return std::exp(mu + sigma * norm_quantile(p));
}

/**
 * @brief Log-normal distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param mu Log-mean
 * @param sigma Log-standard deviation
 * @param engine Random engine
 * @return Random number following log-normal distribution
 * @throws std::invalid_argument If sigma <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rlnorm() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double lognormal_rand(double mu, double sigma, Engine& engine)
{
    // A NaN parameter gives NaN, as R's rlnorm() does; std::*_distribution must never see NaN
    if (std::isnan(mu) || std::isnan(sigma)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (sigma <= 0.0) {
        throw std::invalid_argument("statcpp::lognormal_rand: sigma must be positive");
    }
    std::lognormal_distribution<double> dist(mu, sigma);
    return dist(engine);
}

/**
 * @brief Log-normal distribution random number generation (using default engine)
 *
 * @param mu Log-mean (default: 0.0)
 * @param sigma Log-standard deviation (default: 1.0)
 * @return Random number following log-normal distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rlnorm() does (docs/NAN_POLICY.md).
 */
inline double lognormal_rand(double mu = 0.0, double sigma = 1.0)
{
    return lognormal_rand(mu, sigma, get_random_engine());
}

// ============================================================================
// Weibull Distribution
// ============================================================================

/**
 * @brief Weibull distribution probability density function (PDF)
 *
 * f(x) = (k/lambda) * (x/lambda)^(k-1) * exp(-(x/lambda)^k)
 *
 * @param x Random variable value
 * @param shape Shape parameter k
 * @param scale Scale parameter lambda (default: 1.0)
 * @return Probability density
 * @throws std::invalid_argument If shape <= 0 or scale <= 0
 */
inline double weibull_pdf(double x, double shape, double scale = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(shape) || std::isnan(scale)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_pdf: shape must be positive");
    }
    if (scale <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_pdf: scale must be positive");
    }
    if (x < 0.0) {
        return 0.0;
    }
    if (x == 0.0) {
        if (shape < 1.0) {
            return std::numeric_limits<double>::infinity();
        } else if (shape == 1.0) {
            return 1.0 / scale;
        } else {
            return 0.0;
        }
    }
    double z = x / scale;
    return (shape / scale) * std::pow(z, shape - 1.0) * std::exp(-std::pow(z, shape));
}

/**
 * @brief Weibull distribution cumulative distribution function (CDF)
 *
 * F(x) = 1 - exp(-(x/lambda)^k)
 *
 * @param x Random variable value
 * @param shape Shape parameter k
 * @param scale Scale parameter lambda (default: 1.0)
 * @return Cumulative probability
 * @throws std::invalid_argument If shape <= 0 or scale <= 0
 *
 * @note Returns NaN if the input contains NaN, as R does (docs/NAN_POLICY.md).
 */
inline double weibull_cdf(double x, double shape, double scale = 1.0)
{
    // A NaN argument gives NaN, as R's pweibull() does (docs/NAN_POLICY.md)
    if (std::isnan(x) || std::isnan(shape) || std::isnan(scale)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_cdf: shape must be positive");
    }
    if (scale <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_cdf: scale must be positive");
    }
    if (x <= 0.0) {
        return 0.0;
    }
    double z = x / scale;
    return 1.0 - std::exp(-std::pow(z, shape));
}

/**
 * @brief Weibull distribution quantile function
 *
 * Q(p) = lambda * (-ln(1 - p))^(1/k)
 *
 * @param p Probability (0 <= p <= 1)
 * @param shape Shape parameter k
 * @param scale Scale parameter lambda (default: 1.0)
 * @return Quantile
 * @throws std::invalid_argument If shape <= 0, scale <= 0, or p is outside [0, 1]
 */
inline double weibull_quantile(double p, double shape, double scale = 1.0)
{
    // A NaN argument gives NaN, as in R, also where a shortcut (x outside the support, p = 0 or 1)
    // would return a fixed value (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(shape) || std::isnan(scale)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_quantile: shape must be positive");
    }
    if (scale <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_quantile: scale must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::weibull_quantile: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return std::numeric_limits<double>::infinity();
    return scale * std::pow(-std::log(1.0 - p), 1.0 / shape);
}

/**
 * @brief Weibull distribution random number generation
 *
 * @tparam Engine Random engine type
 * @param shape Shape parameter k
 * @param scale Scale parameter lambda
 * @param engine Random engine
 * @return Random number following Weibull distribution
 * @throws std::invalid_argument If shape <= 0 or scale <= 0
 *
 * @note Returns NaN if a parameter is NaN, as R's rweibull() does (docs/NAN_POLICY.md).
 */
template <typename Engine = default_random_engine>
double weibull_rand(double shape, double scale, Engine& engine)
{
    // A NaN parameter gives NaN, as R's rweibull() does; std::*_distribution must never see NaN
    if (std::isnan(shape) || std::isnan(scale)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (shape <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_rand: shape must be positive");
    }
    if (scale <= 0.0) {
        throw std::invalid_argument("statcpp::weibull_rand: scale must be positive");
    }
    std::weibull_distribution<double> dist(shape, scale);
    return dist(engine);
}

/**
 * @brief Weibull distribution random number generation (using default engine)
 *
 * @param shape Shape parameter k
 * @param scale Scale parameter lambda (default: 1.0)
 * @return Random number following Weibull distribution
 *
 * @note Returns NaN if a parameter is NaN, as R's rweibull() does (docs/NAN_POLICY.md).
 */
inline double weibull_rand(double shape, double scale = 1.0)
{
    return weibull_rand(shape, scale, get_random_engine());
}

// ============================================================================
// Studentized Range Distribution
// ============================================================================

/**
 * @brief CDF of the studentized range distribution
 *
 * Computes P(Q <= q) where Q follows the studentized range distribution
 * with k groups and df degrees of freedom.
 *
 * Uses the Copenhaver & Holland (1988) algorithm with nested Gauss-Legendre
 * quadrature, equivalent to R's ptukey().
 *
 * @param q Quantile value
 * @param k Number of groups (must be >= 2)
 * @param df Degrees of freedom (must be > 0)
 * @return Probability P(Q <= q)
 *
 * @throws std::invalid_argument If k < 2 or df <= 0
 *
 * @note Returns NaN if the input contains NaN, as R does (docs/NAN_POLICY.md).
 */
inline double studentized_range_cdf(double q, double k, double df)
{
    // A NaN argument gives NaN, as R's ptukey() does (docs/NAN_POLICY.md)
    if (std::isnan(q) || std::isnan(k) || std::isnan(df)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 2.0) {
        throw std::invalid_argument("statcpp::studentized_range_cdf: k must be >= 2");
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::studentized_range_cdf: df must be positive");
    }
    if (q <= 0.0) return 0.0;

    // k=2 special case: exact via t-distribution
    // F(q; 2, v) = 2 * t_cdf(q / sqrt(2), v) - 1
    if (k == 2.0) {
        double result = 2.0 * t_cdf(q / sqrt_2, df) - 1.0;
        return std::max(0.0, std::min(1.0, result));
    }

    // 12-point Gauss-Legendre half-nodes and half-weights (for inner integral)
    // Following R ptukey.c: only half-nodes stored, symmetric evaluation
    static constexpr int ihalf = 6;
    static constexpr double xleg[ihalf] = {
        0.981560634246719250690549090149,
        0.904117256370474856678465866119,
        0.769902674194304687036893833213,
        0.587317954286617447296702418941,
        0.367831498998180193752691536644,
        0.125233408511468915472441369464
    };
    static constexpr double aleg[ihalf] = {
        0.047175336386511827194615961485,
        0.106939325995318430960254718194,
        0.160078328543346226334652529543,
        0.203167426723065921749064455810,
        0.233492536538354808760849898925,
        0.249147045813402785000562436043
    };

    // Inner function: range probability (Hartley's form)
    // Faithful port of R's wprob()
    auto wprob = [&](double w, double cc) -> double {
        static constexpr double C1 = -30.0;
        static constexpr double C2 = -50.0;
        static constexpr double C3 = 60.0;
        static constexpr double bb = 8.0;
        static constexpr double wlar = 3.0;
        static constexpr double wincr1 = 2.0;
        static constexpr double wincr2 = 3.0;
        static constexpr double M_1_SQRT_2PI = 0.398942280401432677939946059934;

        double qsqz = w * 0.5;
        if (qsqz >= bb) return 1.0;

        // First term: [2*Phi(w/2) - 1]^cc
        double pr_w = 2.0 * norm_cdf(qsqz) - 1.0;
        if (pr_w >= std::exp(C2 / cc))
            pr_w = std::pow(pr_w, cc);
        else
            pr_w = 0.0;

        // Interval subdivision for second integral
        double wincr = (w > wlar) ? wincr1 : wincr2;

        // Integrate from w/2 to 8 using Gauss-Legendre
        double blb = qsqz;
        double binc = (bb - qsqz) / wincr;
        double bub = blb + binc;
        double einsum = 0.0;
        double cc1 = cc - 1.0;

        for (int wi = 0; wi < static_cast<int>(wincr); ++wi) {
            double elsum = 0.0;
            double a = 0.5 * (bub + blb);
            double b = 0.5 * (bub - blb);

            for (int jj = 1; jj <= 12; ++jj) {
                double xx;
                int j;
                if (ihalf < jj) {
                    j = 12 - jj;
                    xx = xleg[j];
                } else {
                    j = jj - 1;
                    xx = -xleg[j];
                }
                double ac = a + b * xx;

                double qexpo = ac * ac;
                if (qexpo > C3) break;

                double pplus = 2.0 * norm_cdf(ac);
                double pminus = 2.0 * norm_cdf(ac - w);
                double rinsum = (pplus * 0.5) - (pminus * 0.5);

                if (rinsum >= std::exp(C1 / cc1)) {
                    rinsum = aleg[jj <= ihalf ? jj - 1 : 12 - jj]
                             * std::exp(-0.5 * qexpo) * std::pow(rinsum, cc1);
                    elsum += rinsum;
                }
            }
            elsum *= (2.0 * b) * cc * M_1_SQRT_2PI;
            einsum += elsum;
            blb = bub;
            bub += binc;
        }

        pr_w += einsum;
        if (pr_w <= std::exp(C1)) return 0.0;

        pr_w = std::pow(pr_w, 1.0);  // rr=1 for Tukey HSD
        return std::max(0.0, std::min(1.0, pr_w));
    };

    // Asymptotic case: df > 25000
    if (df > 25000.0) {
        return wprob(q, k);
    }

    // General case: integrate over chi-squared density
    // 16-point Gauss-Legendre half-nodes and half-weights (outer integral)
    static constexpr int ihalfq = 8;
    static constexpr double xlegq[ihalfq] = {
        0.989400934991649932596154244360,
        0.944575023073232576077988415535,
        0.865631202387831743880467897712,
        0.755404408355003033895101194847,
        0.617876244402643748446671764049,
        0.458016777657227386342419442984,
        0.281603550779258913230460501460,
        0.095012509837637440185319335425
    };
    static constexpr double alegq[ihalfq] = {
        0.027152459411754094851780572456,
        0.062253523938647892862843836994,
        0.095158511682492784809925107602,
        0.124628971255533872052476282192,
        0.149595988816576732081501730547,
        0.169156519395002538189312079030,
        0.182603415044923588866763667969,
        0.189450610455068496285396723208
    };

    // Precompute chi-squared density constants (following R ptukey.c)
    double f2 = df * 0.5;
    double f2lf = (f2 * std::log(df)) - (df * std::log(2.0)) - lgamma(f2);
    double f21 = f2 - 1.0;
    double ff4 = df * 0.25;

    // Adaptive interval width
    double ulen;
    if (df <= 100.0) ulen = 1.0;
    else if (df <= 800.0) ulen = 0.5;
    else if (df <= 5000.0) ulen = 0.25;
    else ulen = 0.125;

    f2lf += std::log(ulen);

    double ans = 0.0;

    for (int i = 1; i <= 50; ++i) {
        double otsum = 0.0;
        double twa1 = (2.0 * i - 1.0) * ulen;

        for (int jj = 1; jj <= 16; ++jj) {
            double t1;
            int j;
            double t_point;

            if (ihalfq < jj) {
                j = jj - ihalfq - 1;
                t_point = twa1 + xlegq[j] * ulen;
                t1 = f2lf + f21 * std::log(t_point) - t_point * ff4;
            } else {
                j = jj - 1;
                t_point = twa1 - xlegq[j] * ulen;
                t1 = f2lf + f21 * std::log(t_point) - t_point * ff4;
            }

            if (t_point <= 0.0) continue;
            if (t1 >= -30.0) {
                double qsqz;
                if (ihalfq < jj) {
                    qsqz = q * std::sqrt((xlegq[j] * ulen + twa1) * 0.5);
                } else {
                    qsqz = q * std::sqrt((-(xlegq[j] * ulen) + twa1) * 0.5);
                }

                double wprb = wprob(qsqz, k);
                otsum += (wprb * alegq[j]) * std::exp(t1);
            }
        }

        // Convergence check (R: if i*ulen >= 1.0 && otsum <= 1e-14)
        if (static_cast<double>(i) * ulen >= 1.0 && otsum <= 1e-14) {
            break;
        }

        ans += otsum;
    }

    return std::max(0.0, std::min(1.0, ans));
}

/**
 * @brief Quantile function of the studentized range distribution
 *
 * Computes q such that P(Q <= q) = p where Q follows the studentized
 * range distribution with k groups and df degrees of freedom.
 *
 * Uses the Illinois method (modified regula falsi) on a bracket found by doubling an upper bound.
 *
 * @param p Probability (must be in [0, 1])
 * @param k Number of groups (must be >= 2)
 * @param df Degrees of freedom (must be > 0)
 * @return Quantile value
 *
 * @throws std::invalid_argument If k < 2, df <= 0, or p is outside [0, 1]
 * @throws std::runtime_error If the quantile cannot be bracketed or the iteration does not converge
 *
 * @note Since v0.8.0 the root is bracketed and solved to a relative width of 1e-12. Before, a
 *       Newton iteration could stop on a zero derivative and return an unconverged value for
 *       larger k and df, which made tukey_hsd()'s critical values and intervals wrong.
 *
 * @note Returns NaN if the input contains NaN, as R does (docs/NAN_POLICY.md).
 */
inline double studentized_range_quantile(double p, double k, double df)
{
    // A NaN argument gives NaN, as R's qtukey() does (docs/NAN_POLICY.md)
    if (std::isnan(p) || std::isnan(k) || std::isnan(df)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (k < 2.0) {
        throw std::invalid_argument("statcpp::studentized_range_quantile: k must be >= 2");
    }
    if (df <= 0.0) {
        throw std::invalid_argument("statcpp::studentized_range_quantile: df must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::studentized_range_quantile: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return std::numeric_limits<double>::infinity();

    // The CDF increases from 0 at q = 0 to 1, so the quantile is bracketed by doubling an upper
    // bound from the heuristic start. Newton's method from that start jumped to a q where the
    // computed CDF is exactly 1, stopped on a zero derivative and returned the unconverged value:
    // (0.95, 20, 1000) gave 26.67 instead of 5.025 (review R31)
    double lo = 0.0;
    double f_lo = -p;
    double q0 = norm_quantile(1.0 - (1.0 - p) * 0.5);
    double hi = q0 * (1.0 + 0.2 * (k - 2.0) / std::sqrt(df));
    if (!std::isfinite(hi) || hi < 1.0) hi = 1.0;
    double f_hi = studentized_range_cdf(hi, k, df) - p;
    while (f_hi < 0.0) {
        lo = hi;
        f_lo = f_hi;
        hi *= 2.0;
        if (hi > 1e300) {
            throw std::runtime_error("statcpp::studentized_range_quantile: could not bracket the quantile");
        }
        f_hi = studentized_range_cdf(hi, k, df) - p;
    }

    // Illinois (modified regula falsi): keeps the bracket and converges superlinearly
    constexpr int kMaxIter = 300;
    constexpr double kRelTol = 1e-12;
    int side = 0;
    for (int i = 0; i < kMaxIter; ++i) {
        if (hi - lo <= kRelTol * hi) {
            return 0.5 * (lo + hi);
        }
        double x = (f_hi - f_lo != 0.0) ? hi - f_hi * (hi - lo) / (f_hi - f_lo) : 0.5 * (lo + hi);
        if (!(x > lo && x < hi)) {
            x = 0.5 * (lo + hi);
        }
        const double fx = studentized_range_cdf(x, k, df) - p;
        if (fx == 0.0) {
            return x;
        }
        if (fx < 0.0) {
            lo = x;
            f_lo = fx;
            if (side == -1) f_hi *= 0.5;
            side = -1;
        } else {
            hi = x;
            f_hi = fx;
            if (side == 1) f_lo *= 0.5;
            side = 1;
        }
    }
    throw std::runtime_error("statcpp::studentized_range_quantile: iteration did not converge");
}

} // namespace statcpp
