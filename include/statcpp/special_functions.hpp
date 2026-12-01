/**
 * @file special_functions.hpp
 * @brief Special mathematical functions implementation
 *
 * Provides special mathematical functions required for statistical calculations
 * including gamma, beta, and error functions.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace statcpp {

// ============================================================================
// Constants
// ============================================================================

/**
 * @brief Pi constant
 */
inline constexpr double pi = 3.14159265358979323846;

/**
 * @brief Square root of 2
 */
inline constexpr double sqrt_2 = 1.41421356237309504880;

/**
 * @brief Square root of 2*pi
 */
inline constexpr double sqrt_2_pi = 2.50662827463100050242;

/**
 * @brief Natural logarithm of sqrt(2*pi)
 */
inline constexpr double log_sqrt_2_pi = 0.91893853320467274178;

// ============================================================================
// Gamma Function / Log-Gamma Function
// ============================================================================

/**
 * @brief Internal log-gamma function implementation
 *
 * Calculates log(Gamma(x)) using Lanczos approximation.
 *
 * @param x Argument (must be positive or non-integer if negative)
 * @return log(Gamma(x))
 * @throws std::domain_error If x is a non-positive integer
 *
 * @note Reference: Numerical Recipes, Press et al.
 * @note Uses Lanczos coefficients for g=7
 * @warning Returns NaN where Gamma(x) < 0. See lgamma() for details.
 */
inline double lgamma_impl(double x)
{
    if (x <= 0.0 && x == std::floor(x)) {
        throw std::domain_error("statcpp::lgamma: non-positive integer argument");
    }

    // Lanczos coefficients for g=7
    static const double c[9] = {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    };

    if (x < 0.5) {
        // Reflection formula: Gamma(x) * Gamma(1-x) = pi / sin(pi*x)
        return std::log(pi / std::sin(pi * x)) - lgamma_impl(1.0 - x);
    }

    x -= 1.0;
    double a = c[0];
    for (int i = 1; i < 9; ++i) {
        a += c[i] / (x + static_cast<double>(i));
    }

    double t = x + 7.5;
    return log_sqrt_2_pi + (x + 0.5) * std::log(t) - t + std::log(a);
}

/**
 * @brief Log-gamma function
 *
 * Computes the natural logarithm of the gamma function.
 *
 * @param x Argument
 * @return log(Gamma(x))
 * @throws std::domain_error If x is a non-positive integer
 *
 * @warning Returns NaN, not log|Gamma(x)|, for negative non-integer x where
 *          Gamma(x) < 0, that is x in (-1, 0), (-3, -2), (-5, -4), ...
 *          For x < 0.5 the reflection formula takes log(pi / sin(pi * x)), and
 *          sin(pi * x) is negative on these intervals. std::lgamma returns
 *          log|Gamma(x)| there (x = -0.5 gives 1.2655...). Positive x and the
 *          intervals where Gamma(x) > 0, such as (-2, -1), are not affected.
 */
inline double lgamma(double x)
{
    return lgamma_impl(x);
}

/**
 * @brief Gamma function
 *
 * Computes the gamma function Gamma(x).
 *
 * @param x Argument
 * @return Gamma(x)
 * @throws std::domain_error If x is a non-positive integer
 *
 * @note For small positive integers, computes factorial directly.
 *
 * @warning Non-integer x is computed as exp(lgamma(x)), so the result is never
 *          negative. Where Gamma(x) < 0, that is x in (-1, 0), (-3, -2), ...,
 *          it returns NaN (x = -0.5 gives NaN; the true value is -3.5449...).
 *          Use std::tgamma when negative arguments are needed.
 */
inline double tgamma(double x)
{
    if (x <= 0.0 && x == std::floor(x)) {
        throw std::domain_error("statcpp::tgamma: non-positive integer argument");
    }

    // For small positive integers, use factorial
    if (x > 0.0 && x <= 20.0 && x == std::floor(x)) {
        double result = 1.0;
        for (int i = 2; i < static_cast<int>(x); ++i) {
            result *= i;
        }
        return result;
    }

    return std::exp(lgamma_impl(x));
}

// ============================================================================
// Beta Function / Incomplete Beta Function
// ============================================================================

/**
 * @brief Beta function
 *
 * Computes the beta function B(a, b) = Gamma(a) * Gamma(b) / Gamma(a + b).
 *
 * @param a First parameter (must be positive)
 * @param b Second parameter (must be positive)
 * @return B(a, b)
 * @throws std::domain_error If a or b is non-positive
 */
inline double beta(double a, double b)
{
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::beta: parameters must be positive");
    }
    return std::exp(lgamma(a) + lgamma(b) - lgamma(a + b));
}

/**
 * @brief Log-beta function
 *
 * Computes the natural logarithm of the beta function.
 *
 * @param a First parameter (must be positive)
 * @param b Second parameter (must be positive)
 * @return log(B(a, b))
 * @throws std::domain_error If a or b is non-positive
 */
inline double lbeta(double a, double b)
{
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::lbeta: parameters must be positive");
    }
    return lgamma(a) + lgamma(b) - lgamma(a + b);
}

/**
 * @brief Internal regularized incomplete beta function
 *
 * Computes the regularized incomplete beta function I_x(a, b) using continued fraction expansion.
 *
 * @param a First parameter
 * @param b Second parameter
 * @param x Upper limit of integration (must be in [0, 1])
 * @param recursion_depth Recursion depth for tracking
 * @return I_x(a, b)
 * @throws std::runtime_error If recursion depth is exceeded or the continued fraction does not
 *         converge within 200 + 20 sqrt(max(a, b)) iterations (capped at 1e7)
 *
 * @note Reference: Numerical Recipes, Press et al.
 * @note Uses Lentz's algorithm
 */
inline double betainc_impl(double a, double b, double x, int recursion_depth)
{
    // Recursion depth check (prevent infinite recursion)
    // At most 1 recursive call is made via the symmetry relation I_x(a,b) = 1 - I_{1-x}(b,a).
    // After that single redirect the continued fraction always converges, so depth > 1 is unreachable.
    // We keep the guard at depth > 1 to be safe and ensure we never loop.
    if (recursion_depth > 1) {
        throw std::runtime_error("statcpp::betainc: maximum recursion depth exceeded");
    }

    // Use symmetry relation for better convergence
    // I_x(a, b) = 1 - I_{1-x}(b, a)
    if (x > (a + 1.0) / (a + b + 2.0)) {
        return 1.0 - betainc_impl(b, a, 1.0 - x, recursion_depth + 1);
    }

    // Continued fraction (Lentz's algorithm)
    const double eps = std::numeric_limits<double>::epsilon();
    const double tiny = std::numeric_limits<double>::min();
    // The continued fraction needs O(sqrt(max(a, b))) terms near the switch point (626 at
    // a = b = 1e6, about 16500 for (5e7, 0.5)); a fixed cap of 200 returned the partial result,
    // so beta_cdf(0.5, 1e8, 1e8) was 1.31 (review R30). The budget grows as in gammainc_tails()
    // A NaN argument propagates as before instead of exhausting the budget
    if (std::isnan(a) || std::isnan(b) || std::isnan(x)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double budget = std::min(200.0 + 20.0 * std::sqrt(std::max(a, b)), 1e7);
    const long long max_iter = static_cast<long long>(budget);

    double qab = a + b;
    double qap = a + 1.0;
    double qam = a - 1.0;

    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < tiny) d = tiny;
    d = 1.0 / d;
    double h = d;

    bool converged = false;
    for (long long mi = 1; mi <= max_iter; ++mi) {
        const double m = static_cast<double>(mi);
        const double m2 = 2.0 * m;

        // Even step
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        h *= d * c;

        // Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        double del = d * c;
        h *= del;

        if (std::abs(del - 1.0) < eps) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        throw std::runtime_error("statcpp::betainc: continued fraction did not converge");
    }

    double front = std::exp(a * std::log(x) + b * std::log(1.0 - x) - lbeta(a, b)) / a;
    return front * h;
}

/**
 * @brief Regularized incomplete beta function
 *
 * Computes the regularized incomplete beta function I_x(a, b).
 *
 * @param a First parameter (must be positive)
 * @param b Second parameter (must be positive)
 * @param x Upper limit of integration (must be in [0, 1])
 * @return I_x(a, b)
 * @throws std::domain_error If parameters are invalid
 *
 * @note Used for computing CDFs of beta, F, and t distributions.
 * @throws std::runtime_error If the continued fraction does not converge within
 *         200 + 20 sqrt(max(a, b)) iterations (capped at 1e7)
 *
 * @note Since v0.8.0 the iteration budget grows with sqrt(max(a, b)); a fixed 200 iterations
 *       returned partial results for large shapes (beta_cdf(0.5, 1e8, 1e8) was 1.31). The
 *       prefactor still loses accuracy to the cancellation of its log-gamma terms for large
 *       shapes: the relative error of I_0.5(a, a) is about 3e-9 at a = 1e6, 2e-7 at 1e8 and
 *       3e-5 at 1e10.
 */
inline double betainc(double a, double b, double x)
{
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::betainc: parameters must be positive");
    }
    if (x < 0.0 || x > 1.0) {
        throw std::domain_error("statcpp::betainc: x must be in [0, 1]");
    }
    if (x == 0.0) return 0.0;
    if (x == 1.0) return 1.0;

    return betainc_impl(a, b, x, 0);
}

namespace detail {

/**
 * @brief Both tails of the regularized incomplete beta function at u <= 0.5
 *
 * The tail on the side of the continued fraction is computed directly and
 * keeps full relative accuracy however small it is; the other tail is its
 * complement.
 *
 * @param a First parameter (must be positive)
 * @param b Second parameter (must be positive)
 * @param u Evaluation point in (0, 0.5]
 * @return {I_u(a, b), 1 - I_u(a, b)}
 */
inline std::pair<double, double> betainc_tails(double a, double b, double u)
{
    if (u <= (a + 1.0) / (a + b + 2.0)) {
        const double lower = betainc_impl(a, b, u, 0);
        return {lower, 1.0 - lower};
    }
    // 1 - u is exact enough for u <= 0.5, and the swapped call does not swap back
    const double upper = betainc_impl(b, a, 1.0 - u, 0);
    return {1.0 - upper, upper};
}

/**
 * @brief Solves a tail equation of the beta distribution for u in (0, 0.5]
 *
 * Finds u with I_u(a, b) = q (upper_tail = false) or 1 - I_u(a, b) = q
 * (upper_tail = true). The unknown is kept at most 0.5, so it can be resolved
 * with full relative precision near 0, and q is at most 0.5, so it is the tail
 * that carries the significant digits.
 *
 * Newton's method runs on log(tail) against t = log(u), where the tail is
 * close to a power of u and the iteration converges in a few steps even for
 * probabilities such as 1e-300. Every evaluation narrows a bracket in t, and a
 * step that leaves the bracket is replaced by bisection (or by a downward
 * expansion while no lower bound is known), so the iteration cannot diverge.
 *
 * @param a First parameter (must be positive)
 * @param b Second parameter (must be positive)
 * @param q Target tail probability in (0, 0.5]
 * @param upper_tail true to solve for the upper tail, false for the lower tail
 * @return u in [0, 0.5]; 0 when the root is below the smallest positive double
 * @throws std::runtime_error If the iteration does not converge
 */
inline double betaincinv_tail(double a, double b, double q, bool upper_tail)
{
    constexpr double kTol = 4.0 * std::numeric_limits<double>::epsilon();
    constexpr int kMaxIter = 300;
    constexpr double kHalf = 0.5;
    constexpr double kQuarter = 0.25;

    // +1: the tail increases with u (lower tail); -1: it decreases (upper tail)
    const double sign = upper_tail ? -1.0 : 1.0;
    const double log_q = std::log(q);
    const double lbeta_ab = lbeta(a, b);
    auto tail_at = [a, b, upper_tail](double u) {
        const std::pair<double, double> tails = betainc_tails(a, b, u);
        return upper_tail ? tails.second : tails.first;
    };

    // The root lies below the smallest positive double: report 0 (as an underflow)
    const double u_min = std::numeric_limits<double>::denorm_min();
    if (sign * (tail_at(u_min) - q) >= 0.0) {
        return 0.0;
    }

    // Bracket in t = log(u). The lower end is open until an evaluation falls short.
    double t_lo = -std::numeric_limits<double>::infinity();
    double t_hi = std::log(kHalf);

    // Initial value. Lower tail: I_u(a, b) ~ u^a / (a B(a, b)) as u -> 0.
    // Upper tail: start near the mean; the bracketed iteration does the rest.
    double t = upper_tail ? std::log(std::min(kQuarter, a / (a + b)))
                          : (log_q + std::log(a) + lbeta_ab) / a;
    if (!(t < t_hi)) {
        t = std::log(kQuarter);
    }

    for (int iter = 0; iter < kMaxIter; ++iter) {
        const double u = std::exp(t);
        // exp() underflows to 0 for very negative t, where the tail is at its limit
        double tail = upper_tail ? 1.0 : 0.0;
        if (u > 0.0) {
            tail = tail_at(u);
        }
        const double log_tail = std::log(tail);
        const double h = log_tail - log_q;
        if (std::abs(h) <= kTol) {
            return u;
        }
        if (sign * h < 0.0) {
            t_lo = t;
        } else {
            t_hi = t;
        }

        // d log(tail) / dt = sign * u * pdf(u) / tail
        const double log_pdf = (a - 1.0) * t + (b - 1.0) * std::log1p(-u) - lbeta_ab;
        const double slope = sign * std::exp(t + log_pdf - log_tail);
        double t_new = t - h / slope;
        // The negated test also catches a NaN step
        if (!(t_new > t_lo && t_new < t_hi)) {
            if (std::isfinite(t_lo)) {
                t_new = 0.5 * (t_lo + t_hi);
            } else {
                t_new = t_hi - 2.0 * (std::abs(t_hi) + 1.0);
            }
        }
        // A change in t is a relative change in u
        if (std::abs(t_new - t) <= kTol * std::max(1.0, std::abs(t))) {
            return std::exp(t_new);
        }
        t = t_new;
    }
    throw std::runtime_error("statcpp::betaincinv: did not converge");
}

/**
 * @brief Inverse regularized incomplete beta function returning x and 1 - x
 *
 * Both values are accurate in relative terms, which matters when the quantile
 * is close to 1: 1 - x then cannot be recovered from x. Callers that need the
 * complement (such as f_quantile) use this instead of betaincinv.
 *
 * @param a First parameter (must be positive)
 * @param b Second parameter (must be positive)
 * @param p Probability in (0, 1)
 * @return {x, 1 - x} such that I_x(a, b) = p
 * @throws std::runtime_error If the iteration does not converge
 */
inline std::pair<double, double> betaincinv_pair(double a, double b, double p)
{
    constexpr double kHalf = 0.5;
    // Work with the smaller of the two tail probabilities; 1 - p is exact for p > 0.5
    const bool upper_tail = p > kHalf;
    const double q = upper_tail ? 1.0 - p : p;

    // Decide on which side of 0.5 the quantile lies
    const std::pair<double, double> tails = betainc_tails(a, b, kHalf);
    const bool at_most_half = upper_tail ? (tails.second <= q) : (tails.first >= q);
    if (at_most_half) {
        const double x = betaincinv_tail(a, b, q, upper_tail);
        return {x, 1.0 - x};
    }
    // Solve for y = 1 - x instead: the lower tail of (a, b) at x is the upper tail of (b, a) at y
    const double y = betaincinv_tail(b, a, q, !upper_tail);
    return {1.0 - y, y};
}

}  // namespace detail

/**
 * @brief Inverse regularized incomplete beta function
 *
 * Computes x such that I_x(a, b) = p (quantile function).
 *
 * @param a First parameter (must be positive)
 * @param b Second parameter (must be positive)
 * @param p Probability value (must be in [0, 1])
 * @return x such that I_x(a, b) = p; NaN if an argument is NaN
 * @throws std::domain_error If parameters are invalid
 * @throws std::runtime_error If the iteration does not converge
 *
 * @note Solves for the smaller of x and 1 - x against the smaller of p and
 *       1 - p, with bracketed Newton iteration on the logarithm of the tail
 *       probability. The result has full relative precision in both tails,
 *       including probabilities near the limits of double precision. A
 *       quantile below the smallest positive double is returned as 0.
 */
inline double betaincinv(double a, double b, double p)
{
    // A NaN argument gives NaN, as R's qbeta() does (docs/NAN_POLICY.md)
    if (std::isnan(a) || std::isnan(b) || std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::betaincinv: parameters must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::domain_error("statcpp::betaincinv: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return 1.0;

    return detail::betaincinv_pair(a, b, p).first;
}

// ============================================================================
// Error Function (erf / erfc)
// ============================================================================

/**
 * @brief Error function
 *
 * Computes the error function erf(x).
 *
 * @param x Argument
 * @return erf(x)
 *
 * @note Reference: Abramowitz and Stegun, 7.1.26
 * @note Uses Horner's method approximation
 */
inline double erf(double x)
{
    return std::erf(x);
}

/**
 * @brief Complementary error function
 *
 * Computes the complementary error function erfc(x) = 1 - erf(x).
 *
 * @param x Argument
 * @return erfc(x)
 */
inline double erfc(double x)
{
    return std::erfc(x);
}

// ============================================================================
// Normal Distribution CDF and Quantile (Phi and Phi^{-1})
// ============================================================================

/**
 * @brief Standard normal CDF
 *
 * Computes the cumulative distribution function Phi(x) of the standard normal distribution.
 *
 * @param x Argument
 * @return Phi(x) = P(Z <= x) where Z ~ N(0, 1)
 */
inline double norm_cdf(double x)
{
    // Evaluated through erfc rather than as 0.5 (1 + erf(x / sqrt(2))). In the
    // left tail erf approaches -1, so that sum cancels catastrophically: it loses
    // all significance below x = -5.8 and underflows to exactly zero below
    // x = -8.33, where the true value is still far inside the representable
    // range. The complementary form is computed directly by std::erfc and stays
    // accurate over the whole domain.
    return 0.5 * erfc(-x / sqrt_2);
}

/**
 * @brief Standard normal survival function
 *
 * Computes the upper tail probability P(Z > x) where Z ~ N(0, 1).
 *
 * @param x Argument
 * @return P(Z > x)
 *
 * @note Mathematically 1 - norm_cdf(x), but forming that complement by
 *       subtraction loses all significance in the upper tail: it is already
 *       seven percent wrong at x = 8 and returns exactly zero from x = 8.30,
 *       where the true value is still far inside the representable range.
 *       Evaluating erfc directly stays accurate down to about 1e-299.
 * @note Use this rather than 1 - norm_cdf(x) whenever an upper tail probability
 *       is needed, for example when forming a p-value from a z statistic.
 */
inline double norm_sf(double x)
{
    return 0.5 * erfc(x / sqrt_2);
}

/**
 * @brief Standard normal quantile function
 *
 * Computes the quantile function Phi^{-1}(p) of the standard normal distribution.
 *
 * @param p Probability (must be in (0, 1))
 * @return x such that Phi(x) = p
 *
 * @note Reference: https://home.online.no/~pjacklam/notes/invnorm/
 * @note Rational approximation by Acklam's algorithm
 */
inline double norm_quantile(double p)
{
    if (p <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (p >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }

    // Coefficients for rational approximation
    static const double a[6] = {
        -3.969683028665376e+01,
         2.209460984245205e+02,
        -2.759285104469687e+02,
         1.383577518672690e+02,
        -3.066479806614716e+01,
         2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,
         1.615858368580409e+02,
        -1.556989798598866e+02,
         6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
         4.374664141464968e+00,
         2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,
         3.224671290700398e-01,
         2.445134137142996e+00,
         3.754408661907416e+00
    };

    const double p_low  = 0.02425;
    const double p_high = 1.0 - p_low;

    double q, r;

    if (p < p_low) {
        // Rational approximation for lower region
        q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= p_high) {
        // Rational approximation for central region
        q = p - 0.5;
        r = q * q;
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        // Rational approximation for upper region
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
}

// ============================================================================
// Lower Incomplete Gamma Function (for chi-square, gamma distributions)
// ============================================================================

namespace detail {

/// Shape from which the log prefactor uses the Stirling series (truncation error below 1e-17)
inline constexpr double kGammaincStirlingMinShape = 20.0;
/// |t| below which t - log(1 + t) is summed as a power series
inline constexpr double kLog1pmxSeriesLimit = 0.1;
/// Iterations allowed for every shape
inline constexpr double kGammaincBaseIterations = 200.0;
/// Extra iterations per sqrt(a): just below x = a the series needs about 9 sqrt(a) terms
inline constexpr double kGammaincIterationsPerSqrtShape = 20.0;
/// Hard cap on the iterations; the series can reach it for shapes above about 1e12
inline constexpr double kGammaincMaxIterations = 1e7;
/// Convergence tolerance of the continued fraction (a few ulps, so rounding cannot stall it)
inline constexpr double kGammaincCfTol = 4.0 * std::numeric_limits<double>::epsilon();

/**
 * @brief Stirling correction lgamma(a) - ((a - 0.5) log(a) - a + log(sqrt(2 pi)))
 *
 * Five terms of the asymptotic series. For a >= kGammaincStirlingMinShape the
 * first omitted term is below 1e-17.
 *
 * @param a Argument (a >= kGammaincStirlingMinShape)
 * @return The correction term
 */
inline double stirling_correction(double a)
{
    const double r = 1.0 / a;
    const double r2 = r * r;
    return r * (1.0 / 12.0 - r2 * (1.0 / 360.0 - r2 * (1.0 / 1260.0 - r2 * (1.0 / 1680.0 - r2 / 1188.0))));
}

/**
 * @brief log(x^a e^(-x) / Gamma(a)), the prefactor of both incomplete gamma expansions
 *
 * Written directly, the three terms are each about a log(a) and cancel to
 * about log(a) / 2, which leaves an absolute error of about a * eps (1e-10 at
 * a = 1e6). From kGammaincStirlingMinShape on, the form
 * -a (t - log(1 + t)) + log(a) / 2 - log(sqrt(2 pi)) - stirling_correction(a)
 * with t = (x - a) / a has no such cancellation; t - log(1 + t) is summed as a
 * series for small |t|.
 *
 * @param a Shape parameter (positive, finite)
 * @param x Evaluation point (positive, finite)
 * @return The log prefactor (may be -infinity)
 */
inline double gammainc_log_prefactor(double a, double x)
{
    if (a < kGammaincStirlingMinShape) {
        return a * std::log(x) - x - lgamma(a);
    }

    const double t = (x - a) / a;
    double t_minus_log1p = 0.0;
    if (std::abs(t) < kLog1pmxSeriesLimit) {
        // t - log(1 + t) = t^2/2 - t^3/3 + t^4/4 - ...
        const double eps = std::numeric_limits<double>::epsilon();
        double power = -t;
        for (int k = 2; k < 64; ++k) {
            power *= -t;
            const double term = power / static_cast<double>(k);
            t_minus_log1p += term;
            if (std::abs(term) <= eps * std::abs(t_minus_log1p)) {
                break;
            }
        }
    } else {
        // log(x / a) keeps its relative accuracy when x / a is close to 0
        t_minus_log1p = t - std::log(x / a);
    }
    return -a * t_minus_log1p + 0.5 * std::log(a) - log_sqrt_2_pi - stirling_correction(a);
}

/**
 * @brief Both regularized incomplete gamma functions {P(a, x), Q(a, x)}
 *
 * The series is used for x < a + 1 and the continued fraction otherwise, as in
 * Numerical Recipes. The tail that the chosen expansion computes keeps full
 * relative accuracy; the other one is its complement. Just below x = a the
 * series needs O(sqrt(a)) terms, so the iteration budget grows with sqrt(a).
 * The continued fraction usually converges in a few terms, but for shapes of 2^53
 * or more near x = a it breaks down (a + 1 rounds to a; issue R28 of the 0.7.0
 * review). A non-finite value in either expansion throws instead of returning NaN
 * (since v0.8.0).
 *
 * @param a Shape parameter (must be positive)
 * @param x Evaluation point (must be positive)
 * @return {P(a, x), Q(a, x)}; both NaN if a or x is NaN or infinite
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 */
inline std::pair<double, double> gammainc_tails(double a, double x)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(a) || !std::isfinite(x)) {
        return {nan, nan};
    }

    const double eps = std::numeric_limits<double>::epsilon();
    const double budget = std::min(kGammaincBaseIterations + kGammaincIterationsPerSqrtShape * std::sqrt(a),
                                   kGammaincMaxIterations);
    const long long max_iter = static_cast<long long>(budget);
    const double log_prefactor = gammainc_log_prefactor(a, x);

    if (x < a + 1.0) {
        // Series: P(a, x) = x^a e^(-x) / Gamma(a) * sum_n x^n / (a (a + 1) ... (a + n))
        double term = 1.0 / a;
        double sum = term;
        bool converged = false;
        for (long long n = 1; n <= max_iter; ++n) {
            term *= x / (a + static_cast<double>(n));
            sum += term;
            if (term < eps * sum) {
                converged = true;
                break;
            }
        }
        if (!converged || !std::isfinite(sum)) {
            // A non-finite sum cannot be a probability; report it rather than return NaN
            throw std::runtime_error("statcpp::gammainc: series did not converge");
        }
        const double lower = sum * std::exp(log_prefactor);
        return {lower, 1.0 - lower};
    }

    // Continued fraction for Q(a, x) (modified Lentz's algorithm)
    const double tiny = std::numeric_limits<double>::min();
    double b = x + 1.0 - a;
    double c = 1.0 / tiny;
    double d = 1.0 / b;
    double h = d;
    bool converged = false;
    for (long long i = 1; i <= max_iter; ++i) {
        const double di = static_cast<double>(i);
        const double an = -di * (di - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        // For shapes of 2^53 or more a + 1 rounds to a, b can be 0 and the recurrence produces
        // Inf or NaN, which the convergence test below would not catch (review R28)
        if (!std::isfinite(h)) {
            break;
        }
        if (std::abs(del - 1.0) < kGammaincCfTol) {
            converged = true;
            break;
        }
    }
    if (!converged || !std::isfinite(h)) {
        throw std::runtime_error("statcpp::gammainc: continued fraction did not converge");
    }
    const double upper = std::exp(log_prefactor) * h;
    return {1.0 - upper, upper};
}

/**
 * @brief Solves a tail equation of the gamma distribution: P(a, x) = q or Q(a, x) = q
 *
 * q is the smaller of the two tail probabilities, so it carries the
 * significant digits however small it is. Newton's method runs on log(tail)
 * against t = log(x), on which the tails are close to linear in both
 * directions. Every evaluation narrows a bracket in t; a step that leaves the
 * bracket is replaced by bisection, or by an expansion while one end is still
 * open, so the iteration cannot diverge.
 *
 * @param a Shape parameter (positive, finite)
 * @param q Target tail probability in (0, 0.5]
 * @param upper_tail true to solve Q(a, x) = q, false to solve P(a, x) = q
 * @return x; 0 when the root of the lower tail is below the smallest positive double
 * @throws std::runtime_error If the iteration does not converge
 */
inline double gammaincinv_tail(double a, double q, bool upper_tail)
{
    constexpr double kTol = 4.0 * std::numeric_limits<double>::epsilon();
    constexpr int kMaxIter = 300;
    constexpr double kWilsonHilfertyMinShape = 1.0;

    // +1: the tail increases with x (lower tail); -1: it decreases (upper tail)
    const double sign = upper_tail ? -1.0 : 1.0;
    const double log_q = std::log(q);
    auto tail_at = [a, upper_tail](double x) {
        if (x <= 0.0) {
            return upper_tail ? 1.0 : 0.0;
        }
        if (!std::isfinite(x)) {
            return upper_tail ? 0.0 : 1.0;
        }
        const std::pair<double, double> tails = gammainc_tails(a, x);
        return upper_tail ? tails.second : tails.first;
    };

    // The root lies below the smallest positive double: report 0 (as an underflow)
    if (!upper_tail && tail_at(std::numeric_limits<double>::denorm_min()) >= q) {
        return 0.0;
    }

    // Initial value: Wilson-Hilferty for a > 1, otherwise the leading term of each tail
    // (P(a, x) ~ x^a / Gamma(a + 1) as x -> 0, Q(a, x) ~ e^(-x) for large x and a <= 1)
    double t = 0.0;
    if (a > kWilsonHilfertyMinShape) {
        const double z = upper_tail ? -norm_quantile(q) : norm_quantile(q);
        const double v = 1.0 - 1.0 / (9.0 * a) + z * std::sqrt(1.0 / (9.0 * a));
        t = v > 0.0 ? std::log(a) + 3.0 * std::log(v) : (log_q + lgamma(a + 1.0)) / a;
    } else {
        t = upper_tail ? std::log(-log_q) : (log_q + lgamma(a + 1.0)) / a;
    }

    double t_lo = -std::numeric_limits<double>::infinity();
    double t_hi = std::numeric_limits<double>::infinity();
    for (int iter = 0; iter < kMaxIter; ++iter) {
        const double x = std::exp(t);
        const double tail = tail_at(x);
        const double log_tail = std::log(tail);
        const double h = log_tail - log_q;
        if (std::abs(h) <= kTol) {
            return x;
        }
        if (sign * h < 0.0) {
            t_lo = t;
        } else {
            t_hi = t;
        }

        // d log(tail) / dt = sign * x * pdf(x) / tail, and x * pdf(x) = x^a e^(-x) / Gamma(a)
        const double slope = sign * std::exp(gammainc_log_prefactor(a, x) - log_tail);
        double t_new = t - h / slope;
        // The negated test also catches a NaN step
        if (!(t_new > t_lo && t_new < t_hi)) {
            if (std::isfinite(t_lo) && std::isfinite(t_hi)) {
                t_new = 0.5 * (t_lo + t_hi);
            } else if (std::isfinite(t_hi)) {
                t_new = t_hi - 2.0 * (std::abs(t_hi) + 1.0);
            } else {
                t_new = t_lo + 2.0 * (std::abs(t_lo) + 1.0);
            }
        }
        // A change in t is a relative change in x
        const double scale = kTol * std::max(1.0, std::abs(t));
        if (std::abs(t_new - t) <= scale || t_hi - t_lo <= scale) {
            return std::exp(t_new);
        }
        t = t_new;
    }
    throw std::runtime_error("statcpp::gammainc_lower_inv: did not converge");
}

}  // namespace detail

/**
 * @brief Lower regularized incomplete gamma function
 *
 * Computes the lower regularized incomplete gamma function P(a, x) = gamma(a, x) / Gamma(a).
 *
 * @param a Shape parameter (must be positive)
 * @param x Upper limit of integration (must be non-negative)
 * @return P(a, x)
 * @throws std::domain_error If parameters are invalid
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 *
 * @note Uses series expansion for x < a + 1, continued fraction for x >= a + 1
 * @note The iteration budget grows with sqrt(a), and the prefactor is computed without
 *       cancellation, so large shapes (such as a = 1e6 at x = a) are accurate
 */
inline double gammainc_lower(double a, double x)
{
    if (a <= 0.0) {
        throw std::domain_error("statcpp::gammainc_lower: a must be positive");
    }
    if (x < 0.0) {
        throw std::domain_error("statcpp::gammainc_lower: x must be non-negative");
    }
    if (x == 0.0) return 0.0;

    return detail::gammainc_tails(a, x).first;
}

/**
 * @brief Upper regularized incomplete gamma function
 *
 * Computes the upper regularized incomplete gamma function Q(a, x) = Gamma(a, x) / Gamma(a) = 1 - P(a, x).
 *
 * @param a Shape parameter (must be positive)
 * @param x Lower limit of integration (must be non-negative)
 * @return Q(a, x)
 * @throws std::domain_error If parameters are invalid
 * @throws std::runtime_error If the incomplete gamma function cannot be evaluated near x = a: the series does
 *         not converge (shapes above about 1e12) or the continued fraction breaks down (shapes of 2^53, about
 *         9e15, or more)
 * @note Computed directly, not as 1 - P(a, x), so a small Q keeps its relative precision
 *       (Q(1, 50) = 1.9e-22; before v0.7.0 it was 0)
 */
inline double gammainc_upper(double a, double x)
{
    if (a <= 0.0) {
        throw std::domain_error("statcpp::gammainc_upper: a must be positive");
    }
    if (x < 0.0) {
        throw std::domain_error("statcpp::gammainc_upper: x must be non-negative");
    }
    if (x == 0.0) return 1.0;

    return detail::gammainc_tails(a, x).second;
}

/**
 * @brief Inverse lower regularized incomplete gamma function
 *
 * Computes x such that P(a, x) = p.
 *
 * @param a Shape parameter (must be positive)
 * @param p Probability value (must be in [0, 1])
 * @return x such that P(a, x) = p; NaN if an argument is NaN
 * @throws std::domain_error If parameters are invalid
 * @throws std::runtime_error If the iteration does not converge
 *
 * @note Solves P(a, x) = p or Q(a, x) = 1 - p, whichever probability is
 *       smaller, with bracketed Newton iteration on the logarithm of the tail
 *       against log(x). The result matches the requested probability to full
 *       relative precision in both tails. A quantile below the smallest
 *       positive double is returned as 0.
 */
inline double gammainc_lower_inv(double a, double p)
{
    // A NaN argument gives NaN, as R's qgamma() does (docs/NAN_POLICY.md)
    if (std::isnan(a) || std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a <= 0.0) {
        throw std::domain_error("statcpp::gammainc_lower_inv: a must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::domain_error("statcpp::gammainc_lower_inv: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return std::numeric_limits<double>::infinity();

    constexpr double kHalf = 0.5;
    // Work with the smaller of the two tail probabilities; 1 - p is exact for p > 0.5
    if (p > kHalf) {
        return detail::gammaincinv_tail(a, 1.0 - p, true);
    }
    return detail::gammaincinv_tail(a, p, false);
}

} // namespace statcpp
