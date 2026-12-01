/**
 * @file order_statistics.hpp
 * @brief Order statistics implementation
 *
 * Provides minimum, maximum, quartiles, percentiles, weighted median, and more.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "statcpp/nan_utils.hpp"

namespace statcpp {

// ============================================================================
// Result Structures
// ============================================================================

/**
 * @brief Quartile result
 */
struct quartile_result {
    double q1;  ///< First quartile (25th percentile)
    double q2;  ///< Second quartile (median, 50th percentile)
    double q3;  ///< Third quartile (75th percentile)
};

/**
 * @brief Five-number summary result
 */
struct five_number_summary_result {
    double min;     ///< Minimum
    double q1;      ///< First quartile
    double median;  ///< Median
    double q3;      ///< Third quartile
    double max;     ///< Maximum
};

// ============================================================================
// Linear Interpolation Helper (R type=7 / Excel QUARTILE.INC equivalent)
// ============================================================================

/**
 * @brief Linear interpolation at position
 *
 * Decomposes position p * (n-1) into integer part lo and fractional part frac,
 * then performs linear interpolation.
 *
 * @tparam Iterator Iterator type
 * @param first Beginning of sorted range
 * @param n Number of elements
 * @param p Position (0.0 to 1.0)
 * @return Interpolated value
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throws std::invalid_argument If n is 0 or p is outside [0, 1]
 * @note As in R's quantile(), an exact order statistic or two equal neighbours are returned as is, so
 *       an infinite neighbour does not turn the result into Inf * 0 = NaN (since v0.8.0).
 *
 * @note Assumes sorted range.
 */
template <typename Iterator>
double interpolate_at(Iterator first, std::size_t n, double p)
{
    static_assert(
        std::is_base_of_v<
            std::random_access_iterator_tag,
            typename std::iterator_traits<Iterator>::iterator_category>,
        "statcpp::interpolate_at requires random access iterators");

    // A NaN position would reach the size_t cast below, which is undefined behaviour
    detail::require_param_not_nan(p, "interpolate_at", "p");
    // interpolate_at is public: an empty range or p outside [0, 1] would read outside the range
    if (n == 0) {
        throw std::invalid_argument("statcpp::interpolate_at: empty range");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::interpolate_at: p must be in [0, 1]");
    }
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    detail::require_no_nan(first, first + static_cast<std::ptrdiff_t>(n), "interpolate_at");

    double index = p * static_cast<double>(n - 1);
    auto lo = static_cast<std::size_t>(std::floor(index));
    double frac = index - static_cast<double>(lo);
    // As R's quantile() does, an exact order statistic, or two equal neighbours, is returned as is:
    // with an infinite neighbour the weighted sum would give Inf * 0 = NaN
    const double x_lo = static_cast<double>(*(first + lo));
    if (frac == 0.0 || lo + 1 >= n) {
        return x_lo;
    }
    const double x_hi = static_cast<double>(*(first + lo + 1));
    if (x_hi == x_lo) {
        return x_lo;
    }
    return x_lo * (1.0 - frac) + x_hi * frac;
}

/**
 * @brief Linear interpolation at position with projection
 *
 * @tparam Iterator Iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of sorted range
 * @param n Number of elements
 * @param p Position (0.0 to 1.0)
 * @param proj Projection function
 * @return Interpolated value
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throws std::invalid_argument If n is 0 or p is outside [0, 1]
 * @note As in R's quantile(), an exact order statistic or two equal neighbours are returned as is, so
 *       an infinite neighbour does not turn the result into Inf * 0 = NaN (since v0.8.0).
 */
template <typename Iterator, typename Projection>
double interpolate_at(Iterator first, std::size_t n, double p, Projection proj)
{
    static_assert(
        std::is_base_of_v<
            std::random_access_iterator_tag,
            typename std::iterator_traits<Iterator>::iterator_category>,
        "statcpp::interpolate_at requires random access iterators");

    // A NaN position would reach the size_t cast below, which is undefined behaviour
    detail::require_param_not_nan(p, "interpolate_at", "p");
    // interpolate_at is public: an empty range or p outside [0, 1] would read outside the range
    if (n == 0) {
        throw std::invalid_argument("statcpp::interpolate_at: empty range");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::interpolate_at: p must be in [0, 1]");
    }
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    if (detail::has_nan(first, first + static_cast<std::ptrdiff_t>(n), proj)) {
        throw std::invalid_argument("statcpp::interpolate_at: data contains NaN");
    }

    double index = p * static_cast<double>(n - 1);
    auto lo = static_cast<std::size_t>(std::floor(index));
    double frac = index - static_cast<double>(lo);
    // As R's quantile() does, an exact order statistic, or two equal neighbours, is returned as is:
    // with an infinite neighbour the weighted sum would give Inf * 0 = NaN
    const double x_lo = static_cast<double>(std::invoke(proj, *(first + lo)));
    if (frac == 0.0 || lo + 1 >= n) {
        return x_lo;
    }
    const double x_hi = static_cast<double>(std::invoke(proj, *(first + lo + 1)));
    if (x_hi == x_lo) {
        return x_lo;
    }
    return x_lo * (1.0 - frac) + x_hi * frac;
}

// ============================================================================
// Minimum
// ============================================================================

/**
 * @brief Return minimum value
 *
 * @tparam Iterator Iterator type
 * @param first Beginning of range
 * @param last End of range
 * @return Minimum value
 * @throws std::invalid_argument If range is empty
 *
 * @note Returns NaN if the data contain NaN, as R's min() does (docs/NAN_POLICY.md).
 */
template <typename Iterator>
auto minimum(Iterator first, Iterator last)
{
    // NaN data gives NaN, as R's min() does (docs/NAN_POLICY.md)
    for (auto it = first; it != last; ++it) {
        if (detail::is_nan_value(*it)) {
            return *it;
        }
    }
    if (first == last) {
        throw std::invalid_argument("statcpp::minimum: empty range");
    }
    return *std::min_element(first, last);
}

/**
 * @brief Return minimum value with projection
 *
 * @tparam Iterator Iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of range
 * @param last End of range
 * @param proj Projection function
 * @return Minimum value
 * @throws std::invalid_argument If range is empty
 *
 * @note Returns NaN if the data contain NaN, as R's min() does (docs/NAN_POLICY.md).
 */
template <typename Iterator, typename Projection>
auto minimum(Iterator first, Iterator last, Projection proj)
{
    // NaN data gives NaN, as R's min() does (docs/NAN_POLICY.md)
    for (auto it = first; it != last; ++it) {
        auto value = std::invoke(proj, *it);
        if (detail::is_nan_value(value)) {
            return value;
        }
    }
    if (first == last) {
        throw std::invalid_argument("statcpp::minimum: empty range");
    }
    auto min_val = std::invoke(proj, *first);
    for (auto it = std::next(first); it != last; ++it) {
        auto val = std::invoke(proj, *it);
        if (val < min_val) {
            min_val = val;
        }
    }
    return min_val;
}

// ============================================================================
// Maximum
// ============================================================================

/**
 * @brief Return maximum value
 *
 * @tparam Iterator Iterator type
 * @param first Beginning of range
 * @param last End of range
 * @return Maximum value
 * @throws std::invalid_argument If range is empty
 *
 * @note Returns NaN if the data contain NaN, as R's max() does (docs/NAN_POLICY.md).
 */
template <typename Iterator>
auto maximum(Iterator first, Iterator last)
{
    // NaN data gives NaN, as R's max() does (docs/NAN_POLICY.md)
    for (auto it = first; it != last; ++it) {
        if (detail::is_nan_value(*it)) {
            return *it;
        }
    }
    if (first == last) {
        throw std::invalid_argument("statcpp::maximum: empty range");
    }
    return *std::max_element(first, last);
}

/**
 * @brief Return maximum value with projection
 *
 * @tparam Iterator Iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of range
 * @param last End of range
 * @param proj Projection function
 * @return Maximum value
 * @throws std::invalid_argument If range is empty
 *
 * @note Returns NaN if the data contain NaN, as R's max() does (docs/NAN_POLICY.md).
 */
template <typename Iterator, typename Projection>
auto maximum(Iterator first, Iterator last, Projection proj)
{
    // NaN data gives NaN, as R's max() does (docs/NAN_POLICY.md)
    for (auto it = first; it != last; ++it) {
        auto value = std::invoke(proj, *it);
        if (detail::is_nan_value(value)) {
            return value;
        }
    }
    if (first == last) {
        throw std::invalid_argument("statcpp::maximum: empty range");
    }
    auto max_val = std::invoke(proj, *first);
    for (auto it = std::next(first); it != last; ++it) {
        auto val = std::invoke(proj, *it);
        if (val > max_val) {
            max_val = val;
        }
    }
    return max_val;
}

// ============================================================================
// Quartiles (Q1, Q2, Q3)
// ============================================================================

/**
 * @brief Return quartiles
 *
 * Calculates quartiles (Q1, Q2, Q3) from sorted range.
 *
 * @tparam Iterator Iterator type
 * @param first Beginning of sorted range
 * @param last End of sorted range
 * @return Quartiles
 * @throws std::invalid_argument If range is empty
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 *
 * @note Equivalent to R's type=7 (default) or Excel's QUARTILE.INC.
 */
template <typename Iterator>
quartile_result quartiles(Iterator first, Iterator last)
{
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    detail::require_no_nan(first, last, "quartiles");
    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::quartiles: empty range");
    }
    return {
        interpolate_at(first, n, 0.25),
        interpolate_at(first, n, 0.50),
        interpolate_at(first, n, 0.75)
    };
}

/**
 * @brief Return quartiles with projection
 *
 * @tparam Iterator Iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of sorted range
 * @param last End of sorted range
 * @param proj Projection function
 * @return Quartiles
 * @throws std::invalid_argument If range is empty
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename Iterator, typename Projection>
quartile_result quartiles(Iterator first, Iterator last, Projection proj)
{
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    if (detail::has_nan(first, last, proj)) {
        throw std::invalid_argument("statcpp::quartiles: data contains NaN");
    }
    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::quartiles: empty range");
    }
    return {
        interpolate_at(first, n, 0.25, proj),
        interpolate_at(first, n, 0.50, proj),
        interpolate_at(first, n, 0.75, proj)
    };
}

// ============================================================================
// Percentile
// ============================================================================

/**
 * @brief Return percentile
 *
 * Calculates specified percentile from sorted range.
 *
 * @tparam Iterator Iterator type
 * @param first Beginning of sorted range
 * @param last End of sorted range
 * @param p Percentile as proportion 0.0-1.0 (e.g., 90th percentile -> p = 0.9)
 * @return Percentile value
 * @throws std::invalid_argument If range is empty or p is out of range
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 */
template <typename Iterator>
double percentile(Iterator first, Iterator last, double p)
{
    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::percentile: empty range");
    }
    detail::require_param_not_nan(p, "percentile", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::percentile: p must be in [0, 1]");
    }
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    detail::require_no_nan(first, last, "percentile");
    return interpolate_at(first, n, p);
}

/**
 * @brief Return percentile with projection
 *
 * @tparam Iterator Iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of sorted range
 * @param last End of sorted range
 * @param p Percentile as proportion 0.0-1.0
 * @param proj Projection function
 * @return Percentile value
 * @throws std::invalid_argument If range is empty or p is out of range
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 */
template <typename Iterator, typename Projection>
double percentile(Iterator first, Iterator last, double p, Projection proj)
{
    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::percentile: empty range");
    }
    detail::require_param_not_nan(p, "percentile", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::percentile: p must be in [0, 1]");
    }
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    if (detail::has_nan(first, last, proj)) {
        throw std::invalid_argument("statcpp::percentile: data contains NaN");
    }
    return interpolate_at(first, n, p, proj);
}

// ============================================================================
// Five-Number Summary
// ============================================================================

/**
 * @brief Return five-number summary
 *
 * Calculates five-number summary (min, Q1, median, Q3, max) from sorted range.
 *
 * @tparam Iterator Iterator type
 * @param first Beginning of sorted range
 * @param last End of sorted range
 * @return Five-number summary
 * @throws std::invalid_argument If range is empty
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 *
 * @note Provides basic statistics needed for box plot visualization.
 */
template <typename Iterator>
five_number_summary_result five_number_summary(Iterator first, Iterator last)
{
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    detail::require_no_nan(first, last, "five_number_summary");
    static_assert(
        std::is_base_of_v<
            std::random_access_iterator_tag,
            typename std::iterator_traits<Iterator>::iterator_category>,
        "statcpp::five_number_summary requires random access iterators");

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::five_number_summary: empty range");
    }
    return {
        static_cast<double>(*first),
        interpolate_at(first, n, 0.25),
        interpolate_at(first, n, 0.50),
        interpolate_at(first, n, 0.75),
        static_cast<double>(*(first + (n - 1)))
    };
}

/**
 * @brief Return five-number summary with projection
 *
 * @tparam Iterator Iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of sorted range
 * @param last End of sorted range
 * @param proj Projection function
 * @return Five-number summary
 * @throws std::invalid_argument If range is empty
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename Iterator, typename Projection>
five_number_summary_result five_number_summary(Iterator first, Iterator last, Projection proj)
{
    // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
    if (detail::has_nan(first, last, proj)) {
        throw std::invalid_argument("statcpp::five_number_summary: data contains NaN");
    }
    static_assert(
        std::is_base_of_v<
            std::random_access_iterator_tag,
            typename std::iterator_traits<Iterator>::iterator_category>,
        "statcpp::five_number_summary requires random access iterators");

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::five_number_summary: empty range");
    }
    return {
        static_cast<double>(std::invoke(proj, *first)),
        interpolate_at(first, n, 0.25, proj),
        interpolate_at(first, n, 0.50, proj),
        interpolate_at(first, n, 0.75, proj),
        static_cast<double>(std::invoke(proj, *(first + (n - 1))))
    };
}

// ============================================================================
// Weighted Median
// ============================================================================

/**
 * @brief Weighted median (safe overload)
 *
 * Calculates the weighted median with range safety validation.
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @param weight_last End of weights
 * @return Weighted median
 * @throws std::invalid_argument If range is empty, sizes mismatch, weight is negative, or sum of weights is zero
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename Iterator, typename WeightIterator>
double weighted_median(Iterator first, Iterator last, WeightIterator weight_first, WeightIterator weight_last)
{
    if (std::distance(first, last) != std::distance(weight_first, weight_last)) {
        throw std::invalid_argument("statcpp::weighted_median: data and weight ranges must have the same size");
    }

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_median: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(*it);
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_median: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_median: negative weight");
        }
        pairs.emplace_back(value, weight);
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& p : pairs) {
        total_weight += p.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_median: sum of weights is zero");
    }

    // Calculate cumulative weight to find median.
    // Use a relative tolerance when testing whether cumulative == half_weight.
    // Plain == on a floating-point accumulator is unreliable because sequential
    // additions may produce a value within rounding error of half_weight without
    // being bit-identical.
    double cumulative = 0.0;
    double half_weight = total_weight / 2.0;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - half_weight) <= tol) {
            for (std::size_t j = i + 1; j < pairs.size(); ++j) {
                if (pairs[j].second > 0.0) {
                    return (pairs[i].first + pairs[j].first) / 2.0;
                }
            }
            return pairs[i].first;
        }
        if (cumulative >= half_weight) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

/**
 * @brief Weighted median
 *
 * Calculates the weighted median.
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @return Weighted median
 * @throws std::invalid_argument If range is empty, weight is negative, or sum of weights is zero
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename Iterator, typename WeightIterator>
[[deprecated("Use weighted_median(first, last, weight_first, weight_last) overload for range safety")]]
double weighted_median(Iterator first, Iterator last, WeightIterator weight_first)
{
    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_median: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(*it);
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_median: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_median: negative weight");
        }
        pairs.emplace_back(value, weight);
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& p : pairs) {
        total_weight += p.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_median: sum of weights is zero");
    }

    // Calculate cumulative weight to find median.
    // Use a relative tolerance when testing whether cumulative == half_weight.
    // Plain == on a floating-point accumulator is unreliable because sequential
    // additions may produce a value within rounding error of half_weight without
    // being bit-identical.
    double cumulative = 0.0;
    double half_weight = total_weight / 2.0;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - half_weight) <= tol) {
            for (std::size_t j = i + 1; j < pairs.size(); ++j) {
                if (pairs[j].second > 0.0) {
                    return (pairs[i].first + pairs[j].first) / 2.0;
                }
            }
            return pairs[i].first;
        }
        if (cumulative >= half_weight) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

/**
 * @brief Weighted median with projection (safe overload)
 *
 * Calculates the weighted median with range safety validation.
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @param weight_last End of weights
 * @param proj Projection function
 * @return Weighted median
 * @throws std::invalid_argument If range is empty, sizes mismatch, weight is negative, or sum of weights is zero
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename Iterator, typename WeightIterator, typename Projection>
double weighted_median(Iterator first, Iterator last, WeightIterator weight_first, WeightIterator weight_last, Projection proj)
{
    if (std::distance(first, last) != std::distance(weight_first, weight_last)) {
        throw std::invalid_argument("statcpp::weighted_median: data and weight ranges must have the same size");
    }

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_median: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(std::invoke(proj, *it));
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_median: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_median: negative weight");
        }
        pairs.emplace_back(value, weight);
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& p : pairs) {
        total_weight += p.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_median: sum of weights is zero");
    }

    // Calculate cumulative weight to find median.
    // Use a relative tolerance when testing whether cumulative == half_weight.
    // Plain == on a floating-point accumulator is unreliable because sequential
    // additions may produce a value within rounding error of half_weight without
    // being bit-identical.
    double cumulative = 0.0;
    double half_weight = total_weight / 2.0;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - half_weight) <= tol) {
            for (std::size_t j = i + 1; j < pairs.size(); ++j) {
                if (pairs[j].second > 0.0) {
                    return (pairs[i].first + pairs[j].first) / 2.0;
                }
            }
            return pairs[i].first;
        }
        if (cumulative >= half_weight) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

/**
 * @brief Weighted median with projection
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @param proj Projection function
 * @return Weighted median
 * @throws std::invalid_argument If range is empty, weight is negative, or sum of weights is zero
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename Iterator, typename WeightIterator, typename Projection>
[[deprecated("Use weighted_median(first, last, weight_first, weight_last, proj) overload for range safety")]]
double weighted_median(Iterator first, Iterator last, WeightIterator weight_first, Projection proj)
{
    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_median: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(std::invoke(proj, *it));
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_median: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_median: negative weight");
        }
        pairs.emplace_back(value, weight);
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& p : pairs) {
        total_weight += p.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_median: sum of weights is zero");
    }

    // Calculate cumulative weight to find median.
    // Use a relative tolerance when testing whether cumulative == half_weight.
    // Plain == on a floating-point accumulator is unreliable because sequential
    // additions may produce a value within rounding error of half_weight without
    // being bit-identical.
    double cumulative = 0.0;
    double half_weight = total_weight / 2.0;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - half_weight) <= tol) {
            for (std::size_t j = i + 1; j < pairs.size(); ++j) {
                if (pairs[j].second > 0.0) {
                    return (pairs[i].first + pairs[j].first) / 2.0;
                }
            }
            return pairs[i].first;
        }
        if (cumulative >= half_weight) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

// ============================================================================
// Weighted Percentile
// ============================================================================

/**
 * @brief Weighted percentile (safe overload)
 *
 * Calculates the weighted percentile with range safety validation.
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @param weight_last End of weights
 * @param p Percentile as proportion 0.0-1.0
 * @return Weighted percentile value
 * @throws std::invalid_argument If parameters are invalid or sizes mismatch
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @note Observations with zero weight are ignored, so adding or removing one does not change the result
 */
template <typename Iterator, typename WeightIterator>
double weighted_percentile(Iterator first, Iterator last, WeightIterator weight_first, WeightIterator weight_last, double p)
{
    if (std::distance(first, last) != std::distance(weight_first, weight_last)) {
        throw std::invalid_argument("statcpp::weighted_percentile: data and weight ranges must have the same size");
    }

    if (!(0.0 <= p && p <= 1.0)) {
        throw std::invalid_argument("statcpp::weighted_percentile: p must be in [0, 1]");
    }

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_percentile: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(*it);
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_percentile: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_percentile: negative weight");
        }
        // An observation of zero weight does not count, so it must not move the percentile
        if (weight > 0.0) {
            pairs.emplace_back(value, weight);
        }
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& pair : pairs) {
        total_weight += pair.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_percentile: sum of weights is zero");
    }

    // Explicit endpoint handling to avoid relying on floating-point loop
    if (p <= 0.0) return pairs.front().first;
    if (p >= 1.0) return pairs.back().first;

    // Calculate cumulative weight to find target percentile
    // For p=0.5, find position at 50% of total weight
    double target = p * total_weight;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;
    double cumulative = 0.0;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - target) <= tol) {
            if (i + 1 < pairs.size()) {
                return (pairs[i].first + pairs[i + 1].first) / 2.0;
            }
            return pairs[i].first;
        }
        if (cumulative >= target) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

/**
 * @brief Weighted percentile
 *
 * Calculates the weighted percentile.
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @param p Percentile as proportion 0.0-1.0
 * @return Weighted percentile value
 * @throws std::invalid_argument If parameters are invalid
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @note Observations with zero weight are ignored, so adding or removing one does not change the result
 */
template <typename Iterator, typename WeightIterator>
[[deprecated("Use weighted_percentile(first, last, weight_first, weight_last, p) overload for range safety")]]
double weighted_percentile(Iterator first, Iterator last, WeightIterator weight_first, double p)
{
    if (!(0.0 <= p && p <= 1.0)) {
        throw std::invalid_argument("statcpp::weighted_percentile: p must be in [0, 1]");
    }

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_percentile: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(*it);
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_percentile: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_percentile: negative weight");
        }
        // An observation of zero weight does not count, so it must not move the percentile
        if (weight > 0.0) {
            pairs.emplace_back(value, weight);
        }
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& pair : pairs) {
        total_weight += pair.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_percentile: sum of weights is zero");
    }

    // Explicit endpoint handling to avoid relying on floating-point loop
    if (p <= 0.0) return pairs.front().first;
    if (p >= 1.0) return pairs.back().first;

    // Calculate cumulative weight to find target percentile
    // For p=0.5, find position at 50% of total weight
    double target = p * total_weight;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;
    double cumulative = 0.0;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - target) <= tol) {
            if (i + 1 < pairs.size()) {
                return (pairs[i].first + pairs[i + 1].first) / 2.0;
            }
            return pairs[i].first;
        }
        if (cumulative >= target) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

/**
 * @brief Weighted percentile with projection (safe overload)
 *
 * Calculates the weighted percentile with range safety validation.
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @param weight_last End of weights
 * @param p Percentile as proportion 0.0-1.0
 * @param proj Projection function
 * @return Weighted percentile value
 * @throws std::invalid_argument If parameters are invalid or sizes mismatch
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @note Observations with zero weight are ignored, so adding or removing one does not change the result
 */
template <typename Iterator, typename WeightIterator, typename Projection>
double weighted_percentile(Iterator first, Iterator last, WeightIterator weight_first, WeightIterator weight_last, double p, Projection proj)
{
    if (std::distance(first, last) != std::distance(weight_first, weight_last)) {
        throw std::invalid_argument("statcpp::weighted_percentile: data and weight ranges must have the same size");
    }

    if (!(0.0 <= p && p <= 1.0)) {
        throw std::invalid_argument("statcpp::weighted_percentile: p must be in [0, 1]");
    }

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_percentile: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(std::invoke(proj, *it));
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_percentile: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_percentile: negative weight");
        }
        // An observation of zero weight does not count, so it must not move the percentile
        if (weight > 0.0) {
            pairs.emplace_back(value, weight);
        }
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& pair : pairs) {
        total_weight += pair.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_percentile: sum of weights is zero");
    }

    // Explicit endpoint handling to avoid relying on floating-point loop
    if (p <= 0.0) return pairs.front().first;
    if (p >= 1.0) return pairs.back().first;

    // Calculate cumulative weight to find target percentile
    // For p=0.5, find position at 50% of total weight
    double target = p * total_weight;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;
    double cumulative = 0.0;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - target) <= tol) {
            if (i + 1 < pairs.size()) {
                return (pairs[i].first + pairs[i + 1].first) / 2.0;
            }
            return pairs[i].first;
        }
        if (cumulative >= target) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

/**
 * @brief Weighted percentile with projection
 *
 * @tparam Iterator Iterator type
 * @tparam WeightIterator Weight iterator type
 * @tparam Projection Projection function type
 * @param first Beginning of range
 * @param last End of range
 * @param weight_first Beginning of weights
 * @param p Percentile as proportion 0.0-1.0
 * @param proj Projection function
 * @return Weighted percentile value
 * @throws std::invalid_argument If parameters are invalid
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @note Observations with zero weight are ignored, so adding or removing one does not change the result
 */
template <typename Iterator, typename WeightIterator, typename Projection>
[[deprecated("Use weighted_percentile(first, last, weight_first, weight_last, p, proj) overload for range safety")]]
double weighted_percentile(Iterator first, Iterator last, WeightIterator weight_first, double p, Projection proj)
{
    if (!(0.0 <= p && p <= 1.0)) {
        throw std::invalid_argument("statcpp::weighted_percentile: p must be in [0, 1]");
    }

    auto n = static_cast<std::size_t>(std::distance(first, last));
    if (n == 0) {
        throw std::invalid_argument("statcpp::weighted_percentile: empty range");
    }

    // Create value-weight pairs
    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(n);
    auto weight_it = weight_first;
    for (auto it = first; it != last; ++it, ++weight_it) {
        double value = static_cast<double>(std::invoke(proj, *it));
        double weight = static_cast<double>(*weight_it);
        // Quantiles of data containing NA are an error, as R's quantile() is (docs/NAN_POLICY.md)
        if (std::isnan(value) || std::isnan(weight)) {
            throw std::invalid_argument("statcpp::weighted_percentile: data contains NaN");
        }
        if (weight < 0.0) {
            throw std::invalid_argument("statcpp::weighted_percentile: negative weight");
        }
        // An observation of zero weight does not count, so it must not move the percentile
        if (weight > 0.0) {
            pairs.emplace_back(value, weight);
        }
    }

    // Sort by value
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    // Sum of weights
    double total_weight = 0.0;
    for (const auto& pair : pairs) {
        total_weight += pair.second;
    }

    if (total_weight == 0.0) {
        throw std::invalid_argument("statcpp::weighted_percentile: sum of weights is zero");
    }

    // Explicit endpoint handling to avoid relying on floating-point loop
    if (p <= 0.0) return pairs.front().first;
    if (p >= 1.0) return pairs.back().first;

    // Calculate cumulative weight to find target percentile
    // For p=0.5, find position at 50% of total weight
    double target = p * total_weight;
    // Two separately rounded sums (the running total and the target) can differ by up to
    // about n eps total, so the tolerance scales with n; with 1 eps, fourteen weights of 0.1
    // missed the exact half and returned 8 instead of 7.5 (review R34)
    const double tol = static_cast<double>(pairs.size()) * std::numeric_limits<double>::epsilon() * total_weight;
    double cumulative = 0.0;

    for (std::size_t i = 0; i < pairs.size(); ++i) {
        cumulative += pairs[i].second;
        // Test for an exact hit before >=: a running total just below the target is a hit too
        if (std::abs(cumulative - target) <= tol) {
            if (i + 1 < pairs.size()) {
                return (pairs[i].first + pairs[i + 1].first) / 2.0;
            }
            return pairs[i].first;
        }
        if (cumulative >= target) {
            return pairs[i].first;
        }
    }

    return pairs.back().first;
}

} // namespace statcpp
