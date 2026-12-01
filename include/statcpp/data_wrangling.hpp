/**
 * @file data_wrangling.hpp
 * @brief Data wrangling (data manipulation and transformation) functions
 *
 * Provides missing value handling, filtering, transformation, grouping, aggregation,
 * sampling, rolling aggregations, categorical encoding, and other functions.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "statcpp/basic_statistics.hpp"
#include "statcpp/random_engine.hpp"
#include "statcpp/nan_utils.hpp"

namespace statcpp {

// ============================================================================
// Missing Data Handling
// ============================================================================

/**
 * @brief Constant representing NA (NaN)
 */
inline constexpr double NA = std::numeric_limits<double>::quiet_NaN();

/**
 * @brief Check if a value is NA
 * @param x Value to check
 * @return true if NA, false otherwise
 */
inline bool is_na(double x) {
    return std::isnan(x);
}

/**
 * @brief Drop rows containing NA
 * @tparam T Data type
 * @param data 2-dimensional data
 * @return Data containing only rows without NA
 */
template <typename T>
std::vector<std::vector<T>> dropna(const std::vector<std::vector<T>>& data)
{
    std::vector<std::vector<T>> result;
    result.reserve(data.size());

    for (const auto& row : data) {
        bool has_na = false;
        for (const auto& val : row) {
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(static_cast<double>(val))) {
                    has_na = true;
                    break;
                }
            }
        }
        if (!has_na) {
            result.push_back(row);
        }
    }
    return result;
}

/**
 * @brief Drop NA from a 1-dimensional vector
 * @tparam T Data type
 * @param data 1-dimensional data
 * @return Data without NA
 */
template <typename T>
std::vector<T> dropna(const std::vector<T>& data)
{
    std::vector<T> result;
    result.reserve(data.size());

    for (const auto& val : data) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isnan(static_cast<double>(val))) {
                result.push_back(val);
            }
        } else {
            result.push_back(val);
        }
    }
    return result;
}

/**
 * @brief Fill NA with a specified value
 * @tparam T Data type
 * @param data Data vector
 * @param fill_value Value to fill
 * @return Data with NA filled
 */
template <typename T>
std::vector<T> fillna(const std::vector<T>& data, T fill_value)
{
    std::vector<T> result = data;
    for (auto& val : result) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(static_cast<double>(val))) {
                val = fill_value;
            }
        }
    }
    return result;
}

/**
 * @brief Fill NA with mean
 * @param data Data vector
 * @return Data with NA filled with mean
 */
inline std::vector<double> fillna_mean(const std::vector<double>& data)
{
    std::vector<double> non_na;
    non_na.reserve(data.size());

    for (double val : data) {
        if (!std::isnan(val)) {
            non_na.push_back(val);
        }
    }

    if (non_na.empty()) {
        return data;  // Return as-is if all values are NA
    }

    double m = mean(non_na.begin(), non_na.end());
    return fillna(data, m);
}

/**
 * @brief Fill NA with median
 * @param data Data vector
 * @return Data with NA filled with median
 */
inline std::vector<double> fillna_median(const std::vector<double>& data)
{
    std::vector<double> non_na;
    non_na.reserve(data.size());

    for (double val : data) {
        if (!std::isnan(val)) {
            non_na.push_back(val);
        }
    }

    if (non_na.empty()) {
        return data;
    }

    // median() expects sorted data (docs/NAN_POLICY.md: the unsorted values gave a wrong fill value)
    std::sort(non_na.begin(), non_na.end());
    double med = median(non_na.begin(), non_na.end());
    return fillna(data, med);
}

/**
 * @brief Fill NA with forward fill
 * @param data Data vector
 * @return Data with NA filled with forward values
 */
inline std::vector<double> fillna_ffill(const std::vector<double>& data)
{
    std::vector<double> result = data;
    double last_valid = NA;

    for (auto& val : result) {
        if (!std::isnan(val)) {
            last_valid = val;
        } else if (!std::isnan(last_valid)) {
            val = last_valid;
        }
    }
    return result;
}

/**
 * @brief Fill NA with backward fill
 * @param data Data vector
 * @return Data with NA filled with backward values
 */
inline std::vector<double> fillna_bfill(const std::vector<double>& data)
{
    std::vector<double> result = data;
    double next_valid = NA;

    for (auto it = result.rbegin(); it != result.rend(); ++it) {
        if (!std::isnan(*it)) {
            next_valid = *it;
        } else if (!std::isnan(next_valid)) {
            *it = next_valid;
        }
    }
    return result;
}

/**
 * @brief Fill NA with linear interpolation
 * @param data Data vector
 * @return Data with NA filled with linear interpolation
 */
inline std::vector<double> fillna_interpolate(const std::vector<double>& data)
{
    std::vector<double> result = data;
    std::size_t n = result.size();

    for (std::size_t i = 0; i < n; ++i) {
        if (std::isnan(result[i])) {
            // Find valid values before and after
            std::size_t prev_idx = i;
            std::size_t next_idx = i;

            // Forward direction
            while (prev_idx > 0 && std::isnan(result[prev_idx])) {
                --prev_idx;
            }
            if (std::isnan(result[prev_idx])) {
                continue;  // No valid value before
            }

            // Backward direction
            while (next_idx < n - 1 && std::isnan(result[next_idx])) {
                ++next_idx;
            }
            if (std::isnan(result[next_idx])) {
                continue;  // No valid value after
            }

            // Linear interpolation
            double prev_val = result[prev_idx];
            double next_val = result[next_idx];
            double ratio = static_cast<double>(i - prev_idx) / static_cast<double>(next_idx - prev_idx);
            result[i] = prev_val + ratio * (next_val - prev_val);
        }
    }
    return result;
}

// ============================================================================
// Filtering
// ============================================================================

/**
 * @brief Filter elements that match a condition
 * @tparam T Data type
 * @tparam Predicate Predicate type
 * @param data Data vector
 * @param pred Predicate function
 * @return Vector of elements satisfying the condition
 */
template <typename T, typename Predicate>
std::vector<T> filter(const std::vector<T>& data, Predicate pred)
{
    std::vector<T> result;
    result.reserve(data.size());

    for (const auto& val : data) {
        if (pred(val)) {
            result.push_back(val);
        }
    }
    return result;
}

/**
 * @brief Filter rows that match a condition (2-dimensional)
 * @tparam T Data type
 * @tparam Predicate Predicate type
 * @param data 2-dimensional data
 * @param pred Predicate function
 * @return Data containing only rows satisfying the condition
 */
template <typename T, typename Predicate>
std::vector<std::vector<T>> filter_rows(const std::vector<std::vector<T>>& data, Predicate pred)
{
    std::vector<std::vector<T>> result;
    result.reserve(data.size());

    for (const auto& row : data) {
        if (pred(row)) {
            result.push_back(row);
        }
    }
    return result;
}

/**
 * @brief Filter values within a range
 * @tparam T Data type
 * @param data Data vector
 * @param min_val Minimum value
 * @param max_val Maximum value
 * @return Vector of values within the range
 * @throws std::invalid_argument If min_val or max_val is NaN; NaN data values are dropped by the comparison
 *         (docs/NAN_POLICY.md)
 */
template <typename T>
std::vector<T> filter_range(const std::vector<T>& data, T min_val, T max_val)
{
    // A NaN bound is an error (docs/NAN_POLICY.md #9); NaN data is dropped by the comparison
    if (detail::is_nan_value(min_val) || detail::is_nan_value(max_val)) {
        throw std::invalid_argument("statcpp::filter_range: min_val or max_val is NaN");
    }
    return filter(data, [min_val, max_val](const T& val) {
        return val >= min_val && val <= max_val;
    });
}

// ============================================================================
// Transformations
// ============================================================================

/**
 * @brief Logarithmic transformation (natural logarithm)
 * @param data Data vector
 * @return Log-transformed data (values <= 0 become NA)
 */
inline std::vector<double> log_transform(const std::vector<double>& data)
{
    std::vector<double> result;
    result.reserve(data.size());

    for (double val : data) {
        if (val <= 0.0) {
            result.push_back(NA);
        } else {
            result.push_back(std::log(val));
        }
    }
    return result;
}

/**
 * @brief Logarithmic transformation (log1p: log(1 + x))
 * @param data Data vector
 * @return log1p-transformed data (values < -1 become NA)
 */
inline std::vector<double> log1p_transform(const std::vector<double>& data)
{
    std::vector<double> result;
    result.reserve(data.size());

    for (double val : data) {
        if (val < -1.0) {
            result.push_back(NA);
        } else {
            result.push_back(std::log1p(val));
        }
    }
    return result;
}

/**
 * @brief Square root transformation
 * @param data Data vector
 * @return Square root-transformed data (negative values become NA)
 */
inline std::vector<double> sqrt_transform(const std::vector<double>& data)
{
    std::vector<double> result;
    result.reserve(data.size());

    for (double val : data) {
        if (val < 0.0) {
            result.push_back(NA);
        } else {
            result.push_back(std::sqrt(val));
        }
    }
    return result;
}

/**
 * @brief Box-Cox transformation
 *
 * When lambda = 0, performs logarithmic transformation
 *
 * @param data Data vector
 * @param lambda Transformation parameter
 * @return Box-Cox transformed data (values <= 0 become NA)
 */
inline std::vector<double> boxcox_transform(const std::vector<double>& data, double lambda)
{
    std::vector<double> result;
    result.reserve(data.size());

    for (double val : data) {
        if (val <= 0.0) {
            result.push_back(NA);
        } else if (std::abs(lambda) < 1e-10) {
            result.push_back(std::log(val));
        } else {
            result.push_back((std::pow(val, lambda) - 1.0) / lambda);
        }
    }
    return result;
}

/**
 * @brief Rank transformation
 *
 * Uses average rank for ties
 *
 * @param data Data vector
 * @return Vector of ranks
 *
 * @note NaN keeps a NaN rank, as R's rank(na.last = "keep") does (docs/NAN_POLICY.md).
 */
inline std::vector<double> rank_transform(const std::vector<double>& data)
{
    std::size_t n = data.size();
    if (n == 0) {
        return {};
    }

    // Extract non-NaN indices
    std::vector<std::size_t> valid_indices;
    valid_indices.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isnan(data[i])) {
            valid_indices.push_back(i);
        }
    }

    // Initialize result vector with NaN
    std::vector<double> ranks(n, std::numeric_limits<double>::quiet_NaN());

    if (valid_indices.empty()) {
        return ranks;
    }

    // Sort non-NaN indices by value
    std::sort(valid_indices.begin(), valid_indices.end(),
              [&data](std::size_t a, std::size_t b) { return data[a] < data[b]; });

    // Assign ranks (average rank for ties)
    std::size_t i = 0;
    std::size_t valid_n = valid_indices.size();
    while (i < valid_n) {
        std::size_t j = i;
        // Find elements with the same value
        while (j < valid_n && data[valid_indices[j]] == data[valid_indices[i]]) {
            ++j;
        }
        // Compute average rank
        double avg_rank = (static_cast<double>(i) + static_cast<double>(j) - 1.0) / 2.0 + 1.0;
        for (std::size_t k = i; k < j; ++k) {
            ranks[valid_indices[k]] = avg_rank;
        }
        i = j;
    }
    return ranks;
}

// ============================================================================
// Group-by and Aggregation
// ============================================================================

/**
 * @brief Grouping result
 * @tparam K Key type
 * @tparam V Value type
 */
template <typename K, typename V>
struct group_result {
    std::map<K, std::vector<V>> groups;  ///< Values for each group
};

/**
 * @brief Aggregation result per group
 * @tparam K Key type
 */
template <typename K>
struct aggregation_result {
    std::vector<K> keys;            ///< Vector of keys
    std::vector<double> values;     ///< Vector of aggregated values
};

/**
 * @brief Group by
 * @tparam K Key type
 * @tparam V Value type
 * @param keys Vector of keys
 * @param values Vector of values
 * @return Grouping result
 *
 * @note Rows whose key is NaN are dropped, as R's split() does (docs/NAN_POLICY.md).
 */
template <typename K, typename V>
group_result<K, V> group_by(const std::vector<K>& keys, const std::vector<V>& values)
{
    if (keys.size() != values.size()) {
        throw std::invalid_argument("statcpp::group_by: keys and values must have same size");
    }

    group_result<K, V> result;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        // A row with a NaN key is dropped, as R's split and tapply do; a NaN key would
        // also break the ordering of std::map (docs/NAN_POLICY.md)
        if (detail::is_nan_value(keys[i])) {
            continue;
        }
        result.groups[keys[i]].push_back(values[i]);
    }
    return result;
}

/**
 * @brief Mean per group
 * @tparam K Key type
 * @param keys Vector of keys
 * @param values Vector of values
 * @return Mean value for each group
 *
 * @note Rows whose key is NaN are dropped, as R's tapply() does (docs/NAN_POLICY.md).
 */
template <typename K>
aggregation_result<K> group_mean(const std::vector<K>& keys, const std::vector<double>& values)
{
    auto groups = group_by(keys, values);
    aggregation_result<K> result;

    for (const auto& pair : groups.groups) {
        result.keys.push_back(pair.first);
        result.values.push_back(mean(pair.second.begin(), pair.second.end()));
    }
    return result;
}

/**
 * @brief Sum per group
 * @tparam K Key type
 * @param keys Vector of keys
 * @param values Vector of values
 * @return Sum for each group
 *
 * @note Rows whose key is NaN are dropped, as R's tapply() does (docs/NAN_POLICY.md).
 */
template <typename K>
aggregation_result<K> group_sum(const std::vector<K>& keys, const std::vector<double>& values)
{
    auto groups = group_by(keys, values);
    aggregation_result<K> result;

    for (const auto& pair : groups.groups) {
        result.keys.push_back(pair.first);
        result.values.push_back(sum(pair.second.begin(), pair.second.end()));
    }
    return result;
}

/**
 * @brief Count per group
 * @tparam K Key type
 * @param keys Vector of keys
 * @param values Vector of values
 * @return Element count for each group
 *
 * @note Rows whose key is NaN are dropped, as R's tapply() does (docs/NAN_POLICY.md).
 */
template <typename K>
aggregation_result<K> group_count(const std::vector<K>& keys, const std::vector<double>& values)
{
    auto groups = group_by(keys, values);
    aggregation_result<K> result;

    for (const auto& pair : groups.groups) {
        result.keys.push_back(pair.first);
        result.values.push_back(static_cast<double>(pair.second.size()));
    }
    return result;
}

// ============================================================================
// Sorting
// ============================================================================

/**
 * @brief Return a sorted vector (ascending)
 * @tparam T Data type
 * @param data Data vector
 * @param ascending true for ascending, false for descending
 * @return Sorted vector
 *
 * @note NaN values are removed, as R's sort() does (docs/NAN_POLICY.md).
 */
template <typename T>
std::vector<T> sort_values(const std::vector<T>& data, bool ascending = true)
{
    // NaN is removed, as R's sort does; it would also break std::sort (docs/NAN_POLICY.md)
    std::vector<T> result = detail::drop_nan(data.begin(), data.end());
    if (ascending) {
        std::sort(result.begin(), result.end());
    } else {
        std::sort(result.begin(), result.end(), std::greater<T>());
    }
    return result;
}

/**
 * @brief Return indices in sorted order
 * @tparam T Data type
 * @param data Data vector
 * @param ascending true for ascending, false for descending
 * @return Indices in sorted order
 *
 * @note NaN values are placed last in their original order, as R's order() does (docs/NAN_POLICY.md).
 * @note Tied values keep their original order in both directions, as R's order() and
 *       order(decreasing = TRUE) do (since v0.8.0; before, the order of ties was unspecified).
 */
template <typename T>
std::vector<std::size_t> argsort(const std::vector<T>& data, bool ascending = true)
{
    std::vector<std::size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);

    // NaN goes last in its original order, as R's order(na.last = TRUE) does. Ordering the
    // NaN by index keeps the comparison a strict weak ordering (docs/NAN_POLICY.md)
    auto before = [&data, ascending](std::size_t i, std::size_t j) {
        const bool i_nan = detail::is_nan_value(data[i]);
        const bool j_nan = detail::is_nan_value(data[j]);
        if (i_nan || j_nan) {
            return (i_nan && j_nan) ? i < j : !i_nan;
        }
        return ascending ? data[i] < data[j] : data[i] > data[j];
    };
    // A stable sort keeps tied values in their original order, as R's order() does
    std::stable_sort(indices.begin(), indices.end(), before);
    return indices;
}

// ============================================================================
// Sampling
// ============================================================================

/**
 * @brief Random sampling (with replacement)
 * @tparam T Data type
 * @param data Data vector
 * @param n Sample size
 * @return Sampled data
 */
template <typename T>
std::vector<T> sample_with_replacement(const std::vector<T>& data, std::size_t n)
{
    if (data.empty()) {
        throw std::invalid_argument("statcpp::sample_with_replacement: empty data");
    }

    std::vector<T> result;
    result.reserve(n);

    auto& rng = get_random_engine();
    std::uniform_int_distribution<std::size_t> dist(0, data.size() - 1);

    for (std::size_t i = 0; i < n; ++i) {
        result.push_back(data[dist(rng)]);
    }
    return result;
}

/**
 * @brief Random sampling (without replacement)
 * @tparam T Data type
 * @param data Data vector
 * @param n Sample size
 * @return Sampled data
 */
template <typename T>
std::vector<T> sample_without_replacement(const std::vector<T>& data, std::size_t n)
{
    if (data.empty()) {
        throw std::invalid_argument("statcpp::sample_without_replacement: empty data");
    }
    if (n > data.size()) {
        throw std::invalid_argument("statcpp::sample_without_replacement: n > data.size()");
    }

    std::vector<T> pool = data;
    auto& rng = get_random_engine();

    // Execute only the first n iterations of Fisher-Yates shuffle
    for (std::size_t i = 0; i < n; ++i) {
        std::uniform_int_distribution<std::size_t> dist(i, pool.size() - 1);
        std::swap(pool[i], pool[dist(rng)]);
    }

    return std::vector<T>(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(n));
}

/**
 * @brief Stratified sampling
 * @tparam K Stratum type
 * @tparam V Data type
 * @param strata Vector of strata
 * @param data Data vector
 * @param sample_ratio Sampling ratio
 * @return Stratified sampled data
 * @throws std::invalid_argument If the strata contain NaN or sample_ratio is NaN (docs/NAN_POLICY.md)
 *
 * @note NaN in the data is sampled like any other value (docs/NAN_POLICY.md).
 */
template <typename K, typename V>
std::vector<V> stratified_sample(const std::vector<K>& strata,
                                  const std::vector<V>& data,
                                  double sample_ratio)
{
    if (strata.size() != data.size()) {
        throw std::invalid_argument("statcpp::stratified_sample: strata and data must have same size");
    }
    detail::require_param_not_nan(sample_ratio, "stratified_sample", "sample_ratio");
    if (detail::has_nan(strata.begin(), strata.end())) {
        // A NaN key cannot form a stratum; NaN data values are sampled like any other (docs/NAN_POLICY.md)
        throw std::invalid_argument("statcpp::stratified_sample: strata contains NaN");
    }
    if (sample_ratio <= 0.0 || sample_ratio > 1.0) {
        throw std::invalid_argument("statcpp::stratified_sample: sample_ratio must be in (0, 1]");
    }

    // Group by stratum
    auto groups = group_by(strata, data);

    std::vector<V> result;
    auto& rng = get_random_engine();

    for (auto& pair : groups.groups) {
        std::size_t n = static_cast<std::size_t>(std::ceil(pair.second.size() * sample_ratio));
        n = std::min(n, pair.second.size());

        // Shuffle and take first n elements
        std::shuffle(pair.second.begin(), pair.second.end(), rng);
        for (std::size_t i = 0; i < n; ++i) {
            result.push_back(pair.second[i]);
        }
    }
    return result;
}

// ============================================================================
// Duplicate Handling
// ============================================================================

/**
 * @brief Drop duplicates
 * @tparam T Data type
 * @param data Data vector
 * @return Data with duplicates removed
 *
 * @note NaN values are treated as equal to each other, as R's unique() does (docs/NAN_POLICY.md).
 */
template <typename T>
std::vector<T> drop_duplicates(const std::vector<T>& data)
{
    std::vector<T> result;
    std::unordered_set<T> seen;
    bool seen_nan = false;  // NaN != NaN, so the set cannot find a NaN it already holds

    for (const auto& val : data) {
        // NaN values are equal to each other, as in R's unique (docs/NAN_POLICY.md)
        if (detail::is_nan_value(val)) {
            if (!seen_nan) {
                result.push_back(val);
                seen_nan = true;
            }
            continue;
        }
        if (seen.find(val) == seen.end()) {
            result.push_back(val);
            seen.insert(val);
        }
    }
    return result;
}

/**
 * @brief Count duplicates
 * @tparam T Data type
 * @param data Data vector
 * @return Map of values and their occurrence counts
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename T>
std::map<T, std::size_t> value_counts(const std::vector<T>& data)
{
    // A count table cannot hold NaN as a key (docs/NAN_POLICY.md section 5)
    detail::require_no_nan(data.begin(), data.end(), "value_counts");
    std::map<T, std::size_t> counts;
    for (const auto& val : data) {
        ++counts[val];
    }
    return counts;
}

/**
 * @brief Get duplicate values
 * @tparam T Data type
 * @param data Data vector
 * @return Vector of duplicate values
 *
 * @note NaN values are treated as equal to each other, as R's duplicated() does (docs/NAN_POLICY.md).
 */
template <typename T>
std::vector<T> get_duplicates(const std::vector<T>& data)
{
    std::unordered_map<T, std::size_t> counts;
    std::size_t nan_count = 0;  // NaN values are equal to each other, as in R's duplicated
    for (const auto& val : data) {
        if (detail::is_nan_value(val)) {
            ++nan_count;
            continue;
        }
        ++counts[val];
    }

    std::vector<T> result;
    std::unordered_set<T> added;
    for (const auto& pair : counts) {
        if (pair.second > 1 && added.find(pair.first) == added.end()) {
            result.push_back(pair.first);
            added.insert(pair.first);
        }
    }
    if constexpr (std::is_floating_point_v<T>) {
        if (nan_count > 1) {
            result.push_back(std::numeric_limits<T>::quiet_NaN());
        }
    }
    return result;
}

namespace detail {

/**
 * @brief Running sum of a sliding window that keeps NaN and infinite values out of the sum
 *
 * NaN, +Inf and -Inf are counted instead of added, so a value leaving the window never subtracts
 * Inf - Inf = NaN and corrupts the windows after it. The sum of a window is NaN if it contains NaN
 * or both infinities, +Inf or -Inf if it contains only one kind, and the finite sum otherwise,
 * which is the sum of each window evaluated directly.
 */
class rolling_window_sum {
public:
    /// @brief Add a value entering the window
    void add(double v) { update(v, 1); }
    /// @brief Remove a value leaving the window
    void remove(double v) { update(v, -1); }
    /// @brief Sum of the values currently in the window
    [[nodiscard]] double total() const
    {
        if (nan_count_ > 0 || (pos_inf_count_ > 0 && neg_inf_count_ > 0)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (pos_inf_count_ > 0) {
            return std::numeric_limits<double>::infinity();
        }
        if (neg_inf_count_ > 0) {
            return -std::numeric_limits<double>::infinity();
        }
        return sum_;
    }

private:
    void update(double v, int sign)
    {
        if (std::isnan(v)) {
            nan_count_ += sign;
        } else if (v == std::numeric_limits<double>::infinity()) {
            pos_inf_count_ += sign;
        } else if (v == -std::numeric_limits<double>::infinity()) {
            neg_inf_count_ += sign;
        } else if (sign > 0) {
            sum_ += v;
        } else {
            sum_ -= v;
        }
    }

    double sum_ = 0.0;               ///< Sum of the finite values in the window
    long long nan_count_ = 0;        ///< Number of NaN values in the window
    long long pos_inf_count_ = 0;    ///< Number of +Inf values in the window
    long long neg_inf_count_ = 0;    ///< Number of -Inf values in the window
};

}  // namespace detail

// ============================================================================
// Rolling Aggregations
// ============================================================================

/**
 * @brief Moving average
 * @param data Data vector
 * @param window Window size
 * @return Vector of moving averages
 * @note A window containing NaN gives NaN. Infinite values give +Inf or -Inf only in the windows that
 *       contain them (NaN if a window holds both), as evaluating each window does in
 *       zoo::rollapply (since v0.8.0). zoo::rollmean differs once both infinities have appeared: it differences
 *       a cumulative sum and returns NaN from then on.
 */
inline std::vector<double> rolling_mean(const std::vector<double>& data, std::size_t window)
{
    if (window == 0 || window > data.size()) {
        throw std::invalid_argument("statcpp::rolling_mean: invalid window size");
    }

    std::vector<double> result;
    result.reserve(data.size() - window + 1);

    detail::rolling_window_sum window_sum;
    for (std::size_t i = 0; i < window; ++i) {
        window_sum.add(data[i]);
    }
    result.push_back(window_sum.total() / static_cast<double>(window));

    for (std::size_t i = window; i < data.size(); ++i) {
        window_sum.add(data[i]);
        window_sum.remove(data[i - window]);
        result.push_back(window_sum.total() / static_cast<double>(window));
    }
    return result;
}

/**
 * @brief Moving standard deviation
 * @param data Data vector
 * @param window Window size
 * @return Vector of moving standard deviations
 */
inline std::vector<double> rolling_std(const std::vector<double>& data, std::size_t window)
{
    if (window < 2 || window > data.size()) {
        throw std::invalid_argument("statcpp::rolling_std: invalid window size");
    }

    std::vector<double> result;
    result.reserve(data.size() - window + 1);

    for (std::size_t i = 0; i <= data.size() - window; ++i) {
        auto start = data.begin() + static_cast<std::ptrdiff_t>(i);
        auto end = start + static_cast<std::ptrdiff_t>(window);
        double m = mean(start, end);
        double var = 0.0;
        for (auto it = start; it != end; ++it) {
            double diff = *it - m;
            var += diff * diff;
        }
        result.push_back(std::sqrt(var / static_cast<double>(window - 1)));
    }
    return result;
}

/**
 * @brief Moving minimum
 * @param data Data vector
 * @param window Window size
 * @return Vector of moving minimums
 *
 * @note A window containing NaN gives NaN, wherever the NaN is (docs/NAN_POLICY.md).
 */
inline std::vector<double> rolling_min(const std::vector<double>& data, std::size_t window)
{
    if (window == 0 || window > data.size()) {
        throw std::invalid_argument("statcpp::rolling_min: invalid window size");
    }

    std::vector<double> result;
    result.reserve(data.size() - window + 1);

    for (std::size_t i = 0; i <= data.size() - window; ++i) {
        auto start = data.begin() + static_cast<std::ptrdiff_t>(i);
        auto end = start + static_cast<std::ptrdiff_t>(window);
        // A window containing NaN gives NaN, whatever its position (docs/NAN_POLICY.md)
        result.push_back(detail::has_nan(start, end) ? NA : *std::min_element(start, end));
    }
    return result;
}

/**
 * @brief Moving maximum
 * @param data Data vector
 * @param window Window size
 * @return Vector of moving maximums
 *
 * @note A window containing NaN gives NaN, wherever the NaN is (docs/NAN_POLICY.md).
 */
inline std::vector<double> rolling_max(const std::vector<double>& data, std::size_t window)
{
    if (window == 0 || window > data.size()) {
        throw std::invalid_argument("statcpp::rolling_max: invalid window size");
    }

    std::vector<double> result;
    result.reserve(data.size() - window + 1);

    for (std::size_t i = 0; i <= data.size() - window; ++i) {
        auto start = data.begin() + static_cast<std::ptrdiff_t>(i);
        auto end = start + static_cast<std::ptrdiff_t>(window);
        // A window containing NaN gives NaN, whatever its position (docs/NAN_POLICY.md)
        result.push_back(detail::has_nan(start, end) ? NA : *std::max_element(start, end));
    }
    return result;
}

/**
 * @brief Moving sum
 * @param data Data vector
 * @param window Window size
 * @return Vector of moving sums
 * @note A window containing NaN gives NaN. Infinite values give +Inf or -Inf only in the windows that
 *       contain them (NaN if a window holds both), as evaluating each window does in
 *       zoo::rollapply (since v0.8.0). zoo::rollsum differs once both infinities have appeared: it differences
 *       a cumulative sum and returns NaN from then on.
 */
inline std::vector<double> rolling_sum(const std::vector<double>& data, std::size_t window)
{
    if (window == 0 || window > data.size()) {
        throw std::invalid_argument("statcpp::rolling_sum: invalid window size");
    }

    std::vector<double> result;
    result.reserve(data.size() - window + 1);

    detail::rolling_window_sum window_sum;
    for (std::size_t i = 0; i < window; ++i) {
        window_sum.add(data[i]);
    }
    result.push_back(window_sum.total());

    for (std::size_t i = window; i < data.size(); ++i) {
        window_sum.add(data[i]);
        window_sum.remove(data[i - window]);
        result.push_back(window_sum.total());
    }
    return result;
}

// ============================================================================
// Categorical Encoding
// ============================================================================

/**
 * @brief Label encoding result
 * @tparam T Data type
 */
template <typename T>
struct label_encoding_result {
    std::vector<std::size_t> encoded;   ///< Encoded values
    std::map<T, std::size_t> mapping;   ///< Mapping from original values to encoded values
    std::vector<T> classes;             ///< List of classes
};

/**
 * @brief Label encoding
 * @tparam T Data type
 * @param data Data vector
 * @return Label encoding result
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename T>
label_encoding_result<T> label_encode(const std::vector<T>& data)
{
    // A class code cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_no_nan(data.begin(), data.end(), "label_encode");
    label_encoding_result<T> result;
    std::map<T, std::size_t> mapping;
    std::vector<T> classes;

    result.encoded.reserve(data.size());

    for (const auto& val : data) {
        auto it = mapping.find(val);
        if (it == mapping.end()) {
            std::size_t idx = classes.size();
            mapping[val] = idx;
            classes.push_back(val);
            result.encoded.push_back(idx);
        } else {
            result.encoded.push_back(it->second);
        }
    }

    result.mapping = std::move(mapping);
    result.classes = std::move(classes);
    return result;
}

/**
 * @brief One-hot encoding
 * @tparam T Data type
 * @param data Data vector
 * @return One-hot encoded 2-dimensional vector
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 */
template <typename T>
std::vector<std::vector<double>> one_hot_encode(const std::vector<T>& data)
{
    // A class indicator cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_no_nan(data.begin(), data.end(), "one_hot_encode");
    auto label_result = label_encode(data);
    std::size_t n_classes = label_result.classes.size();
    std::size_t n = data.size();

    std::vector<std::vector<double>> result(n, std::vector<double>(n_classes, 0.0));

    for (std::size_t i = 0; i < n; ++i) {
        result[i][label_result.encoded[i]] = 1.0;
    }
    return result;
}

/**
 * @brief Binning (equal width)
 *
 * Splits [min, max] into n_bins intervals of equal width and returns the 0-based bin of each value.
 *
 * @note The bins are closed on the left, [a, b); the maximum goes to the last bin. R's cut(x, n_bins)
 *       closes them on the right, (a, b], and widens the range by 0.1%, so a value on an inner boundary
 *       goes to the upper bin here and to the lower bin in R. The closest R call is
 *       cut(x, n_bins, right = FALSE, include.lowest = TRUE) on breaks seq(min, max, length.out = n_bins + 1).
 * @param data Data vector
 * @param n_bins Number of bins
 * @return Vector of bin numbers
 * @throws std::invalid_argument If n_bins is 0
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @throws std::invalid_argument If the data contain +Inf or -Inf, as R's cut() does
 */
inline std::vector<std::size_t> bin_equal_width(const std::vector<double>& data, std::size_t n_bins)
{
    if (n_bins == 0) {
        throw std::invalid_argument("statcpp::bin_equal_width: n_bins must be > 0");
    }
    if (data.empty()) {
        return {};
    }

    // A bin number cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_no_nan(data.begin(), data.end(), "bin_equal_width");

    double min_val = *std::min_element(data.begin(), data.end());
    double max_val = *std::max_element(data.begin(), data.end());

    // An infinite range has no equal-width bins; R's cut() is an error here too
    if (!std::isfinite(min_val) || !std::isfinite(max_val)) {
        throw std::invalid_argument("statcpp::bin_equal_width: data contains infinite values");
    }

    if (min_val == max_val) {
        return std::vector<std::size_t>(data.size(), 0);
    }

    const double n_bins_d = static_cast<double>(n_bins);
    // For finite data max - min can still overflow (e.g. -1e308 and 1e308), which made
    // (val - min) / width = inf / inf = NaN. Such a range is computed from halved values;
    // any other range keeps the original formula, so its bin numbers are unchanged.
    const bool range_overflows = !std::isfinite(max_val - min_val);
    const double bin_width = range_overflows ? (max_val / 2.0 - min_val / 2.0) / n_bins_d
                                             : (max_val - min_val) / n_bins_d;

    std::vector<std::size_t> result;
    result.reserve(data.size());

    for (double val : data) {
        const double offset = range_overflows ? (val / 2.0 - min_val / 2.0) : (val - min_val);
        const double position = offset / bin_width;
        // Clamp before the cast: with a huge n_bins the position can reach 2^64, which
        // does not fit in std::size_t (undefined behaviour)
        std::size_t bin = n_bins - 1;
        if (position < n_bins_d) {
            bin = std::min(static_cast<std::size_t>(position), n_bins - 1);
        }
        result.push_back(bin);
    }
    return result;
}

/**
 * @brief Binning (equal frequency)
 * @param data Data vector
 * @param n_bins Number of bins
 * @return Vector of bin numbers
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @note The element of rank i (ties in their original order, as argsort() keeps them) goes to bin
 *       floor(i * n_bins / n), so bin sizes differ by at most one (since v0.8.0). R's cut(rank(x, ties.method = "first"),
 *       n_bins) also balances the bins but may place the larger ones elsewhere.
 */
inline std::vector<std::size_t> bin_equal_freq(const std::vector<double>& data, std::size_t n_bins)
{
    if (n_bins == 0) {
        throw std::invalid_argument("statcpp::bin_equal_freq: n_bins must be > 0");
    }
    if (data.empty()) {
        return {};
    }

    // Get sorted indices
    // A bin number cannot represent NA (docs/NAN_POLICY.md section 5)
    detail::require_no_nan(data.begin(), data.end(), "bin_equal_freq");
    auto sorted_idx = argsort(data);
    std::size_t n = data.size();
    // The element of rank i goes to bin floor(i * n_bins / n), so bin sizes differ by at most one.
    // The old rule i / ceil(n / n_bins) put all the shortfall in the last bins, leaving some
    // empty (n = 9, 4 bins gave 3 3 3 0; review R36). The quotient is tracked incrementally so
    // that i * n_bins cannot overflow.
    const std::size_t step_quotient = n_bins / n;
    const std::size_t step_remainder = n_bins % n;

    std::vector<std::size_t> result(n);
    std::size_t bin = 0;
    std::size_t remainder = 0;
    for (std::size_t i = 0; i < n; ++i) {
        result[sorted_idx[i]] = bin;
        bin += step_quotient;
        remainder += step_remainder;
        if (remainder >= n) {
            remainder -= n;
            ++bin;
        }
    }
    return result;
}

// ============================================================================
// Data Validation
// ============================================================================

/**
 * @brief Data validation result
 */
struct validation_result {
    bool is_valid = true;                           ///< Whether data is valid
    std::size_t n_missing = 0;                      ///< Number of missing values
    std::size_t n_infinite = 0;                     ///< Number of infinite values
    std::size_t n_negative = 0;                     ///< Number of negative values
    std::vector<std::size_t> missing_indices;       ///< Indices of missing values
    std::vector<std::size_t> infinite_indices;      ///< Indices of infinite values
    std::vector<std::size_t> negative_indices;      ///< Indices of negative values
};

/**
 * @brief Data validation
 * @param data Data vector
 * @param allow_missing Allow missing values
 * @param allow_infinite Allow infinite values
 * @param allow_negative Allow negative values
 * @return Validation result
 */
inline validation_result validate_data(const std::vector<double>& data,
                                       bool allow_missing = false,
                                       bool allow_infinite = false,
                                       bool allow_negative = true)
{
    validation_result result;

    for (std::size_t i = 0; i < data.size(); ++i) {
        double val = data[i];

        if (std::isnan(val)) {
            ++result.n_missing;
            result.missing_indices.push_back(i);
            if (!allow_missing) {
                result.is_valid = false;
            }
        } else if (std::isinf(val)) {
            ++result.n_infinite;
            result.infinite_indices.push_back(i);
            if (!allow_infinite) {
                result.is_valid = false;
            }
        } else if (val < 0.0) {
            ++result.n_negative;
            result.negative_indices.push_back(i);
            if (!allow_negative) {
                result.is_valid = false;
            }
        }
    }
    return result;
}

/**
 * @brief Range validation
 * @param data Data vector
 * @param min_val Minimum value
 * @param max_val Maximum value
 * @return true if all values are within range
 * @throws std::invalid_argument If max_val or min_val is NaN (docs/NAN_POLICY.md section 5)
 */
inline bool validate_range(const std::vector<double>& data,
                          double min_val = -std::numeric_limits<double>::infinity(),
                          double max_val = std::numeric_limits<double>::infinity())
{
    // A NaN bound is an error (docs/NAN_POLICY.md #9)
    detail::require_param_not_nan(min_val, "validate_range", "min_val");
    detail::require_param_not_nan(max_val, "validate_range", "max_val");
    for (double val : data) {
        if (std::isnan(val)) {
            continue;  // NA is not considered out of range
        }
        if (val < min_val || val > max_val) {
            return false;
        }
    }
    return true;
}

}  // namespace statcpp
