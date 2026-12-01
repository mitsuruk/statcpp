/**
 * @file distance_metrics.hpp
 * @brief Distance and similarity metrics
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <iterator>
#include <vector>

#include "statcpp/nan_utils.hpp"

namespace statcpp {

/**
 * @brief Euclidean distance (L2 norm)
 *
 * Computes the Euclidean distance between two points in n-dimensional space:
 * d(x, y) = sqrt(sum((x_i - y_i)^2))
 *
 * @tparam Iterator1 RandomAccessIterator type for first sequence
 * @tparam Iterator2 RandomAccessIterator type for second sequence
 * @param first1 Beginning of first sequence
 * @param last1 End of first sequence
 * @param first2 Beginning of second sequence
 * @param last2 End of second sequence
 * @return Euclidean distance
 * @throw std::invalid_argument if sequences have different lengths
 *
 * @note Coordinates whose difference is NaN are skipped and the sum is scaled by n / n_used, as R's dist()
 *       does; NaN if no coordinate is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2>
double euclidean_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::euclidean_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::euclidean_distance: empty sequences");
    }

    // A coordinate whose difference is NaN is skipped and the sum is scaled up by n / n_used,
    // as R's dist() does; no usable coordinate gives NaN (docs/NAN_POLICY.md)
    double sum_sq = 0.0;
    std::size_t n_used = 0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double diff = static_cast<double>(*it1) - static_cast<double>(*it2);
        if (!std::isnan(diff)) {
            sum_sq += diff * diff;
            ++n_used;
        }
        ++it1;
        ++it2;
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_used < static_cast<std::size_t>(n1)) {
        sum_sq *= static_cast<double>(n1) / static_cast<double>(n_used);
    }

    return std::sqrt(sum_sq);
}

/**
 * @brief Euclidean distance with projection
 *
 * @note Coordinates whose difference is NaN are skipped and the sum is scaled by n / n_used, as R's dist()
 *       does; NaN if no coordinate is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2, typename Proj1, typename Proj2>
double euclidean_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2,
                          Proj1 proj1, Proj2 proj2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::euclidean_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::euclidean_distance: empty sequences");
    }

    // A coordinate whose difference is NaN is skipped and the sum is scaled up by n / n_used,
    // as R's dist() does; no usable coordinate gives NaN (docs/NAN_POLICY.md)
    double sum_sq = 0.0;
    std::size_t n_used = 0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double v1 = static_cast<double>(proj1(*it1));
        double v2 = static_cast<double>(proj2(*it2));
        double diff = v1 - v2;
        if (!std::isnan(diff)) {
            sum_sq += diff * diff;
            ++n_used;
        }
        ++it1;
        ++it2;
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_used < static_cast<std::size_t>(n1)) {
        sum_sq *= static_cast<double>(n1) / static_cast<double>(n_used);
    }

    return std::sqrt(sum_sq);
}

/**
 * @brief Manhattan distance (L1 norm, taxicab distance)
 *
 * Computes the Manhattan distance between two points:
 * d(x, y) = sum(|x_i - y_i|)
 *
 * @tparam Iterator1 RandomAccessIterator type for first sequence
 * @tparam Iterator2 RandomAccessIterator type for second sequence
 * @param first1 Beginning of first sequence
 * @param last1 End of first sequence
 * @param first2 Beginning of second sequence
 * @param last2 End of second sequence
 * @return Manhattan distance
 * @throw std::invalid_argument if sequences have different lengths
 *
 * @note Coordinates whose difference is NaN are skipped and the sum is scaled by n / n_used, as R's dist()
 *       does; NaN if no coordinate is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2>
double manhattan_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::manhattan_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::manhattan_distance: empty sequences");
    }

    // A coordinate whose difference is NaN is skipped and the sum is scaled up by n / n_used,
    // as R's dist() does; no usable coordinate gives NaN (docs/NAN_POLICY.md)
    double sum_abs = 0.0;
    std::size_t n_used = 0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double diff = static_cast<double>(*it1) - static_cast<double>(*it2);
        if (!std::isnan(diff)) {
            sum_abs += std::abs(diff);
            ++n_used;
        }
        ++it1;
        ++it2;
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_used < static_cast<std::size_t>(n1)) {
        sum_abs *= static_cast<double>(n1) / static_cast<double>(n_used);
    }

    return sum_abs;
}

/**
 * @brief Manhattan distance with projection
 *
 * @note Coordinates whose difference is NaN are skipped and the sum is scaled by n / n_used, as R's dist()
 *       does; NaN if no coordinate is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2, typename Proj1, typename Proj2>
double manhattan_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2,
                          Proj1 proj1, Proj2 proj2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::manhattan_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::manhattan_distance: empty sequences");
    }

    // A coordinate whose difference is NaN is skipped and the sum is scaled up by n / n_used,
    // as R's dist() does; no usable coordinate gives NaN (docs/NAN_POLICY.md)
    double sum_abs = 0.0;
    std::size_t n_used = 0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double v1 = static_cast<double>(proj1(*it1));
        double v2 = static_cast<double>(proj2(*it2));
        double diff = v1 - v2;
        if (!std::isnan(diff)) {
            sum_abs += std::abs(diff);
            ++n_used;
        }
        ++it1;
        ++it2;
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_used < static_cast<std::size_t>(n1)) {
        sum_abs *= static_cast<double>(n1) / static_cast<double>(n_used);
    }

    return sum_abs;
}

/**
 * @brief Cosine similarity
 *
 * Computes the cosine of the angle between two vectors:
 * similarity(x, y) = (x · y) / (||x|| * ||y||)
 *
 * Returns a value in [-1, 1]:
 * - 1: vectors point in the same direction
 * - 0: vectors are orthogonal
 * - -1: vectors point in opposite directions
 *
 * @tparam Iterator1 RandomAccessIterator type for first sequence
 * @tparam Iterator2 RandomAccessIterator type for second sequence
 * @param first1 Beginning of first sequence
 * @param last1 End of first sequence
 * @param first2 Beginning of second sequence
 * @param last2 End of second sequence
 * @return Cosine similarity
 * @throw std::invalid_argument if sequences have different lengths or if either vector has zero norm
 *
 * @note Pairs containing NaN are skipped (pairwise deletion); NaN if no pair is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2>
double cosine_similarity(Iterator1 first1, Iterator1 last1,
                         Iterator2 first2, Iterator2 last2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::cosine_similarity: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::cosine_similarity: empty sequences");
    }

    double dot_product = 0.0;
    double norm1_sq = 0.0;
    double norm2_sq = 0.0;
    std::size_t n_used = 0;  // pairs without NaN

    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double v1 = static_cast<double>(*it1);
        double v2 = static_cast<double>(*it2);

        // A pair containing NaN is skipped (pairwise deletion, as proxy::simil does; docs/NAN_POLICY.md)
        if (!std::isnan(v1) && !std::isnan(v2)) {
            dot_product += v1 * v2;
            norm1_sq += v1 * v1;
            norm2_sq += v2 * v2;
            ++n_used;
        }

        ++it1;
        ++it2;
    }

    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (norm1_sq == 0.0 || norm2_sq == 0.0) {
        throw std::invalid_argument("statcpp::cosine_similarity: zero vector encountered");
    }

    return dot_product / (std::sqrt(norm1_sq) * std::sqrt(norm2_sq));
}

/**
 * @brief Cosine similarity with projection
 *
 * @note Pairs containing NaN are skipped (pairwise deletion); NaN if no pair is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2, typename Proj1, typename Proj2>
double cosine_similarity(Iterator1 first1, Iterator1 last1,
                         Iterator2 first2, Iterator2 last2,
                         Proj1 proj1, Proj2 proj2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::cosine_similarity: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::cosine_similarity: empty sequences");
    }

    double dot_product = 0.0;
    double norm1_sq = 0.0;
    double norm2_sq = 0.0;
    std::size_t n_used = 0;  // pairs without NaN

    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double v1 = static_cast<double>(proj1(*it1));
        double v2 = static_cast<double>(proj2(*it2));

        // A pair containing NaN is skipped (pairwise deletion, as proxy::simil does; docs/NAN_POLICY.md)
        if (!std::isnan(v1) && !std::isnan(v2)) {
            dot_product += v1 * v2;
            norm1_sq += v1 * v1;
            norm2_sq += v2 * v2;
            ++n_used;
        }

        ++it1;
        ++it2;
    }

    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (norm1_sq == 0.0 || norm2_sq == 0.0) {
        throw std::invalid_argument("statcpp::cosine_similarity: zero vector encountered");
    }

    return dot_product / (std::sqrt(norm1_sq) * std::sqrt(norm2_sq));
}

/**
 * @brief Cosine distance
 *
 * Defined as: distance = 1 - similarity
 * Returns a value in [0, 2], where 0 means identical direction
 *
 * @tparam Iterator1 RandomAccessIterator type for first sequence
 * @tparam Iterator2 RandomAccessIterator type for second sequence
 * @param first1 Beginning of first sequence
 * @param last1 End of first sequence
 * @param first2 Beginning of second sequence
 * @param last2 End of second sequence
 * @return Cosine distance
 *
 * @note Pairs containing NaN are skipped (pairwise deletion); NaN if no pair is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2>
double cosine_distance(Iterator1 first1, Iterator1 last1,
                       Iterator2 first2, Iterator2 last2)
{
    return 1.0 - cosine_similarity(first1, last1, first2, last2);
}

/**
 * @brief Cosine distance with projection
 *
 * @note Pairs containing NaN are skipped (pairwise deletion); NaN if no pair is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2, typename Proj1, typename Proj2>
double cosine_distance(Iterator1 first1, Iterator1 last1,
                       Iterator2 first2, Iterator2 last2,
                       Proj1 proj1, Proj2 proj2)
{
    return 1.0 - cosine_similarity(first1, last1, first2, last2, proj1, proj2);
}

/**
 * @brief Mahalanobis distance
 *
 * Computes the Mahalanobis distance between a point and a distribution.
 * This accounts for correlations in the data and is scale-invariant.
 *
 * For a point x and a distribution with mean μ and covariance matrix Σ:
 * d(x, μ) = sqrt((x - μ)ᵀ Σ⁻¹ (x - μ))
 *
 * Current implementation supports 2-dimensional data only.
 *
 * @param x Point to measure distance from
 * @param mean Mean of the distribution
 * @param cov_matrix Covariance matrix (2x2)
 * @return Mahalanobis distance
 * @throw std::invalid_argument if dimensions mismatch or covariance matrix is singular
 * @throws std::invalid_argument If the covariance matrix is not positive definite (R's mahalanobis()
 *         does not check and returns a value for an indefinite matrix)
 * @note Singularity is judged relative to the scale, det <= eps * trace^2, like R's solve() (since v0.8.0):
 *       diag(1e-6, 1e-6) is accepted. The former absolute test det < 1e-10 rejected it.
 */
inline double mahalanobis_distance(const std::vector<double>& x,
                                   const std::vector<double>& mean,
                                   const std::vector<std::vector<double>>& cov_matrix)
{
    if (x.size() != mean.size()) {
        throw std::invalid_argument("statcpp::mahalanobis_distance: x and mean must have same dimension");
    }
    if (x.size() != 2) {
        throw std::invalid_argument("statcpp::mahalanobis_distance: only 2D is currently supported");
    }
    if (cov_matrix.size() != 2 || cov_matrix[0].size() != 2 || cov_matrix[1].size() != 2) {
        throw std::invalid_argument("statcpp::mahalanobis_distance: covariance matrix must be 2x2");
    }

    // Compute difference vector: d = x - mean
    double d0 = x[0] - mean[0];
    double d1 = x[1] - mean[1];

    // Compute inverse of 2x2 covariance matrix
    // Σ = [a b]
    //     [c d]
    // Σ⁻¹ = (1/det) * [d  -b]
    //                 [-c  a]

    double a = cov_matrix[0][0];
    double b = cov_matrix[0][1];
    double c = cov_matrix[1][0];
    double d = cov_matrix[1][1];

    double det = a * d - b * c;

    // A covariance matrix must be positive definite. The singularity test is relative, like R's
    // solve(), which fails when the reciprocal condition number is below machine epsilon; for a 2x2
    // matrix det / trace^2 measures it. The former absolute test det < 1e-10 rejected
    // diag(1e-6, 1e-6), and an indefinite matrix gave a negative quadratic form that was set to 0
    if (!(a > 0.0 && d > 0.0 && det > 0.0)) {
        throw std::invalid_argument("statcpp::mahalanobis_distance: covariance matrix must be positive definite");
    }
    const double trace = a + d;
    if (det <= std::numeric_limits<double>::epsilon() * trace * trace) {
        throw std::invalid_argument("statcpp::mahalanobis_distance: covariance matrix is singular");
    }

    // Inverse matrix elements
    double inv_a = d / det;
    double inv_b = -b / det;
    double inv_c = -c / det;
    double inv_d = a / det;

    // Compute dᵀ Σ⁻¹ d
    // First compute Σ⁻¹ d
    double temp0 = inv_a * d0 + inv_b * d1;
    double temp1 = inv_c * d0 + inv_d * d1;

    // Then compute dᵀ (Σ⁻¹ d)
    double mahalanobis_sq = d0 * temp0 + d1 * temp1;

    if (mahalanobis_sq < 0.0) {
        // Due to numerical errors, ensure non-negative
        mahalanobis_sq = 0.0;
    }

    return std::sqrt(mahalanobis_sq);
}

/**
 * @brief Minkowski distance (generalized Lp distance)
 *
 * Computes the Minkowski distance with parameter p:
 * d(x, y) = (sum(|x_i - y_i|^p))^(1/p)
 *
 * Special cases:
 * - p = 1: Manhattan distance
 * - p = 2: Euclidean distance
 * - p → ∞: Chebyshev distance (max |x_i - y_i|)
 *
 * @tparam Iterator1 RandomAccessIterator type for first sequence
 * @tparam Iterator2 RandomAccessIterator type for second sequence
 * @param first1 Beginning of first sequence
 * @param last1 End of first sequence
 * @param first2 Beginning of second sequence
 * @param last2 End of second sequence
 * @param p The order of the Minkowski distance (must be >= 1)
 * @return Minkowski distance
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 * @throw std::invalid_argument if sequences have different lengths or p < 1
 *
 * @note Coordinates whose difference is NaN are skipped and the sum is scaled by n / n_used, as R's dist()
 *       does; NaN if no coordinate is usable (docs/NAN_POLICY.md).
 * @note p = +Inf gives the limit, the Chebyshev distance max |x_i - y_i| (as scipy does; R's dist() rejects
 *       p = Inf). Before v0.8.0 it returned 1 for any input.
 */
template <typename Iterator1, typename Iterator2>
double minkowski_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2,
                          double p)
{
    detail::require_param_not_nan(p, "minkowski_distance", "p");
    if (p < 1.0) {
        throw std::invalid_argument("statcpp::minkowski_distance: p must be >= 1");
    }

    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::minkowski_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::minkowski_distance: empty sequences");
    }

    // A coordinate whose difference is NaN is skipped and the sum is scaled up by n / n_used,
    // as R's dist() does; no usable coordinate gives NaN (docs/NAN_POLICY.md)
    // p = Inf is the limit of the sum, max |x_i - y_i| (the Chebyshev distance); pow(sum, 1 / Inf)
    // would give 1. The n / n_used scaling tends to 1 in that limit, so it is not applied
    const bool chebyshev = std::isinf(p);
    double sum = 0.0;
    std::size_t n_used = 0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double diff = std::abs(static_cast<double>(*it1) - static_cast<double>(*it2));
        if (!std::isnan(diff)) {
            if (chebyshev) {
                sum = std::max(sum, diff);
            } else {
                sum += std::pow(diff, p);
            }
            ++n_used;
        }
        ++it1;
        ++it2;
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (chebyshev) {
        return sum;
    }
    if (n_used < static_cast<std::size_t>(n1)) {
        sum *= static_cast<double>(n1) / static_cast<double>(n_used);
    }

    return std::pow(sum, 1.0 / p);
}

/**
 * @brief Minkowski distance with projection
 *
 * @throws std::invalid_argument If p is NaN (docs/NAN_POLICY.md section 5)
 *
 * @note Coordinates whose difference is NaN are skipped and the sum is scaled by n / n_used, as R's dist()
 *       does; NaN if no coordinate is usable (docs/NAN_POLICY.md).
 */
template <typename Iterator1, typename Iterator2, typename Proj1, typename Proj2>
double minkowski_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2,
                          double p, Proj1 proj1, Proj2 proj2)
{
    detail::require_param_not_nan(p, "minkowski_distance", "p");
    if (p < 1.0) {
        throw std::invalid_argument("statcpp::minkowski_distance: p must be >= 1");
    }

    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::minkowski_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::minkowski_distance: empty sequences");
    }

    // A coordinate whose difference is NaN is skipped and the sum is scaled up by n / n_used,
    // as R's dist() does; no usable coordinate gives NaN (docs/NAN_POLICY.md)
    // p = Inf is the limit of the sum, max |x_i - y_i| (the Chebyshev distance); pow(sum, 1 / Inf)
    // would give 1. The n / n_used scaling tends to 1 in that limit, so it is not applied
    const bool chebyshev = std::isinf(p);
    double sum = 0.0;
    std::size_t n_used = 0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double v1 = static_cast<double>(proj1(*it1));
        double v2 = static_cast<double>(proj2(*it2));
        double diff = std::abs(v1 - v2);
        if (!std::isnan(diff)) {
            if (chebyshev) {
                sum = std::max(sum, diff);
            } else {
                sum += std::pow(diff, p);
            }
            ++n_used;
        }
        ++it1;
        ++it2;
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (chebyshev) {
        return sum;
    }
    if (n_used < static_cast<std::size_t>(n1)) {
        sum *= static_cast<double>(n1) / static_cast<double>(n_used);
    }

    return std::pow(sum, 1.0 / p);
}

/**
 * @brief Chebyshev distance (L∞ norm, maximum metric)
 *
 * Computes the maximum absolute difference:
 * d(x, y) = max(|x_i - y_i|)
 *
 * @tparam Iterator1 RandomAccessIterator type for first sequence
 * @tparam Iterator2 RandomAccessIterator type for second sequence
 * @param first1 Beginning of first sequence
 * @param last1 End of first sequence
 * @param first2 Beginning of second sequence
 * @param last2 End of second sequence
 * @return Chebyshev distance
 * @throw std::invalid_argument if sequences have different lengths
 */
template <typename Iterator1, typename Iterator2>
double chebyshev_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::chebyshev_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::chebyshev_distance: empty sequences");
    }

    double max_diff = 0.0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double diff = std::abs(static_cast<double>(*it1) - static_cast<double>(*it2));
        if (diff > max_diff) {
            max_diff = diff;
        }
        ++it1;
        ++it2;
    }

    return max_diff;
}

/**
 * @brief Chebyshev distance with projection
 */
template <typename Iterator1, typename Iterator2, typename Proj1, typename Proj2>
double chebyshev_distance(Iterator1 first1, Iterator1 last1,
                          Iterator2 first2, Iterator2 last2,
                          Proj1 proj1, Proj2 proj2)
{
    auto n1 = std::distance(first1, last1);
    auto n2 = std::distance(first2, last2);

    if (n1 != n2) {
        throw std::invalid_argument("statcpp::chebyshev_distance: sequences must have the same length");
    }
    if (n1 == 0) {
        throw std::invalid_argument("statcpp::chebyshev_distance: empty sequences");
    }

    double max_diff = 0.0;
    auto it1 = first1;
    auto it2 = first2;

    while (it1 != last1) {
        double v1 = static_cast<double>(proj1(*it1));
        double v2 = static_cast<double>(proj2(*it2));
        double diff = std::abs(v1 - v2);
        if (diff > max_diff) {
            max_diff = diff;
        }
        ++it1;
        ++it2;
    }

    return max_diff;
}

} // namespace statcpp
