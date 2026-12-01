/**
 * @file multivariate.hpp
 * @brief Multivariate analysis functions
 *
 * Provides functions for multivariate data analysis including covariance matrices,
 * correlation matrices, principal component analysis (PCA), and data standardization.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "statcpp/nan_utils.hpp"
#include "statcpp/linear_regression.hpp"  // for detail::validate_matrix_structure

namespace statcpp {

// ============================================================================
// Covariance Matrix
// ============================================================================

/**
 * @brief Calculate sample covariance matrix
 *
 * Calculates the covariance matrix for multivariate data.
 * Data is passed with rows=observations and columns=variables.
 *
 * @param data Matrix data (rows=observations, columns=variables)
 * @return Covariance matrix (p x p)
 * @throws std::invalid_argument If data is empty, rows have different column counts, or there are fewer than 2 observations
 */
inline std::vector<std::vector<double>> covariance_matrix(
    const std::vector<std::vector<double>>& data)
{
    // Validate matrix structure (empty check and column count consistency)
    detail::validate_matrix_structure(data, "covariance_matrix");

    std::size_t n = data.size();      // Number of observations
    std::size_t p = data[0].size();   // Number of variables

    if (n < 2) {
        throw std::invalid_argument("statcpp::covariance_matrix: need at least 2 observations");
    }

    // Calculate mean for each variable
    std::vector<double> means(p, 0.0);
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            means[j] += data[i][j];
        }
        means[j] /= static_cast<double>(n);
    }

    // Calculate covariance matrix
    std::vector<std::vector<double>> cov(p, std::vector<double>(p, 0.0));
    for (std::size_t j1 = 0; j1 < p; ++j1) {
        for (std::size_t j2 = j1; j2 < p; ++j2) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                sum += (data[i][j1] - means[j1]) * (data[i][j2] - means[j2]);
            }
            cov[j1][j2] = sum / static_cast<double>(n - 1);
            cov[j2][j1] = cov[j1][j2];  // Symmetric matrix
        }
    }

    return cov;
}

// ============================================================================
// Correlation Matrix
// ============================================================================

/**
 * @brief Calculate Pearson correlation matrix
 *
 * Calculates the correlation matrix for multivariate data.
 * Standardizes the covariance matrix to obtain correlation coefficients.
 *
 * @param data Matrix data (rows=observations, columns=variables)
 * @return Correlation matrix (p x p)
 * @throws std::invalid_argument If data is empty, rows have different column counts, there are fewer than 2 observations, or any variable has zero variance
 *
 * @note NaN propagates element-wise and the diagonal is 1, as R's cor() gives (docs/NAN_POLICY.md).
 * @note The diagonal is exactly 1 and the other entries are clamped to [-1, 1], as in R's cor() (since v0.8.0;
 *       before, rounding could give 1.0000000000000002).
 */
inline std::vector<std::vector<double>> correlation_matrix(
    const std::vector<std::vector<double>>& data)
{
    // Validate matrix structure
    detail::validate_matrix_structure(data, "correlation_matrix");

    std::size_t n = data.size();
    std::size_t p = data[0].size();

    if (n < 2) {
        throw std::invalid_argument("statcpp::correlation_matrix: need at least 2 observations");
    }

    // Calculate covariance matrix
    auto cov = covariance_matrix(data);

    // Calculate standard deviations
    std::vector<double> stddevs(p);
    for (std::size_t j = 0; j < p; ++j) {
        stddevs[j] = std::sqrt(cov[j][j]);
        if (stddevs[j] == 0.0) {
            throw std::invalid_argument("statcpp::correlation_matrix: zero variance variable");
        }
    }

    // Convert to correlation matrix
    std::vector<std::vector<double>> corr(p, std::vector<double>(p, 0.0));
    for (std::size_t j1 = 0; j1 < p; ++j1) {
        for (std::size_t j2 = 0; j2 < p; ++j2) {
            corr[j1][j2] = cov[j1][j2] / (stddevs[j1] * stddevs[j2]);
            if (corr[j1][j2] > 1.0) {
                corr[j1][j2] = 1.0;
            } else if (corr[j1][j2] < -1.0) {
                corr[j1][j2] = -1.0;
            }
        }
    }

    // Off-diagonal values are clamped to [-1, 1] and the diagonal is exactly 1, as in R's cor():
    // var / (sd * sd) is off by an ulp, and rounding can push |r| slightly above 1. NaN stays NaN; the
    // diagonal is 1 also for a variable containing NA (docs/NAN_POLICY.md)
    for (std::size_t j = 0; j < p; ++j) {
        corr[j][j] = 1.0;
    }

    return corr;
}

// ============================================================================
// Standardization (Z-score)
// ============================================================================

/**
 * @brief Z-score standardization
 *
 * Standardizes each variable to mean 0 and standard deviation 1.
 * Data is passed with rows=observations and columns=variables.
 *
 * @param data Matrix data (rows=observations, columns=variables)
 * @return Standardized data
 * @throws std::invalid_argument If data is empty, rows have different column counts, there are fewer than 2 observations, or any variable has zero variance
 *
 * @note Column statistics use the non-NaN values only and a NaN cell stays NaN, as R's scale() does
 *       (docs/NAN_POLICY.md).
 */
inline std::vector<std::vector<double>> standardize(
    const std::vector<std::vector<double>>& data)
{
    // Validate matrix structure
    detail::validate_matrix_structure(data, "standardize");

    std::size_t n = data.size();
    std::size_t p = data[0].size();

    if (n < 2) {
        throw std::invalid_argument("statcpp::standardize: need at least 2 observations");
    }

    // Calculate mean and standard deviation for each variable
    std::vector<double> means(p, 0.0);
    std::vector<double> stddevs(p, 0.0);

    for (std::size_t j = 0; j < p; ++j) {
        // As R's scale() does, the column statistics use the non-NaN values only and a NaN
        // cell stays NaN in the result (docs/NAN_POLICY.md #11)
        std::size_t n_j = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isnan(data[i][j])) {
                means[j] += data[i][j];
                ++n_j;
            }
        }
        if (n_j < 2) {
            // The standard deviation needs 2 values; otherwise the whole column is NaN
            means[j] = std::numeric_limits<double>::quiet_NaN();
            stddevs[j] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        means[j] /= static_cast<double>(n_j);

        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isnan(data[i][j])) {
                double diff = data[i][j] - means[j];
                stddevs[j] += diff * diff;
            }
        }
        stddevs[j] = std::sqrt(stddevs[j] / static_cast<double>(n_j - 1));

        if (stddevs[j] == 0.0) {
            throw std::invalid_argument("statcpp::standardize: zero variance variable");
        }
    }

    // Standardize
    std::vector<std::vector<double>> result(n, std::vector<double>(p));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            result[i][j] = (data[i][j] - means[j]) / stddevs[j];
        }
    }

    return result;
}

// ============================================================================
// Min-Max Scaling
// ============================================================================

/**
 * @brief Min-Max normalization (0-1 scaling)
 *
 * Scales each variable to the [0, 1] range.
 * Data is passed with rows=observations and columns=variables.
 *
 * @param data Matrix data (rows=observations, columns=variables)
 * @return Scaled data
 * @throws std::invalid_argument If data is empty, rows have different column counts, or any variable has zero range
 */
inline std::vector<std::vector<double>> min_max_scale(
    const std::vector<std::vector<double>>& data)
{
    // Validate matrix structure
    detail::validate_matrix_structure(data, "min_max_scale");

    std::size_t n = data.size();
    std::size_t p = data[0].size();

    // Calculate minimum and maximum for each variable
    std::vector<double> mins(p, std::numeric_limits<double>::max());
    std::vector<double> maxs(p, std::numeric_limits<double>::lowest());

    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            mins[j] = std::min(mins[j], data[i][j]);
            maxs[j] = std::max(maxs[j], data[i][j]);
        }

        if (maxs[j] == mins[j]) {
            throw std::invalid_argument("statcpp::min_max_scale: zero range variable");
        }
    }

    // Scale
    std::vector<std::vector<double>> result(n, std::vector<double>(p));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            result[i][j] = (data[i][j] - mins[j]) / (maxs[j] - mins[j]);
        }
    }

    return result;
}

// ============================================================================
// Principal Component Analysis (PCA)
// ============================================================================

/**
 * @brief PCA result
 *
 * Holds the results of principal component analysis.
 */
struct pca_result {
    std::vector<std::vector<double>> components;  ///< Principal components (eigenvectors) p x n_components
    std::vector<double> explained_variance;       ///< Explained variance (eigenvalues)
    std::vector<double> explained_variance_ratio; ///< Variance explained ratio
    std::vector<double> mean;                     ///< Training mean of each variable (centers pca_transform input)
};

namespace detail {

/// Maximum number of Jacobi sweeps used by pca(); convergence takes about 10 in practice
inline constexpr std::size_t kJacobiMaxSweeps = 100;
/// Factor of n * eps below which the off-diagonal norm is rounding noise
inline constexpr double kJacobiFloorFactor = 4.0;
/// Relative asymmetry |a_ij - a_ji| / max|a| still accepted as rounding
inline constexpr double kSymmetryTol = 1e-10;

/**
 * @brief Eigendecomposition of a symmetric matrix by the cyclic Jacobi method
 *
 * Each sweep applies a plane rotation to every off-diagonal pair, which
 * converges quadratically to a diagonal matrix for any starting matrix. Unlike
 * power iteration it finds every eigenpair, including the largest one when the
 * starting vector is orthogonal to it, and repeated eigenvalues.
 *
 * @param matrix Symmetric matrix (n x n)
 * @param max_sweeps Maximum number of sweeps
 * @param tol Convergence threshold on the off-diagonal Frobenius norm relative to
 *            the Frobenius norm of the matrix; raised to 4 n eps, the rounding floor
 * @param func_name Function name for error messages
 * @return {eigenvalues, eigenvectors}: eigenvectors[k] belongs to eigenvalues[k],
 *         the pairs are sorted by decreasing eigenvalue, and the largest-magnitude
 *         component of each eigenvector is positive (the first one on a tie)
 * @throws std::invalid_argument If the matrix is not square or not symmetric
 * @throws std::runtime_error If the off-diagonal norm does not reach tol within max_sweeps sweeps
 */
inline std::pair<std::vector<double>, std::vector<std::vector<double>>> symmetric_eigen(
    const std::vector<std::vector<double>>& matrix, std::size_t max_sweeps, double tol, const char* func_name)
{
    const std::size_t n = matrix.size();
    double max_abs = 0.0;
    for (const auto& row : matrix) {
        if (row.size() != n) {
            throw std::invalid_argument(std::string("statcpp::") + func_name + ": matrix must be square");
        }
        for (double value : row) {
            max_abs = std::max(max_abs, std::abs(value));
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if (std::abs(matrix[i][j] - matrix[j][i]) > kSymmetryTol * max_abs) {
                throw std::invalid_argument(std::string("statcpp::") + func_name + ": matrix must be symmetric");
            }
        }
    }

    // Work on the exactly symmetric part; v accumulates the rotations
    std::vector<std::vector<double>> a(n, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> v(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            a[i][j] = 0.5 * (matrix[i][j] + matrix[j][i]);
        }
        v[i][i] = 1.0;
    }

    const double floor = kJacobiFloorFactor * static_cast<double>(n) * std::numeric_limits<double>::epsilon();
    const double threshold = std::max(tol, floor);
    for (std::size_t sweep = 0;; ++sweep) {
        double off = 0.0;
        double total = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                total += a[i][j] * a[i][j];
                if (i != j) off += a[i][j] * a[i][j];
            }
        }
        if (off <= threshold * threshold * total) {
            break;
        }
        if (sweep == max_sweeps) {
            throw std::runtime_error(std::string("statcpp::") + func_name + ": Jacobi iteration did not converge");
        }

        for (std::size_t p = 0; p + 1 < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a[p][q];
                if (apq == 0.0) continue;
                // Rotation angle phi with cot(2 phi) = theta; t = tan(phi) is the smaller root
                const double theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                // a <- J^T a J and v <- v J, with J the rotation in the (p, q) plane
                for (std::size_t k = 0; k < n; ++k) {
                    const double akp = a[k][p];
                    const double akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double apk = a[p][k];
                    const double aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = v[k][p];
                    const double vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }

    // Sort by decreasing eigenvalue (stable, so equal eigenvalues keep their order)
    std::vector<std::size_t> order(n);
    for (std::size_t k = 0; k < n; ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(),
                     [&a](std::size_t i, std::size_t j) { return a[i][i] > a[j][j]; });

    std::vector<double> values(n);
    std::vector<std::vector<double>> vectors(n, std::vector<double>(n));
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t col = order[k];
        values[k] = a[col][col];
        std::size_t largest = 0;
        for (std::size_t i = 0; i < n; ++i) {
            vectors[k][i] = v[i][col];
            if (std::abs(v[i][col]) > std::abs(v[largest][col])) largest = i;
        }
        // The sign of an eigenvector is arbitrary: make the largest-magnitude component positive
        if (vectors[k][largest] < 0.0) {
            for (double& e : vectors[k]) e = -e;
        }
    }
    return {values, vectors};
}

}  // namespace detail

/**
 * @brief Find the dominant eigenvalue and eigenvector of a symmetric matrix
 *
 * Returns the eigenvalue of largest magnitude (the positive one if two have the
 * same magnitude) and its unit eigenvector, whose largest-magnitude component
 * is positive. The name is kept for compatibility: since v0.7.0 the result
 * comes from a full Jacobi eigendecomposition, because power iteration from a
 * fixed starting vector misses the dominant eigenvalue when the vector is
 * orthogonal to it ({{2, -1}, {-1, 2}} gave 1 instead of 3).
 *
 * @param matrix Symmetric matrix
 * @param max_iter Maximum number of Jacobi sweeps (default: 1000)
 * @param tol Convergence threshold on the off-diagonal norm relative to the norm of the matrix (default: 1e-10)
 * @return Pair of (eigenvalue, eigenvector); (0, {}) for an empty matrix
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @throws std::invalid_argument If tol is NaN (docs/NAN_POLICY.md section 5)
 * @throws std::invalid_argument If the matrix is not square or not symmetric
 * @throws std::runtime_error If the iteration does not converge within max_iter sweeps
 */
inline std::pair<double, std::vector<double>> power_iteration(
    const std::vector<std::vector<double>>& matrix,
    std::size_t max_iter = 1000,
    double tol = 1e-10)
{
    // NaN is rejected (docs/NAN_POLICY.md)
    detail::require_no_nan_matrix(matrix, "power_iteration");
    detail::require_param_not_nan(tol, "power_iteration", "tol");
    if (matrix.empty()) {
        return {0.0, {}};
    }

    const auto [values, vectors] = detail::symmetric_eigen(matrix, max_iter, tol, "power_iteration");
    // values are sorted in decreasing order, so the dominant one is the first or the last
    const std::size_t last = values.size() - 1;
    const std::size_t k = (std::abs(values[last]) > std::abs(values[0])) ? last : 0;
    return {values[k], vectors[k]};
}

/**
 * @brief Principal Component Analysis
 *
 * Finds principal components through eigenvalue decomposition of the covariance matrix.
 *
 * @param data Matrix data (rows=observations, columns=variables)
 * @param n_components Number of principal components to extract
 * @return PCA result
 * @throws std::invalid_argument If data is empty or rows have different column counts
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 * @throws std::runtime_error If the eigendecomposition does not converge
 *
 * @note The covariance matrix is decomposed in full by the cyclic Jacobi method,
 *       and the components are the eigenvectors of the largest eigenvalues. The
 *       sign of each component is chosen so that its largest-magnitude loading is
 *       positive (R's prcomp leaves it arbitrary). An eigenvalue that rounds below
 *       0 is reported as 0. Before v0.7.0 power iteration with deflation was used,
 *       which missed the largest eigenvalue when the fixed starting vector was
 *       orthogonal to it (two perfectly anti-correlated variables gave (0, 0)
 *       instead of (2, 0)).
 */
inline pca_result pca(const std::vector<std::vector<double>>& data,
                      std::size_t n_components)
{
    // Validate matrix structure
    detail::validate_matrix_structure(data, "pca");
    // NaN is rejected (docs/NAN_POLICY.md)
    detail::require_no_nan_matrix(data, "pca");

    std::size_t p = data[0].size();

    if (n_components > p) {
        n_components = p;
    }

    // Calculate covariance matrix
    auto cov = covariance_matrix(data);

    // Mean of each variable; pca_transform centers new data with it
    std::vector<double> means(p, 0.0);
    for (const auto& row : data) {
        for (std::size_t j = 0; j < p; ++j) {
            means[j] += row[j];
        }
    }
    for (std::size_t j = 0; j < p; ++j) {
        means[j] /= static_cast<double>(data.size());
    }

    pca_result result;
    result.mean = means;
    result.components.resize(p, std::vector<double>(n_components));
    result.explained_variance.resize(n_components);
    result.explained_variance_ratio.resize(n_components);

    // Total variance (trace)
    double total_variance = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        total_variance += cov[j][j];
    }

    // Full eigendecomposition; tol = 0 asks for the rounding floor
    const auto [values, vectors] = detail::symmetric_eigen(cov, detail::kJacobiMaxSweeps, 0.0, "pca");

    for (std::size_t k = 0; k < n_components; ++k) {
        // A covariance matrix is positive semi-definite; a negative eigenvalue is rounding
        const double eigenvalue = std::max(0.0, values[k]);
        result.explained_variance[k] = eigenvalue;
        result.explained_variance_ratio[k] = eigenvalue / total_variance;
        for (std::size_t j = 0; j < p; ++j) {
            result.components[j][k] = vectors[k][j];
        }
    }

    return result;
}

/**
 * @brief Project data onto principal component space
 *
 * Transforms data to principal component space using PCA results.
 *
 * @param data Matrix data (rows=observations, columns=variables)
 * @param pca PCA result
 * @return Data projected onto principal component space (n x n_components)
 * @throws std::invalid_argument If data is empty, PCA components are empty, or dimensions don't match
 * @throws std::invalid_argument If pca.mean does not hold one mean per variable
 * @throws std::invalid_argument If the rows of pca.components differ in width
 * @throws std::invalid_argument If the data contain NaN (docs/NAN_POLICY.md)
 *
 * @note The data are centered with the training mean stored in pca.mean, so new
 *       observations are projected onto the same axes as the training data (as R's
 *       predict.prcomp does). Before v0.7.0 the data were centered with their own mean,
 *       which maps a single new observation to 0.
 */
inline std::vector<std::vector<double>> pca_transform(
    const std::vector<std::vector<double>>& data,
    const pca_result& pca)
{
    // Validate matrix structure
    detail::validate_matrix_structure(data, "pca_transform");
    // NaN is rejected (docs/NAN_POLICY.md)
    detail::require_no_nan_matrix(data, "pca_transform");

    // Also validate PCA components structure
    if (pca.components.empty() || pca.components[0].empty()) {
        throw std::invalid_argument("statcpp::pca_transform: pca.components is empty");
    }

    std::size_t n = data.size();
    std::size_t p = data[0].size();
    std::size_t n_components = pca.components[0].size();
    // Every row of a hand-built components matrix must have the same width; a shorter row
    // was read out of bounds (review R38)
    for (const auto& row : pca.components) {
        if (row.size() != n_components) {
            throw std::invalid_argument("statcpp::pca_transform: rows of pca.components differ in width");
        }
    }

    // Check that data and PCA components dimensions match
    if (p != pca.components.size()) {
        throw std::invalid_argument("statcpp::pca_transform: dimension mismatch between data and pca.components");
    }

    // Center with the training means stored by pca(), as R's predict.prcomp does
    if (pca.mean.size() != p) {
        throw std::invalid_argument(
            "statcpp::pca_transform: pca.mean must hold the training mean of each variable (use the result of pca())");
    }

    // Project
    std::vector<std::vector<double>> result(n, std::vector<double>(n_components, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < n_components; ++k) {
            for (std::size_t j = 0; j < p; ++j) {
                result[i][k] += (data[i][j] - pca.mean[j]) * pca.components[j][k];
            }
        }
    }

    return result;
}

} // namespace statcpp
