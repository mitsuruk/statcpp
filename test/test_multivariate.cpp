#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>

#include "statcpp/multivariate.hpp"

// ============================================================================
// Covariance Matrix Tests
// ============================================================================

/**
 * @brief Tests basic covariance matrix computation
 * @test Verifies that covariance matrix is computed with correct dimensions and symmetry
 */
TEST(CovarianceMatrixTest, Basic) {
    std::vector<std::vector<double>> data = {
        {1.0, 2.0},
        {2.0, 4.0},
        {3.0, 6.0}
    };

    auto cov = statcpp::covariance_matrix(data);

    EXPECT_EQ(cov.size(), 2);
    EXPECT_EQ(cov[0].size(), 2);

    // Covariance matrix is symmetric
    EXPECT_DOUBLE_EQ(cov[0][1], cov[1][0]);
}

/**
 * @brief Tests error handling for empty data in covariance matrix
 * @test Verifies that covariance matrix computation throws exception for empty input
 */
TEST(CovarianceMatrixTest, EmptyData) {
    std::vector<std::vector<double>> data;
    EXPECT_THROW(statcpp::covariance_matrix(data), std::invalid_argument);
}

/**
 * @brief Tests error handling for insufficient data points
 * @test Verifies that covariance matrix computation throws exception when n < 2
 */
TEST(CovarianceMatrixTest, InsufficientData) {
    std::vector<std::vector<double>> data = {{1.0, 2.0}};
    EXPECT_THROW(statcpp::covariance_matrix(data), std::invalid_argument);
}

// ============================================================================
// Correlation Matrix Tests
// ============================================================================

/**
 * @brief Tests correlation matrix computation for perfectly correlated variables
 * @test Verifies that diagonal elements are 1 and off-diagonal elements approach 1 for perfect correlation
 */
TEST(CorrelationMatrixTest, PerfectCorrelation) {
    std::vector<std::vector<double>> data = {
        {1.0, 2.0},
        {2.0, 4.0},
        {3.0, 6.0}
    };

    auto corr = statcpp::correlation_matrix(data);

    // Diagonal elements are 1
    EXPECT_DOUBLE_EQ(corr[0][0], 1.0);
    EXPECT_DOUBLE_EQ(corr[1][1], 1.0);

    // Perfect correlation
    EXPECT_NEAR(corr[0][1], 1.0, 1e-10);
}

// ============================================================================
// Standardize Tests
// ============================================================================

/**
 * @brief Tests basic data standardization (z-score normalization)
 * @test Verifies that standardized data has mean approximately zero for each variable
 */
TEST(StandardizeTest, Basic) {
    std::vector<std::vector<double>> data = {
        {1.0, 10.0},
        {2.0, 20.0},
        {3.0, 30.0}
    };

    auto result = statcpp::standardize(data);

    EXPECT_EQ(result.size(), 3);
    EXPECT_EQ(result[0].size(), 2);

    // Mean of each variable is close to 0
    double col0_mean = (result[0][0] + result[1][0] + result[2][0]) / 3.0;
    double col1_mean = (result[0][1] + result[1][1] + result[2][1]) / 3.0;
    EXPECT_NEAR(col0_mean, 0.0, 1e-10);
    EXPECT_NEAR(col1_mean, 0.0, 1e-10);
}

// ============================================================================
// Min-Max Scale Tests
// ============================================================================

/**
 * @brief Tests min-max scaling to [0,1] range
 * @test Verifies that scaled data has minimum value 0 and maximum value 1 for each variable
 */
TEST(MinMaxScaleTest, Basic) {
    std::vector<std::vector<double>> data = {
        {0.0, 100.0},
        {50.0, 200.0},
        {100.0, 300.0}
    };

    auto result = statcpp::min_max_scale(data);

    // Minimum is 0, maximum is 1
    EXPECT_DOUBLE_EQ(result[0][0], 0.0);
    EXPECT_DOUBLE_EQ(result[2][0], 1.0);
    EXPECT_DOUBLE_EQ(result[0][1], 0.0);
    EXPECT_DOUBLE_EQ(result[2][1], 1.0);
}

// ============================================================================
// PCA Tests
// ============================================================================

/**
 * @brief Tests basic Principal Component Analysis
 * @test Verifies that PCA produces correct number of components and explained variance ratios sum to approximately 1
 */
TEST(PCATest, Basic) {
    std::vector<std::vector<double>> data = {
        {1.0, 2.0},
        {2.0, 4.0},
        {3.0, 6.0},
        {4.0, 8.0},
        {5.0, 10.0}
    };

    auto result = statcpp::pca(data, 2);

    EXPECT_EQ(result.components.size(), 2);  // 2 variables
    EXPECT_EQ(result.explained_variance.size(), 2);
    EXPECT_EQ(result.explained_variance_ratio.size(), 2);

    // Sum of explained variance ratios is close to 1
    double total_ratio = result.explained_variance_ratio[0] + result.explained_variance_ratio[1];
    EXPECT_NEAR(total_ratio, 1.0, 0.1);  // Using larger tolerance due to approximation
}

/**
 * @brief Tests PCA transformation of data to principal component space
 * @test Verifies that PCA transform produces correct dimensions based on number of components
 */
TEST(PCATest, Transform) {
    std::vector<std::vector<double>> data = {
        {1.0, 2.0},
        {2.0, 4.0},
        {3.0, 6.0}
    };

    auto pca_result = statcpp::pca(data, 1);
    auto transformed = statcpp::pca_transform(data, pca_result);

    EXPECT_EQ(transformed.size(), 3);
    EXPECT_EQ(transformed[0].size(), 1);
}

// ============================================================================
// NaN Handling (v0.5.0, docs/NAN_POLICY.md)
// ============================================================================

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

// Columns a = c(1, 2, NA, 4, 5) and b = c(2, 1, 4, 3, 5)
const std::vector<std::vector<double>> kNanData = {{1, 2}, {2, 1}, {kNaN, 4}, {4, 3}, {5, 5}};

}  // namespace

/**
 * @brief Tests correlation_matrix with a NaN variable
 * @test Verifies R's cor(): NaN off the diagonal, exactly 1 on the diagonal
 */
TEST(MultivariateNanTest, CorrelationMatrixDiagonalIsOne) {
    auto r = statcpp::correlation_matrix(kNanData);
    EXPECT_DOUBLE_EQ(r[0][0], 1.0);
    EXPECT_DOUBLE_EQ(r[1][1], 1.0);
    EXPECT_TRUE(std::isnan(r[0][1]));
    EXPECT_TRUE(std::isnan(r[1][0]));
}

/**
 * @brief Tests that standardize follows R's scale()
 * @test Expected values: scale(d) in R 4.4.2; column statistics come from the non-NaN values
 */
TEST(MultivariateNanTest, StandardizeLikeRScale) {
    auto z = statcpp::standardize(kNanData);
    EXPECT_NEAR(z[0][0], -1.0954451150103321, 1e-12);
    EXPECT_NEAR(z[1][0], -0.54772255750516607, 1e-12);
    EXPECT_TRUE(std::isnan(z[2][0]));
    EXPECT_NEAR(z[3][0], 0.54772255750516607, 1e-12);
    EXPECT_NEAR(z[4][0], 1.0954451150103321, 1e-12);
    EXPECT_NEAR(z[2][1], 0.63245553203367588, 1e-12);
    EXPECT_NEAR(z[3][1], 0.0, 1e-12);
}

/**
 * @brief Tests that the eigen and PCA functions reject NaN
 * @test Verifies power_iteration, pca and pca_transform throw (they returned all-NaN results)
 */
TEST(MultivariateNanTest, PcaThrows) {
    std::vector<std::vector<double>> m = {{2.0, kNaN}, {kNaN, 1.0}};
    EXPECT_THROW(statcpp::power_iteration(m), std::invalid_argument);
    EXPECT_THROW(statcpp::pca(kNanData, 1), std::invalid_argument);
    std::vector<std::vector<double>> clean = {{1, 2}, {2, 1}, {3, 4}, {4, 3}, {5, 5}};
    auto model = statcpp::pca(clean, 1);
    EXPECT_THROW(statcpp::pca_transform(kNanData, model), std::invalid_argument);
}

// ============================================================================
// Projection of new data with the training mean (v0.7.0)
// ============================================================================

/**
 * @brief Tests that pca stores the training mean and pca_transform uses it (v0.7.0, R07)
 * @test A single observation equal to the training mean has score 0, and one away from it
 *       does not. Before v0.7.0 pca_transform centered the data with their own mean, so
 *       any single observation was mapped to 0.
 */
TEST(PcaV070Test, NewDataUsesTrainingMean) {
    const std::vector<std::vector<double>> data = {{1.0, 2.0}, {2.0, 3.5}, {3.0, 3.9}, {4.0, 6.1}, {5.0, 6.5}};
    const auto model = statcpp::pca(data, 2);
    ASSERT_EQ(model.mean.size(), 2u);
    EXPECT_NEAR(model.mean[0], 3.0, 1e-15);
    EXPECT_NEAR(model.mean[1], 4.4, 1e-15);

    const auto at_mean = statcpp::pca_transform({{3.0, 4.4}}, model);
    EXPECT_NEAR(at_mean[0][0], 0.0, 1e-12);
    EXPECT_NEAR(at_mean[0][1], 0.0, 1e-12);

    const auto away = statcpp::pca_transform({{6.0, 8.0}}, model);
    EXPECT_GT(std::abs(away[0][0]), 1.0);
}

/**
 * @brief Tests that pca_transform rejects a result without the training mean (v0.7.0, R07)
 * @test A pca_result built by hand from its first three members has an empty mean.
 */
TEST(PcaV070Test, MissingMeanThrows) {
    statcpp::pca_result model;
    model.components = {{1.0}, {0.0}};
    model.explained_variance = {1.0};
    model.explained_variance_ratio = {1.0};
    EXPECT_THROW(statcpp::pca_transform({{1.0, 2.0}}, model), std::invalid_argument);
    model.mean = {0.0};
    EXPECT_THROW(statcpp::pca_transform({{1.0, 2.0}}, model), std::invalid_argument);
    model.mean = {0.0, 0.0};
    EXPECT_NO_THROW(statcpp::pca_transform({{1.0, 2.0}}, model));
}

// ============================================================================
// Eigendecomposition (v0.7.0, R06)
// ============================================================================

/**
 * @brief Tests the eigenvalue that power iteration from (1, 1) / sqrt(2) could not reach (v0.7.0, R06)
 * @test The starting vector is the eigenvector of 1, orthogonal to that of 3. Before v0.7.0
 *       power_iteration returned 1 and pca of two anti-correlated variables gave (0, 0).
 */
TEST(EigenV070Test, StartingVectorOrthogonalToDominant) {
    const auto [value, vector] = statcpp::power_iteration({{2.0, -1.0}, {-1.0, 2.0}});
    EXPECT_NEAR(value, 3.0, 1e-14);
    ASSERT_EQ(vector.size(), 2u);
    EXPECT_NEAR(std::abs(vector[0]), std::sqrt(0.5), 1e-14);
    EXPECT_NEAR(vector[0], -vector[1], 1e-14);

    const auto model = statcpp::pca({{1.0, -1.0}, {2.0, -2.0}, {3.0, -3.0}}, 2);
    EXPECT_NEAR(model.explained_variance[0], 2.0, 1e-14);
    EXPECT_NEAR(model.explained_variance[1], 0.0, 1e-14);
    EXPECT_GE(model.explained_variance[1], 0.0);
}

/**
 * @brief Tests a negative dominant eigenvalue (v0.7.0, R06)
 * @test {{1, 2}, {2, -3}} has eigenvalues -1 +- sqrt(8); the one of largest magnitude is negative.
 */
TEST(EigenV070Test, NegativeDominantEigenvalue) {
    EXPECT_NEAR(statcpp::power_iteration({{1.0, 2.0}, {2.0, -3.0}}).first, -1.0 - std::sqrt(8.0), 1e-14);
}

/**
 * @brief Tests the Jacobi eigendecomposition for residual and orthonormality (v0.7.0, R06)
 * @test A v = lambda v and V^T V = I to rounding, eigenvalues in decreasing order, and a
 *       positive largest-magnitude component in each eigenvector.
 */
TEST(EigenV070Test, ResidualAndOrthonormality) {
    const std::vector<std::vector<double>> a = {
        {4.0, 1.0, -2.0, 0.5}, {1.0, 3.0, 0.0, 1.5}, {-2.0, 0.0, 5.0, -1.0}, {0.5, 1.5, -1.0, 2.0}};
    const auto [values, vectors] = statcpp::detail::symmetric_eigen(a, 100, 0.0, "test");
    ASSERT_EQ(values.size(), 4u);
    for (std::size_t k = 0; k < 4; ++k) {
        if (k > 0) EXPECT_GE(values[k - 1], values[k]);
        double largest = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            double av = 0.0;
            for (std::size_t j = 0; j < 4; ++j) av += a[i][j] * vectors[k][j];
            EXPECT_NEAR(av, values[k] * vectors[k][i], 1e-13) << "k=" << k << " i=" << i;
            if (std::abs(vectors[k][i]) > std::abs(largest)) largest = vectors[k][i];
        }
        EXPECT_GT(largest, 0.0) << "k=" << k;
        for (std::size_t m = 0; m < 4; ++m) {
            double dot = 0.0;
            for (std::size_t i = 0; i < 4; ++i) dot += vectors[k][i] * vectors[m][i];
            EXPECT_NEAR(dot, k == m ? 1.0 : 0.0, 1e-14) << "k=" << k << " m=" << m;
        }
    }
}

/**
 * @brief Tests a repeated eigenvalue (v0.7.0, R06)
 * @test The covariance of {{1, 0}, {-1, 0}, {0, 1}, {0, -1}} is (2/3) I. Before v0.7.0 deflation
 *       left a zero matrix after the first component and the second eigenvalue came out as 0.
 */
TEST(EigenV070Test, RepeatedEigenvalue) {
    const auto model = statcpp::pca({{1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}}, 2);
    EXPECT_NEAR(model.explained_variance[0], 2.0 / 3.0, 1e-15);
    EXPECT_NEAR(model.explained_variance[1], 2.0 / 3.0, 1e-15);
    EXPECT_NEAR(model.explained_variance_ratio[0] + model.explained_variance_ratio[1], 1.0, 1e-15);
}

/**
 * @brief Tests that power_iteration rejects a matrix it cannot decompose (v0.7.0, R06)
 * @test A non-square or non-symmetric matrix throws std::invalid_argument; a sweep limit of 0
 *       on a non-diagonal matrix throws std::runtime_error; an empty matrix gives (0, {}).
 */
TEST(EigenV070Test, InvalidMatrices) {
    EXPECT_THROW(statcpp::power_iteration({{1.0, 2.0}, {3.0}}), std::invalid_argument);
    EXPECT_THROW(statcpp::power_iteration({{1.0, 2.0}, {0.0, 1.0}}), std::invalid_argument);
    EXPECT_THROW(statcpp::power_iteration({{2.0, 1.0}, {1.0, 2.0}}, 0), std::runtime_error);
    EXPECT_NEAR(statcpp::power_iteration({{2.0, 0.0}, {0.0, 5.0}}, 0).first, 5.0, 0.0);
    const auto empty = statcpp::power_iteration({});
    EXPECT_EQ(empty.first, 0.0);
    EXPECT_TRUE(empty.second.empty());
}

// ============================================================================
// v0.8.0: hand-built pca_result with ragged components (review R38)
// ============================================================================

/**
 * @brief Tests that pca_transform rejects component rows of different widths
 * @test {{0.6, 0.8}, {0.8}} was read out of bounds (ASan: heap-buffer-overflow)
 */
TEST(PCAV080Test, RaggedComponentsThrow) {
    statcpp::pca_result model;
    model.components = {{0.6, 0.8}, {0.8}};
    model.mean = {0.0, 0.0};
    const std::vector<std::vector<double>> data{{1.0, 2.0}, {3.0, 4.0}};
    EXPECT_THROW(statcpp::pca_transform(data, model), std::invalid_argument);
}

// ============================================================================
// v0.8.0: correlation matrix within [-1, 1] with an exact diagonal (review R100)
// ============================================================================

/**
 * @brief Tests that the correlation matrix has a diagonal of exactly 1 and entries within [-1, 1]
 * @test var / (sd * sd) gave 1.0000000000000002 on the diagonal and off it for an exact linear relation
 */
TEST(CorrelationMatrixV080Test, ExactDiagonalAndClamped) {
    std::vector<std::vector<double>> m = {{-6.4, -0x1.6d8790881eb09p+5},
                                          {-0.4, 0x1.18b2a6bc566fap+1},
                                          {5.5, 0x1.8a3b7353105bfp+5},
                                          {-2.0, -0x1.526fd9773305bp+3}};
    const auto c = statcpp::correlation_matrix(m);
    EXPECT_EQ(c[0][0], 1.0);
    EXPECT_EQ(c[1][1], 1.0);
    EXPECT_EQ(c[0][1], 1.0);
    EXPECT_EQ(c[1][0], 1.0);
}
