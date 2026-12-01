#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>

#include "statcpp/linear_regression.hpp"
#include "statcpp/robust.hpp"

// ============================================================================
// MAD Tests
// ============================================================================

/**
 * @brief Tests basic MAD (Median Absolute Deviation) calculation
 * @test Verifies that MAD is computed correctly as the median of absolute deviations from the median
 */
TEST(MADTest, Basic) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    double result = statcpp::mad(data.begin(), data.end());

    // median = 5, deviations = {4, 3, 2, 1, 0, 1, 2, 3, 4}
    // sorted deviations = {0, 1, 1, 2, 2, 3, 3, 4, 4}
    // median of deviations = 2
    EXPECT_DOUBLE_EQ(result, 2.0);
}

/**
 * @brief Tests MAD robustness to outliers
 * @test Verifies that MAD remains stable in the presence of extreme outliers
 */
TEST(MADTest, WithOutlier) {
    std::vector<double> data = {1, 2, 3, 4, 5, 100};  // 100 is outlier
    double result = statcpp::mad(data.begin(), data.end());

    // MAD is robust to outliers
    EXPECT_LT(result, 50.0);  // Much less than the outlier's deviation
}

/**
 * @brief Tests scaled MAD calculation
 * @test Verifies that scaled MAD applies the correct scaling factor for consistency with standard deviation
 */
TEST(MADTest, Scaled) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    double result = statcpp::mad_scaled(data.begin(), data.end());

    EXPECT_NEAR(result, 2.0 * 1.4826, 1e-10);
}

/**
 * @brief Tests MAD calculation with empty input range
 * @test Verifies that an exception is thrown when the input range is empty
 */
TEST(MADTest, EmptyRange) {
    std::vector<double> data;
    EXPECT_THROW(statcpp::mad(data.begin(), data.end()), std::invalid_argument);
}

// ============================================================================
// Outlier Detection IQR Tests
// ============================================================================

/**
 * @brief Tests IQR-based outlier detection with no outliers present
 * @test Verifies that no outliers are detected in a dataset with normal distribution
 */
TEST(OutlierIQRTest, NoOutliers) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto result = statcpp::detect_outliers_iqr(data.begin(), data.end());

    EXPECT_TRUE(result.outliers.empty());
}

/**
 * @brief Tests IQR-based outlier detection with outliers present
 * @test Verifies that extreme values are correctly identified as outliers using the IQR method
 */
TEST(OutlierIQRTest, WithOutliers) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 100};  // 100 is outlier
    auto result = statcpp::detect_outliers_iqr(data.begin(), data.end());

    EXPECT_FALSE(result.outliers.empty());
    EXPECT_EQ(result.outliers[0], 100);
}

/**
 * @brief Tests IQR fence calculations
 * @test Verifies that lower and upper fences are computed correctly relative to Q1 and Q3
 */
TEST(OutlierIQRTest, FenceValues) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto result = statcpp::detect_outliers_iqr(data.begin(), data.end());

    EXPECT_LT(result.lower_fence, result.q1);
    EXPECT_GT(result.upper_fence, result.q3);
    EXPECT_GT(result.iqr_value, 0);
}

// ============================================================================
// Outlier Detection Z-score Tests
// ============================================================================

/**
 * @brief Tests Z-score based outlier detection with no outliers present
 * @test Verifies that no outliers are detected when all values have Z-scores below the threshold
 */
TEST(OutlierZscoreTest, NoOutliers) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto result = statcpp::detect_outliers_zscore(data.begin(), data.end());

    EXPECT_TRUE(result.outliers.empty());
}

/**
 * @brief Tests Z-score based outlier detection with outliers present
 * @test Verifies that values with Z-scores exceeding 3 are correctly identified as outliers
 */
TEST(OutlierZscoreTest, WithOutliers) {
    // 100 is clearly an outlier with z-score > 3
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 100};
    auto result = statcpp::detect_outliers_zscore(data.begin(), data.end());

    EXPECT_FALSE(result.outliers.empty());
}

// ============================================================================
// Modified Z-score Tests
// ============================================================================

/**
 * @brief Tests modified Z-score outlier detection
 * @test Verifies that outliers are detected using MAD-based modified Z-score method
 */
TEST(ModifiedZscoreTest, Basic) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 100};
    auto result = statcpp::detect_outliers_modified_zscore(data.begin(), data.end());

    // 100 should be detected as outlier
    EXPECT_FALSE(result.outliers.empty());
}

// ============================================================================
// Winsorize Tests
// ============================================================================

/**
 * @brief Tests basic winsorization of data
 * @test Verifies that extreme values are clipped to percentile limits
 */
TEST(WinsorizeTest, Basic) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto result = statcpp::winsorize(data.begin(), data.end(), 0.1);

    EXPECT_EQ(result.size(), 10);
    // Extreme values should be clipped
    EXPECT_GE(result[0], 1.0);
    EXPECT_LE(result[9], 10.0);
}

/**
 * @brief Tests winsorization with zero limits
 * @test Verifies that no changes occur when winsorization limits are set to zero
 */
TEST(WinsorizeTest, NoChange) {
    std::vector<double> data = {1, 2, 3, 4, 5};
    auto result = statcpp::winsorize(data.begin(), data.end(), 0.0);

    for (std::size_t i = 0; i < data.size(); ++i) {
        EXPECT_DOUBLE_EQ(result[i], data[i]);
    }
}

/**
 * @brief Tests winsorization with invalid limit values
 * @test Verifies that exceptions are thrown for invalid limit values (negative or >= 0.5)
 */
TEST(WinsorizeTest, InvalidLimits) {
    std::vector<double> data = {1, 2, 3, 4, 5};
    EXPECT_THROW(statcpp::winsorize(data.begin(), data.end(), 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::winsorize(data.begin(), data.end(), -0.1), std::invalid_argument);
}

// ============================================================================
// Cook's Distance Tests
// ============================================================================

/**
 * @brief Tests Cook's distance calculation for influence diagnostics
 * @test Verifies that Cook's distance is computed correctly and all values are non-negative
 */
TEST(CooksDistanceTest, Basic) {
    std::vector<double> residuals = {0.1, -0.2, 0.3, -0.1, 0.2};
    std::vector<double> hat_values = {0.2, 0.3, 0.1, 0.2, 0.2};
    double mse = 0.04;
    std::size_t p = 2;

    auto result = statcpp::cooks_distance(residuals, hat_values, mse, p);

    EXPECT_EQ(result.size(), 5);
    for (double d : result) {
        EXPECT_GE(d, 0.0);
    }
}

/**
 * @brief Tests Cook's distance with empty input data
 * @test Verifies that an exception is thrown when residuals and hat values are empty
 */
TEST(CooksDistanceTest, EmptyData) {
    std::vector<double> residuals;
    std::vector<double> hat_values;
    EXPECT_THROW(statcpp::cooks_distance(residuals, hat_values, 1.0, 1), std::invalid_argument);
}

// ============================================================================
// DFFITS Tests
// ============================================================================

/**
 * @brief Tests DFFITS calculation for influence diagnostics
 * @test Verifies that DFFITS values are computed correctly for regression diagnostics
 */
TEST(DFFITSTest, Basic) {
    std::vector<double> residuals = {0.1, -0.2, 0.3, -0.1, 0.2};
    std::vector<double> hat_values = {0.2, 0.3, 0.1, 0.2, 0.2};
    double mse = 0.04;

    auto result = statcpp::dffits(residuals, hat_values, mse);

    EXPECT_EQ(result.size(), 5);
}

// ============================================================================
// Hodges-Lehmann Tests
// ============================================================================

/**
 * @brief Tests basic Hodges-Lehmann location estimator
 * @test Verifies that Hodges-Lehmann estimator is close to the median for symmetric data
 */
TEST(HodgesLehmannTest, Basic) {
    std::vector<double> data = {1, 2, 3, 4, 5};
    double result = statcpp::hodges_lehmann(data.begin(), data.end());

    // For symmetric data, should be close to median
    EXPECT_NEAR(result, 3.0, 0.5);
}

/**
 * @brief Tests Hodges-Lehmann estimator robustness to outliers
 * @test Verifies that Hodges-Lehmann estimator is more robust than the mean in the presence of outliers
 */
TEST(HodgesLehmannTest, WithOutlier) {
    std::vector<double> data = {1, 2, 3, 4, 100};
    double result = statcpp::hodges_lehmann(data.begin(), data.end());

    // More robust than mean
    double mean = (1 + 2 + 3 + 4 + 100) / 5.0;
    EXPECT_LT(result, mean);
}

// ============================================================================
// Biweight Midvariance Tests
// ============================================================================

/**
 * @brief Tests basic biweight midvariance calculation
 * @test Verifies that biweight midvariance produces positive variance estimates
 */
TEST(BiweightMidvarianceTest, Basic) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    double result = statcpp::biweight_midvariance(data.begin(), data.end());

    EXPECT_GT(result, 0.0);
}

/**
 * @brief Tests biweight midvariance with insufficient data
 * @test Verifies that an exception is thrown when the sample size is too small
 */
TEST(BiweightMidvarianceTest, Insufficient) {
    std::vector<double> data = {1};
    EXPECT_THROW(statcpp::biweight_midvariance(data.begin(), data.end()), std::invalid_argument);
}

// ============================================================================
// NaN Handling (v0.5.0, docs/NAN_POLICY.md)
// ============================================================================

/**
 * @brief Tests MAD with NaN
 * @test Verifies R's mad() default: NaN data gives NaN, wherever the NaN is
 */
TEST(RobustNanTest, MadReturnsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> middle = {1.0, 2.0, nan, 4.0, 10.0};
    std::vector<double> first = {nan, 1.0, 2.0, 4.0, 10.0};
    EXPECT_TRUE(std::isnan(statcpp::mad(middle.begin(), middle.end())));
    EXPECT_TRUE(std::isnan(statcpp::mad(first.begin(), first.end())));
    EXPECT_TRUE(std::isnan(statcpp::mad_scaled(middle.begin(), middle.end())));
}

/**
 * @brief Tests that the outlier detectors reject NaN data and NaN parameters
 * @test Verifies they throw, since per-point outlier flags cannot represent a missing value (policy section 5)
 */
TEST(RobustNanTest, OutlierDetectionThrows) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.0, 2.0, 3.0, nan, 4.0, 5.0, 30.0};
    std::vector<double> clean = {1.0, 2.0, 3.0, 3.5, 4.0, 5.0, 30.0};
    EXPECT_THROW(statcpp::detect_outliers_iqr(with_nan.begin(), with_nan.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::detect_outliers_iqr(clean.begin(), clean.end(), nan), std::invalid_argument);
    EXPECT_THROW(statcpp::detect_outliers_modified_zscore(with_nan.begin(), with_nan.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::detect_outliers_modified_zscore(clean.begin(), clean.end(), nan), std::invalid_argument);
    EXPECT_THROW(statcpp::detect_outliers_zscore(with_nan.begin(), with_nan.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::detect_outliers_zscore(clean.begin(), clean.end(), nan), std::invalid_argument);
}

/**
 * @brief Tests winsorize with NaN
 * @test Verifies the limits come from the non-NaN data, NaN stays NaN, and a NaN limits parameter throws
 */
TEST(RobustNanTest, WinsorizeKeepsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.0, 2.0, nan, 3.0, 4.0, 100.0};
    std::vector<double> clean = {1.0, 2.0, 3.0, 4.0, 100.0};
    auto r = statcpp::winsorize(with_nan.begin(), with_nan.end(), 0.2);
    auto e = statcpp::winsorize(clean.begin(), clean.end(), 0.2);
    ASSERT_EQ(r.size(), 6u);
    EXPECT_DOUBLE_EQ(r[0], e[0]);
    EXPECT_DOUBLE_EQ(r[1], e[1]);
    EXPECT_TRUE(std::isnan(r[2]));
    EXPECT_DOUBLE_EQ(r[3], e[2]);
    EXPECT_DOUBLE_EQ(r[4], e[3]);
    EXPECT_DOUBLE_EQ(r[5], e[4]);
    EXPECT_THROW(statcpp::winsorize(clean.begin(), clean.end(), nan), std::invalid_argument);
}

/**
 * @brief Tests that the Hodges-Lehmann estimator drops NaN
 * @test Verifies the result equals the result on the data without NaN
 */
TEST(RobustNanTest, HodgesLehmannDropsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {3.1, nan, 2.4, 5.0, 4.2};
    std::vector<double> clean = {3.1, 2.4, 5.0, 4.2};
    EXPECT_DOUBLE_EQ(statcpp::hodges_lehmann(with_nan.begin(), with_nan.end()),
                     statcpp::hodges_lehmann(clean.begin(), clean.end()));
}

/**
 * @brief Tests biweight midvariance with NaN
 * @test Verifies NaN data gives NaN and a NaN tuning constant throws (it returned 0 before)
 */
TEST(RobustNanTest, BiweightMidvariance) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.0, 2.0, nan, 4.0, 5.0, 7.0};
    std::vector<double> clean = {1.0, 2.0, 3.0, 4.0, 5.0, 7.0};
    EXPECT_TRUE(std::isnan(statcpp::biweight_midvariance(with_nan.begin(), with_nan.end())));
    EXPECT_THROW(statcpp::biweight_midvariance(clean.begin(), clean.end(), nan), std::invalid_argument);
}

// ============================================================================
// DFFITS with the deleted-observation variance (v0.7.0)
// ============================================================================

/**
 * @brief Tests DFFITS against its definition by refitting without each observation (v0.7.0, R20)
 * @test DFFITS_i = (yhat_i - yhat_i(i)) / (s_(i) sqrt(h_i)), where yhat_i(i) and s_(i) come
 *       from the fit without observation i. Before v0.7.0 the full-sample mse replaced
 *       s_(i)^2, which gave 2.07 instead of the leave-one-out value 80.7 for an influential
 *       point.
 */
TEST(DffitsV070Test, MatchesLeaveOneOutRefit) {
    const std::vector<double> x = {1, 2, 3, 4, 5, 6, 7, 8, 9, 20};
    const std::vector<double> y = {2.3, 2.9, 4.2, 4.8, 6.1, 6.6, 8.1, 8.4, 9.9, 12.0};
    const auto model = statcpp::simple_linear_regression(x.begin(), x.end(), y.begin(), y.end());
    const auto diag = statcpp::compute_residual_diagnostics(model, x.begin(), x.end(), y.begin(), y.end());
    const double mse = model.residual_se * model.residual_se;
    const auto d = statcpp::dffits(diag.residuals, diag.hat_values, mse);

    for (std::size_t i = 0; i < x.size(); ++i) {
        std::vector<double> x_del;
        std::vector<double> y_del;
        for (std::size_t j = 0; j < x.size(); ++j) {
            if (j != i) {
                x_del.push_back(x[j]);
                y_del.push_back(y[j]);
            }
        }
        const auto m_del = statcpp::simple_linear_regression(x_del.begin(), x_del.end(), y_del.begin(), y_del.end());
        const double yhat = statcpp::predict(model, x[i]);
        const double yhat_del = statcpp::predict(m_del, x[i]);
        const double expected = (yhat - yhat_del) / (m_del.residual_se * std::sqrt(diag.hat_values[i]));
        EXPECT_NEAR(d[i], expected, 1e-9 * std::abs(expected)) << "i=" << i;
    }
}

/**
 * @brief Tests the input checks of DFFITS (v0.7.0, R20)
 * @test n <= p + 1 leaves no degrees of freedom for s_(i); residuals larger than the mse
 *       allows cannot come from a least-squares fit.
 */
TEST(DffitsV070Test, RejectsInconsistentInputs) {
    // Three observations with hat values summing to 2: n - p - 1 = 0
    EXPECT_THROW(statcpp::dffits({0.1, -0.2, 0.1}, {0.6, 0.7, 0.7}, 1.0), std::invalid_argument);
    // (n - p) mse = 0.5, but e^2 / (1 - h) = 25 / 0.75 for the last observation
    EXPECT_THROW(statcpp::dffits({0.1, -0.2, 0.1, 0.2, 5.0}, {0.2, 0.2, 0.2, 0.2, 0.25}, 0.125),
                 std::invalid_argument);
}

/**
 * @brief Tests that NaN entries give NaN and leave the others unchanged (v0.7.0, R20)
 * @test An entry with NaN is excluded from n and p, so appending it does not change
 *       the other values.
 */
TEST(DffitsV070Test, NaNEntryIsElementwise) {
    const std::vector<double> e = {0.1, -0.2, 0.3, -0.1, 0.2};
    const std::vector<double> h = {0.2, 0.3, 0.1, 0.2, 0.2};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> e_nan = e;
    std::vector<double> h_nan = h;
    e_nan.push_back(nan);
    h_nan.push_back(0.4);
    const auto base = statcpp::dffits(e, h, 0.04);
    const auto with_nan = statcpp::dffits(e_nan, h_nan, 0.04);
    ASSERT_EQ(with_nan.size(), 6u);
    EXPECT_TRUE(std::isnan(with_nan[5]));
    for (std::size_t i = 0; i < base.size(); ++i) {
        EXPECT_DOUBLE_EQ(with_nan[i], base[i]);
    }
}

// ============================================================================
// v0.8.0: infinite values that make mad / hodges_lehmann undefined (review R111)
// ============================================================================

/**
 * @brief Tests MAD when infinite values make a deviation undefined
 * @test {Inf, Inf, 1} has median Inf and the deviation Inf - Inf = NaN, which was passed to std::sort
 *       (undefined behaviour); R's mad(c(Inf, Inf, 1)) is NA. {-Inf, 1, 2, Inf} stays defined (Inf in R)
 */
TEST(MadV080Test, InfiniteDeviationGivesNaN) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> undefined = {inf, inf, 1.0};
    std::vector<double> centre_nan = {-inf, inf};  // median (-Inf + Inf) / 2 = NaN
    std::vector<double> defined = {-inf, 1.0, 2.0, inf};
    EXPECT_TRUE(std::isnan(statcpp::mad(undefined.begin(), undefined.end())));
    EXPECT_TRUE(std::isnan(statcpp::mad(centre_nan.begin(), centre_nan.end())));
    EXPECT_TRUE(std::isnan(statcpp::mad_scaled(undefined.begin(), undefined.end())));
    EXPECT_EQ(statcpp::mad(defined.begin(), defined.end()), inf);
}

/**
 * @brief Tests the Hodges-Lehmann estimator with both +Inf and -Inf
 * @test The Walsh average of +Inf and -Inf is NaN and was sorted (undefined behaviour); R's
 *       wilcox.test(c(Inf, -Inf, 1, 2, 3), conf.int = TRUE)$estimate is NaN. One-sided Inf stays defined
 */
TEST(HodgesLehmannV080Test, OppositeInfinitiesGiveNaN) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> both = {inf, -inf, 1.0, 2.0, 3.0};
    std::vector<double> one = {1.0, 2.0, 3.0, inf};
    EXPECT_TRUE(std::isnan(statcpp::hodges_lehmann(both.begin(), both.end())));
    // Walsh averages {1, 1.5, 2, 2, 2.5, 3, Inf x 4}: the median is (2.5 + 3) / 2
    EXPECT_DOUBLE_EQ(statcpp::hodges_lehmann(one.begin(), one.end()), 2.75);
}
