#include <gtest/gtest.h>
#include "statcpp/order_statistics.hpp"
#include <limits>
#include <cmath>
#include <string>
#include <stdexcept>
#include <numeric>
#include <vector>

// ============================================================================
// Minimum Tests
// ============================================================================

/**
 * @brief Test minimum value calculation
 * @test Verify minimum function returns smallest value in dataset
 */
TEST(MinimumTest, BasicMinimum) {
    std::vector<int> data = {5, 2, 8, 1, 9};
    EXPECT_EQ(statcpp::minimum(data.begin(), data.end()), 1);
}

/**
 * @brief Test minimum when all values are identical
 * @test Verify minimum function returns the repeated value when all elements are the same
 */
TEST(MinimumTest, AllSame) {
    std::vector<int> data = {5, 5, 5, 5};
    EXPECT_EQ(statcpp::minimum(data.begin(), data.end()), 5);
}

/**
 * @brief Test minimum with single element
 * @test Verify minimum function returns the element itself for single-element dataset
 */
TEST(MinimumTest, SingleElement) {
    std::vector<int> data = {42};
    EXPECT_EQ(statcpp::minimum(data.begin(), data.end()), 42);
}

/**
 * @brief Test minimum with empty range
 * @test Verify minimum function throws exception for empty input
 */
TEST(MinimumTest, EmptyRange) {
    std::vector<int> data;
    EXPECT_THROW(statcpp::minimum(data.begin(), data.end()), std::invalid_argument);
}

/**
 * @brief Test minimum calculation with projection function
 * @test Verify minimum function works with custom projection to extract values
 */
TEST(MinimumTest, Projection) {
    struct Item { int value; };
    std::vector<Item> data = {{5}, {2}, {8}};
    auto result = statcpp::minimum(data.begin(), data.end(), [](const Item& i) { return i.value; });
    EXPECT_EQ(result, 2);
}

// ============================================================================
// Maximum Tests
// ============================================================================

/**
 * @brief Test maximum value calculation
 * @test Verify maximum function returns largest value in dataset
 */
TEST(MaximumTest, BasicMaximum) {
    std::vector<int> data = {5, 2, 8, 1, 9};
    EXPECT_EQ(statcpp::maximum(data.begin(), data.end()), 9);
}

/**
 * @brief Test maximum when all values are identical
 * @test Verify maximum function returns the repeated value when all elements are the same
 */
TEST(MaximumTest, AllSame) {
    std::vector<int> data = {5, 5, 5, 5};
    EXPECT_EQ(statcpp::maximum(data.begin(), data.end()), 5);
}

/**
 * @brief Test maximum with single element
 * @test Verify maximum function returns the element itself for single-element dataset
 */
TEST(MaximumTest, SingleElement) {
    std::vector<int> data = {42};
    EXPECT_EQ(statcpp::maximum(data.begin(), data.end()), 42);
}

/**
 * @brief Test maximum with empty range
 * @test Verify maximum function throws exception for empty input
 */
TEST(MaximumTest, EmptyRange) {
    std::vector<int> data;
    EXPECT_THROW(statcpp::maximum(data.begin(), data.end()), std::invalid_argument);
}

/**
 * @brief Test maximum calculation with projection function
 * @test Verify maximum function works with custom projection to extract values
 */
TEST(MaximumTest, Projection) {
    struct Item { int value; };
    std::vector<Item> data = {{5}, {2}, {8}};
    auto result = statcpp::maximum(data.begin(), data.end(), [](const Item& i) { return i.value; });
    EXPECT_EQ(result, 8);
}

// ============================================================================
// Quartiles Tests
// ============================================================================

/**
 * @brief Test quartiles calculation with ten elements
 * @test Verify quartiles function computes Q1, Q2 (median), and Q3 correctly
 */
TEST(QuartilesTest, TenElements) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};  // sorted
    auto result = statcpp::quartiles(data.begin(), data.end());
    // Q1: index = 0.25 * 9 = 2.25 -> 3 * 0.75 + 4 * 0.25 = 3.25
    // Q2: index = 0.50 * 9 = 4.5 -> 5 * 0.5 + 6 * 0.5 = 5.5
    // Q3: index = 0.75 * 9 = 6.75 -> 7 * 0.25 + 8 * 0.75 = 7.75
    EXPECT_NEAR(result.q1, 3.25, 1e-10);
    EXPECT_NEAR(result.q2, 5.5, 1e-10);
    EXPECT_NEAR(result.q3, 7.75, 1e-10);
}

/**
 * @brief Test quartiles calculation with four elements
 * @test Verify quartiles function handles small datasets correctly
 */
TEST(QuartilesTest, FourElements) {
    std::vector<double> data = {1, 2, 3, 4};  // sorted
    auto result = statcpp::quartiles(data.begin(), data.end());
    // Q1: index = 0.25 * 3 = 0.75 -> 1 * 0.25 + 2 * 0.75 = 1.75
    // Q2: index = 0.50 * 3 = 1.5 -> 2 * 0.5 + 3 * 0.5 = 2.5
    // Q3: index = 0.75 * 3 = 2.25 -> 3 * 0.75 + 4 * 0.25 = 3.25
    EXPECT_NEAR(result.q1, 1.75, 1e-10);
    EXPECT_NEAR(result.q2, 2.5, 1e-10);
    EXPECT_NEAR(result.q3, 3.25, 1e-10);
}

/**
 * @brief Test quartiles calculation with single element
 * @test Verify quartiles function returns same value for all quartiles with single element
 */
TEST(QuartilesTest, SingleElement) {
    std::vector<double> data = {5};
    auto result = statcpp::quartiles(data.begin(), data.end());
    EXPECT_DOUBLE_EQ(result.q1, 5.0);
    EXPECT_DOUBLE_EQ(result.q2, 5.0);
    EXPECT_DOUBLE_EQ(result.q3, 5.0);
}

/**
 * @brief Test quartiles calculation with empty range
 * @test Verify quartiles function throws exception for empty input
 */
TEST(QuartilesTest, EmptyRange) {
    std::vector<double> data;
    EXPECT_THROW(statcpp::quartiles(data.begin(), data.end()), std::invalid_argument);
}

// ============================================================================
// Percentile Tests
// ============================================================================

/**
 * @brief Test percentile calculation for median (50th percentile)
 * @test Verify percentile function computes 50th percentile correctly
 */
TEST(PercentileTest, Median) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};  // sorted
    EXPECT_NEAR(statcpp::percentile(data.begin(), data.end(), 0.5), 5.5, 1e-10);
}

/**
 * @brief Test percentile calculation for minimum (0th percentile)
 * @test Verify percentile function returns minimum for p=0.0
 */
TEST(PercentileTest, Minimum) {
    std::vector<double> data = {1, 2, 3, 4, 5};  // sorted
    EXPECT_DOUBLE_EQ(statcpp::percentile(data.begin(), data.end(), 0.0), 1.0);
}

/**
 * @brief Test percentile calculation for maximum (100th percentile)
 * @test Verify percentile function returns maximum for p=1.0
 */
TEST(PercentileTest, Maximum) {
    std::vector<double> data = {1, 2, 3, 4, 5};  // sorted
    EXPECT_DOUBLE_EQ(statcpp::percentile(data.begin(), data.end(), 1.0), 5.0);
}

/**
 * @brief Test percentile calculation for 90th percentile
 * @test Verify percentile function computes arbitrary percentiles correctly
 */
TEST(PercentileTest, NinetiethPercentile) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};  // sorted
    // index = 0.9 * 9 = 8.1 -> 9 * 0.9 + 10 * 0.1 = 9.1
    EXPECT_NEAR(statcpp::percentile(data.begin(), data.end(), 0.9), 9.1, 1e-10);
}

/**
 * @brief Test percentile calculation with invalid percentile values
 * @test Verify percentile function throws exception for p outside [0, 1]
 */
TEST(PercentileTest, InvalidPercentile) {
    std::vector<double> data = {1, 2, 3};
    EXPECT_THROW(statcpp::percentile(data.begin(), data.end(), -0.1), std::invalid_argument);
    EXPECT_THROW(statcpp::percentile(data.begin(), data.end(), 1.1), std::invalid_argument);
}

/**
 * @brief Test percentile calculation with empty range
 * @test Verify percentile function throws exception for empty input
 */
TEST(PercentileTest, EmptyRange) {
    std::vector<double> data;
    EXPECT_THROW(statcpp::percentile(data.begin(), data.end(), 0.5), std::invalid_argument);
}

// ============================================================================
// Five Number Summary Tests
// ============================================================================

/**
 * @brief Test five number summary calculation with ten elements
 * @test Verify five_number_summary function computes min, Q1, median, Q3, max correctly
 */
TEST(FiveNumberSummaryTest, TenElements) {
    std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};  // sorted
    auto result = statcpp::five_number_summary(data.begin(), data.end());
    EXPECT_DOUBLE_EQ(result.min, 1.0);
    EXPECT_NEAR(result.q1, 3.25, 1e-10);
    EXPECT_NEAR(result.median, 5.5, 1e-10);
    EXPECT_NEAR(result.q3, 7.75, 1e-10);
    EXPECT_DOUBLE_EQ(result.max, 10.0);
}

/**
 * @brief Test five number summary calculation with single element
 * @test Verify five_number_summary function returns same value for all statistics with single element
 */
TEST(FiveNumberSummaryTest, SingleElement) {
    std::vector<double> data = {42};
    auto result = statcpp::five_number_summary(data.begin(), data.end());
    EXPECT_DOUBLE_EQ(result.min, 42.0);
    EXPECT_DOUBLE_EQ(result.q1, 42.0);
    EXPECT_DOUBLE_EQ(result.median, 42.0);
    EXPECT_DOUBLE_EQ(result.q3, 42.0);
    EXPECT_DOUBLE_EQ(result.max, 42.0);
}

/**
 * @brief Test five number summary calculation with empty range
 * @test Verify five_number_summary function throws exception for empty input
 */
TEST(FiveNumberSummaryTest, EmptyRange) {
    std::vector<double> data;
    EXPECT_THROW(statcpp::five_number_summary(data.begin(), data.end()), std::invalid_argument);
}

// ============================================================================
// Projection Tests
// ============================================================================

/**
 * @brief Test quartiles calculation with projection function
 * @test Verify quartiles function works with custom projection
 */
TEST(OrderStatisticsProjectionTest, QuartilesWithProjection) {
    struct Item { double value; };
    std::vector<Item> data = {{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}};
    auto result = statcpp::quartiles(data.begin(), data.end(),
                                     [](const Item& i) { return i.value; });
    EXPECT_NEAR(result.q1, 3.25, 1e-10);
    EXPECT_NEAR(result.q2, 5.5, 1e-10);
    EXPECT_NEAR(result.q3, 7.75, 1e-10);
}

/**
 * @brief Test percentile calculation with projection function
 * @test Verify percentile function works with custom projection
 */
TEST(OrderStatisticsProjectionTest, PercentileWithProjection) {
    struct Item { double value; };
    std::vector<Item> data = {{1}, {2}, {3}, {4}, {5}};
    auto result = statcpp::percentile(data.begin(), data.end(), 0.5,
                                      [](const Item& i) { return i.value; });
    EXPECT_DOUBLE_EQ(result, 3.0);
}

/**
 * @brief Test five number summary calculation with projection function
 * @test Verify five_number_summary function works with custom projection
 */
TEST(OrderStatisticsProjectionTest, FiveNumberSummaryWithProjection) {
    struct Item { double value; };
    std::vector<Item> data = {{1}, {2}, {3}, {4}, {5}};
    auto result = statcpp::five_number_summary(data.begin(), data.end(),
                                               [](const Item& i) { return i.value; });
    EXPECT_DOUBLE_EQ(result.min, 1.0);
    EXPECT_DOUBLE_EQ(result.max, 5.0);
    EXPECT_DOUBLE_EQ(result.median, 3.0);
}

// ============================================================================
// Weighted Median Tests
// ============================================================================

// 非推奨3引数版 weighted_median/weighted_percentile テストの警告を抑制
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

/**
 * @brief Test weighted median with odd number of uniform weights
 * @test Verify weighted_median returns the middle value when all weights are equal
 */
TEST(WeightedMedianTest, UniformWeights) {
    std::vector<double> data    = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<double> weights = {1.0, 1.0, 1.0, 1.0, 1.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_median(data.begin(), data.end(), weights.begin()), 3.0);
}

/**
 * @brief Test weighted median where a single large weight dominates
 * @test Verify weighted_median returns the element with the dominant weight
 */
TEST(WeightedMedianTest, DominantWeight) {
    std::vector<double> data    = {1.0, 2.0, 3.0};
    std::vector<double> weights = {1.0, 10.0, 1.0};
    // Sum = 12, half = 6; after element 0 cumulative = 1, after element 1 cumulative = 11 >= 6
    EXPECT_DOUBLE_EQ(statcpp::weighted_median(data.begin(), data.end(), weights.begin()), 2.0);
}

/**
 * @brief Test weighted median when cumulative weight lands exactly on half (floating-point)
 * @test Verify the half-weight boundary case averages the two straddling values.
 *       This exercises the tolerance-based comparison that replaced exact == .
 */
TEST(WeightedMedianTest, ExactHalfWeightBoundary) {
    // weights {1, 1, 1, 1}: total = 4, half = 2.0
    // After element[1] cumulative = 2.0 exactly; should average elements[1] and [2]
    std::vector<double> data    = {10.0, 20.0, 30.0, 40.0};
    std::vector<double> weights = {1.0,  1.0,  1.0,  1.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_median(data.begin(), data.end(), weights.begin()), 25.0);
}

/**
 * @brief Test weighted median throws for empty range
 * @test Verify weighted_median throws std::invalid_argument for empty input
 */
TEST(WeightedMedianTest, EmptyRange) {
    std::vector<double> data;
    std::vector<double> weights;
    EXPECT_THROW(statcpp::weighted_median(data.begin(), data.end(), weights.begin()),
                 std::invalid_argument);
}

/**
 * @brief Test weighted median throws for negative weight
 * @test Verify weighted_median throws std::invalid_argument for negative weight
 */
TEST(WeightedMedianTest, NegativeWeight) {
    std::vector<double> data    = {1.0, 2.0, 3.0};
    std::vector<double> weights = {1.0, -1.0, 1.0};
    EXPECT_THROW(statcpp::weighted_median(data.begin(), data.end(), weights.begin()),
                 std::invalid_argument);
}

/**
 * @brief Test weighted median throws when all weights are zero
 * @test Verify weighted_median throws std::invalid_argument when sum of weights is zero
 */
TEST(WeightedMedianTest, AllZeroWeights) {
    std::vector<double> data    = {1.0, 2.0, 3.0};
    std::vector<double> weights = {0.0, 0.0, 0.0};
    EXPECT_THROW(statcpp::weighted_median(data.begin(), data.end(), weights.begin()),
                 std::invalid_argument);
}

// ============================================================================
// Weighted Percentile Tests
// ============================================================================

/**
 * @brief Test weighted percentile with uniform weights
 * @test Verify weighted_percentile returns the median for p=0.5 with equal weights
 */
TEST(WeightedPercentileTest, UniformWeightsMedian) {
    std::vector<double> data    = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<double> weights = {1.0, 1.0, 1.0, 1.0, 1.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(), 0.5), 3.0);
}

/**
 * @brief Test weighted percentile at p=0.0 boundary
 * @test Verify weighted_percentile returns the minimum value for p=0
 */
TEST(WeightedPercentileTest, PZero) {
    std::vector<double> data    = {10.0, 20.0, 30.0};
    std::vector<double> weights = {1.0, 1.0, 1.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(), 0.0), 10.0);
}

/**
 * @brief Test weighted percentile at p=1.0 boundary
 * @test Verify weighted_percentile returns the maximum value for p=1
 */
TEST(WeightedPercentileTest, POne) {
    std::vector<double> data    = {10.0, 20.0, 30.0};
    std::vector<double> weights = {1.0, 1.0, 1.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(), 1.0), 30.0);
}

/**
 * @brief Test weighted percentile with tolerance-based comparison
 * @test Verify that cumulative weight near target triggers averaging (not exact ==)
 */
TEST(WeightedPercentileTest, ToleranceComparison) {
    // weights {1, 1, 1, 1}: total = 4, target for p=0.5 = 2.0
    // After element[1] cumulative = 2.0; should average elements[1] and [2]
    std::vector<double> data    = {10.0, 20.0, 30.0, 40.0};
    std::vector<double> weights = {1.0,  1.0,  1.0,  1.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(), 0.5), 25.0);
}

/**
 * @brief Test weighted percentile with NaN p throws exception
 * @test Verify that NaN p is rejected by the range check
 */
TEST(WeightedPercentileTest, NaNPThrows) {
    std::vector<double> data    = {1.0, 2.0, 3.0};
    std::vector<double> weights = {1.0, 1.0, 1.0};
    EXPECT_THROW(statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(),
                 std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

/**
 * @brief Test weighted percentile with empty range throws exception
 * @test Verify weighted_percentile throws for empty input
 */
TEST(WeightedPercentileTest, EmptyRange) {
    std::vector<double> data;
    std::vector<double> weights;
    EXPECT_THROW(statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(), 0.5),
                 std::invalid_argument);
}

/**
 * @brief Test weighted percentile with negative weight throws exception
 * @test Verify weighted_percentile throws for negative weight
 */
TEST(WeightedPercentileTest, NegativeWeight) {
    std::vector<double> data    = {1.0, 2.0, 3.0};
    std::vector<double> weights = {1.0, -1.0, 1.0};
    EXPECT_THROW(statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(), 0.5),
                 std::invalid_argument);
}

/**
 * @brief Test weighted percentile with projection
 * @test Verify weighted_percentile with projection function works correctly
 */
TEST(WeightedPercentileTest, WithProjection) {
    struct Item { double value; };
    std::vector<Item> data = {{10.0}, {20.0}, {30.0}};
    std::vector<double> weights = {1.0, 1.0, 1.0};
    double result = statcpp::weighted_percentile(data.begin(), data.end(), weights.begin(), 1.0,
                                                  [](const Item& i) { return i.value; });
    EXPECT_DOUBLE_EQ(result, 30.0);
}

#pragma GCC diagnostic pop

// ============================================================================
// NaN Handling (v0.5.0, docs/NAN_POLICY.md)
// ============================================================================

/**
 * @brief Tests that percentile rejects NaN data and a NaN p
 * @test Verifies R's quantile() behaviour (an error when the data contain NA) and policy section 5 for p
 */
TEST(OrderStatisticsNanTest, PercentileThrows) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.0, 2.0, nan, 4.0};
    std::vector<double> clean = {1.0, 2.0, 3.0, 4.0};
    EXPECT_THROW(statcpp::percentile(with_nan.begin(), with_nan.end(), 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::percentile(clean.begin(), clean.end(), nan), std::invalid_argument);
    EXPECT_THROW(statcpp::percentile(clean.begin(), clean.end(), nan, [](double v) { return v; }),
                 std::invalid_argument);
}

/**
 * @brief Tests that interpolate_at rejects NaN data and a NaN position
 * @test Verifies the quantile-family rule for the helper used by percentile and quartiles
 */
TEST(OrderStatisticsNanTest, InterpolateAtThrows) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.0, nan, 3.0};
    std::vector<double> clean = {1.0, 2.0, 3.0};
    EXPECT_THROW(statcpp::interpolate_at(with_nan.begin(), with_nan.size(), 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::interpolate_at(clean.begin(), clean.size(), nan), std::invalid_argument);
}

/**
 * @brief Tests that quartiles and five_number_summary reject NaN data
 * @test Verifies they follow the quantile family through interpolate_at
 */
TEST(OrderStatisticsNanTest, QuartilesThrow) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.0, 2.0, 3.0, nan};
    EXPECT_THROW(statcpp::quartiles(with_nan.begin(), with_nan.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::five_number_summary(with_nan.begin(), with_nan.end()), std::invalid_argument);
}

/**
 * @brief Tests that weighted_median and weighted_percentile reject NaN values and weights
 * @test Verifies the quantile-family rule for data and weights, and policy section 5 for p
 */
TEST(OrderStatisticsNanTest, WeightedQuantilesThrow) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> x = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> x_nan = {1.0, nan, 3.0, 4.0};
    std::vector<double> w = {1.0, 1.0, 1.0, 1.0};
    std::vector<double> w_nan = {1.0, 1.0, nan, 1.0};
    EXPECT_THROW(statcpp::weighted_median(x_nan.begin(), x_nan.end(), w.begin(), w.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::weighted_median(x.begin(), x.end(), w_nan.begin(), w_nan.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::weighted_percentile(x_nan.begin(), x_nan.end(), w.begin(), w.end(), 0.5),
                 std::invalid_argument);
    EXPECT_THROW(statcpp::weighted_percentile(x.begin(), x.end(), w_nan.begin(), w_nan.end(), 0.5),
                 std::invalid_argument);
    EXPECT_THROW(statcpp::weighted_percentile(x.begin(), x.end(), w.begin(), w.end(), nan), std::invalid_argument);
}

/**
 * @brief Tests that minimum / maximum return NaN for NaN data
 * @test Verifies R's min() / max() default wherever the NaN is (the result used to depend on its position)
 */
TEST(OrderStatisticsNanTest, MinimumMaximumReturnNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> middle = {3.0, nan, 1.0, 5.0};
    std::vector<double> first = {nan, 3.0, 1.0, 5.0};
    auto id = [](double v) { return v; };
    for (const auto* v : {&middle, &first}) {
        EXPECT_TRUE(std::isnan(statcpp::minimum(v->begin(), v->end())));
        EXPECT_TRUE(std::isnan(statcpp::maximum(v->begin(), v->end())));
        EXPECT_TRUE(std::isnan(statcpp::minimum(v->begin(), v->end(), id)));
        EXPECT_TRUE(std::isnan(statcpp::maximum(v->begin(), v->end(), id)));
    }
}

/**
 * @brief Tests that quartiles and five_number_summary report their own name for NaN data
 * @test Verifies the error message names the function that was called
 */
TEST(OrderStatisticsNanTest, QuartileFamilyErrorNamesFunction) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.0, 2.0, 3.0, nan};
    try {
        statcpp::quartiles(with_nan.begin(), with_nan.end());
        ADD_FAILURE() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("statcpp::quartiles:"), std::string::npos) << e.what();
    }
    try {
        statcpp::five_number_summary(with_nan.begin(), with_nan.end());
        ADD_FAILURE() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("statcpp::five_number_summary:"), std::string::npos) << e.what();
    }
}

// ============================================================================
// interpolate_at input validation (v0.5.1)
// ============================================================================

/**
 * @brief Tests that interpolate_at rejects an empty range and p outside [0, 1]
 * @test Verifies exceptions; v0.5.0 read outside the range
 */
TEST(InterpolateAtTest, InvalidInputThrows) {
    std::vector<double> v = {1.0, 2.0};
    EXPECT_THROW(statcpp::interpolate_at(v.begin(), 0, 0.5), std::invalid_argument);
    EXPECT_THROW(statcpp::interpolate_at(v.begin(), 2, 2.0), std::invalid_argument);
    EXPECT_THROW(statcpp::interpolate_at(v.begin(), 2, -0.1), std::invalid_argument);
    auto identity = [](double x) { return x; };
    EXPECT_THROW(statcpp::interpolate_at(v.begin(), 0, 0.5, identity), std::invalid_argument);
    EXPECT_THROW(statcpp::interpolate_at(v.begin(), 2, 2.0, identity), std::invalid_argument);
    EXPECT_DOUBLE_EQ(statcpp::interpolate_at(v.begin(), 2, 0.5), 1.5);
    EXPECT_DOUBLE_EQ(statcpp::interpolate_at(v.begin(), 2, 1.0, identity), 2.0);
}

// ============================================================================
// Statistical corrections (v0.6.0)
// ============================================================================

/**
 * @brief Tests that an observation of zero weight does not move the weighted percentile (R19)
 * @test Verifies equality with the data without that observation and with weighted_median;
 *       v0.5.1 gave 1.5 instead of 2 for {1,2,3} with weights {1,0,1}
 */
TEST(WeightedPercentileV060Test, ZeroWeightIgnored) {
    const std::vector<double> v = {1.0, 2.0, 3.0};
    const std::vector<double> w = {1.0, 0.0, 1.0};
    const std::vector<double> v_kept = {1.0, 3.0};
    const std::vector<double> w_kept = {1.0, 1.0};
    for (double p : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(v.begin(), v.end(), w.begin(), w.end(), p),
                         statcpp::weighted_percentile(v_kept.begin(), v_kept.end(), w_kept.begin(), w_kept.end(), p))
            << "p = " << p;
    }
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(v.begin(), v.end(), w.begin(), w.end(), 0.5),
                     statcpp::weighted_median(v.begin(), v.end(), w.begin(), w.end()));
}

/**
 * @brief Tests that zero-weight extremes do not become the endpoints (R19)
 * @test Verifies p = 0 and p = 1 skip a minimum and a maximum of zero weight
 */
TEST(WeightedPercentileV060Test, ZeroWeightEndpoints) {
    const std::vector<double> v = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> w = {0.0, 1.0, 1.0, 0.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(v.begin(), v.end(), w.begin(), w.end(), 0.0), 2.0);
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(v.begin(), v.end(), w.begin(), w.end(), 1.0), 3.0);
}

/**
 * @brief Tests the projection overloads with zero weights (R19)
 * @test Verifies that the safe and deprecated projection overloads give the same result as the plain one
 */
TEST(WeightedPercentileV060Test, ProjectionOverloadsIgnoreZeroWeight) {
    struct Item { double value; };
    const std::vector<Item> items = {{1.0}, {2.0}, {3.0}};
    const std::vector<double> w = {1.0, 0.0, 1.0};
    auto proj = [](const Item& i) { return i.value; };
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(items.begin(), items.end(), w.begin(), w.end(), 0.5, proj), 2.0);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const std::vector<double> v = {1.0, 2.0, 3.0};
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(v.begin(), v.end(), w.begin(), 0.5), 2.0);
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(items.begin(), items.end(), w.begin(), 0.5, proj), 2.0);
#pragma GCC diagnostic pop
}

// ============================================================================
// v0.8.0: exact half-weight hits with non-integer weights (review R34)
// ============================================================================

/**
 * @brief Tests the exact hit at half the total weight with equal non-integer weights
 * @test Fourteen weights of 0.1 gave 8 instead of 7.5 (R's median(1:14)); the running total
 *       fell one ulp below half the total and the averaging branch was skipped
 */
TEST(WeightedMedianV080Test, EqualNonIntegerWeights) {
    std::vector<double> x(14);
    std::iota(x.begin(), x.end(), 1.0);
    std::vector<double> w(14, 0.1);
    EXPECT_DOUBLE_EQ(statcpp::weighted_median(x.begin(), x.end(), w.begin(), w.end()), 7.5);
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(x.begin(), x.end(), w.begin(), w.end(), 0.5), 7.5);
    auto id = [](double v) { return v; };
    EXPECT_DOUBLE_EQ(statcpp::weighted_median(x.begin(), x.end(), w.begin(), w.end(), id), 7.5);
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(x.begin(), x.end(), w.begin(), w.end(), 0.5, id), 7.5);
}

/**
 * @brief Tests normalised weights 1/n for every even n up to 1000
 * @test 436 of 500 even n gave the next order statistic instead of the midpoint
 */
TEST(WeightedMedianV080Test, NormalisedWeights) {
    for (std::size_t n = 2; n <= 1000; n += 2) {
        std::vector<double> x(n);
        std::iota(x.begin(), x.end(), 1.0);
        std::vector<double> w(n, 1.0 / static_cast<double>(n));
        const double expected = (static_cast<double>(n) + 1.0) / 2.0;
        ASSERT_DOUBLE_EQ(statcpp::weighted_median(x.begin(), x.end(), w.begin(), w.end()), expected) << "n = " << n;
    }
}

/**
 * @brief Tests symmetric weights and agreement between weighted_median and weighted_percentile
 * @test {0.3, 0.4, 0.4, 0.3} gave 3 instead of 2.5 (R: median(rep(1:4, c(3, 4, 4, 3)))); for
 *       {0.8, 0.3 x 6, 0.8} weighted_median gave 4 and weighted_percentile(0.5) gave 4.5
 */
TEST(WeightedMedianV080Test, SymmetricWeights) {
    const std::vector<double> x4{1, 2, 3, 4};
    const std::vector<double> w4{0.3, 0.4, 0.4, 0.3};
    EXPECT_DOUBLE_EQ(statcpp::weighted_median(x4.begin(), x4.end(), w4.begin(), w4.end()), 2.5);
    const std::vector<double> x8{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<double> w8{0.8, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.8};
    EXPECT_DOUBLE_EQ(statcpp::weighted_median(x8.begin(), x8.end(), w8.begin(), w8.end()), 4.5);
    EXPECT_DOUBLE_EQ(statcpp::weighted_percentile(x8.begin(), x8.end(), w8.begin(), w8.end(), 0.5), 4.5);
}
