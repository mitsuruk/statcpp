#include <gtest/gtest.h>
#include "statcpp/nonparametric_tests.hpp"
#include <cmath>
#include <limits>
#include <vector>
#include <algorithm>

// ============================================================================
// Rank Computation Helper Tests
// ============================================================================

/**
 * @brief Test rank computation without ties.
 * @test Verifies that ranks are computed correctly when all values are unique.
 */
TEST(ComputeRanksTest, NoTies) {
    std::vector<double> data = {3.0, 1.0, 4.0, 1.5, 2.0};
    auto ranks = statcpp::compute_ranks_with_ties(data.begin(), data.end());

    // Expected ranks: 1.0->1, 1.5->2, 2.0->3, 3.0->4, 4.0->5
    // Original order: 3.0(4), 1.0(1), 4.0(5), 1.5(2), 2.0(3)
    EXPECT_NEAR(ranks[0], 4.0, 1e-10);  // 3.0
    EXPECT_NEAR(ranks[1], 1.0, 1e-10);  // 1.0
    EXPECT_NEAR(ranks[2], 5.0, 1e-10);  // 4.0
    EXPECT_NEAR(ranks[3], 2.0, 1e-10);  // 1.5
    EXPECT_NEAR(ranks[4], 3.0, 1e-10);  // 2.0
}

/**
 * @brief Test rank computation with tied values.
 * @test Verifies that average ranks are assigned to tied values.
 */
TEST(ComputeRanksTest, WithTies) {
    std::vector<double> data = {3.0, 1.0, 3.0, 1.0, 2.0};
    auto ranks = statcpp::compute_ranks_with_ties(data.begin(), data.end());

    // Values sorted: 1.0, 1.0, 2.0, 3.0, 3.0
    // Ranks: 1.0->1.5 (avg of 1,2), 2.0->3, 3.0->4.5 (avg of 4,5)
    EXPECT_NEAR(ranks[0], 4.5, 1e-10);  // 3.0
    EXPECT_NEAR(ranks[1], 1.5, 1e-10);  // 1.0
    EXPECT_NEAR(ranks[2], 4.5, 1e-10);  // 3.0
    EXPECT_NEAR(ranks[3], 1.5, 1e-10);  // 1.0
    EXPECT_NEAR(ranks[4], 3.0, 1e-10);  // 2.0
}

// ============================================================================
// Shapiro-Wilk Test Tests
// ============================================================================

/**
 * @brief Test Shapiro-Wilk test with normal data.
 * @test Verifies that W statistic is close to 1 for normally distributed data.
 */
TEST(ShapiroWilkTest, NormalData) {
    // Data from a normal distribution
    std::vector<double> normal_data = {
        -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.2, -0.3, 0.8
    };

    auto result = statcpp::shapiro_wilk_test(normal_data.begin(), normal_data.end());

    // W statistic should be in [0, 1]
    EXPECT_GT(result.statistic, 0.0);
    EXPECT_LE(result.statistic, 1.0);
    // For roughly normal data, W should be close to 1
    EXPECT_GT(result.statistic, 0.8);
    // p-value should be valid
    EXPECT_GE(result.p_value, 0.0);
    EXPECT_LE(result.p_value, 1.0);
}

/**
 * @brief Test Shapiro-Wilk test with non-normal data.
 * @test Verifies that W statistic is lower for skewed/non-normal data.
 */
TEST(ShapiroWilkTest, NonNormalData) {
    // Highly skewed data
    std::vector<double> skewed_data = {
        1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 10.0, 20.0, 50.0
    };

    auto result = statcpp::shapiro_wilk_test(skewed_data.begin(), skewed_data.end());

    // W statistic should be in [0, 1]
    EXPECT_GT(result.statistic, 0.0);
    EXPECT_LE(result.statistic, 1.0);
    // For non-normal data, W should be lower
    EXPECT_LT(result.statistic, 0.95);
    // p-value should be valid
    EXPECT_GE(result.p_value, 0.0);
    EXPECT_LE(result.p_value, 1.0);
}

/**
 * @brief Test Shapiro-Wilk test with insufficient data.
 * @test Verifies that exception is thrown for sample size less than 3.
 */
TEST(ShapiroWilkTest, TooFewElements) {
    std::vector<double> data = {1.0, 2.0};
    EXPECT_THROW(statcpp::shapiro_wilk_test(data.begin(), data.end()), std::invalid_argument);
}

// ============================================================================
// Kolmogorov-Smirnov Test Tests
// ============================================================================

// Suppress deprecation warnings for legacy ks_test_normal tests
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

/**
 * @brief Test Kolmogorov-Smirnov test for normality (deprecated alias).
 * @test Verifies that KS test D statistic is computed for normal data.
 */
TEST(KSTestNormalTest, NormalData) {
    std::vector<double> normal_data = {
        -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.2, -0.3, 0.8
    };

    auto result = statcpp::ks_test_normal(normal_data.begin(), normal_data.end());

    EXPECT_GT(result.statistic, 0.0);  // D > 0
    EXPECT_LE(result.statistic, 1.0);  // D <= 1
}

/**
 * @brief Test KS test with insufficient data (deprecated alias).
 * @test Verifies that exception is thrown for empty sample.
 */
TEST(KSTestNormalTest, TooFewElements) {
    std::vector<double> data = {1.0};
    EXPECT_THROW(statcpp::ks_test_normal(data.begin(), data.end()), std::invalid_argument);
}

#pragma GCC diagnostic pop

// ============================================================================
// Lilliefors Test (new name) Tests
// ============================================================================

/**
 * @brief Test Lilliefors test (renamed from ks_test_normal) with normal data.
 * @test Verifies that lilliefors_test works correctly with the new function name.
 */
TEST(LillieforsTestTest, NormalData) {
    std::vector<double> normal_data = {
        -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.2, -0.3, 0.8
    };

    auto result = statcpp::lilliefors_test(normal_data.begin(), normal_data.end());

    EXPECT_GT(result.statistic, 0.0);
    EXPECT_LE(result.statistic, 1.0);
}

/**
 * @brief Test that deprecated ks_test_normal still works and produces identical results.
 * @test Verifies backward compatibility of the deprecated alias.
 */
TEST(LillieforsTestTest, DeprecatedAliasProducesSameResult) {
    std::vector<double> data = {
        -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.2, -0.3, 0.8
    };

    auto result_new = statcpp::lilliefors_test(data.begin(), data.end());

    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    auto result_old = statcpp::ks_test_normal(data.begin(), data.end());
    #pragma GCC diagnostic pop

    EXPECT_DOUBLE_EQ(result_new.statistic, result_old.statistic);
    EXPECT_DOUBLE_EQ(result_new.p_value, result_old.p_value);
}

/**
 * @brief Test Lilliefors test with insufficient data.
 * @test Verifies that exception is thrown for insufficient sample.
 */
TEST(LillieforsTestTest, TooFewElements) {
    std::vector<double> data = {1.0};
    EXPECT_THROW(statcpp::lilliefors_test(data.begin(), data.end()), std::invalid_argument);
}

// ============================================================================
// Levene's Test Tests
// ============================================================================

/**
 * @brief Test Levene's test with equal variances.
 * @test Verifies that Levene's test does not reject when variances are equal.
 */
TEST(LeveneTest, EqualVariances) {
    std::vector<std::vector<double>> groups = {
        {10.0, 12.0, 14.0, 16.0, 18.0},
        {11.0, 13.0, 15.0, 17.0, 19.0},
        {12.0, 14.0, 16.0, 18.0, 20.0}
    };

    auto result = statcpp::levene_test(groups);

    // Equal variances, should not reject
    EXPECT_GT(result.p_value, 0.05);
}

/**
 * @brief Test Levene's test with unequal variances.
 * @test Verifies that Levene's test rejects when variances differ significantly.
 */
TEST(LeveneTest, UnequalVariances) {
    std::vector<std::vector<double>> groups = {
        {10.0, 10.1, 10.2, 10.3, 10.4},  // Low variance
        {5.0, 15.0, 8.0, 12.0, 20.0}      // High variance
    };

    auto result = statcpp::levene_test(groups);

    // Unequal variances, should reject
    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test Levene's test degrees of freedom calculation.
 * @test Verifies that df equals k-1 where k is the number of groups.
 */
TEST(LeveneTest, DegreesOfFreedom) {
    std::vector<std::vector<double>> groups = {
        {1.0, 2.0, 3.0, 4.0, 5.0},  // n1 = 5
        {6.0, 7.0, 8.0},            // n2 = 3
        {9.0, 10.0, 11.0, 12.0}     // n3 = 4
    };

    auto result = statcpp::levene_test(groups);

    // df1 = k - 1 = 3 - 1 = 2
    EXPECT_NEAR(result.df, 2.0, 1e-10);
}

/**
 * @brief Test Levene's test with insufficient groups.
 * @test Verifies that exception is thrown when fewer than 2 groups are provided.
 */
TEST(LeveneTest, TooFewGroups) {
    std::vector<std::vector<double>> groups = {{1.0, 2.0, 3.0}};
    EXPECT_THROW(statcpp::levene_test(groups), std::invalid_argument);
}

// ============================================================================
// Bartlett's Test Tests
// ============================================================================

/**
 * @brief Test Bartlett's test with equal variances.
 * @test Verifies that Bartlett's test does not reject when variances are equal.
 */
TEST(BartlettTest, EqualVariances) {
    std::vector<std::vector<double>> groups = {
        {10.0, 12.0, 14.0, 16.0, 18.0},
        {11.0, 13.0, 15.0, 17.0, 19.0}
    };

    auto result = statcpp::bartlett_test(groups);

    // Equal variances, should not reject
    EXPECT_GT(result.p_value, 0.05);
}

/**
 * @brief Test Bartlett's test with unequal variances.
 * @test Verifies that Bartlett's test rejects when variances differ significantly.
 */
TEST(BartlettTest, UnequalVariances) {
    std::vector<std::vector<double>> groups = {
        {10.0, 10.1, 10.2, 10.3, 10.4},  // Low variance
        {5.0, 15.0, 8.0, 12.0, 20.0}      // High variance
    };

    auto result = statcpp::bartlett_test(groups);

    // Unequal variances, should reject
    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test Bartlett's test with insufficient groups.
 * @test Verifies that exception is thrown when fewer than 2 groups are provided.
 */
TEST(BartlettTest, TooFewGroups) {
    std::vector<std::vector<double>> groups = {{1.0, 2.0, 3.0}};
    EXPECT_THROW(statcpp::bartlett_test(groups), std::invalid_argument);
}

// ============================================================================
// Wilcoxon Signed-Rank Test Tests
// ============================================================================

/**
 * @brief Test Wilcoxon signed-rank test with symmetric data.
 * @test Verifies that test does not reject when data is symmetric around zero.
 */
TEST(WilcoxonSignedRankTest, SymmetricAroundZero) {
    std::vector<double> data = {-2.0, -1.0, 0.5, 1.0, 2.0};
    auto result = statcpp::wilcoxon_signed_rank_test(data.begin(), data.end(), 0.0);

    // Symmetric around 0, should not reject
    EXPECT_GT(result.p_value, 0.05);
}

/**
 * @brief Test Wilcoxon signed-rank test with non-symmetric data.
 * @test Verifies that test rejects when data is not symmetric around zero.
 */
TEST(WilcoxonSignedRankTest, NotSymmetricAroundZero) {
    std::vector<double> data = {5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
    auto result = statcpp::wilcoxon_signed_rank_test(data.begin(), data.end(), 0.0);

    // All positive, should reject
    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test Wilcoxon signed-rank test with custom location parameter.
 * @test Verifies test with non-zero hypothesized median.
 */
TEST(WilcoxonSignedRankTest, CustomMu0) {
    std::vector<double> data = {10.0, 12.0, 14.0, 16.0, 18.0};
    auto result = statcpp::wilcoxon_signed_rank_test(data.begin(), data.end(), 14.0);

    // Symmetric around 14, should not reject
    EXPECT_GT(result.p_value, 0.05);
}

/**
 * @brief Test one-sided Wilcoxon signed-rank test (greater alternative).
 * @test Verifies test with alternative hypothesis that median is greater.
 */
TEST(WilcoxonSignedRankTest, OneSidedGreater) {
    std::vector<double> data = {5.0, 6.0, 7.0, 8.0, 9.0};
    auto result = statcpp::wilcoxon_signed_rank_test(data.begin(), data.end(), 0.0,
                                                      statcpp::alternative_hypothesis::greater);

    EXPECT_LT(result.p_value, 0.05);
    EXPECT_EQ(result.alternative, statcpp::alternative_hypothesis::greater);
}

// ============================================================================
// Mann-Whitney U Test Tests
// ============================================================================

/**
 * @brief Test Mann-Whitney U test with similar distributions.
 * @test Verifies that p-value is valid for slightly shifted distributions.
 */
TEST(MannWhitneyUTest, SimilarDistributions) {
    std::vector<double> data1 = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<double> data2 = {1.5, 2.5, 3.5, 4.5, 5.5};  // Shifted by 0.5

    auto result = statcpp::mann_whitney_u_test(data1.begin(), data1.end(),
                                                data2.begin(), data2.end());

    // p-value should be valid
    EXPECT_GE(result.p_value, 0.0);
    EXPECT_LE(result.p_value, 1.0);
}

/**
 * @brief Test Mann-Whitney U test with clearly different distributions.
 * @test Verifies that test rejects when distributions differ significantly.
 */
TEST(MannWhitneyUTest, ClearlyDifferent) {
    std::vector<double> data1 = {1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<double> data2 = {10.0, 11.0, 12.0, 13.0, 14.0};

    auto result = statcpp::mann_whitney_u_test(data1.begin(), data1.end(),
                                                data2.begin(), data2.end());

    // Clearly different, should reject
    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test one-sided Mann-Whitney U test (greater alternative).
 * @test Verifies test with alternative hypothesis that first sample is greater.
 */
TEST(MannWhitneyUTest, OneSidedGreater) {
    std::vector<double> data1 = {10.0, 11.0, 12.0, 13.0, 14.0};
    std::vector<double> data2 = {1.0, 2.0, 3.0, 4.0, 5.0};

    auto result = statcpp::mann_whitney_u_test(data1.begin(), data1.end(),
                                                data2.begin(), data2.end(),
                                                statcpp::alternative_hypothesis::greater);

    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test Mann-Whitney U test with insufficient data.
 * @test Verifies that exception is thrown when either sample is too small.
 */
TEST(MannWhitneyUTest, TooFewElements) {
    std::vector<double> data1 = {1.0};
    std::vector<double> data2 = {2.0, 3.0, 4.0};

    EXPECT_THROW(statcpp::mann_whitney_u_test(data1.begin(), data1.end(),
                                               data2.begin(), data2.end()),
                 std::invalid_argument);
}

// ============================================================================
// Kruskal-Wallis Test Tests
// ============================================================================

/**
 * @brief Test Kruskal-Wallis test with similar groups.
 * @test Verifies that H statistic and p-value are valid for similar groups.
 */
TEST(KruskalWallisTest, SimilarGroups) {
    std::vector<std::vector<double>> groups = {
        {1.0, 2.0, 3.0, 4.0, 5.0},
        {1.5, 2.5, 3.5, 4.5, 5.5},
        {2.0, 3.0, 4.0, 5.0, 6.0}
    };

    auto result = statcpp::kruskal_wallis_test(groups);

    // p-value should be valid
    EXPECT_GE(result.p_value, 0.0);
    EXPECT_LE(result.p_value, 1.0);
    // H statistic should be non-negative
    EXPECT_GE(result.statistic, 0.0);
}

/**
 * @brief Test Kruskal-Wallis test with clearly different groups.
 * @test Verifies that test rejects when groups differ significantly.
 */
TEST(KruskalWallisTest, ClearlyDifferent) {
    std::vector<std::vector<double>> groups = {
        {1.0, 2.0, 3.0, 4.0, 5.0},
        {10.0, 11.0, 12.0, 13.0, 14.0},
        {20.0, 21.0, 22.0, 23.0, 24.0}
    };

    auto result = statcpp::kruskal_wallis_test(groups);

    // Clearly different, should reject
    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test Kruskal-Wallis degrees of freedom calculation.
 * @test Verifies that df equals k-1 where k is the number of groups.
 */
TEST(KruskalWallisTest, DegreesOfFreedom) {
    std::vector<std::vector<double>> groups = {
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0},
        {7.0, 8.0, 9.0},
        {10.0, 11.0, 12.0}
    };

    auto result = statcpp::kruskal_wallis_test(groups);

    // df = k - 1 = 4 - 1 = 3
    EXPECT_NEAR(result.df, 3.0, 1e-10);
}

/**
 * @brief Test Kruskal-Wallis with insufficient groups.
 * @test Verifies that exception is thrown when fewer than 2 groups are provided.
 */
TEST(KruskalWallisTest, TooFewGroups) {
    std::vector<std::vector<double>> groups = {{1.0, 2.0, 3.0}};
    EXPECT_THROW(statcpp::kruskal_wallis_test(groups), std::invalid_argument);
}

/**
 * @brief Test Kruskal-Wallis with empty group.
 * @test Verifies that exception is thrown when a group is empty.
 */
TEST(KruskalWallisTest, EmptyGroup) {
    std::vector<std::vector<double>> groups = {{1.0, 2.0}, {}};
    EXPECT_THROW(statcpp::kruskal_wallis_test(groups), std::invalid_argument);
}

// ============================================================================
// Tie Correction Tests
// ============================================================================

/**
 * @brief Test Wilcoxon signed-rank test with tied differences.
 * @test Verifies that the tie correction produces valid results when differences are tied.
 */
TEST(WilcoxonSignedRankTest, WithTiedDifferences) {
    // Data where differences from mu0=0 produce ties: |5|,|5|,|5|,|10|,|10|
    std::vector<double> data = {5.0, 5.0, -5.0, 10.0, -10.0};
    auto result = statcpp::wilcoxon_signed_rank_test(data.begin(), data.end(), 0.0);

    // Symmetric around 0, should not reject
    EXPECT_GT(result.p_value, 0.05);
    EXPECT_GE(result.p_value, 0.0);
    EXPECT_LE(result.p_value, 1.0);
}

/**
 * @brief Test Mann-Whitney U test with tied values between groups.
 * @test Verifies that the tie correction produces valid results when values are shared across groups.
 */
TEST(MannWhitneyUTest, WithTiedValues) {
    // Groups share some identical values (ties across groups)
    std::vector<double> data1 = {1.0, 2.0, 3.0, 3.0, 4.0};
    std::vector<double> data2 = {3.0, 3.0, 5.0, 6.0, 7.0};

    auto result = statcpp::mann_whitney_u_test(data1.begin(), data1.end(),
                                                data2.begin(), data2.end());

    EXPECT_GE(result.p_value, 0.0);
    EXPECT_LE(result.p_value, 1.0);
    // Group 2 is generally larger, should show some significance
    EXPECT_LT(result.p_value, 0.15);
}

/**
 * @brief Test Kruskal-Wallis test with tied values across groups.
 * @test Verifies that the tie correction factor is applied to the H statistic.
 */
TEST(KruskalWallisTest, WithTiedValues) {
    // Groups with ties across them
    std::vector<std::vector<double>> groups = {
        {1.0, 2.0, 2.0, 3.0, 3.0},
        {3.0, 3.0, 4.0, 5.0, 5.0},
        {5.0, 5.0, 6.0, 7.0, 7.0}
    };

    auto result = statcpp::kruskal_wallis_test(groups);

    EXPECT_GE(result.statistic, 0.0);
    EXPECT_GE(result.p_value, 0.0);
    EXPECT_LE(result.p_value, 1.0);
    // Groups are clearly different, should reject
    EXPECT_LT(result.p_value, 0.05);
}

// ============================================================================
// Fisher's Exact Test Tests
// ============================================================================

/**
 * @brief Test Fisher's exact test with no association.
 * @test Verifies that odds ratio equals 1 and test does not reject for independent data.
 */
TEST(FisherExactTest, NoAssociation) {
    // 2x2 table with no association
    // a=25, b=25, c=25, d=25
    auto result = statcpp::fisher_exact_test(25, 25, 25, 25);

    // Odds ratio should be 1
    EXPECT_NEAR(result.statistic, 1.0, 1e-10);
    EXPECT_GT(result.p_value, 0.05);
}

/**
 * @brief Test Fisher's exact test with strong association.
 * @test Verifies that test rejects and odds ratio is greater than 1 for associated data.
 */
TEST(FisherExactTest, StrongAssociation) {
    // 2x2 table with strong association
    // a=30, b=5, c=5, d=30
    auto result = statcpp::fisher_exact_test(30, 5, 5, 30);

    // Strong association, should reject
    EXPECT_LT(result.p_value, 0.05);
    EXPECT_GT(result.statistic, 1.0);  // Odds ratio > 1
}

/**
 * @brief Test one-sided Fisher's exact test (greater alternative).
 * @test Verifies test with alternative hypothesis of positive association.
 */
TEST(FisherExactTest, OneSidedGreater) {
    auto result = statcpp::fisher_exact_test(30, 5, 5, 30,
                                              statcpp::alternative_hypothesis::greater);

    EXPECT_EQ(result.alternative, statcpp::alternative_hypothesis::greater);
    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test one-sided Fisher's exact test (less alternative).
 * @test Verifies test with alternative hypothesis of negative association.
 */
TEST(FisherExactTest, OneSidedLess) {
    // Reverse the association
    auto result = statcpp::fisher_exact_test(5, 30, 30, 5,
                                              statcpp::alternative_hypothesis::less);

    EXPECT_EQ(result.alternative, statcpp::alternative_hypothesis::less);
    EXPECT_LT(result.p_value, 0.05);
}

/**
 * @brief Test Fisher's exact test with very small sample.
 * @test Verifies that test handles small samples and computes infinite odds ratio correctly.
 */
TEST(FisherExactTest, SmallSample) {
    // Very small sample - Fisher's exact test is especially useful here
    auto result = statcpp::fisher_exact_test(3, 0, 0, 3);

    // Perfect association - odds ratio should be infinity (b=0 or c=0)
    EXPECT_EQ(result.statistic, std::numeric_limits<double>::infinity());
    // p-value should be small for this extreme case
    EXPECT_LT(result.p_value, 0.15);
}

/**
 * @brief Regression guard for Kruskal-Wallis with all-tied values (review #11).
 * @test When every observation is identical the tie correction divisor is 0.
 *       H must be a finite 0 (not -inf/NaN) and p = 1.
 */
TEST(KruskalWallisTest, AllTiedValuesGivesZero) {
    std::vector<std::vector<double>> groups = {
        {5.0, 5.0, 5.0}, {5.0, 5.0}, {5.0, 5.0, 5.0}
    };
    auto result = statcpp::kruskal_wallis_test(groups);

    EXPECT_TRUE(std::isfinite(result.statistic));
    EXPECT_DOUBLE_EQ(result.statistic, 0.0);
    EXPECT_DOUBLE_EQ(result.p_value, 1.0);
}

/**
 * @brief Regression guard for Shapiro-Wilk with W >= 1 (review #12).
 * @test Perfectly equispaced data yields W ~ 1 (maximally normal shape). The
 *       pre-fix code returned p ~ 0.001 (rejecting normality); it must be high now.
 */
TEST(ShapiroWilkTest, EquispacedNotRejected) {
    std::vector<double> data = {1.0, 2.0, 3.0};
    auto result = statcpp::shapiro_wilk_test(data.begin(), data.end());

    EXPECT_GT(result.p_value, 0.5);  // must NOT strongly reject normality
}

// ============================================================================
// NaN Handling (v0.5.0, docs/NAN_POLICY.md)
// ============================================================================

/**
 * @brief Tests that compute_ranks_with_ties keeps NaN as NaN
 * @test Verifies that NaN gets a NaN rank and the other values are ranked among themselves (R rank(na.last = "keep"))
 */
TEST(NonparametricNanTest, ComputeRanksWithTiesKeepsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> data = {3.0, nan, 1.0, 1.0};
    auto ranks = statcpp::compute_ranks_with_ties(data.begin(), data.end());
    ASSERT_EQ(ranks.size(), 4u);
    EXPECT_DOUBLE_EQ(ranks[0], 3.0);
    EXPECT_TRUE(std::isnan(ranks[1]));
    EXPECT_DOUBLE_EQ(ranks[2], 1.5);
    EXPECT_DOUBLE_EQ(ranks[3], 1.5);
}

/**
 * @brief Tests that compute_tie_groups rejects NaN
 * @test Verifies that a NaN in the sorted input throws, since tie group sizes cannot represent a missing value
 */
TEST(NonparametricNanTest, ComputeTieGroupsThrowsOnNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> sorted = {1.0, 1.0, 2.0, nan};
    EXPECT_THROW(statcpp::compute_tie_groups(sorted), std::invalid_argument);
}

/**
 * @brief Tests that the Wilcoxon signed-rank test drops NaN
 * @test Verifies that the result equals the result on the data without NaN, as R's wilcox.test does
 */
TEST(NonparametricNanTest, WilcoxonDropsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {1.2, nan, 2.5, 0.3, -0.4, 1.8, 2.2};
    std::vector<double> clean = {1.2, 2.5, 0.3, -0.4, 1.8, 2.2};
    auto r = statcpp::wilcoxon_signed_rank_test(with_nan.begin(), with_nan.end(), 0.5);
    auto e = statcpp::wilcoxon_signed_rank_test(clean.begin(), clean.end(), 0.5);
    EXPECT_DOUBLE_EQ(r.statistic, e.statistic);
    EXPECT_DOUBLE_EQ(r.p_value, e.p_value);
}

/**
 * @brief Tests that the Wilcoxon signed-rank test rejects a NaN mu0
 * @test Verifies that a NaN hypothesised location throws, as R's wilcox.test(mu = NA) is an error
 */
TEST(NonparametricNanTest, WilcoxonNaNMu0Throws) {
    std::vector<double> data = {1.2, 2.5, 0.3, -0.4, 1.8, 2.2};
    EXPECT_THROW(statcpp::wilcoxon_signed_rank_test(data.begin(), data.end(),
                                                    std::numeric_limits<double>::quiet_NaN()),
                 std::invalid_argument);
}

/**
 * @brief Tests that the Mann-Whitney U test drops NaN
 * @test Verifies that NaN in either sample is removed before testing, as R's wilcox.test does
 */
TEST(NonparametricNanTest, MannWhitneyDropsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> x = {3.1, nan, 4.2, 2.8, 5.0, 3.9};
    std::vector<double> y = {1.9, 2.4, nan, 3.0, 2.2};
    std::vector<double> x_clean = {3.1, 4.2, 2.8, 5.0, 3.9};
    std::vector<double> y_clean = {1.9, 2.4, 3.0, 2.2};
    auto r = statcpp::mann_whitney_u_test(x.begin(), x.end(), y.begin(), y.end());
    auto e = statcpp::mann_whitney_u_test(x_clean.begin(), x_clean.end(), y_clean.begin(), y_clean.end());
    EXPECT_DOUBLE_EQ(r.statistic, e.statistic);
    EXPECT_DOUBLE_EQ(r.p_value, e.p_value);
}

/**
 * @brief Tests that the Kruskal-Wallis test drops NaN
 * @test Verifies that NaN in any group is removed before testing, as R's kruskal.test does
 */
TEST(NonparametricNanTest, KruskalWallisDropsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<double>> groups = {{2.9, 3.0, nan, 2.5}, {3.8, 2.7, 4.0, 2.4}, {nan, 1.6, 2.4, 2.8}};
    std::vector<std::vector<double>> clean = {{2.9, 3.0, 2.5}, {3.8, 2.7, 4.0, 2.4}, {1.6, 2.4, 2.8}};
    auto r = statcpp::kruskal_wallis_test(groups);
    auto e = statcpp::kruskal_wallis_test(clean);
    EXPECT_DOUBLE_EQ(r.statistic, e.statistic);
    EXPECT_DOUBLE_EQ(r.p_value, e.p_value);
}

/**
 * @brief Tests that the normality tests drop NaN
 * @test Verifies R's shapiro.test() / nortest::lillie.test() behaviour; they used to report W = 1 / D = 0 with p = 1.
 *       The deprecated ks_test_normal() delegates to lilliefors_test() and is covered through it.
 */
TEST(NonparametricNanTest, NormalityTestsDropNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> with_nan = {2.3, 3.1, nan, 2.8, 4.0, 3.3, 2.5, 3.7, 2.9};
    std::vector<double> clean = {2.3, 3.1, 2.8, 4.0, 3.3, 2.5, 3.7, 2.9};
    auto check = [](const statcpp::test_result& a, const statcpp::test_result& b) {
        EXPECT_DOUBLE_EQ(a.statistic, b.statistic);
        EXPECT_DOUBLE_EQ(a.p_value, b.p_value);
    };
    check(statcpp::shapiro_wilk_test(with_nan.begin(), with_nan.end()),
          statcpp::shapiro_wilk_test(clean.begin(), clean.end()));
    check(statcpp::lilliefors_test(with_nan.begin(), with_nan.end()),
          statcpp::lilliefors_test(clean.begin(), clean.end()));
}

/**
 * @brief Tests that the homogeneity-of-variance tests drop NaN
 * @test Verifies R's car::leveneTest() / bartlett.test() behaviour (NA removed from every group)
 */
TEST(NonparametricNanTest, VarianceHomogeneityDropsNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<double>> groups = {{2.9, 3.0, nan, 2.5, 3.3},
                                               {3.8, 2.7, 4.0, 2.4},
                                               {nan, 1.6, 2.4, 2.8, 3.1}};
    std::vector<std::vector<double>> clean = {{2.9, 3.0, 2.5, 3.3}, {3.8, 2.7, 4.0, 2.4}, {1.6, 2.4, 2.8, 3.1}};
    EXPECT_DOUBLE_EQ(statcpp::levene_test(groups).statistic, statcpp::levene_test(clean).statistic);
    EXPECT_DOUBLE_EQ(statcpp::levene_test(groups).p_value, statcpp::levene_test(clean).p_value);
    EXPECT_DOUBLE_EQ(statcpp::bartlett_test(groups).statistic, statcpp::bartlett_test(clean).statistic);
    EXPECT_DOUBLE_EQ(statcpp::bartlett_test(groups).p_value, statcpp::bartlett_test(clean).p_value);
}

// ============================================================================
// Statistical corrections (v0.6.0 and v0.7.0)
// ============================================================================

/**
 * @brief Tests that the Wilcoxon signed-rank test does not correct a statistic at the centre (R14)
 * @test Verifies p = 1 for {1, -1}; v0.5.1 applied -0.5 and gave about 0.637.
 *       The comparisons with R are in testWithR (RNonparametricTests)
 */
TEST(WilcoxonSignedRankV060Test, NoCorrectionAtCentre) {
    const std::vector<double> d = {1.0, -1.0};
    EXPECT_DOUBLE_EQ(statcpp::wilcoxon_signed_rank_test(d.begin(), d.end(), 0.0).p_value, 1.0);
}

/**
 * @brief Tests the exact n = 3 distribution of W at its endpoints (v0.7.0, R09)
 * @test W ranges over [3/4, 1] for n = 3: two equal values give W = 3/4 with p = 0, and
 *       equally spaced values give W = 1 with p = 1. Before v0.7.0 the n <= 11
 *       normalizing transform was applied to n = 3 as well.
 */
TEST(ShapiroWilkV070Test, ExactEndpointsForThree) {
    const std::vector<double> tied = {0.0, 0.0, 1.0};
    const auto r_tied = statcpp::shapiro_wilk_test(tied.begin(), tied.end());
    EXPECT_NEAR(r_tied.statistic, 0.75, 1e-15);
    EXPECT_NEAR(r_tied.p_value, 0.0, 1e-7);

    const std::vector<double> spaced = {1.0, 2.0, 3.0};
    const auto r_spaced = statcpp::shapiro_wilk_test(spaced.begin(), spaced.end());
    EXPECT_NEAR(r_spaced.statistic, 1.0, 1e-15);
    EXPECT_NEAR(r_spaced.p_value, 1.0, 1e-15);
}

/**
 * @brief Tests that W for n = 4 and 5 does not depend on location and scale (v0.7.0, R09)
 * @test The coefficients changed for n = 4 and 5; W must stay invariant under x -> 3 x + 10.
 */
TEST(ShapiroWilkV070Test, AffineInvarianceSmallN) {
    const std::vector<std::vector<double>> samples = {{1.0, 2.0, 3.0, 5.0}, {1.0, 2.0, 3.0, 4.0, 12.0}};
    for (const auto& x : samples) {
        std::vector<double> y;
        for (double v : x) {
            y.push_back(3.0 * v + 10.0);
        }
        const auto rx = statcpp::shapiro_wilk_test(x.begin(), x.end());
        const auto ry = statcpp::shapiro_wilk_test(y.begin(), y.end());
        EXPECT_NEAR(rx.statistic, ry.statistic, 1e-14);
        EXPECT_NEAR(rx.p_value, ry.p_value, 1e-13);
    }
}

// ============================================================================
// v0.8.0: non-finite statistics of the normality tests (review R49)
// ============================================================================

/**
 * @brief Tests that infinite data are rejected by the normality tests
 * @test The statistic became NaN and was clamped to W = 1, p = 1 (Shapiro-Wilk) or D = 0, p = 1
 *       (Lilliefors): data with an infinite value were reported as normal
 */
TEST(NormalityV080Test, InfiniteDataThrows) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> x = {1.0, 2.0, 3.0, 4.0, 5.0, inf};
    std::vector<double> y = {-inf, 1.0, 2.0, 3.0, 4.0, 5.0};
    EXPECT_THROW(statcpp::shapiro_wilk_test(x.begin(), x.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::shapiro_wilk_test(y.begin(), y.end()), std::invalid_argument);
    EXPECT_THROW(statcpp::lilliefors_test(x.begin(), x.end()), std::invalid_argument);
}

/**
 * @brief Tests the normality tests on data at the edges of the double range
 * @test W and D are scale-invariant, so data scaled by 2^k must give the same statistic and p-value.
 *       Data around 1e300 overflowed the sum of squares (W = 1, p = 1); data around 1e-200 underflowed
 *       it to 0 and threw "zero variance"
 */
TEST(NormalityV080Test, ExtremeScalesMatchUnscaled) {
    std::vector<double> x = {2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 7.9, 3.1, 4.0, 2.2, 6.1};
    const auto sw = statcpp::shapiro_wilk_test(x.begin(), x.end());
    const auto lf = statcpp::lilliefors_test(x.begin(), x.end());
    for (int k : {1000, -700}) {
        std::vector<double> scaled;
        for (double v : x) {
            scaled.push_back(std::ldexp(v, k));
        }
        const auto sw_s = statcpp::shapiro_wilk_test(scaled.begin(), scaled.end());
        const auto lf_s = statcpp::lilliefors_test(scaled.begin(), scaled.end());
        EXPECT_EQ(sw_s.statistic, sw.statistic) << "k = " << k;
        EXPECT_EQ(sw_s.p_value, sw.p_value) << "k = " << k;
        EXPECT_EQ(lf_s.statistic, lf.statistic) << "k = " << k;
        EXPECT_EQ(lf_s.p_value, lf.p_value) << "k = " << k;
    }
    EXPECT_LT(sw.statistic, 1.0);
}

// ============================================================================
// v0.8.0: Levene test without within-group spread of the deviations (review R48)
// ============================================================================

/**
 * @brief Tests the Levene test when every group has two values
 * @test The deviations of a two-value group are {d, d}, so the within sum of squares is 0 and the test
 *       returned F = 0, p = 1 whatever the groups; R's car::leveneTest gives F = 2.9e33 for
 *       {1, 3}, {10, 30}, {5, 6}. Equal deviations keep F = 0, p = 1, as one_way_anova does
 */
TEST(LeveneV080Test, NoWithinSpreadOfDeviations) {
    const auto differ = statcpp::levene_test({{1.0, 3.0}, {10.0, 30.0}, {5.0, 6.0}});
    EXPECT_TRUE(std::isinf(differ.statistic));
    EXPECT_EQ(differ.p_value, 0.0);
    EXPECT_DOUBLE_EQ(differ.df, 2.0);
    const auto equal = statcpp::levene_test({{1.0, 2.0}, {5.0, 6.0}, {9.0, 10.0}});
    EXPECT_EQ(equal.statistic, 0.0);
    EXPECT_EQ(equal.p_value, 1.0);
}
