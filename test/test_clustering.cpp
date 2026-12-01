#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>

#include "statcpp/clustering.hpp"

// ============================================================================
// Distance Tests
// ============================================================================

/**
 * @brief Tests Euclidean distance calculation
 * @test Verifies that Euclidean distance is computed correctly using the standard formula
 */
TEST(DistanceTest, Euclidean) {
    std::vector<double> a = {0, 0};
    std::vector<double> b = {3, 4};

    double result = statcpp::euclidean_distance(a, b);
    EXPECT_DOUBLE_EQ(result, 5.0);
}

/**
 * @brief Tests Manhattan distance calculation
 * @test Verifies that Manhattan distance is computed as sum of absolute differences
 */
TEST(DistanceTest, Manhattan) {
    std::vector<double> a = {0, 0};
    std::vector<double> b = {3, 4};

    double result = statcpp::manhattan_distance(a, b);
    EXPECT_DOUBLE_EQ(result, 7.0);
}

/**
 * @brief Tests distance calculation for identical points
 * @test Verifies that distance between identical points is zero for both metrics
 */
TEST(DistanceTest, SamePoint) {
    std::vector<double> a = {1, 2, 3};
    EXPECT_DOUBLE_EQ(statcpp::euclidean_distance(a, a), 0.0);
    EXPECT_DOUBLE_EQ(statcpp::manhattan_distance(a, a), 0.0);
}

/**
 * @brief Tests distance calculation with mismatched dimensions
 * @test Verifies that an exception is thrown when points have different dimensions
 */
TEST(DistanceTest, DimensionMismatch) {
    std::vector<double> a = {1, 2};
    std::vector<double> b = {1, 2, 3};
    EXPECT_THROW(statcpp::euclidean_distance(a, b), std::invalid_argument);
}

// ============================================================================
// K-means Tests
// ============================================================================

/**
 * @brief Tests K-means clustering with two well-separated clusters
 * @test Verifies that K-means correctly separates two distinct groups of points
 */
TEST(KmeansTest, TwoClusters) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {1, 0}, {0, 1}, {1, 1},
        {10, 10}, {11, 10}, {10, 11}, {11, 11}
    };

    statcpp::set_seed(42);
    auto result = statcpp::kmeans(data, 2);

    EXPECT_EQ(result.labels.size(), 8);
    EXPECT_EQ(result.centroids.size(), 2);
    EXPECT_GT(result.inertia, 0.0);

    // Points in same cluster should have same label
    EXPECT_EQ(result.labels[0], result.labels[1]);
    EXPECT_EQ(result.labels[4], result.labels[5]);
    // Points in different clusters should have different labels
    EXPECT_NE(result.labels[0], result.labels[4]);
}

/**
 * @brief Tests K-means clustering with a single cluster
 * @test Verifies that all points are assigned to the same cluster when K=1
 */
TEST(KmeansTest, SingleCluster) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {1, 0}, {0, 1}, {1, 1}
    };

    auto result = statcpp::kmeans(data, 1);

    EXPECT_EQ(result.labels.size(), 4);
    // All should have same label
    for (auto label : result.labels) {
        EXPECT_EQ(label, 0);
    }
}

/**
 * @brief Tests K-means clustering with empty input data
 * @test Verifies that an exception is thrown when the input dataset is empty
 */
TEST(KmeansTest, EmptyData) {
    std::vector<std::vector<double>> data;
    EXPECT_THROW(statcpp::kmeans(data, 2), std::invalid_argument);
}

/**
 * @brief Tests K-means clustering with K larger than the number of data points
 * @test Verifies that an exception is thrown when K exceeds the dataset size
 */
TEST(KmeansTest, KTooLarge) {
    std::vector<std::vector<double>> data = {{0, 0}, {1, 1}};
    EXPECT_THROW(statcpp::kmeans(data, 5), std::invalid_argument);
}

/**
 * @brief Tests K-means convergence behavior
 * @test Verifies that K-means converges within the maximum number of iterations
 */
TEST(KmeansTest, Convergence) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1},
        {5, 5}, {5, 6}, {6, 5}, {6, 6}
    };

    statcpp::set_seed(42);
    auto result = statcpp::kmeans(data, 2, 1000, 1e-10);

    EXPECT_LE(result.n_iter, 1000);
}

// ============================================================================
// Hierarchical Clustering Tests
// ============================================================================

/**
 * @brief Tests basic hierarchical clustering
 * @test Verifies that hierarchical clustering produces n-1 merges for n data points
 */
TEST(HierarchicalTest, Basic) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {1, 0}, {5, 5}, {6, 5}
    };

    auto dendrogram = statcpp::hierarchical_clustering(data);

    EXPECT_EQ(dendrogram.size(), 3);  // n-1 merges
}

/**
 * @brief Tests hierarchical clustering with single linkage
 * @test Verifies that single linkage merges clusters based on minimum distance
 */
TEST(HierarchicalTest, SingleLinkage) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {1, 0}, {2, 0}
    };

    auto dendrogram = statcpp::hierarchical_clustering(data, statcpp::linkage_type::single);

    EXPECT_EQ(dendrogram.size(), 2);
    // First merge should be distance 1
    EXPECT_DOUBLE_EQ(dendrogram[0].distance, 1.0);
}

/**
 * @brief Tests hierarchical clustering with complete linkage
 * @test Verifies that complete linkage merges clusters based on maximum distance
 */
TEST(HierarchicalTest, CompleteLinkage) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {1, 0}, {2, 0}
    };

    auto dendrogram = statcpp::hierarchical_clustering(data, statcpp::linkage_type::complete);

    EXPECT_EQ(dendrogram.size(), 2);
}

// ============================================================================
// Cut Dendrogram Tests
// ============================================================================

/**
 * @brief Tests cutting dendrogram to produce two clusters
 * @test Verifies that dendrogram can be cut to produce the desired number of clusters
 */
TEST(CutDendrogramTest, TwoClusters) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {1, 0}, {10, 10}, {11, 10}
    };

    auto dendrogram = statcpp::hierarchical_clustering(data);
    auto labels = statcpp::cut_dendrogram(dendrogram, 4, 2);

    EXPECT_EQ(labels.size(), 4);

    // First two should be in same cluster
    EXPECT_EQ(labels[0], labels[1]);
    // Last two should be in same cluster
    EXPECT_EQ(labels[2], labels[3]);
    // Different clusters
    EXPECT_NE(labels[0], labels[2]);
}

/**
 * @brief Tests cutting dendrogram with invalid K values
 * @test Verifies that exceptions are thrown for invalid number of clusters (K <= 0 or K > n)
 */
TEST(CutDendrogramTest, InvalidK) {
    std::vector<std::vector<double>> data = {{0, 0}, {1, 1}};
    auto dendrogram = statcpp::hierarchical_clustering(data);

    EXPECT_THROW(statcpp::cut_dendrogram(dendrogram, 2, 0), std::invalid_argument);
    EXPECT_THROW(statcpp::cut_dendrogram(dendrogram, 2, 5), std::invalid_argument);
}

// ============================================================================
// Silhouette Score Tests
// ============================================================================

/**
 * @brief Tests silhouette score for well-separated clusters
 * @test Verifies that silhouette score is high for clearly separated clusters
 */
TEST(SilhouetteTest, PerfectClusters) {
    std::vector<std::vector<double>> data = {
        {0, 0}, {0, 1}, {1, 0}, {1, 1},
        {10, 10}, {10, 11}, {11, 10}, {11, 11}
    };
    std::vector<std::size_t> labels = {0, 0, 0, 0, 1, 1, 1, 1};

    double score = statcpp::silhouette_score(data, labels);

    // Well-separated clusters should have high silhouette score
    EXPECT_GT(score, 0.5);
}

/**
 * @brief Tests silhouette score for a single cluster
 * @test Verifies that a single cluster, whose silhouette is undefined (R: NA), is rejected (since v0.8.0;
 *       before, labels {0, 0, 0} gave 0 and labels {1, 1, 1} gave 1)
 */
TEST(SilhouetteTest, SingleCluster) {
    std::vector<std::vector<double>> data = {{0, 0}, {1, 1}, {2, 2}};
    EXPECT_THROW(statcpp::silhouette_score(data, {0, 0, 0}), std::invalid_argument);
    EXPECT_THROW(statcpp::silhouette_score(data, {1, 1, 1}), std::invalid_argument);
}

/**
 * @brief Tests silhouette score with empty input data
 * @test Verifies that an exception is thrown when computing silhouette score for empty data
 */
TEST(SilhouetteTest, EmptyData) {
    std::vector<std::vector<double>> data;
    std::vector<std::size_t> labels;
    EXPECT_THROW(statcpp::silhouette_score(data, labels), std::invalid_argument);
}

// ============================================================================
// NaN Handling (v0.5.0, docs/NAN_POLICY.md)
// ============================================================================

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

}  // namespace

/**
 * @brief Tests that the vector distances skip NaN coordinates and rescale, as R's dist() does
 * @test Expected values: dist(rbind(c(1,2,NA,4,6), c(2,NA,1,1,3)), method) in R 4.4.2
 */
TEST(ClusteringNanTest, DistancesRescaleLikeRDist) {
    std::vector<double> a = {1.0, 2.0, kNaN, 4.0, 6.0};
    std::vector<double> b = {2.0, kNaN, 1.0, 1.0, 3.0};
    EXPECT_NEAR(statcpp::euclidean_distance(a, b), 5.6273143387113773, 1e-12);
    EXPECT_NEAR(statcpp::manhattan_distance(a, b), 11.666666666666668, 1e-12);
    std::vector<double> c = {kNaN, 1.0};
    std::vector<double> d = {2.0, kNaN};
    EXPECT_TRUE(std::isnan(statcpp::euclidean_distance(c, d)));
    EXPECT_TRUE(std::isnan(statcpp::manhattan_distance(c, d)));
}

/**
 * @brief Tests that the clustering functions reject NaN
 * @test Verifies policy #12 (a NaN point was always chosen as a centroid or merged at a bogus distance)
 */
TEST(ClusteringNanTest, ClusteringThrows) {
    std::vector<std::vector<double>> data = {{1, 1}, {1.2, 0.9}, {kNaN, 5}, {5, 5}, {5.1, 4.8}, {4.9, 5.2}};
    std::vector<std::size_t> labels = {0, 0, 1, 1, 1, 1};
    EXPECT_THROW(statcpp::kmeans_plusplus_init(data, 2), std::invalid_argument);
    EXPECT_THROW(statcpp::kmeans(data, 2), std::invalid_argument);
    EXPECT_THROW(statcpp::hierarchical_clustering(data), std::invalid_argument);
    EXPECT_THROW(statcpp::silhouette_score(data, labels), std::invalid_argument);
    std::vector<std::vector<double>> clean = {{1, 1}, {1.2, 0.9}, {5, 5}, {5.1, 4.8}};
    EXPECT_THROW(statcpp::kmeans(clean, 2, 100, kNaN), std::invalid_argument);
}

// ============================================================================
// Dendrogram validation (v0.5.1)
// ============================================================================

/**
 * @brief Tests that cut_dendrogram rejects malformed dendrograms
 * @test Verifies exceptions; v0.5.0 indexed its cluster map with the node indices unchecked
 */
TEST(CutDendrogramValidationTest, MalformedThrows) {
    // Cluster 100 does not exist
    EXPECT_THROW(statcpp::cut_dendrogram({{100, 200, 1.0, 2}}, 2, 1), std::invalid_argument);
    // The first merge cannot refer to cluster 3 (= n_data + 0), which it creates itself
    EXPECT_THROW(statcpp::cut_dendrogram({{0, 3, 1.0, 2}, {1, 2, 2.0, 2}}, 3, 1), std::invalid_argument);
    // Two merges are needed for k = 1 with three points
    EXPECT_THROW(statcpp::cut_dendrogram({{0, 1, 1.0, 2}}, 3, 1), std::invalid_argument);
}

/**
 * @brief Tests that a dendrogram from hierarchical_clustering still cuts as before
 * @test Verifies two well-separated pairs give two clusters
 */
TEST(CutDendrogramValidationTest, ValidDendrogramUnchanged) {
    const std::vector<std::vector<double>> data = {{0.0}, {0.1}, {10.0}, {10.1}};
    auto dendrogram = statcpp::hierarchical_clustering(data);
    auto labels = statcpp::cut_dendrogram(dendrogram, data.size(), 2);
    EXPECT_EQ(labels[0], labels[1]);
    EXPECT_EQ(labels[2], labels[3]);
    EXPECT_NE(labels[0], labels[2]);
}

// ============================================================================
// Statistical corrections (v0.6.0)
// ============================================================================

/**
 * @brief Tests the silhouette score when a point and its nearest cluster are at distance 0 (R21)
 * @test Verifies s = 0 for a = b = 0, as R's cluster::silhouette; v0.5.1 returned NaN
 */
TEST(SilhouetteV060Test, DuplicatePointsAcrossClusters) {
    const std::vector<std::vector<double>> data = {{0.0}, {0.0}, {0.0}};
    const std::vector<std::size_t> labels = {0, 0, 1};
    EXPECT_DOUBLE_EQ(statcpp::silhouette_score(data, labels), 0.0);
}

// ============================================================================
// v0.8.0: input validation of k-means (review R38)
// ============================================================================

/**
 * @brief Tests that kmeans_plusplus_init rejects empty data and invalid k
 * @test Empty data made the index distribution wrap around (ASan: SEGV)
 */
TEST(KMeansV080Test, PlusPlusInitInvalidInputsThrow) {
    const std::vector<std::vector<double>> empty;
    const std::vector<std::vector<double>> data{{0.0}, {1.0}, {5.0}};
    EXPECT_THROW(statcpp::kmeans_plusplus_init(empty, 2), std::invalid_argument);
    EXPECT_THROW(statcpp::kmeans_plusplus_init(data, 0), std::invalid_argument);
    EXPECT_THROW(statcpp::kmeans_plusplus_init(data, 4), std::invalid_argument);
}

/**
 * @brief Tests that kmeans rejects max_iter = 0
 * @test No assignment step ran, so the labels were not the nearest centroids; R errors too
 */
TEST(KMeansV080Test, ZeroMaxIterThrows) {
    const std::vector<std::vector<double>> data{{0.0}, {0.1}, {10.0}, {10.1}};
    EXPECT_THROW(statcpp::kmeans(data, 2, 0), std::invalid_argument);
}

// ============================================================================
// v0.8.0: non-finite distances in hierarchical clustering (review R98)
// ============================================================================

/**
 * @brief Tests that non-finite distances are rejected by hierarchical_clustering
 * @test With an infinite coordinate, or coordinates whose squared distance overflows for Ward, no pair
 *       compared below the initial minimum and cluster 0 was merged with itself (an invalid dendrogram)
 */
TEST(HierarchicalV080Test, NonFiniteDistancesThrow) {
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> with_inf = {{0.0, 0.0}, {inf, 1.0}, {1.0, 1.0}};
    EXPECT_THROW(statcpp::hierarchical_clustering(with_inf), std::invalid_argument);
    // The Euclidean distance of 1e200 and -1e200 overflows to Inf
    std::vector<std::vector<double>> huge = {{0.0}, {1e200}, {-1e200}};
    EXPECT_THROW(statcpp::hierarchical_clustering(huge, statcpp::linkage_type::ward), std::invalid_argument);
    EXPECT_THROW(statcpp::hierarchical_clustering(huge, statcpp::linkage_type::single), std::invalid_argument);
    // Large finite distances still work
    std::vector<std::vector<double>> large = {{0.0}, {1e100}, {-1e100}, {3e100}};
    EXPECT_EQ(statcpp::hierarchical_clustering(large, statcpp::linkage_type::ward).size(), 3u);
}

// ============================================================================
// v0.8.0: silhouette score with non-consecutive labels (review R59)
// ============================================================================

/**
 * @brief Tests that the silhouette score depends on the partition, not on the label values
 * @test The number of clusters was the largest label + 1, so large labels cost O(n^2 x label) and empty
 *       clusters entered the search. Relabelling {0, 1} as {7, 1000000} must give the same score
 */
TEST(SilhouetteV080Test, LabelValuesDoNotMatter) {
    std::vector<std::vector<double>> data = {{0.0, 0.0}, {0.5, 0.2}, {0.1, 0.9}, {5.0, 5.0}, {5.5, 4.8}, {4.9, 5.6}};
    const double base = statcpp::silhouette_score(data, {0, 0, 0, 1, 1, 1});
    EXPECT_DOUBLE_EQ(statcpp::silhouette_score(data, {7, 7, 7, 1000000, 1000000, 1000000}), base);
    EXPECT_DOUBLE_EQ(statcpp::silhouette_score(data, {1, 1, 1, 0, 0, 0}), base);
    EXPECT_GT(base, 0.8);
}

// ============================================================================
// v0.8.0: scale-free convergence of k-means (review R57)
// ============================================================================

/**
 * @brief Tests that k-means gives the same partition for data at any scale
 * @test With the absolute tolerance 1e-6 on the centroid shift, data scaled by 1e-7 stopped after the
 *       first iteration with a poorer partition; convergence is now judged on unchanged assignments and
 *       relative to the spread of the data
 */
TEST(KmeansV080Test, ScaleFreeConvergence) {
    std::vector<std::vector<double>> data;
    for (int i = 0; i < 60; ++i) {
        const double t = static_cast<double>(i);
        // Three elongated, touching groups, so the first assignment is not yet final
        data.push_back({std::fmod(t * 7.3, 10.0) + (i % 3) * 6.0, std::fmod(t * 3.1, 4.0) + (i % 3 == 1 ? 3.0 : 0.0)});
    }
    for (std::uint64_t seed : {1u, 2u, 3u, 4u, 5u}) {
        statcpp::set_seed(seed);
        const auto base = statcpp::kmeans(data, 3);
        std::vector<std::vector<double>> small;
        for (const auto& p : data) {
            small.push_back({p[0] * 1e-7, p[1] * 1e-7});
        }
        statcpp::set_seed(seed);
        const auto scaled = statcpp::kmeans(small, 3);
        EXPECT_EQ(scaled.labels, base.labels) << "seed " << seed;
        EXPECT_NEAR(scaled.inertia * 1e14, base.inertia, 1e-9 * base.inertia) << "seed " << seed;
        EXPECT_EQ(scaled.n_iter, base.n_iter) << "seed " << seed;
    }
}
