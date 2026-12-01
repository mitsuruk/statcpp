/**
 * @file clustering.hpp
 * @brief クラスタリングアルゴリズムの実装 (Clustering algorithms implementation)
 *
 * K-means、階層的クラスタリング、シルエットスコアなどを提供します。
 * Provides K-means, hierarchical clustering, silhouette score, and related algorithms.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "statcpp/nan_utils.hpp"
#include "statcpp/random_engine.hpp"

namespace statcpp {

// ============================================================================
// Distance Functions
// ============================================================================

/**
 * @brief ユークリッド距離 (Euclidean distance)
 *
 * 2つのベクトル間のユークリッド距離を計算します。
 * Computes the Euclidean distance between two vectors.
 *
 * @param a 第1ベクトル (first vector)
 * @param b 第2ベクトル (second vector)
 * @return ユークリッド距離 (Euclidean distance)
 * @throws std::invalid_argument ベクトルの次元が一致しない場合 (if vector dimensions mismatch)
 *
 * @note R の dist() と同じく、差が NaN の座標を除き、和を n / n_used 倍に補正する。使える座標がなければ NaN を返す(docs-ja/NAN_POLICY.md)。
 */
inline double euclidean_distance(const std::vector<double>& a, const std::vector<double>& b)
{
    if (a.size() != b.size()) {
        throw std::invalid_argument("statcpp::euclidean_distance: dimension mismatch");
    }

    // R の dist() と同じく、差が NaN の座標は除き、和を n / n_used 倍に補正する。
    // 使える座標がなければ NaN を返す(docs-ja/NAN_POLICY.md)
    double sum = 0.0;
    std::size_t n_used = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double diff = a[i] - b[i];
        if (!std::isnan(diff)) {
            sum += diff * diff;
            ++n_used;
        }
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_used < a.size()) {
        sum *= static_cast<double>(a.size()) / static_cast<double>(n_used);
    }
    return std::sqrt(sum);
}

/**
 * @brief マンハッタン距離 (Manhattan distance)
 *
 * 2つのベクトル間のマンハッタン距離を計算します。
 * Computes the Manhattan distance between two vectors.
 *
 * @param a 第1ベクトル (first vector)
 * @param b 第2ベクトル (second vector)
 * @return マンハッタン距離 (Manhattan distance)
 * @throws std::invalid_argument ベクトルの次元が一致しない場合 (if vector dimensions mismatch)
 *
 * @note R の dist() と同じく、差が NaN の座標を除き、和を n / n_used 倍に補正する。使える座標がなければ NaN を返す(docs-ja/NAN_POLICY.md)。
 */
inline double manhattan_distance(const std::vector<double>& a, const std::vector<double>& b)
{
    if (a.size() != b.size()) {
        throw std::invalid_argument("statcpp::manhattan_distance: dimension mismatch");
    }

    // R の dist() と同じく、差が NaN の座標は除き、和を n / n_used 倍に補正する。
    // 使える座標がなければ NaN を返す(docs-ja/NAN_POLICY.md)
    double sum = 0.0;
    std::size_t n_used = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double diff = a[i] - b[i];
        if (!std::isnan(diff)) {
            sum += std::abs(diff);
            ++n_used;
        }
    }
    if (n_used == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_used < a.size()) {
        sum *= static_cast<double>(a.size()) / static_cast<double>(n_used);
    }
    return sum;
}

// ============================================================================
// K-means Clustering
// ============================================================================

/**
 * @brief K-means の結果 (K-means clustering result)
 */
struct kmeans_result {
    std::vector<std::size_t> labels;              ///< クラスタ割り当て (cluster assignments)
    std::vector<std::vector<double>> centroids;   ///< クラスタ中心 (cluster centroids)
    double inertia;                               ///< 慣性（クラスタ内平方和）(inertia, within-cluster sum of squares)
    std::size_t n_iter;                           ///< 収束までの反復回数 (number of iterations until convergence)
};

/**
 * @brief K-means++ 初期化 (K-means++ initialization)
 *
 * K-means++ アルゴリズムによる初期クラスタ中心の選択を行います。
 * Selects initial cluster centroids using the K-means++ algorithm.
 *
 * @param data データ点のベクトル (vector of data points)
 * @param k クラスタ数 (number of clusters)
 * @return 初期クラスタ中心 (initial cluster centroids)
 * @throws std::invalid_argument データが空、kが0、またはkがデータ数を超える場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 *
 * @note Arthur & Vassilvitskii (2007) "k-means++: the advantages of careful seeding"
 */
inline std::vector<std::vector<double>> kmeans_plusplus_init(
    const std::vector<std::vector<double>>& data,
    std::size_t k)
{
    // R の kmeans と同じく、クラスタリングでは NaN をエラーにする(docs-ja/NAN_POLICY.md #12)
    detail::require_no_nan_matrix(data, "kmeans_plusplus_init");
    // 空のデータでは添字の分布 (0, n - 1) が巻き戻り、範囲外を読んでいた（レビュー R38）
    if (data.empty()) {
        throw std::invalid_argument("statcpp::kmeans_plusplus_init: empty data");
    }
    if (k == 0) {
        throw std::invalid_argument("statcpp::kmeans_plusplus_init: k must be positive");
    }
    if (k > data.size()) {
        throw std::invalid_argument("statcpp::kmeans_plusplus_init: k exceeds number of data points");
    }
    std::size_t n = data.size();

    std::vector<std::vector<double>> centroids;
    centroids.reserve(k);

    auto& rng = get_random_engine();
    std::uniform_int_distribution<std::size_t> init_dist(0, n - 1);

    // 最初のセントロイドをランダムに選択
    centroids.push_back(data[init_dist(rng)]);

    // 残りのセントロイドを確率的に選択
    std::vector<double> distances(n);

    for (std::size_t c = 1; c < k; ++c) {
        double total_dist = 0.0;

        for (std::size_t i = 0; i < n; ++i) {
            double min_dist = std::numeric_limits<double>::max();
            for (const auto& centroid : centroids) {
                double dist = euclidean_distance(data[i], centroid);
                min_dist = std::min(min_dist, dist);
            }
            distances[i] = min_dist * min_dist;
            total_dist += distances[i];
        }

        // 全データ点が既存のセントロイドと一致する場合のフォールバック
        if (total_dist <= 0.0) {
            std::uniform_int_distribution<std::size_t> rand_dist(0, n - 1);
            centroids.push_back(data[rand_dist(rng)]);
            continue;
        }

        // 確率的に次のセントロイドを選択
        std::uniform_real_distribution<double> prob_dist(0.0, total_dist);
        double threshold = prob_dist(rng);
        double cumsum = 0.0;

        for (std::size_t i = 0; i < n; ++i) {
            cumsum += distances[i];
            if (cumsum >= threshold) {
                centroids.push_back(data[i]);
                break;
            }
        }
    }

    return centroids;
}

/**
 * @brief K-means クラスタリング (K-means clustering)
 *
 * K-means アルゴリズムによるクラスタリングを実行します。
 * Performs clustering using the K-means algorithm.
 *
 * @param data データ点のベクトル (vector of data points)
 * @param k クラスタ数 (number of clusters)
 * @param max_iter 最大反復回数 (maximum number of iterations, default: 100)
 * @param tol 重心の最大移動量に対する収束判定の閾値. データの広がり(全体平均への RMS 距離)に対する相対値
 *            (default: 1e-6)
 * @return クラスタリング結果 (clustering result)
 * @throws std::invalid_argument データが空、kが0、kがデータ数を超える、またはmax_iterが0の場合
 *         (if data is empty, k is 0, k exceeds number of data points, or max_iter is 0)
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument tol が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @note 割り当てが変わらなくなったとき(不動点. R の Lloyd 法と同じ), または重心の最大移動量がデータの広がりの
 *       tol 倍以下になったときに反復を止める(v0.8.0 から). それより前は tol が絶対値で, 1e-7 倍したデータは
 *       1 回の反復で止まり, 劣った分割を返していた.
 */
inline kmeans_result kmeans(
    const std::vector<std::vector<double>>& data,
    std::size_t k,
    std::size_t max_iter = 100,
    double tol = 1e-6)
{
    if (data.empty()) {
        throw std::invalid_argument("statcpp::kmeans: empty data");
    }
    if (k == 0) {
        throw std::invalid_argument("statcpp::kmeans: k must be positive");
    }
    if (k > data.size()) {
        throw std::invalid_argument("statcpp::kmeans: k exceeds number of data points");
    }
    // max_iter = 0 では割り当てが一度も行われず、ラベルが最寄りの重心にならなかった
    if (max_iter == 0) {
        throw std::invalid_argument("statcpp::kmeans: max_iter must be positive");
    }
    // R の kmeans と同じく、クラスタリングでは NaN をエラーにする(docs-ja/NAN_POLICY.md #12)
    detail::require_param_not_nan(tol, "kmeans", "tol");
    detail::require_no_nan_matrix(data, "kmeans");

    std::size_t n = data.size();
    std::size_t dim = data[0].size();

    // 収束はデータの広がり(全体平均への RMS 距離)に対して相対的に判定する.
    // 絶対許容差では, 1e-7 倍したデータが 1 回の反復で止まっていた(レビュー R57)
    std::vector<double> grand_mean(dim, 0.0);
    for (const auto& point : data) {
        for (std::size_t d = 0; d < dim; ++d) {
            grand_mean[d] += point[d] / static_cast<double>(n);
        }
    }
    double spread_sq = 0.0;
    for (const auto& point : data) {
        const double dist = euclidean_distance(point, grand_mean);
        spread_sq += dist * dist / static_cast<double>(n);
    }
    const double spread = std::sqrt(spread_sq);

    // K-means++ 初期化
    auto centroids = kmeans_plusplus_init(data, k);

    std::vector<std::size_t> labels(n);
    std::vector<std::size_t> previous_labels;
    std::size_t iter = 0;

    for (iter = 0; iter < max_iter; ++iter) {
        // 割り当てステップ
        for (std::size_t i = 0; i < n; ++i) {
            double min_dist = std::numeric_limits<double>::max();
            std::size_t best_cluster = 0;

            for (std::size_t c = 0; c < k; ++c) {
                double dist = euclidean_distance(data[i], centroids[c]);
                if (dist < min_dist) {
                    min_dist = dist;
                    best_cluster = c;
                }
            }
            labels[i] = best_cluster;
        }
        if (labels == previous_labels) {
        // 割り当てが変わらなければ, 重心は各クラスタの平均のままで不動点に達している
            iter++;
            break;
        }
        previous_labels = labels;

        // 更新ステップ
        std::vector<std::vector<double>> new_centroids(k, std::vector<double>(dim, 0.0));
        std::vector<std::size_t> cluster_sizes(k, 0);

        for (std::size_t i = 0; i < n; ++i) {
            std::size_t c = labels[i];
            cluster_sizes[c]++;
            for (std::size_t d = 0; d < dim; ++d) {
                new_centroids[c][d] += data[i][d];
            }
        }

        for (std::size_t c = 0; c < k; ++c) {
            if (cluster_sizes[c] > 0) {
                for (std::size_t d = 0; d < dim; ++d) {
                    new_centroids[c][d] /= static_cast<double>(cluster_sizes[c]);
                }
            } else {
                // 空クラスタ: 最もセントロイドから遠いデータ点で再初期化
                double max_dist = -1.0;
                std::size_t farthest = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    double dist = euclidean_distance(data[i], centroids[labels[i]]);
                    if (dist > max_dist) {
                        max_dist = dist;
                        farthest = i;
                    }
                }
                new_centroids[c] = data[farthest];
            }
        }

        // 収束判定
        double max_shift = 0.0;
        for (std::size_t c = 0; c < k; ++c) {
            double shift = euclidean_distance(centroids[c], new_centroids[c]);
            max_shift = std::max(max_shift, shift);
        }

        centroids = std::move(new_centroids);

        if (max_shift <= tol * spread) {
            iter++;
            break;
        }
    }

    // 慣性を計算
    double inertia = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double dist = euclidean_distance(data[i], centroids[labels[i]]);
        inertia += dist * dist;
    }

    return {labels, centroids, inertia, iter};
}

// ============================================================================
// Hierarchical Clustering
// ============================================================================

/**
 * @brief 連結法の種類 (Linkage types)
 */
enum class linkage_type {
    single,    ///< 最短距離法 (single linkage)
    complete,  ///< 最長距離法 (complete linkage)
    average,   ///< 群平均法 (average linkage)
    ward       ///< Ward 法 (Ward's method)
};

/**
 * @brief デンドログラムのノード (Dendrogram node)
 */
struct dendrogram_node {
    std::size_t left;      ///< 左子（クラスタまたはデータ点）(left child)
    std::size_t right;     ///< 右子 (right child)
    double distance;       ///< 結合距離 (merge distance)
    std::size_t count;     ///< クラスタ内のデータ点数 (number of data points in cluster)
};

/**
 * @brief 階層的クラスタリング (Hierarchical clustering)
 *
 * 階層的クラスタリングを実行し、デンドログラムを生成します。
 * Performs hierarchical clustering and generates a dendrogram.
 *
 * @param data データ点のベクトル (vector of data points)
 * @param linkage 連結法の種類 (linkage type, default: single)
 * @return デンドログラム (dendrogram)
 * @throws std::invalid_argument データが空の場合 (if data is empty)
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument 距離が有限でない場合. 無限大のデータや, 距離(Ward では 2 乗)がオーバーフローする
 *         ほど大きい座標. v0.8.0 より前は不正な樹形図を返した
 *
 * @note O(n³) の計算量を持ちます。大規模データには適していません。
 * Has O(n³) time complexity. Not suitable for large datasets.
 */
inline std::vector<dendrogram_node> hierarchical_clustering(
    const std::vector<std::vector<double>>& data,
    linkage_type linkage = linkage_type::single)
{
    if (data.empty()) {
        throw std::invalid_argument("statcpp::hierarchical_clustering: empty data");
    }
    // R の kmeans と同じく、クラスタリングでは NaN をエラーにする(docs-ja/NAN_POLICY.md #12)
    detail::require_no_nan_matrix(data, "hierarchical_clustering");

    std::size_t n = data.size();

    // 距離行列を計算
    std::vector<std::vector<double>> dist_matrix(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            double d = euclidean_distance(data[i], data[j]);
            dist_matrix[i][j] = d;
            dist_matrix[j][i] = d;
        }
    }

    // アクティブなクラスタ
    std::vector<bool> active(2 * n - 1, false);
    for (std::size_t i = 0; i < n; ++i) {
        active[i] = true;
    }

    // クラスタサイズ
    std::vector<std::size_t> cluster_size(2 * n - 1, 1);

    // デンドログラム
    std::vector<dendrogram_node> dendrogram;
    dendrogram.reserve(n - 1);

    // クラスタ間距離を拡張した行列
    // Ward法では二乗距離で管理し、その他では距離をそのまま管理する
    bool use_squared = (linkage == linkage_type::ward);
    std::vector<std::vector<double>> cluster_dist(2 * n - 1, std::vector<double>(2 * n - 1, std::numeric_limits<double>::max()));
    // 初期距離行列をコピー
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double d = dist_matrix[i][j];
            cluster_dist[i][j] = use_squared ? d * d : d;
        }
    }
    // 無限大のデータや, オーバーフローする距離(Ward で 2 乗したときも)では併合の順序が決まらない.
    // 下の探索で組が見つからず, クラスタ 0 を自分自身と併合していた
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if (!std::isfinite(cluster_dist[i][j])) {
                throw std::invalid_argument("statcpp::hierarchical_clustering: distances must be finite");
            }
        }
    }

    for (std::size_t step = 0; step < n - 1; ++step) {
        // 最も近いペアを見つける
        double min_dist = std::numeric_limits<double>::max();
        std::size_t min_i = 0, min_j = 0;

        for (std::size_t i = 0; i < n + step; ++i) {
            if (!active[i]) continue;
            for (std::size_t j = i + 1; j < n + step; ++j) {
                if (!active[j]) continue;
                if (cluster_dist[i][j] < min_dist) {
                    min_dist = cluster_dist[i][j];
                    min_i = i;
                    min_j = j;
                }
            }
        }

        // 有限の組が残っていない(Ward の更新がオーバーフローした). クラスタ 0 を自分自身と併合してしまう
        if (min_i == min_j) {
            throw std::invalid_argument("statcpp::hierarchical_clustering: distances must be finite");
        }

        // 新しいクラスタを作成
        std::size_t new_cluster = n + step;
        active[min_i] = false;
        active[min_j] = false;
        active[new_cluster] = true;

        cluster_size[new_cluster] = cluster_size[min_i] + cluster_size[min_j];

        // デンドログラムにはユークリッド距離を格納（Ward法の場合は平方根を取る）
        double dendro_dist = use_squared ? std::sqrt(min_dist) : min_dist;
        dendrogram.push_back({min_i, min_j, dendro_dist, cluster_size[new_cluster]});

        // 新しいクラスタと他のクラスタ間の距離を更新
        for (std::size_t k = 0; k < new_cluster; ++k) {
            if (!active[k]) continue;

            double new_dist;
            switch (linkage) {
                case linkage_type::single:
                    new_dist = std::min(cluster_dist[min_i][k], cluster_dist[min_j][k]);
                    break;
                case linkage_type::complete:
                    new_dist = std::max(cluster_dist[min_i][k], cluster_dist[min_j][k]);
                    break;
                case linkage_type::average:
                    new_dist = (cluster_size[min_i] * cluster_dist[min_i][k] +
                               cluster_size[min_j] * cluster_dist[min_j][k]) /
                              static_cast<double>(cluster_size[min_i] + cluster_size[min_j]);
                    break;
                case linkage_type::ward: {
                    // Ward法のLance-Williams漸化式（二乗距離に対して適用）
                    double ni = static_cast<double>(cluster_size[min_i]);
                    double nj = static_cast<double>(cluster_size[min_j]);
                    double nk = static_cast<double>(cluster_size[k]);
                    double nijk = ni + nj + nk;
                    new_dist = ((ni + nk) * cluster_dist[min_i][k] +
                                (nj + nk) * cluster_dist[min_j][k] -
                                nk * min_dist) / nijk;
                    break;
                }
            }

            cluster_dist[new_cluster][k] = new_dist;
            cluster_dist[k][new_cluster] = new_dist;
        }
    }

    return dendrogram;
}

/**
 * @brief デンドログラムから k 個のクラスタを抽出 (Extract k clusters from dendrogram)
 *
 * デンドログラムを切断して k 個のクラスタを抽出します。
 * Cuts the dendrogram to extract k clusters.
 *
 * @param dendrogram デンドログラム (dendrogram)
 * @param n_data データ点の数 (number of data points)
 * @param k クラスタ数 (number of clusters)
 * @return クラスタラベル (cluster labels)
 * @throws std::invalid_argument k が無効な場合 (if k is invalid)
 * @throws std::invalid_argument デンドログラムのマージが n_data - k 回より少ない場合、
 *         またはマージがまだ存在しないクラスタを参照している場合
 */
inline std::vector<std::size_t> cut_dendrogram(
    const std::vector<dendrogram_node>& dendrogram,
    std::size_t n_data,
    std::size_t k)
{
    if (k == 0 || k > n_data) {
        throw std::invalid_argument("statcpp::cut_dendrogram: invalid k");
    }

    std::vector<std::size_t> labels(n_data);
    std::iota(labels.begin(), labels.end(), 0);

    if (k == n_data) {
        return labels;
    }

    // n_data - k 回のマージまで適用
    std::size_t n_merges = n_data - k;

    // デンドログラムは呼び出し側から渡されるので、添字に使う前に検査する: i 番目のマージは
    // クラスタ n_data + i を作り、その時点で存在するクラスタだけを結合できる
    // (hierarchical_clustering() が生成するとおり)。それ以外の添字は範囲外を読んでいた
    if (dendrogram.size() < n_merges) {
        throw std::invalid_argument("statcpp::cut_dendrogram: dendrogram has too few merges");
    }
    for (std::size_t i = 0; i < n_merges; ++i) {
        if (dendrogram[i].left >= n_data + i || dendrogram[i].right >= n_data + i) {
            throw std::invalid_argument("statcpp::cut_dendrogram: invalid cluster index in dendrogram");
        }
    }

    std::vector<std::size_t> cluster_map(2 * n_data - 1);
    std::iota(cluster_map.begin(), cluster_map.end(), 0);

    for (std::size_t i = 0; i < n_merges; ++i) {
        const auto& node = dendrogram[i];
        std::size_t new_cluster = n_data + i;

        // マージされるクラスタを同じラベルに
        std::size_t left_label = cluster_map[node.left];
        std::size_t right_label = cluster_map[node.right];

        for (std::size_t j = 0; j < 2 * n_data - 1; ++j) {
            if (cluster_map[j] == right_label) {
                cluster_map[j] = left_label;
            }
        }
        cluster_map[new_cluster] = left_label;
    }

    // ラベルを 0 から k-1 に正規化
    for (std::size_t i = 0; i < n_data; ++i) {
        labels[i] = cluster_map[i];
    }

    // ラベルを連続した整数に変換
    std::map<std::size_t, std::size_t> label_map;
    std::size_t next_label = 0;
    for (std::size_t i = 0; i < n_data; ++i) {
        if (label_map.find(labels[i]) == label_map.end()) {
            label_map[labels[i]] = next_label++;
        }
        labels[i] = label_map[labels[i]];
    }

    return labels;
}

// ============================================================================
// Silhouette Score
// ============================================================================

/**
 * @brief シルエットスコアを計算 (Calculate silhouette score)
 *
 * クラスタリングの品質を評価するシルエットスコアを計算します。
 * Calculates the silhouette score to evaluate clustering quality.
 *
 * @param data データ点のベクトル (vector of data points)
 * @param labels クラスタラベル (cluster labels)
 * @return シルエットスコア (-1〜1、1に近いほど良好) (silhouette score, -1 to 1, closer to 1 is better)
 * @throws std::invalid_argument データが空、またはサイズが一致しない場合
 *         (if data is empty or sizes don't match)
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument 異なるラベルが 2 種類未満の場合(スコアが定まらない. R の cluster::silhouette は NA).
 *         v0.8.0 より前は 0 を, 全ラベルが 1 なら 1 を返していた
 *
 * @note ラベルは連番でなくてよい. クラスタは異なるラベル値で決まる(v0.8.0 から).
 * @note スコアの解釈：0.7-1.0: 強い構造、0.5-0.7: 妥当な構造、0.25-0.5: 弱い構造、< 0.25: 構造なし
 * Score interpretation: 0.7-1.0: strong structure, 0.5-0.7: reasonable structure,
 * 0.25-0.5: weak structure, < 0.25: no substantial structure
 */
inline double silhouette_score(
    const std::vector<std::vector<double>>& data,
    const std::vector<std::size_t>& labels)
{
    if (data.empty()) {
        throw std::invalid_argument("statcpp::silhouette_score: empty data");
    }
    if (data.size() != labels.size()) {
        throw std::invalid_argument("statcpp::silhouette_score: data and labels size mismatch");
    }
    // R の kmeans と同じく、クラスタリングでは NaN をエラーにする(docs-ja/NAN_POLICY.md #12)
    detail::require_no_nan_matrix(data, "silhouette_score");

    std::size_t n = data.size();

    // ラベルを詰める. k は最大ラベル + 1 ではなく異なるラベルの数. 全点が 1 つのクラスタなら
    // シルエットは定まらない(R は NA). pearson_correlation の定数変数と同じく, 1(全ラベルが 1)や
    // 0(全ラベルが 0)を返さずに例外とする
    std::map<std::size_t, std::size_t> index_of;
    for (std::size_t label : labels) {
        index_of.emplace(label, index_of.size());
    }
    const std::size_t k = index_of.size();
    if (k < 2) {
        throw std::invalid_argument("statcpp::silhouette_score: need at least 2 clusters");
    }
    std::vector<std::size_t> cluster(n);
    std::vector<std::size_t> cluster_size(k, 0);
    for (std::size_t i = 0; i < n; ++i) {
        cluster[i] = index_of[labels[i]];
        ++cluster_size[cluster[i]];
    }

    double total_silhouette = 0.0;
    std::vector<double> distance_sum(k);

    for (std::size_t i = 0; i < n; ++i) {
        // 1 回の走査で各クラスタへの距離の和を求める. 全体で O(n^2 + n k)
        std::fill(distance_sum.begin(), distance_sum.end(), 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            if (j != i) {
                distance_sum[cluster[j]] += euclidean_distance(data[i], data[j]);
            }
        }

        // a(i): 同じクラスタ内の平均距離
        const std::size_t own = cluster[i];
        const std::size_t same_cluster_count = cluster_size[own] - 1;
        const double a = same_cluster_count > 0 ? distance_sum[own] / static_cast<double>(same_cluster_count) : 0.0;

        // b(i): 最も近い他クラスタへの平均距離
        double b = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < k; ++c) {
            if (c != own) {
                b = std::min(b, distance_sum[c] / static_cast<double>(cluster_size[c]));
            }
        }

        // シルエット値
        double s = 0.0;
        // a = b = 0(異なるクラスタに同一点がある場合)は、R の cluster::silhouette と同じく 0 とする
        const double denom = std::max(a, b);
        if (same_cluster_count > 0 && denom > 0.0) {
            s = (b - a) / denom;
        }
        total_silhouette += s;
    }

    return total_silhouette / static_cast<double>(n);
}

} // namespace statcpp
