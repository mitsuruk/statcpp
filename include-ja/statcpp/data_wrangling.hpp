/**
 * @file data_wrangling.hpp
 * @brief データラングリング（データ整形・変換）機能
 *
 * 欠損値処理、フィルタリング、変換、グループ化、集約、サンプリング、
 * ローリング集計、カテゴリカルエンコーディングなどの機能を提供します。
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
 * @brief NAを表す定数（NaN）
 */
inline constexpr double NA = std::numeric_limits<double>::quiet_NaN();

/**
 * @brief 値がNAかどうかを判定
 * @param x 判定する値
 * @return NAの場合true、それ以外false
 */
inline bool is_na(double x) {
    return std::isnan(x);
}

/**
 * @brief NAを含む行を削除
 * @tparam T データ型
 * @param data 2次元データ
 * @return NAを含まない行のみのデータ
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
 * @brief 1次元ベクトルからNAを削除
 * @tparam T データ型
 * @param data 1次元データ
 * @return NAを含まないデータ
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
 * @brief NAを指定値で埋める
 * @tparam T データ型
 * @param data データベクトル
 * @param fill_value 埋める値
 * @return NAが埋められたデータ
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
 * @brief NAを平均値で埋める
 * @param data データベクトル
 * @return NAが平均値で埋められたデータ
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
        return data;  // すべてNAの場合はそのまま返す
    }

    double m = mean(non_na.begin(), non_na.end());
    return fillna(data, m);
}

/**
 * @brief NAを中央値で埋める
 * @param data データベクトル
 * @return NAが中央値で埋められたデータ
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

    // median() はソート済みのデータを前提とする(docs-ja/NAN_POLICY.md: 未ソートで誤った値で埋めていた)
    std::sort(non_na.begin(), non_na.end());
    double med = median(non_na.begin(), non_na.end());
    return fillna(data, med);
}

/**
 * @brief NAを前方向の値で埋める (forward fill)
 * @param data データベクトル
 * @return NAが前方向の値で埋められたデータ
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
 * @brief NAを後方向の値で埋める (backward fill)
 * @param data データベクトル
 * @return NAが後方向の値で埋められたデータ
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
 * @brief NAを線形補間で埋める
 * @param data データベクトル
 * @return NAが線形補間で埋められたデータ
 */
inline std::vector<double> fillna_interpolate(const std::vector<double>& data)
{
    std::vector<double> result = data;
    std::size_t n = result.size();

    for (std::size_t i = 0; i < n; ++i) {
        if (std::isnan(result[i])) {
            // 前後の有効な値を探す
            std::size_t prev_idx = i;
            std::size_t next_idx = i;

            // 前方向
            while (prev_idx > 0 && std::isnan(result[prev_idx])) {
                --prev_idx;
            }
            if (std::isnan(result[prev_idx])) {
                continue;  // 前方に有効な値がない
            }

            // 後方向
            while (next_idx < n - 1 && std::isnan(result[next_idx])) {
                ++next_idx;
            }
            if (std::isnan(result[next_idx])) {
                continue;  // 後方に有効な値がない
            }

            // 線形補間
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
 * @brief 条件に合致する要素をフィルタリング
 * @tparam T データ型
 * @tparam Predicate 述語型
 * @param data データベクトル
 * @param pred 述語関数
 * @return 条件を満たす要素のみのベクトル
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
 * @brief 条件に合致する行をフィルタリング（2次元）
 * @tparam T データ型
 * @tparam Predicate 述語型
 * @param data 2次元データ
 * @param pred 述語関数
 * @return 条件を満たす行のみのデータ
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
 * @brief 範囲内の値をフィルタリング
 * @tparam T データ型
 * @param data データベクトル
 * @param min_val 最小値
 * @param max_val 最大値
 * @return 範囲内の値のみのベクトル
 * @throws std::invalid_argument min_val か max_val が NaN の場合。NaN のデータは比較により除かれる(docs-ja/NAN_POLICY.md)
 */
template <typename T>
std::vector<T> filter_range(const std::vector<T>& data, T min_val, T max_val)
{
    // NaN の境界はエラーにする(docs-ja/NAN_POLICY.md #9)。NaN のデータは比較により除かれる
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
 * @brief 対数変換（自然対数）
 * @param data データベクトル
 * @return 対数変換されたデータ（0以下の値はNA）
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
 * @brief 対数変換（log1p: log(1 + x)）
 * @param data データベクトル
 * @return log1p変換されたデータ（-1未満の値はNA）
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
 * @brief 平方根変換
 * @param data データベクトル
 * @return 平方根変換されたデータ（負の値はNA）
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
 * @brief Box-Cox変換
 *
 * lambda = 0 の場合は対数変換
 *
 * @param data データベクトル
 * @param lambda 変換パラメータ
 * @return Box-Cox変換されたデータ（0以下の値はNA）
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
 * @brief 順位変換
 *
 * タイの場合は平均順位を使用
 *
 * @param data データベクトル
 * @return 順位のベクトル
 *
 * @note R の rank(na.last = "keep") と同じく、NaN の順位は NaN のままにする(docs-ja/NAN_POLICY.md)。
 */
inline std::vector<double> rank_transform(const std::vector<double>& data)
{
    std::size_t n = data.size();
    if (n == 0) {
        return {};
    }

    // NaN でないインデックスを抽出
    std::vector<std::size_t> valid_indices;
    valid_indices.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isnan(data[i])) {
            valid_indices.push_back(i);
        }
    }

    // 結果ベクトルを NaN で初期化
    std::vector<double> ranks(n, std::numeric_limits<double>::quiet_NaN());

    if (valid_indices.empty()) {
        return ranks;
    }

    // NaN でない要素のインデックスを値でソート
    std::sort(valid_indices.begin(), valid_indices.end(),
              [&data](std::size_t a, std::size_t b) { return data[a] < data[b]; });

    // 順位を割り当て（タイの場合は平均順位）
    std::size_t i = 0;
    std::size_t valid_n = valid_indices.size();
    while (i < valid_n) {
        std::size_t j = i;
        // 同じ値を持つ要素を見つける
        while (j < valid_n && data[valid_indices[j]] == data[valid_indices[i]]) {
            ++j;
        }
        // 平均順位を計算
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
 * @brief グループ化結果
 * @tparam K キーの型
 * @tparam V 値の型
 */
template <typename K, typename V>
struct group_result {
    std::map<K, std::vector<V>> groups;  ///< グループごとの値
};

/**
 * @brief グループごとの集約結果
 * @tparam K キーの型
 */
template <typename K>
struct aggregation_result {
    std::vector<K> keys;            ///< キーのベクトル
    std::vector<double> values;     ///< 集約された値のベクトル
};

/**
 * @brief グループ化
 * @tparam K キーの型
 * @tparam V 値の型
 * @param keys キーのベクトル
 * @param values 値のベクトル
 * @return グループ化結果
 *
 * @note R の split() と同じく、キーが NaN の行は除く(docs-ja/NAN_POLICY.md)。
 */
template <typename K, typename V>
group_result<K, V> group_by(const std::vector<K>& keys, const std::vector<V>& values)
{
    if (keys.size() != values.size()) {
        throw std::invalid_argument("statcpp::group_by: keys and values must have same size");
    }

    group_result<K, V> result;
    for (std::size_t i = 0; i < keys.size(); ++i) {
        // R の split や tapply と同じく、キーが NaN の行は除く。NaN のキーは std::map の
        // 順序も壊す(docs-ja/NAN_POLICY.md)
        if (detail::is_nan_value(keys[i])) {
            continue;
        }
        result.groups[keys[i]].push_back(values[i]);
    }
    return result;
}

/**
 * @brief グループごとの平均
 * @tparam K キーの型
 * @param keys キーのベクトル
 * @param values 値のベクトル
 * @return グループごとの平均値
 *
 * @note R の tapply() と同じく、キーが NaN の行は除く(docs-ja/NAN_POLICY.md)。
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
 * @brief グループごとの合計
 * @tparam K キーの型
 * @param keys キーのベクトル
 * @param values 値のベクトル
 * @return グループごとの合計値
 *
 * @note R の tapply() と同じく、キーが NaN の行は除く(docs-ja/NAN_POLICY.md)。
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
 * @brief グループごとのカウント
 * @tparam K キーの型
 * @param keys キーのベクトル
 * @param values 値のベクトル
 * @return グループごとの要素数
 *
 * @note R の tapply() と同じく、キーが NaN の行は除く(docs-ja/NAN_POLICY.md)。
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
 * @brief ソートされたベクトルを返す（昇順）
 * @tparam T データ型
 * @param data データベクトル
 * @param ascending trueで昇順、falseで降順
 * @return ソートされたベクトル
 *
 * @note R の sort() と同じく、NaN を除去する(docs-ja/NAN_POLICY.md)。
 */
template <typename T>
std::vector<T> sort_values(const std::vector<T>& data, bool ascending = true)
{
    // R の sort と同じく NaN は除く。NaN は std::sort も壊す(docs-ja/NAN_POLICY.md)
    std::vector<T> result = detail::drop_nan(data.begin(), data.end());
    if (ascending) {
        std::sort(result.begin(), result.end());
    } else {
        std::sort(result.begin(), result.end(), std::greater<T>());
    }
    return result;
}

/**
 * @brief ソートされた順序のインデックスを返す
 * @tparam T データ型
 * @param data データベクトル
 * @param ascending trueで昇順、falseで降順
 * @return ソート順のインデックス
 *
 * @note R の order() と同じく、NaN を元の順序のまま末尾に置く(docs-ja/NAN_POLICY.md)。
 * @note 同値は昇順・降順のどちらでも元の順序を保つ(R の order() と order(decreasing = TRUE) と同じ.
 *       v0.8.0 から. それより前は同値の順序が未規定だった).
 */
template <typename T>
std::vector<std::size_t> argsort(const std::vector<T>& data, bool ascending = true)
{
    std::vector<std::size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);

    // R の order(na.last = TRUE) と同じく、NaN は元の順序のまま末尾に置く。NaN を添字で
    // 順序付けることで、比較が strict weak ordering を保つ(docs-ja/NAN_POLICY.md)
    auto before = [&data, ascending](std::size_t i, std::size_t j) {
        const bool i_nan = detail::is_nan_value(data[i]);
        const bool j_nan = detail::is_nan_value(data[j]);
        if (i_nan || j_nan) {
            return (i_nan && j_nan) ? i < j : !i_nan;
        }
        return ascending ? data[i] < data[j] : data[i] > data[j];
    };
    // 安定ソートで同値を元の順序に保つ(R の order() と同じ)
    std::stable_sort(indices.begin(), indices.end(), before);
    return indices;
}

// ============================================================================
// Sampling
// ============================================================================

/**
 * @brief ランダムサンプリング（復元抽出）
 * @tparam T データ型
 * @param data データベクトル
 * @param n サンプル数
 * @return サンプリングされたデータ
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
 * @brief ランダムサンプリング（非復元抽出）
 * @tparam T データ型
 * @param data データベクトル
 * @param n サンプル数
 * @return サンプリングされたデータ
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

    // Fisher-Yates shuffle の最初の n 回だけ実行
    for (std::size_t i = 0; i < n; ++i) {
        std::uniform_int_distribution<std::size_t> dist(i, pool.size() - 1);
        std::swap(pool[i], pool[dist(rng)]);
    }

    return std::vector<T>(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(n));
}

/**
 * @brief 層化サンプリング
 * @tparam K 層の型
 * @tparam V データ型
 * @param strata 層のベクトル
 * @param data データベクトル
 * @param sample_ratio サンプリング比率
 * @return 層化サンプリングされたデータ
 * @throws std::invalid_argument 層のキーが NaN を含む場合、または sample_ratio が NaN の場合(docs-ja/NAN_POLICY.md)
 *
 * @note データ中の NaN は他の値と同じく抽出の対象になる(docs-ja/NAN_POLICY.md)。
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
        // NaN のキーでは層を作れない。NaN のデータ値は他の値と同様に抽出する(docs-ja/NAN_POLICY.md)
        throw std::invalid_argument("statcpp::stratified_sample: strata contains NaN");
    }
    if (sample_ratio <= 0.0 || sample_ratio > 1.0) {
        throw std::invalid_argument("statcpp::stratified_sample: sample_ratio must be in (0, 1]");
    }

    // 層ごとにグループ化
    auto groups = group_by(strata, data);

    std::vector<V> result;
    auto& rng = get_random_engine();

    for (auto& pair : groups.groups) {
        std::size_t n = static_cast<std::size_t>(std::ceil(pair.second.size() * sample_ratio));
        n = std::min(n, pair.second.size());

        // シャッフルして最初のn個を取得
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
 * @brief 重複を削除
 * @tparam T データ型
 * @param data データベクトル
 * @return 重複が削除されたデータ
 *
 * @note R の unique() と同じく、NaN 同士は等しいとみなす(docs-ja/NAN_POLICY.md)。
 */
template <typename T>
std::vector<T> drop_duplicates(const std::vector<T>& data)
{
    std::vector<T> result;
    std::unordered_set<T> seen;
    bool seen_nan = false;  // NaN != NaN のため、集合は既に入れた NaN を見つけられない

    for (const auto& val : data) {
        // R の unique と同じく、NaN 同士は等しいとみなす(docs-ja/NAN_POLICY.md)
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
 * @brief 重複をカウント
 * @tparam T データ型
 * @param data データベクトル
 * @return 値とその出現回数のマップ
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 */
template <typename T>
std::map<T, std::size_t> value_counts(const std::vector<T>& data)
{
    // 度数表は NaN をキーにできない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_no_nan(data.begin(), data.end(), "value_counts");
    std::map<T, std::size_t> counts;
    for (const auto& val : data) {
        ++counts[val];
    }
    return counts;
}

/**
 * @brief 重複している値を取得
 * @tparam T データ型
 * @param data データベクトル
 * @return 重複している値のベクトル
 *
 * @note R の duplicated() と同じく、NaN 同士は等しいとみなす(docs-ja/NAN_POLICY.md)。
 */
template <typename T>
std::vector<T> get_duplicates(const std::vector<T>& data)
{
    std::unordered_map<T, std::size_t> counts;
    std::size_t nan_count = 0;  // R の duplicated と同じく、NaN 同士は等しいとみなす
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
 * @brief NaN と無限大を和に入れずに保持する, 移動窓の累積和
 *
 * NaN, +Inf, -Inf は加算せずに個数で数える. このため窓から出る値が Inf - Inf = NaN を引き,
 * 以後の窓をすべて壊すことがない. 窓の和は, NaN か両方の無限大を含めば NaN, 一方の無限大だけなら
 * +Inf または -Inf, それ以外は有限値の和になる(各窓を直接合計した値と同じ).
 */
class rolling_window_sum {
public:
    /// @brief 窓に入る値を加える
    void add(double v) { update(v, 1); }
    /// @brief 窓から出る値を除く
    void remove(double v) { update(v, -1); }
    /// @brief 現在の窓の値の和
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

    double sum_ = 0.0;               ///< 窓内の有限値の和
    long long nan_count_ = 0;        ///< 窓内の NaN の個数
    long long pos_inf_count_ = 0;    ///< 窓内の +Inf の個数
    long long neg_inf_count_ = 0;    ///< 窓内の -Inf の個数
};

}  // namespace detail

// ============================================================================
// Rolling Aggregations
// ============================================================================

/**
 * @brief 移動平均
 * @param data データベクトル
 * @param window ウィンドウサイズ
 * @return 移動平均のベクトル
 * @note NaN を含む窓は NaN. 無限大は, それを含む窓だけを +Inf か -Inf にする(両方を含む窓は NaN).
 *       窓ごとに評価する zoo::rollapply と同じ(v0.8.0 から). zoo::rollmean は累積和の差で計算するため,
 *       両方の無限大が現れた後はすべて NaN になる.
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
 * @brief 移動標準偏差
 * @param data データベクトル
 * @param window ウィンドウサイズ
 * @return 移動標準偏差のベクトル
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
 * @brief 移動最小値
 * @param data データベクトル
 * @param window ウィンドウサイズ
 * @return 移動最小値のベクトル
 *
 * @note NaN を含む窓は、NaN の位置によらず NaN になる(docs-ja/NAN_POLICY.md)。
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
        // 窓が NaN を含めば、位置によらず NaN にする(docs-ja/NAN_POLICY.md)
        result.push_back(detail::has_nan(start, end) ? NA : *std::min_element(start, end));
    }
    return result;
}

/**
 * @brief 移動最大値
 * @param data データベクトル
 * @param window ウィンドウサイズ
 * @return 移動最大値のベクトル
 *
 * @note NaN を含む窓は、NaN の位置によらず NaN になる(docs-ja/NAN_POLICY.md)。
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
        // 窓が NaN を含めば、位置によらず NaN にする(docs-ja/NAN_POLICY.md)
        result.push_back(detail::has_nan(start, end) ? NA : *std::max_element(start, end));
    }
    return result;
}

/**
 * @brief 移動合計
 * @param data データベクトル
 * @param window ウィンドウサイズ
 * @return 移動合計のベクトル
 * @note NaN を含む窓は NaN. 無限大は, それを含む窓だけを +Inf か -Inf にする(両方を含む窓は NaN).
 *       窓ごとに評価する zoo::rollapply と同じ(v0.8.0 から). zoo::rollsum は累積和の差で計算するため,
 *       両方の無限大が現れた後はすべて NaN になる.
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
 * @brief ラベルエンコーディング結果
 * @tparam T データ型
 */
template <typename T>
struct label_encoding_result {
    std::vector<std::size_t> encoded;   ///< エンコードされた値
    std::map<T, std::size_t> mapping;   ///< 元の値からエンコード値へのマッピング
    std::vector<T> classes;             ///< クラスのリスト
};

/**
 * @brief ラベルエンコーディング
 * @tparam T データ型
 * @param data データベクトル
 * @return ラベルエンコーディング結果
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 */
template <typename T>
label_encoding_result<T> label_encode(const std::vector<T>& data)
{
    // クラスの符号では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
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
 * @brief ワンホットエンコーディング
 * @tparam T データ型
 * @param data データベクトル
 * @return ワンホットエンコードされた2次元ベクトル
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 */
template <typename T>
std::vector<std::vector<double>> one_hot_encode(const std::vector<T>& data)
{
    // クラスの指示変数では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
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
 * @brief ビニング（等幅）
 *
 * [min, max] を n_bins 個の等幅区間に分け, 各値の 0 始まりのビン番号を返す.
 *
 * @note ビンは左閉じ [a, b) で, 最大値は最後のビンに入る. R の cut(x, n_bins) は右閉じ (a, b] で,
 *       範囲も 0.1% 広げるため, 内側の境界上の値はここでは上のビン, R では下のビンに入る. R で最も近い呼び出しは
 *       区切り seq(min, max, length.out = n_bins + 1) に対する cut(x, n_bins, right = FALSE, include.lowest = TRUE).
 * @param data データベクトル
 * @param n_bins ビン数
 * @return ビン番号のベクトル
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument n_bins が 0 の場合
 * @throws std::invalid_argument データが +Inf または -Inf を含む場合(R の cut() と同じ)
 */
inline std::vector<std::size_t> bin_equal_width(const std::vector<double>& data, std::size_t n_bins)
{
    if (n_bins == 0) {
        throw std::invalid_argument("statcpp::bin_equal_width: n_bins must be > 0");
    }
    if (data.empty()) {
        return {};
    }

    // ビン番号では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_no_nan(data.begin(), data.end(), "bin_equal_width");

    double min_val = *std::min_element(data.begin(), data.end());
    double max_val = *std::max_element(data.begin(), data.end());

    // 範囲が無限なら等幅ビンは作れない。R の cut() もエラーになる
    if (!std::isfinite(min_val) || !std::isfinite(max_val)) {
        throw std::invalid_argument("statcpp::bin_equal_width: data contains infinite values");
    }

    if (min_val == max_val) {
        return std::vector<std::size_t>(data.size(), 0);
    }

    const double n_bins_d = static_cast<double>(n_bins);
    // 有限のデータでも max - min はあふれうる(例: -1e308 と 1e308)。その場合
    // (val - min) / width = inf / inf = NaN になっていた。そのような範囲は半分にした値で計算し、
    // それ以外の範囲は元の式のままにするので、ビン番号は変わらない。
    const bool range_overflows = !std::isfinite(max_val - min_val);
    const double bin_width = range_overflows ? (max_val / 2.0 - min_val / 2.0) / n_bins_d
                                             : (max_val - min_val) / n_bins_d;

    std::vector<std::size_t> result;
    result.reserve(data.size());

    for (double val : data) {
        const double offset = range_overflows ? (val / 2.0 - min_val / 2.0) : (val - min_val);
        const double position = offset / bin_width;
        // 変換の前に上限で丸める: n_bins が巨大だと位置が 2^64 に達し、std::size_t に
        // 収まらない(未定義動作)
        std::size_t bin = n_bins - 1;
        if (position < n_bins_d) {
            bin = std::min(static_cast<std::size_t>(position), n_bins - 1);
        }
        result.push_back(bin);
    }
    return result;
}

/**
 * @brief ビニング（等頻度）
 * @param data データベクトル
 * @param n_bins ビン数
 * @return ビン番号のベクトル
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @note 順位 i の要素(同値は元の順序. argsort() と同じ)をビン floor(i * n_bins / n) に入れるため、ビンの度数の
 *       差は高々 1 になる(v0.8.0 から)。R の cut(rank(x, ties.method = "first"), n_bins) も度数を
 *       そろえるが、度数の多いビンの位置が異なることがある。
 */
inline std::vector<std::size_t> bin_equal_freq(const std::vector<double>& data, std::size_t n_bins)
{
    if (n_bins == 0) {
        throw std::invalid_argument("statcpp::bin_equal_freq: n_bins must be > 0");
    }
    if (data.empty()) {
        return {};
    }

    // ソートされたインデックスを取得
    // ビン番号では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_no_nan(data.begin(), data.end(), "bin_equal_freq");
    auto sorted_idx = argsort(data);
    std::size_t n = data.size();
    // 順位 i の要素はビン floor(i * n_bins / n) に入れるので、ビンの度数の差は高々 1 になる。
    // 以前の規則 i / ceil(n / n_bins) は不足分をすべて末尾のビンに寄せ、空のビンが生じた
    //（n = 9、4 ビンで 3 3 3 0。レビュー R36）。i * n_bins があふれないよう商を逐次求める。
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
 * @brief データ検証結果
 */
struct validation_result {
    bool is_valid = true;                           ///< データが有効かどうか
    std::size_t n_missing = 0;                      ///< 欠損値の数
    std::size_t n_infinite = 0;                     ///< 無限大の数
    std::size_t n_negative = 0;                     ///< 負の値の数
    std::vector<std::size_t> missing_indices;       ///< 欠損値のインデックス
    std::vector<std::size_t> infinite_indices;      ///< 無限大のインデックス
    std::vector<std::size_t> negative_indices;      ///< 負の値のインデックス
};

/**
 * @brief データ検証
 * @param data データベクトル
 * @param allow_missing 欠損値を許可するか
 * @param allow_infinite 無限大を許可するか
 * @param allow_negative 負の値を許可するか
 * @return 検証結果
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
 * @brief 範囲検証
 * @param data データベクトル
 * @param min_val 最小値
 * @param max_val 最大値
 * @return すべての値が範囲内の場合true
 * @throws std::invalid_argument max_val、min_val が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 */
inline bool validate_range(const std::vector<double>& data,
                          double min_val = -std::numeric_limits<double>::infinity(),
                          double max_val = std::numeric_limits<double>::infinity())
{
    // NaN の境界はエラーにする(docs-ja/NAN_POLICY.md #9)
    detail::require_param_not_nan(min_val, "validate_range", "min_val");
    detail::require_param_not_nan(max_val, "validate_range", "max_val");
    for (double val : data) {
        if (std::isnan(val)) {
            continue;  // NAは範囲外とみなさない
        }
        if (val < min_val || val > max_val) {
            return false;
        }
    }
    return true;
}

}  // namespace statcpp
