/**
 * @file discrete_distributions.hpp
 * @brief 離散確率分布関数
 *
 * このファイルは離散確率分布（二項分布、ポアソン分布、幾何分布など）の
 * 確率質量関数（PMF）、累積分布関数（CDF）、分位関数、乱数生成を提供します。
 */

#pragma once

#include "statcpp/special_functions.hpp"
#include "statcpp/random_engine.hpp"
#include "statcpp/nan_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

namespace statcpp {

namespace detail {

/**
 * @brief 離散分布の分位点の探索に使う確率
 *
 * CDF は厳密な段差よりわずかに小さくなる(binomial_cdf(3, 7, 0.5) は 0.49999999999999867)ため、
 * 厳密な確率と比べると次の値を返していた。Bin(7, 0.5) の中央値が 3 ではなく 4 だった（レビュー R33）。
 * 確率を 1024 eps min(prob, 1 - prob) だけ下げる。R の qbinom() の左連続のための fuzz と同じ考え方だが、
 * binomial_cdf() が相対で約 300 eps ずれることがあるため幅を広げた。min(prob, 1 - prob) に比例させ、
 * 下側の裾では相対的な幅を保ち、1 に近い上側の分位点を飲み込まないようにする。段差から fuzz 以内だけ
 * 上の確率は、その段差の値を返す。
 *
 * @param prob (0, 1) の確率
 * @return prob - 1024 eps min(prob, 1 - prob)。0.5 を超える場合はさらに 4 eps 引く
 */
inline double discrete_quantile_target(double prob)
{
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    // 0.5 を超える側では 1 - Q の形の CDF に数 eps の絶対的な丸め誤差も加わる
    const double absolute = prob > 0.5 ? 4.0 * kEps : 0.0;
    return prob - 1024.0 * kEps * std::min(prob, 1.0 - prob) - absolute;
}

} // namespace detail

// ============================================================================
// Helper: Log factorial and binomial coefficient
// ============================================================================

/**
 * @brief 対数階乗の計算
 *
 * @param n 非負整数
 * @return log(n!)の値
 */
inline double log_factorial(std::uint64_t n)
{
    if (n <= 1) return 0.0;
    return lgamma(static_cast<double>(n + 1));
}

/**
 * @brief 対数二項係数の計算
 *
 * log(C(n, k)) = log(n! / (k! * (n-k)!)) を計算します。
 *
 * @param n 全体の要素数
 * @param k 選択する要素数
 * @return log(C(n, k))の値
 */
inline double log_binomial_coef(std::uint64_t n, std::uint64_t k)
{
    if (k > n) return -std::numeric_limits<double>::infinity();
    if (k == 0 || k == n) return 0.0;
    return log_factorial(n) - log_factorial(k) - log_factorial(n - k);
}

/**
 * @brief 二項係数の計算
 *
 * C(n, k) = n! / (k! * (n-k)!) を計算します。
 *
 * @param n 全体の要素数
 * @param k 選択する要素数
 * @return C(n, k)の値
 * @note R と同じく, 引数が NaN なら NaN を返す(docs-ja/NAN_POLICY.md).
 */
inline double binomial_coef(std::uint64_t n, std::uint64_t k)
{
    if (k > n) return 0.0;
    return std::exp(log_binomial_coef(n, k));
}

// ============================================================================
// Binomial Distribution
// ============================================================================

/**
 * @brief 二項分布の確率質量関数（PMF）
 *
 * P(X = k) = C(n, k) * p^k * (1-p)^(n-k)
 *
 * @param k 成功回数
 * @param n 試行回数
 * @param p 各試行の成功確率
 * @return 確率 P(X = k)
 * @throw std::invalid_argument pが[0, 1]の範囲外の場合
 * @note R と同じく, 引数が NaN なら NaN を返す(docs-ja/NAN_POLICY.md).
 */
inline double binomial_pmf(std::uint64_t k, std::uint64_t n, double p)
{
    // R と同じく, 近道(台の外の x, p = 0 や 1)が固定値を返す場合も, NaN の引数は NaN を返す
    // (docs-ja/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_pmf: p must be in [0, 1]");
    }
    if (k > n) return 0.0;

    if (p == 0.0) return (k == 0) ? 1.0 : 0.0;
    if (p == 1.0) return (k == n) ? 1.0 : 0.0;

    double log_pmf = log_binomial_coef(n, k) + k * std::log(p) + (n - k) * std::log(1.0 - p);
    return std::exp(log_pmf);
}

/**
 * @brief 二項分布の累積分布関数（CDF）
 *
 * P(X <= k) を計算します。
 *
 * @param k 成功回数の上限
 * @param n 試行回数
 * @param p 各試行の成功確率
 * @return 累積確率 P(X <= k)
 * @throw std::invalid_argument pが[0, 1]の範囲外の場合
 */
inline double binomial_cdf(std::uint64_t k, std::uint64_t n, double p)
{
    // R と同じく, 近道(台の外の x, p = 0 や 1)が固定値を返す場合も, NaN の引数は NaN を返す
    // (docs-ja/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_cdf: p must be in [0, 1]");
    }
    if (k >= n) return 1.0;

    // Use regularized incomplete beta function
    // P(X <= k) = I_{1-p}(n-k, k+1)
    return betainc(static_cast<double>(n - k), static_cast<double>(k + 1), 1.0 - p);
}

/**
 * @brief 二項分布の分位関数
 *
 * P(X <= k) >= prob となる最小のkを返します。
 *
 * @param prob 確率値
 * @param n 試行回数
 * @param p 各試行の成功確率
 * @return 分位点
 * @throws std::invalid_argument p、prob が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument probまたはpが不正な範囲の場合
 * @note CDF の段差ちょうどの確率はその値を返す（v0.8.0 から）。CDF が厳密な段差より約 300 eps 小さく
 *       なることがあるため、detail::discrete_quantile_target の fuzz で下げた prob と比べる。R の qbinom() は
 *       fuzz が狭く、一部の段差で次の値を返す(101 以下の奇数 n のうち 8 個で Bin(n, 0.5) の中央値)。
 */
inline std::uint64_t binomial_quantile(double prob, std::uint64_t n, double p)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(prob, "binomial_quantile", "prob");
    detail::require_param_not_nan(p, "binomial_quantile", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_quantile: p must be in [0, 1]");
    }
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::binomial_quantile: prob must be in [0, 1]");
    }
    if (prob == 0.0) return 0;
    if (prob == 1.0) return n;

    // Binary search
    const double target = detail::discrete_quantile_target(prob);
    std::uint64_t lo = 0;
    std::uint64_t hi = n;

    while (lo < hi) {
        std::uint64_t mid = lo + (hi - lo) / 2;
        if (binomial_cdf(mid, n, p) < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    return lo;
}

namespace detail {

/// 計数の乱数生成で受け付ける平均の上限: 2^63 付近の値でも uint64 に収まる
inline constexpr double kRandResultLimit = 9223372036854775808.0;

} // namespace detail

/**
 * @brief 二項分布の乱数生成
 *
 * @tparam Engine 乱数エンジン型
 * @param n 試行回数
 * @param p 各試行の成功確率
 * @param engine 乱数エンジン
 * @return 生成された乱数
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument pが[0, 1]の範囲外の場合
 * @throws std::invalid_argument n が 2^53 を超える場合
 */
template <typename Engine = default_random_engine>
std::uint64_t binomial_rand(std::uint64_t n, double p, Engine& engine)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(p, "binomial_rand", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::binomial_rand: p must be in [0, 1]");
    }
    // libc++ は n = UINT64_MAX で戻らない。2^53 を超える試行回数は平均 n p の double でも
    // 正確に表せない（レビュー R38）
    if (n > (std::uint64_t{1} << 53)) {
        throw std::invalid_argument("statcpp::binomial_rand: n must not exceed 2^53");
    }
    if (p == 0.0) return 0;
    if (p == 1.0) return n;
    std::binomial_distribution<std::uint64_t> dist(n, p);
    return dist(engine);
}

/**
 * @brief 二項分布の乱数生成（デフォルトエンジン使用）
 *
 * @param n 試行回数
 * @param p 各試行の成功確率
 * @return 生成された乱数
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument n が 2^53 を超える場合
 */
inline std::uint64_t binomial_rand(std::uint64_t n, double p)
{
    return binomial_rand(n, p, get_random_engine());
}

// ============================================================================
// Poisson Distribution
// ============================================================================

/**
 * @brief ポアソン分布の確率質量関数（PMF）
 *
 * P(X = k) = (λ^k * e^(-λ)) / k!
 *
 * @param k 事象の発生回数
 * @param lambda 平均発生率（λ > 0）
 * @return 確率 P(X = k)
 * @throw std::invalid_argument lambdaが負の場合
 */
inline double poisson_pmf(std::uint64_t k, double lambda)
{
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_pmf: lambda must be non-negative");
    }
    if (lambda == 0.0) return (k == 0) ? 1.0 : 0.0;

    double log_pmf = k * std::log(lambda) - lambda - log_factorial(k);
    return std::exp(log_pmf);
}

/**
 * @brief ポアソン分布の累積分布関数（CDF）
 *
 * P(X <= k) を計算します。
 *
 * @param k 事象の発生回数の上限
 * @param lambda 平均発生率
 * @return 累積確率 P(X <= k)
 * @throw std::invalid_argument lambdaが負の場合
 * @throws std::runtime_error x = a 付近で不完全ガンマ関数を評価できない場合. 級数が収束しない(形状が約 1e12 超)か,
 *         連分数が破綻する(形状が 2^53 ≈ 9e15 以上)
 */
inline double poisson_cdf(std::uint64_t k, double lambda)
{
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_cdf: lambda must be non-negative");
    }
    if (lambda == 0.0) return 1.0;

    // P(X <= k) = Q(k+1, λ) = 1 - P(k+1, λ) (upper regularized incomplete gamma)
    return gammainc_upper(static_cast<double>(k + 1), lambda);
}

/**
 * @brief ポアソン分布の分位関数
 *
 * @param p 確率値
 * @param lambda 平均発生率
 * @return 分位点
 * @throws std::invalid_argument lambda、p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument lambdaが負、またはpが不正な範囲の場合
 * @throws std::invalid_argument lambda が無限大の場合、または分位点が std::uint64_t に収まらない場合
 * @note CDF の段差ちょうどの確率は、detail::discrete_quantile_target の fuzz によりその値を返す
 *       （v0.8.0 から）。1 から数 eps 以内では段差を区別できない。
 */
inline std::uint64_t poisson_quantile(double p, double lambda)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(p, "poisson_quantile", "p");
    detail::require_param_not_nan(lambda, "poisson_quantile", "lambda");
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_quantile: lambda must be non-negative");
    }
    // 平均が無限大なら整数の分位点は無い(R の qpois は NaN を返す)
    detail::require_param_finite(lambda, "poisson_quantile", "lambda");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::poisson_quantile: p must be in [0, 1]");
    }
    if (p == 0.0) return 0;
    // 無限台のため prob == 1.0 に有限の分位点は存在しない. +inf を uint64 へ
    // キャストする未定義動作を避け, 表現可能な最大値を返す.
    if (p == 1.0) return std::numeric_limits<std::uint64_t>::max();
    if (lambda == 0.0) return 0;

    // Start with Gaussian approximation
    double z = norm_quantile(p);
    double guess = lambda + z * std::sqrt(lambda);
    // lambda が巨大だと分位点が std::uint64_t を超える。単純なキャストは未定義動作になる
    std::uint64_t k = detail::checked_unsigned_cast<std::uint64_t>(std::max(0.0, guess), "poisson_quantile");

    // Adjust up or down
    constexpr std::uint64_t kMaxIter = 1000000;
    std::uint64_t iter = 0;
    const double target = detail::discrete_quantile_target(p);
    while (k > 0 && poisson_cdf(k - 1, lambda) >= target) {
        --k;
        if (++iter >= kMaxIter) return k;
    }
    while (poisson_cdf(k, lambda) < target) {
        // 最大値は p == 1 用に予約されている。また ++k が一周してはならない
        if (k >= std::numeric_limits<std::uint64_t>::max() - 1) {
            throw std::invalid_argument("statcpp::poisson_quantile: result is too large to represent");
        }
        ++k;
        if (++iter >= kMaxIter) return k;
    }

    return k;
}

/**
 * @brief ポアソン分布の乱数生成
 *
 * @tparam Engine 乱数エンジン型
 * @param lambda 平均発生率
 * @param engine 乱数エンジン
 * @return 生成された乱数
 * @throws std::invalid_argument lambda が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument lambdaが負の場合
 * @throws std::invalid_argument lambda が 2^63 以上の場合(結果を表現できない)
 */
template <typename Engine = default_random_engine>
std::uint64_t poisson_rand(double lambda, Engine& engine)
{
    // std::uint64_t では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(lambda, "poisson_rand", "lambda");
    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::poisson_rand: lambda must be non-negative");
    }
    // 無限大や巨大な lambda では黙って UINT64_MAX に飽和していた（レビュー R38）
    if (lambda >= detail::kRandResultLimit) {
        throw std::invalid_argument("statcpp::poisson_rand: result is too large to represent");
    }
    std::poisson_distribution<std::uint64_t> dist(lambda);
    return dist(engine);
}

/**
 * @brief ポアソン分布の乱数生成（デフォルトエンジン使用）
 *
 * @param lambda 平均発生率
 * @return 生成された乱数
 * @throws std::invalid_argument lambda が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument lambda が 2^63 以上の場合(結果を表現できない)
 */
inline std::uint64_t poisson_rand(double lambda)
{
    return poisson_rand(lambda, get_random_engine());
}

// ============================================================================
// Geometric Distribution
// ============================================================================

/**
 * @brief 幾何分布の確率質量関数（PMF）
 *
 * P(X = k) = (1-p)^k * p
 * X = 最初の成功までの失敗回数（対応範囲: k = 0, 1, 2, ...）
 *
 * @param k 失敗回数
 * @param p 各試行の成功確率
 * @return 確率 P(X = k)
 * @throw std::invalid_argument pが(0, 1]の範囲外の場合
 */
inline double geometric_pmf(std::uint64_t k, double p)
{
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_pmf: p must be in (0, 1]");
    }
    if (p == 1.0) return (k == 0) ? 1.0 : 0.0;

    return std::pow(1.0 - p, static_cast<double>(k)) * p;
}

/**
 * @brief 幾何分布の累積分布関数（CDF）
 *
 * P(X <= k) = 1 - (1-p)^(k+1)
 *
 * @param k 失敗回数の上限
 * @param p 各試行の成功確率
 * @return 累積確率 P(X <= k)
 * @throw std::invalid_argument pが(0, 1]の範囲外の場合
 */
inline double geometric_cdf(std::uint64_t k, double p)
{
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_cdf: p must be in (0, 1]");
    }
    if (p == 1.0) return 1.0;

    // -expm1((k + 1) log1p(-p)) は小さい p でも精度を保ち、double の k + 1 は巻き戻らない
    return -std::expm1((static_cast<double>(k) + 1.0) * std::log1p(-p));
}

/**
 * @brief 幾何分布の分位関数
 *
 * @param prob 確率値
 * @param p 各試行の成功確率
 * @return 分位点
 * @throws std::invalid_argument p、prob が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument pまたはprobが不正な範囲の場合
 * @note R の qgeom() と同じく ceil(log1p(-prob) / log1p(-p) - 1 - 1e-12) で求める（v0.8.0 から）ため、
 *       CDF の段差ちょうどの確率はその値を返す。1 の近くでは prob 自体の丸めが精度を制限し、cdf(k) > 0.9999
 *       で quantile(cdf(k)) が k + 1 になることがある。
 */
inline std::uint64_t geometric_quantile(double prob, double p)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(prob, "geometric_quantile", "prob");
    detail::require_param_not_nan(p, "geometric_quantile", "p");
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_quantile: p must be in (0, 1]");
    }
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::geometric_quantile: prob must be in [0, 1]");
    }
    if (prob == 0.0) return 0;
    // 無限台のため prob == 1.0 に有限の分位点は存在しない. +inf を uint64 へ
    // キャストする未定義動作を避け, 表現可能な最大値を返す.
    if (prob == 1.0) return std::numeric_limits<std::uint64_t>::max();
    if (p == 1.0) return 0;

    // Q(prob) = ceil(log1p(-prob) / log1p(-p) - 1 - 1e-12)。R の qgeom() と同じ式で、log1p は小さい p でも
    // 精度を保ち、fuzz 1e-12 は段差ちょうどの確率(p = 0.25 での 1 - 0.75^3)が次の値に切り上がるのを防ぐ
    //（レビュー R33）
    const double k_real = std::ceil(std::log1p(-prob) / std::log1p(-p) - 1.0 - 1e-12);
    return detail::checked_unsigned_cast<std::uint64_t>(std::max(0.0, k_real), "geometric_quantile");
}

/**
 * @brief 幾何分布の乱数生成
 *
 * @tparam Engine 乱数エンジン型
 * @param p 各試行の成功確率
 * @param engine 乱数エンジン
 * @return 生成された乱数
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument pが(0, 1]の範囲外の場合
 * @throws std::invalid_argument p が 40 / 2^64 未満の場合(結果を表現できない)
 */
template <typename Engine = default_random_engine>
std::uint64_t geometric_rand(double p, Engine& engine)
{
    // std::uint64_t では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(p, "geometric_rand", "p");
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::geometric_rand: p must be in (0, 1]");
    }
    // p が 40 / 2^64 未満では UINT64_MAX を超える確率が exp(-40) を上回り、黙って飽和していた。
    // p = 1 は std::geometric_distribution の事前条件に反する（レビュー R38）
    if (p < 40.0 / 18446744073709551616.0) {
        throw std::invalid_argument("statcpp::geometric_rand: result is too large to represent");
    }
    if (p == 1.0) return 0;

    // 逆関数法: U を (0, 1] の一様乱数として X = floor(log(U) / log(1 - p))。
    // std::geometric_distribution は使わない。libstdc++ は log(1.0 - p) を計算するため、p が倍精度の
    // 計算機イプシロン（約 1.1e-16）未満だと 0 になり、すべての乱数が -inf / 0 の整数変換という未定義動作
    // （arm64 では 0、x86-64 では INT64_MAX を超える値）になっていた。p が 1e-16 前後でも 1 - p の丸めで平均が最大 11% ずれた。
    // log1p(-p) は小さな p でも精度を保ち、同じアルゴリズムにより libstdc++ と libc++ で乱数列が一致する。
    const double log_q = std::log1p(-p);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    double draw = 0.0;
    do {
        double u = 0.0;
        do {
            u = unif(engine);
        } while (u <= 0.0);  // log(0) は -inf
        draw = std::floor(std::log(u) / log_q);
        // p が下限 40 / 2^64 付近のとき、2^64 以上の値は U が約 2^-64 未満の場合にだけ出る。
        // 表現できない値を変換せず、libstdc++ と同様に棄却する
    } while (draw >= 18446744073709551616.0);
    return static_cast<std::uint64_t>(draw);
}

/**
 * @brief 幾何分布の乱数生成（デフォルトエンジン使用）
 *
 * @param p 各試行の成功確率
 * @return 生成された乱数
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument p が 40 / 2^64 未満の場合(結果を表現できない)
 */
inline std::uint64_t geometric_rand(double p)
{
    return geometric_rand(p, get_random_engine());
}

// ============================================================================
// Hypergeometric Distribution
// ============================================================================

/**
 * @brief 超幾何分布の確率質量関数（PMF）
 *
 * P(X = k) = C(K, k) * C(N-K, n-k) / C(N, n)
 *
 * @param k 抽出した成功の数
 * @param N 母集団サイズ
 * @param K 成功状態の数
 * @param n 抽出数
 * @return 確率 P(X = k)
 * @throw std::invalid_argument パラメータが不正な場合（K > N または n > N）
 */
inline double hypergeom_pmf(std::uint64_t k, std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_pmf: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_pmf: n must be <= N");
    }

    // k must be in valid range
    std::uint64_t k_min = (n > N - K) ? n - (N - K) : 0;
    std::uint64_t k_max = std::min(n, K);

    if (k < k_min || k > k_max) return 0.0;

    double log_pmf = log_binomial_coef(K, k) + log_binomial_coef(N - K, n - k) - log_binomial_coef(N, n);
    return std::exp(log_pmf);
}

/**
 * @brief 超幾何分布の累積分布関数（CDF）
 *
 * P(X <= k) を計算します。
 *
 * @param k 抽出した成功数の上限
 * @param N 母集団サイズ
 * @param K 成功状態の数
 * @param n 抽出数
 * @return 累積確率 P(X <= k)
 * @throw std::invalid_argument パラメータが不正な場合
 */
inline double hypergeom_cdf(std::uint64_t k, std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_cdf: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_cdf: n must be <= N");
    }

    std::uint64_t k_min = (n > N - K) ? n - (N - K) : 0;
    std::uint64_t k_max = std::min(n, K);

    if (k >= k_max) return 1.0;

    // 平均より上では 1 - P(X > k) を使い、下から足すと失われる 1 近くの段差を保つ。上側の裾を探索する
    // hypergeom_quantile() とも一致する（レビュー R33）
    const double mean = static_cast<double>(n) * static_cast<double>(K) / static_cast<double>(N);
    if (static_cast<double>(k) >= mean) {
        double upper = 0.0;
        for (std::uint64_t i = k_max; i > k; --i) {
            upper += hypergeom_pmf(i, N, K, n);
        }
        return std::max(0.0, 1.0 - upper);
    }

    double sum = 0.0;
    for (std::uint64_t i = k_min; i <= k; ++i) {
        sum += hypergeom_pmf(i, N, K, n);
    }
    return std::min(1.0, sum);
}

/**
 * @brief 超幾何分布の分位関数
 *
 * @param p 確率値
 * @param N 母集団サイズ
 * @param K 成功状態の数
 * @param n 抽出数
 * @return 分位点
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument パラメータが不正な範囲の場合
 * @note CDF の段差ちょうどの確率はその値を返す（v0.8.0 から）。0.5 を超える側は上側の確率を上から
 *       足して 1 - prob と比べるため、1 近くの段差も保たれる。
 */
inline std::uint64_t hypergeom_quantile(double p, std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(p, "hypergeom_quantile", "p");
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_quantile: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_quantile: n must be <= N");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::hypergeom_quantile: p must be in [0, 1]");
    }

    std::uint64_t k_min = (n > N - K) ? n - (N - K) : 0;
    std::uint64_t k_max = std::min(n, K);

    if (p == 0.0) return k_min;
    if (p == 1.0) return k_max;

    if (p <= 0.5) {
        const double target = detail::discrete_quantile_target(p);
        double cum = 0.0;
        for (std::uint64_t k = k_min; k <= k_max; ++k) {
            cum += hypergeom_pmf(k, N, K, n);
            if (cum >= target) return k;
        }
        return k_max;
    }

    // 0.5 を超える側は上側確率 P(X > k) を k_max から下へ足し、1 - p(p > 0.5 では厳密)と比べる。
    // 下から確率を足すと上側の段差を取りこぼし、(N, K, n) = (10, 4, 4) の P(X <= 3) = 1 - 1/210 で
    // 4 を返していた（レビュー R33）
    const double q = 1.0 - p;
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    // p 自体が 1 の近くで丸められているため、1 - p は絶対で数 eps の精度しかない
    const double upper_target = q + 1024.0 * kEps * q + 4.0 * kEps;
    double upper = 0.0;  // P(X > k)
    std::uint64_t k = k_max;
    while (k > k_min) {
        const double next = upper + hypergeom_pmf(k, N, K, n);  // P(X > k - 1)
        if (next > upper_target) break;
        upper = next;
        --k;
    }
    return k;
}

/**
 * @brief 超幾何分布の乱数生成
 *
 * 直接サンプリング法を使用します（中程度のnに適しています）。
 *
 * @tparam Engine 乱数エンジン型
 * @param N 母集団サイズ
 * @param K 成功状態の数
 * @param n 抽出数
 * @param engine 乱数エンジン
 * @return 生成された乱数
 * @throw std::invalid_argument パラメータが不正な場合
 */
template <typename Engine = default_random_engine>
std::uint64_t hypergeom_rand(std::uint64_t N, std::uint64_t K, std::uint64_t n, Engine& engine)
{
    if (K > N) {
        throw std::invalid_argument("statcpp::hypergeom_rand: K must be <= N");
    }
    if (n > N) {
        throw std::invalid_argument("statcpp::hypergeom_rand: n must be <= N");
    }

    // Direct sampling (for moderate n)
    std::uint64_t successes = 0;
    std::uint64_t population = N;
    std::uint64_t success_states = K;

    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    for (std::uint64_t i = 0; i < n; ++i) {
        double p = static_cast<double>(success_states) / static_cast<double>(population);
        if (uniform(engine) < p) {
            ++successes;
            --success_states;
        }
        --population;
    }

    return successes;
}

/**
 * @brief 超幾何分布の乱数生成（デフォルトエンジン使用）
 *
 * @param N 母集団サイズ
 * @param K 成功状態の数
 * @param n 抽出数
 * @return 生成された乱数
 */
inline std::uint64_t hypergeom_rand(std::uint64_t N, std::uint64_t K, std::uint64_t n)
{
    return hypergeom_rand(N, K, n, get_random_engine());
}

// ============================================================================
// Negative Binomial Distribution
// ============================================================================

/**
 * @brief 負の二項分布の確率質量関数（PMF）
 *
 * P(X = k) = C(k+r-1, k) * p^r * (1-p)^k
 * X = r回成功するまでの失敗回数（対応範囲: k = 0, 1, 2, ...）
 *
 * @param k 失敗回数
 * @param r 成功回数（分散パラメータ、> 0、非整数も可）
 * @param p 各試行の成功確率
 * @return 確率 P(X = k)
 * @throw std::invalid_argument rが非正、またはpが(0, 1]の範囲外の場合
 *
 * @note パラメータ化の違いについて：
 *       負の二項分布には複数のパラメータ化が存在します。この実装は「失敗回数」を
 *       モデル化する形式（r回成功するまでの失敗回数 X）を使用しています。
 *
 *       - R の dnbinom(x, size, prob): size=r, prob=p で同じ（失敗回数）
 *       - Python scipy.stats.nbinom(k, n, p): n=r, p=p で同じ（失敗回数）
 *       - 一部の教科書: 「r回成功するまでの試行回数」= X + r
 *
 *       また、平均と分散でパラメータ化する「mean-dispersion」形式もあります：
 *       - 平均 μ = r(1-p)/p
 *       - 分散 σ² = r(1-p)/p² = μ + μ²/r
 *       この形式は過分散データのモデリング（GLM等）でよく使われます。
 */
inline double nbinom_pmf(std::uint64_t k, double r, double p)
{
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_pmf: r must be positive");
    }
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_pmf: p must be in (0, 1]");
    }
    if (p == 1.0) return (k == 0) ? 1.0 : 0.0;

    double log_pmf = lgamma(k + r) - log_factorial(k) - lgamma(r)
                   + r * std::log(p) + k * std::log(1.0 - p);
    return std::exp(log_pmf);
}

/**
 * @brief 負の二項分布の累積分布関数（CDF）
 *
 * P(X <= k) = I_p(r, k+1) (incomplete beta関数を使用)
 *
 * @param k 失敗回数の上限
 * @param r 成功回数
 * @param p 各試行の成功確率
 * @return 累積確率 P(X <= k)
 * @throw std::invalid_argument rが非正、またはpが(0, 1]の範囲外の場合
 */
inline double nbinom_cdf(std::uint64_t k, double r, double p)
{
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_cdf: r must be positive");
    }
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_cdf: p must be in (0, 1]");
    }
    if (p == 1.0) return 1.0;

    return betainc(r, static_cast<double>(k + 1), p);
}

/**
 * @brief 負の二項分布の分位関数
 *
 * @param prob 確率値
 * @param r 成功回数
 * @param p 各試行の成功確率
 * @return 分位点
 * @throws std::invalid_argument p、prob、r が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument パラメータが不正な範囲の場合
 * @throws std::invalid_argument r が無限大の場合、または分位点が std::uint64_t に収まらない場合
 * @note CDF の段差ちょうどの確率は、detail::discrete_quantile_target の fuzz によりその値を返す
 *       （v0.8.0 から）。1 から数 eps 以内(cdf が 1 - 2e-15 超)では段差を区別できず、R の qnbinom() と
 *       同じく 1 小さい値になることがある。
 * @note 正規近似から倍々の歩幅で分位点を挟み, 二分法で求める(v0.8.0 から). どの分位点も O(log k) 回の
 *       CDF 評価で見つかる. v0.8.0 より前は 1 歩ずつの探索が 1e6 歩で止まり, 未収束の値を返していた.
 * @note 1e9 以上の分位点では精度が nbinom_cdf で決まる. 第 2 パラメータが大きいと不完全ベータ関数の前因子が
 *       相対精度を失う(k = 5e9, p = 1e-9 で約 1e-6. レビュー R41). qnbinom(0.9, 3, 1e-9) は R で 5322320334,
 *       ここでは 5322324842.
 */
inline std::uint64_t nbinom_quantile(double prob, double r, double p)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(prob, "nbinom_quantile", "prob");
    detail::require_param_not_nan(r, "nbinom_quantile", "r");
    detail::require_param_not_nan(p, "nbinom_quantile", "p");
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_quantile: r must be positive");
    }
    detail::require_param_finite(r, "nbinom_quantile", "r");
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_quantile: p must be in (0, 1]");
    }
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_quantile: prob must be in [0, 1]");
    }
    if (prob == 0.0) return 0;
    // 無限台のため prob == 1.0 に有限の分位点は存在しない. +inf を uint64 へ
    // キャストする未定義動作を避け, 表現可能な最大値を返す.
    if (prob == 1.0) return std::numeric_limits<std::uint64_t>::max();
    if (p == 1.0) return 0;

    // Start with Gaussian approximation
    double mean_val = r * (1.0 - p) / p;
    double var_val = r * (1.0 - p) / (p * p);
    double z = norm_quantile(prob);
    double guess = mean_val + z * std::sqrt(var_val);
    // 平均が巨大だと分位点が std::uint64_t を超える。単純なキャストは未定義動作になる
    std::uint64_t k = detail::checked_unsigned_cast<std::uint64_t>(std::max(0.0, guess), "nbinom_quantile");

    // 推定値から倍々の歩幅で分位点を挟み, 二分法で絞る. CDF の評価は O(log) 回.
    // 以前の 1 歩ずつの探索は 1e6 歩で打ち切り, 未収束の値を返していた
    // (レビュー R42: (0.001, 10, 10 / (10 + 1e7)) が 1227822, R は 2960517)
    const double target = detail::discrete_quantile_target(prob);
    auto reaches = [&](std::uint64_t j) { return nbinom_cdf(j, r, p) >= target; };
    // 最大値は prob == 1 用に予約されている
    constexpr std::uint64_t kLimit = std::numeric_limits<std::uint64_t>::max() - 1;
    std::uint64_t lo = 0;  // 見つかれば cdf(lo) < target
    std::uint64_t hi = k;  // 見つかれば cdf(hi) >= target
    std::uint64_t step = 1;
    if (reaches(k)) {
        // CDF が目標を下回るまで倍々の歩幅で下がる
        for (;;) {
            if (hi == 0) {
                return 0;
            }
            lo = hi > step ? hi - step : 0;
            if (!reaches(lo)) {
                break;
            }
            hi = lo;
            step = step > kLimit / 2 ? kLimit : 2 * step;  // 0 に一周せず飽和させる
        }
    } else {
        lo = k;
        for (;;) {
            if (lo >= kLimit) {
                throw std::invalid_argument("statcpp::nbinom_quantile: result is too large to represent");
            }
            hi = lo < kLimit - step ? lo + step : kLimit;
            if (reaches(hi)) {
                break;
            }
            lo = hi;
            step = step > kLimit / 2 ? kLimit : 2 * step;  // 0 に一周せず飽和させる
        }
    }
    // 二分法の間 cdf(lo) < target <= cdf(hi) を保つ
    while (hi - lo > 1) {
        const std::uint64_t mid = lo + (hi - lo) / 2;
        if (reaches(mid)) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

/**
 * @brief 負の二項分布の乱数生成
 *
 * Poisson-Gamma混合として生成します。
 *
 * @tparam Engine 乱数エンジン型
 * @param r 成功回数
 * @param p 各試行の成功確率
 * @param engine 乱数エンジン
 * @return 生成された乱数
 * @throws std::invalid_argument p、r が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument パラメータが不正な範囲の場合
 * @throws std::invalid_argument r が無限大、または平均 r (1 - p) / p が 2^63 以上の場合
 * @throws std::invalid_argument ポアソン分布の平均になるガンマ乱数が 2^63 以上の場合
 *         (結果を表現できない。平均が 2^63 に近いときにだけ起きる)
 */
template <typename Engine = default_random_engine>
std::uint64_t nbinom_rand(double r, double p, Engine& engine)
{
    // std::uint64_t では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(r, "nbinom_rand", "r");
    detail::require_param_not_nan(p, "nbinom_rand", "p");
    if (r <= 0.0) {
        throw std::invalid_argument("statcpp::nbinom_rand: r must be positive");
    }
    if (p <= 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::nbinom_rand: p must be in (0, 1]");
    }
    // r = Inf では std::gamma_distribution が無限ループし、巨大な平均は黙って飽和し、p = 1 は
    // ガンマの尺度 0 で事前条件に反していた（レビュー R38）
    detail::require_param_finite(r, "nbinom_rand", "r");
    if (p == 1.0) return 0;
    if (!(r * ((1.0 - p) / p) < detail::kRandResultLimit)) {
        throw std::invalid_argument("statcpp::nbinom_rand: result is too large to represent");
    }

    // Negative binomial as Poisson-Gamma mixture
    // X ~ NB(r, p) can be generated as Poisson(Y) where Y ~ Gamma(r, p/(1-p))
    std::gamma_distribution<double> gamma_dist(r, (1.0 - p) / p);
    const double y = gamma_dist(engine);
    // 上の平均の上限はガンマ乱数を抑えない。r = 1 では確率 exp(-2^64 / 平均) で 2^64 を超え、平均が 2^63 の
    // 直前なら 13% になる。そのとき libstdc++ の std::poisson_distribution はすべての候補を棄却し続けて
    // 戻らず、libc++ は UINT64_MAX に飽和していた。poisson_rand() と同じ上限を乱数に適用する
    if (!(y < detail::kRandResultLimit)) {
        throw std::invalid_argument("statcpp::nbinom_rand: result is too large to represent");
    }
    std::poisson_distribution<std::uint64_t> poisson_dist(y);
    return poisson_dist(engine);
}

/**
 * @brief 負の二項分布の乱数生成（デフォルトエンジン使用）
 *
 * @param r 成功回数
 * @param p 各試行の成功確率
 * @return 生成された乱数
 * @throws std::invalid_argument p、r が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument r が無限大、または平均 r (1 - p) / p が 2^63 以上の場合
 * @throws std::invalid_argument ポアソン分布の平均になるガンマ乱数が 2^63 以上の場合
 *         (結果を表現できない。平均が 2^63 に近いときにだけ起きる)
 */
inline std::uint64_t nbinom_rand(double r, double p)
{
    return nbinom_rand(r, p, get_random_engine());
}

// ============================================================================
// Bernoulli Distribution
// ============================================================================

/**
 * @brief ベルヌーイ分布の確率質量関数（PMF）
 *
 * P(X = k) = p^k * (1-p)^(1-k) for k ∈ {0, 1}
 *
 * @param k 結果（0または1）
 * @param p 成功確率
 * @return 確率 P(X = k)
 * @throw std::invalid_argument pが[0, 1]の範囲外の場合
 * @note R と同じく, 引数が NaN なら NaN を返す(docs-ja/NAN_POLICY.md).
 */
inline double bernoulli_pmf(std::uint64_t k, double p)
{
    // R と同じく, 近道(台の外の x, p = 0 や 1)が固定値を返す場合も, NaN の引数は NaN を返す
    // (docs-ja/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_pmf: p must be in [0, 1]");
    }
    if (k == 0) {
        return 1.0 - p;
    } else if (k == 1) {
        return p;
    } else {
        return 0.0;
    }
}

/**
 * @brief ベルヌーイ分布の累積分布関数（CDF）
 *
 * @param k 結果の上限
 * @param p 成功確率
 * @return 累積確率 P(X <= k)
 * @throw std::invalid_argument pが[0, 1]の範囲外の場合
 */
inline double bernoulli_cdf(std::uint64_t k, double p)
{
    // R と同じく, 近道(台の外の x, p = 0 や 1)が固定値を返す場合も, NaN の引数は NaN を返す
    // (docs-ja/NAN_POLICY.md)
    if (std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_cdf: p must be in [0, 1]");
    }
    if (k == 0) {
        return 1.0 - p;
    } else {
        return 1.0;
    }
}

/**
 * @brief ベルヌーイ分布の分位関数
 *
 * @param prob 確率値
 * @param p 成功確率
 * @return P(X <= k) >= prob となる最小のk
 * @throws std::invalid_argument p、prob が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 */
inline std::uint64_t bernoulli_quantile(double prob, double p)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(prob, "bernoulli_quantile", "prob");
    detail::require_param_not_nan(p, "bernoulli_quantile", "p");
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_quantile: prob must be in [0, 1]");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_quantile: p must be in [0, 1]");
    }
    if (prob <= 1.0 - p) return 0;
    return 1;
}

/**
 * @brief ベルヌーイ分布の乱数生成
 *
 * @tparam Engine 乱数エンジン型
 * @param p 成功確率
 * @param engine 乱数エンジン
 * @return 生成された乱数（0または1）
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument pが[0, 1]の範囲外の場合
 */
template <typename Engine = default_random_engine>
std::uint64_t bernoulli_rand(double p, Engine& engine)
{
    // 整数の結果では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(p, "bernoulli_rand", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::bernoulli_rand: p must be in [0, 1]");
    }
    std::bernoulli_distribution dist(p);
    return dist(engine) ? 1 : 0;
}

/**
 * @brief ベルヌーイ分布の乱数生成（デフォルトエンジン使用）
 *
 * @param p 成功確率
 * @return 生成された乱数（0または1）
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 */
inline std::uint64_t bernoulli_rand(double p)
{
    return bernoulli_rand(p, get_random_engine());
}

// ============================================================================
// Discrete Uniform Distribution
// ============================================================================

namespace detail {

/**
 * @brief [a, b] に含まれる整数の個数を、符号付きオーバーフローなしに double で返す
 *
 * 範囲が INT64_MAX より広いと(例: a = INT64_MIN, b = INT64_MAX)b - a + 1 は std::int64_t で
 * あふれ、未定義動作になる。差は std::uint64_t で求める。a <= b なのでこれは正確である。
 * あふれなかった範囲では、結果は static_cast<double>(b - a + 1) と一致する。
 *
 * @param a 下限(含む)
 * @param b 上限(含む、a <= b)
 * @return double で表した b - a + 1(std::int64_t の全範囲では 2^64)
 */
inline double discrete_uniform_count(std::int64_t a, std::int64_t b)
{
    const std::uint64_t count = static_cast<std::uint64_t>(b) - static_cast<std::uint64_t>(a) + 1;
    // count が一周して 0 になるのは全範囲(2^64 個の値)のときだけ
    return (count == 0) ? std::ldexp(1.0, 64) : static_cast<double>(count);
}

}  // namespace detail

/**
 * @brief 離散一様分布の確率質量関数（PMF）
 *
 * P(X = k) = 1 / (b - a + 1) for a <= k <= b
 *
 * @param k 値
 * @param a 範囲の下限
 * @param b 範囲の上限
 * @return 確率 P(X = k)
 * @throw std::invalid_argument a > bの場合
 */
inline double discrete_uniform_pmf(std::int64_t k, std::int64_t a, std::int64_t b)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_pmf: a must be <= b");
    }
    if (k < a || k > b) {
        return 0.0;
    }
    return 1.0 / detail::discrete_uniform_count(a, b);
}

/**
 * @brief 離散一様分布の累積分布関数（CDF）
 *
 * @param k 値の上限
 * @param a 範囲の下限
 * @param b 範囲の上限
 * @return 累積確率 P(X <= k)
 * @throw std::invalid_argument a > bの場合
 */
inline double discrete_uniform_cdf(std::int64_t k, std::int64_t a, std::int64_t b)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_cdf: a must be <= b");
    }
    if (k < a) {
        return 0.0;
    }
    if (k >= b) {
        return 1.0;
    }
    // ここでは a <= k < b なので、[a, k] の個数は 2^64 未満で一周しない
    return detail::discrete_uniform_count(a, k) / detail::discrete_uniform_count(a, b);
}

/**
 * @brief 離散一様分布の分位関数
 *
 * @param p 確率値
 * @param a 範囲の下限
 * @param b 範囲の上限
 * @return 分位点
 * @throws std::invalid_argument p が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throw std::invalid_argument a > bまたはpが不正な範囲の場合
 */
inline std::int64_t discrete_uniform_quantile(double p, std::int64_t a, std::int64_t b)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_quantile: a must be <= b");
    }
    // 整数の分位点では NA を表せない(docs-ja/NAN_POLICY.md 第 5 節)
    detail::require_param_not_nan(p, "discrete_uniform_quantile", "p");
    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument("statcpp::discrete_uniform_quantile: p must be in [0, 1]");
    }
    // P(X <= k) = (k - a + 1) / (b - a + 1) >= p を満たす最小の k
    // a からのオフセットを std::uint64_t で扱う: 範囲が INT64_MAX より広いと b - a + 1 は
    // std::int64_t であふれていた(未定義動作)。2^53 を超える範囲は double で正確でないので、
    // そこでの分位点は double の精度でしか正しくない。
    const std::uint64_t max_offset = static_cast<std::uint64_t>(b) - static_cast<std::uint64_t>(a);
    const double offset = std::ceil(p * detail::discrete_uniform_count(a, b) - 1.0);
    std::uint64_t k_offset = 0;
    if (offset >= static_cast<double>(max_offset)) {
        k_offset = max_offset;
    } else if (offset > 0.0) {
        // 0 < offset < max_offset < 2^64 なので、キャストは範囲内
        k_offset = static_cast<std::uint64_t>(offset);
    }
    // a + k_offset は [a, b] にある。std::int64_t への変換は GCC と Clang ではモジュロ演算
    // (C++20 より前は処理系定義、C++20 からは規格で定義)
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) + k_offset);
}

/**
 * @brief 離散一様分布の乱数生成
 *
 * @tparam Engine 乱数エンジン型
 * @param a 範囲の下限
 * @param b 範囲の上限
 * @param engine 乱数エンジン
 * @return 生成された乱数
 * @throw std::invalid_argument a > bの場合
 */
template <typename Engine = default_random_engine>
std::int64_t discrete_uniform_rand(std::int64_t a, std::int64_t b, Engine& engine)
{
    if (a > b) {
        throw std::invalid_argument("statcpp::discrete_uniform_rand: a must be <= b");
    }
    std::uniform_int_distribution<std::int64_t> dist(a, b);
    return dist(engine);
}

/**
 * @brief 離散一様分布の乱数生成（デフォルトエンジン使用）
 *
 * @param a 範囲の下限
 * @param b 範囲の上限
 * @return 生成された乱数
 */
inline std::int64_t discrete_uniform_rand(std::int64_t a, std::int64_t b)
{
    return discrete_uniform_rand(a, b, get_random_engine());
}

} // namespace statcpp
