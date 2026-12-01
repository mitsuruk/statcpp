/**
 * @file special_functions.hpp
 * @brief 特殊関数の実装 (Special mathematical functions implementation)
 *
 * ガンマ関数、ベータ関数、誤差関数など統計計算に必要な特殊関数を提供します。
 * Provides special mathematical functions required for statistical calculations
 * including gamma, beta, and error functions.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace statcpp {

// ============================================================================
// Constants
// ============================================================================

/**
 * @brief 円周率 π (Pi constant)
 */
inline constexpr double pi = 3.14159265358979323846;

/**
 * @brief √2 の値 (Square root of 2)
 */
inline constexpr double sqrt_2 = 1.41421356237309504880;

/**
 * @brief √(2π) の値 (Square root of 2π)
 */
inline constexpr double sqrt_2_pi = 2.50662827463100050242;

/**
 * @brief log(√(2π)) の値 (Natural logarithm of √(2π))
 */
inline constexpr double log_sqrt_2_pi = 0.91893853320467274178;

// ============================================================================
// Gamma Function / Log-Gamma Function
// ============================================================================

/**
 * @brief 対数ガンマ関数の内部実装 (Internal log-gamma function implementation)
 *
 * Lanczos approximation を使用して log(Γ(x)) を計算します。
 * Calculates log(Γ(x)) using Lanczos approximation.
 *
 * @param x 引数 (argument, must be positive or non-integer if negative)
 * @return log(Γ(x))
 * @throws std::domain_error x が非正の整数の場合 (if x is a non-positive integer)
 *
 * @note Reference: Numerical Recipes, Press et al.
 * @note g=7 の Lanczos 係数を使用 (Uses Lanczos coefficients for g=7)
 * @warning Γ(x) < 0 となる x では NaN を返します。詳細は lgamma() を参照。
 * Returns NaN where Γ(x) < 0. See lgamma() for details.
 */
inline double lgamma_impl(double x)
{
    if (x <= 0.0 && x == std::floor(x)) {
        throw std::domain_error("statcpp::lgamma: non-positive integer argument");
    }

    // Lanczos coefficients for g=7
    static const double c[9] = {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    };

    if (x < 0.5) {
        // Reflection formula: Gamma(x) * Gamma(1-x) = pi / sin(pi*x)
        return std::log(pi / std::sin(pi * x)) - lgamma_impl(1.0 - x);
    }

    x -= 1.0;
    double a = c[0];
    for (int i = 1; i < 9; ++i) {
        a += c[i] / (x + static_cast<double>(i));
    }

    double t = x + 7.5;
    return log_sqrt_2_pi + (x + 0.5) * std::log(t) - t + std::log(a);
}

/**
 * @brief 対数ガンマ関数 (Log-gamma function)
 *
 * ガンマ関数の自然対数を計算します。
 * Computes the natural logarithm of the gamma function.
 *
 * @param x 引数 (argument)
 * @return log(Γ(x))
 * @throws std::domain_error x が非正の整数の場合 (if x is a non-positive integer)
 *
 * @warning Γ(x) < 0 となる負の非整数 x、つまり (-1, 0), (-3, -2), (-5, -4), ... では、
 * log|Γ(x)| ではなく NaN を返します。x < 0.5 で使う反射公式が log(π / sin(πx)) を取り、
 * この区間では sin(πx) が負になるためです。std::lgamma はこの区間で log|Γ(x)| を返します
 * (x = -0.5 で 1.2655...)。正の x と、Γ(x) > 0 となる (-2, -1) などの区間は影響を受けません。
 * Returns NaN, not log|Γ(x)|, for negative non-integer x where Γ(x) < 0,
 * that is x in (-1, 0), (-3, -2), (-5, -4), ... The reflection formula takes
 * log(π / sin(πx)), and sin(πx) is negative on these intervals.
 */
inline double lgamma(double x)
{
    return lgamma_impl(x);
}

/**
 * @brief ガンマ関数 (Gamma function)
 *
 * ガンマ関数 Γ(x) を計算します。
 * Computes the gamma function Γ(x).
 *
 * @param x 引数 (argument)
 * @return Γ(x)
 * @throws std::domain_error x が非正の整数の場合 (if x is a non-positive integer)
 *
 * @note 小さい正の整数については階乗を直接計算します。
 * For small positive integers, computes factorial directly.
 *
 * @warning 非整数の x は exp(lgamma(x)) で計算するため、結果が負になることはありません。
 * Γ(x) < 0 となる (-1, 0), (-3, -2), ... では NaN を返します
 * (x = -0.5 で NaN。真の値は -3.5449...)。負の引数が必要な場合は std::tgamma を使ってください。
 * Non-integer x is computed as exp(lgamma(x)), so the result is never negative.
 * Where Γ(x) < 0 it returns NaN. Use std::tgamma when negative arguments are needed.
 */
inline double tgamma(double x)
{
    if (x <= 0.0 && x == std::floor(x)) {
        throw std::domain_error("statcpp::tgamma: non-positive integer argument");
    }

    // For small positive integers, use factorial
    if (x > 0.0 && x <= 20.0 && x == std::floor(x)) {
        double result = 1.0;
        for (int i = 2; i < static_cast<int>(x); ++i) {
            result *= i;
        }
        return result;
    }

    return std::exp(lgamma_impl(x));
}

// ============================================================================
// Beta Function / Incomplete Beta Function
// ============================================================================

/**
 * @brief ベータ関数 (Beta function)
 *
 * ベータ関数 B(a, b) = Γ(a) * Γ(b) / Γ(a + b) を計算します。
 * Computes the beta function B(a, b) = Γ(a) * Γ(b) / Γ(a + b).
 *
 * @param a 第1パラメータ (first parameter, must be positive)
 * @param b 第2パラメータ (second parameter, must be positive)
 * @return B(a, b)
 * @throws std::domain_error a または b が非正の場合 (if a or b is non-positive)
 */
inline double beta(double a, double b)
{
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::beta: parameters must be positive");
    }
    return std::exp(lgamma(a) + lgamma(b) - lgamma(a + b));
}

/**
 * @brief 対数ベータ関数 (Log-beta function)
 *
 * ベータ関数の自然対数を計算します。
 * Computes the natural logarithm of the beta function.
 *
 * @param a 第1パラメータ (first parameter, must be positive)
 * @param b 第2パラメータ (second parameter, must be positive)
 * @return log(B(a, b))
 * @throws std::domain_error a または b が非正の場合 (if a or b is non-positive)
 */
inline double lbeta(double a, double b)
{
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::lbeta: parameters must be positive");
    }
    return lgamma(a) + lgamma(b) - lgamma(a + b);
}

/**
 * @brief 正則化不完全ベータ関数の内部実装 (Internal regularized incomplete beta function)
 *
 * 連分数展開を使用して正則化不完全ベータ関数 I_x(a, b) を計算します。
 * Computes the regularized incomplete beta function I_x(a, b) using continued fraction expansion.
 *
 * @param a 第1パラメータ (first parameter)
 * @param b 第2パラメータ (second parameter)
 * @param x 積分上限 (upper limit of integration, must be in [0, 1])
 * @param recursion_depth 再帰深さ (recursion depth for tracking)
 * @return I_x(a, b)
 * @throws std::runtime_error 再帰の深さを超えた場合、または連分数が 200 + 20 sqrt(max(a, b)) 回
 *         (上限 1e7)以内に収束しない場合
 *
 * @note Reference: Numerical Recipes, Press et al.
 * @note Lentz's algorithm を使用 (Uses Lentz's algorithm)
 */
inline double betainc_impl(double a, double b, double x, int recursion_depth)
{
    // 再帰深さチェック（無限再帰防止）
    // 対称変換 I_x(a,b) = 1 - I_{1-x}(b,a) による再帰呼び出しは最大1回だけ発生する。
    // depth=1 で渡された (b, a, 1-x) に対して再び対称変換が必要になることは
    // 数学的にあり得ないため、depth > 1 は実際には到達不可能だが、
    // 安全ガードとして保持する。
    if (recursion_depth > 1) {
        throw std::runtime_error("statcpp::betainc: maximum recursion depth exceeded");
    }

    // Use symmetry relation for better convergence
    // I_x(a, b) = 1 - I_{1-x}(b, a)
    if (x > (a + 1.0) / (a + b + 2.0)) {
        return 1.0 - betainc_impl(b, a, 1.0 - x, recursion_depth + 1);
    }

    // Continued fraction (Lentz's algorithm)
    const double eps = std::numeric_limits<double>::epsilon();
    const double tiny = std::numeric_limits<double>::min();
    // 切り替え点の近くで連分数は O(sqrt(max(a, b))) 項を要する(a = b = 1e6 で 626、(5e7, 0.5) で約
    // 16500)。固定の上限 200 では途中の値を返し、beta_cdf(0.5, 1e8, 1e8) が 1.31 になった（レビュー R30）。
    // 予算は gammainc_tails() と同じく増やす
    // NaN の引数は予算を使い切らず、以前どおり NaN を伝える
    if (std::isnan(a) || std::isnan(b) || std::isnan(x)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double budget = std::min(200.0 + 20.0 * std::sqrt(std::max(a, b)), 1e7);
    const long long max_iter = static_cast<long long>(budget);

    double qab = a + b;
    double qap = a + 1.0;
    double qam = a - 1.0;

    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < tiny) d = tiny;
    d = 1.0 / d;
    double h = d;

    bool converged = false;
    for (long long mi = 1; mi <= max_iter; ++mi) {
        const double m = static_cast<double>(mi);
        const double m2 = 2.0 * m;

        // Even step
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        h *= d * c;

        // Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        double del = d * c;
        h *= del;

        if (std::abs(del - 1.0) < eps) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        throw std::runtime_error("statcpp::betainc: continued fraction did not converge");
    }

    double front = std::exp(a * std::log(x) + b * std::log(1.0 - x) - lbeta(a, b)) / a;
    return front * h;
}

/**
 * @brief 正則化不完全ベータ関数 (Regularized incomplete beta function)
 *
 * 正則化不完全ベータ関数 I_x(a, b) を計算します。
 * Computes the regularized incomplete beta function I_x(a, b).
 *
 * @param a 第1パラメータ (first parameter, must be positive)
 * @param b 第2パラメータ (second parameter, must be positive)
 * @param x 積分上限 (upper limit of integration, must be in [0, 1])
 * @return I_x(a, b)
 * @throws std::domain_error パラメータが無効な場合 (if parameters are invalid)
 *
 * @note ベータ分布、F分布、t分布の累積分布関数の計算に使用されます。
 * Used for computing CDFs of beta, F, and t distributions.
 * @throws std::runtime_error 連分数が 200 + 20 sqrt(max(a, b)) 回(上限 1e7)以内に収束しない場合
 *
 * @note v0.8.0 から反復の予算を sqrt(max(a, b)) に比例させた。固定の 200 回では大きい形状で途中の値を
 *       返していた(beta_cdf(0.5, 1e8, 1e8) が 1.31)。大きい形状では前因子の対数ガンマ関数の項の
 *       桁落ちで精度が落ちる: I_0.5(a, a) の相対誤差は a = 1e6 で約 3e-9、1e8 で 2e-7、1e10 で 3e-5。
 */
inline double betainc(double a, double b, double x)
{
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::betainc: parameters must be positive");
    }
    if (x < 0.0 || x > 1.0) {
        throw std::domain_error("statcpp::betainc: x must be in [0, 1]");
    }
    if (x == 0.0) return 0.0;
    if (x == 1.0) return 1.0;

    return betainc_impl(a, b, x, 0);
}

namespace detail {

/**
 * @brief u <= 0.5 における正則化不完全ベータ関数の両側の裾
 *
 * 連分数で直接求める側の裾は、どれほど小さくても相対精度を保つ。もう一方の
 * 裾はその補数とする。
 *
 * @param a 第1パラメータ(正)
 * @param b 第2パラメータ(正)
 * @param u 評価点((0, 0.5])
 * @return {I_u(a, b), 1 - I_u(a, b)}
 */
inline std::pair<double, double> betainc_tails(double a, double b, double u)
{
    if (u <= (a + 1.0) / (a + b + 2.0)) {
        const double lower = betainc_impl(a, b, u, 0);
        return {lower, 1.0 - lower};
    }
    // u <= 0.5 では 1 - u は十分に正確で、入れ替えた呼び出しは再び入れ替わらない
    const double upper = betainc_impl(b, a, 1.0 - u, 0);
    return {1.0 - upper, upper};
}

/**
 * @brief ベータ分布の裾の方程式を u in (0, 0.5] について解く
 *
 * I_u(a, b) = q(upper_tail = false)または 1 - I_u(a, b) = q
 * (upper_tail = true)を満たす u を求める。未知数を 0.5 以下に保つので 0 の
 * 近くでも相対精度を失わず、q も 0.5 以下なので有効桁を担う側の裾になる。
 *
 * Newton 法は t = log(u) に対する log(裾確率) で行う。裾確率は u のべき乗に
 * 近いため、1e-300 のような確率でも数回で収束する。評価のたびに t の区間を
 * 狭め、区間を外れる更新は二分法(下端が未定の間は下方への拡大)に置き換える
 * ので、反復は発散しない。
 *
 * @param a 第1パラメータ(正)
 * @param b 第2パラメータ(正)
 * @param q 目標の裾確率((0, 0.5])
 * @param upper_tail 上側の裾を解くなら true、下側なら false
 * @return [0, 0.5] の u。根が正の最小の double より小さい場合は 0
 * @throws std::runtime_error 反復が収束しない場合
 */
inline double betaincinv_tail(double a, double b, double q, bool upper_tail)
{
    constexpr double kTol = 4.0 * std::numeric_limits<double>::epsilon();
    constexpr int kMaxIter = 300;
    constexpr double kHalf = 0.5;
    constexpr double kQuarter = 0.25;

    // +1: 裾確率が u とともに増える(下側)、-1: 減る(上側)
    const double sign = upper_tail ? -1.0 : 1.0;
    const double log_q = std::log(q);
    const double lbeta_ab = lbeta(a, b);
    auto tail_at = [a, b, upper_tail](double u) {
        const std::pair<double, double> tails = betainc_tails(a, b, u);
        return upper_tail ? tails.second : tails.first;
    };

    // 根が正の最小の double より小さい: 0 を返す(アンダーフロー扱い)
    const double u_min = std::numeric_limits<double>::denorm_min();
    if (sign * (tail_at(u_min) - q) >= 0.0) {
        return 0.0;
    }

    // t = log(u) の区間。下端は評価値が目標に届かなくなるまで開いたままにする
    double t_lo = -std::numeric_limits<double>::infinity();
    double t_hi = std::log(kHalf);

    // 初期値。下側: u -> 0 で I_u(a, b) ~ u^a / (a B(a, b))。
    // 上側: 平均の近くから始め、区間付きの反復に任せる
    double t = upper_tail ? std::log(std::min(kQuarter, a / (a + b)))
                          : (log_q + std::log(a) + lbeta_ab) / a;
    if (!(t < t_hi)) {
        t = std::log(kQuarter);
    }

    for (int iter = 0; iter < kMaxIter; ++iter) {
        const double u = std::exp(t);
        // t が非常に小さいと exp() は 0 にアンダーフローし、裾確率は極限値になる
        double tail = upper_tail ? 1.0 : 0.0;
        if (u > 0.0) {
            tail = tail_at(u);
        }
        const double log_tail = std::log(tail);
        const double h = log_tail - log_q;
        if (std::abs(h) <= kTol) {
            return u;
        }
        if (sign * h < 0.0) {
            t_lo = t;
        } else {
            t_hi = t;
        }

        // d log(裾確率) / dt = sign * u * pdf(u) / 裾確率
        const double log_pdf = (a - 1.0) * t + (b - 1.0) * std::log1p(-u) - lbeta_ab;
        const double slope = sign * std::exp(t + log_pdf - log_tail);
        double t_new = t - h / slope;
        // 否定形の判定は NaN の更新も捕らえる
        if (!(t_new > t_lo && t_new < t_hi)) {
            if (std::isfinite(t_lo)) {
                t_new = 0.5 * (t_lo + t_hi);
            } else {
                t_new = t_hi - 2.0 * (std::abs(t_hi) + 1.0);
            }
        }
        // t の変化は u の相対変化にあたる
        if (std::abs(t_new - t) <= kTol * std::max(1.0, std::abs(t))) {
            return std::exp(t_new);
        }
        t = t_new;
    }
    throw std::runtime_error("statcpp::betaincinv: did not converge");
}

/**
 * @brief x と 1 - x を返す正則化不完全ベータ関数の逆関数
 *
 * 両方の値が相対精度を持つ。分位点が 1 に近いと 1 - x は x から復元できない
 * ため、補数を必要とする呼び出し側(f_quantile など)は betaincinv の代わりに
 * これを使う。
 *
 * @param a 第1パラメータ(正)
 * @param b 第2パラメータ(正)
 * @param p 確率((0, 1))
 * @return I_x(a, b) = p を満たす {x, 1 - x}
 * @throws std::runtime_error 反復が収束しない場合
 */
inline std::pair<double, double> betaincinv_pair(double a, double b, double p)
{
    constexpr double kHalf = 0.5;
    // 2つの裾確率の小さい方を扱う。p > 0.5 では 1 - p は正確
    const bool upper_tail = p > kHalf;
    const double q = upper_tail ? 1.0 - p : p;

    // 分位点が 0.5 のどちら側にあるかを判定する
    const std::pair<double, double> tails = betainc_tails(a, b, kHalf);
    const bool at_most_half = upper_tail ? (tails.second <= q) : (tails.first >= q);
    if (at_most_half) {
        const double x = betaincinv_tail(a, b, q, upper_tail);
        return {x, 1.0 - x};
    }
    // 代わりに y = 1 - x を解く: x における (a, b) の下側は y における (b, a) の上側
    const double y = betaincinv_tail(b, a, q, !upper_tail);
    return {1.0 - y, y};
}

}  // namespace detail

/**
 * @brief 正則化不完全ベータ関数の逆関数 (Inverse regularized incomplete beta function)
 *
 * I_x(a, b) = p を満たす x を計算します（分位点関数）。
 *
 * @param a 第1パラメータ (first parameter, must be positive)
 * @param b 第2パラメータ (second parameter, must be positive)
 * @param p 確率値 (probability value, must be in [0, 1])
 * @return I_x(a, b) = p を満たす x。引数が NaN なら NaN
 * @throws std::domain_error パラメータが無効な場合 (if parameters are invalid)
 * @throws std::runtime_error 反復が収束しない場合
 *
 * @note x と 1 - x の小さい方を、p と 1 - p の小さい方に対して解く。裾確率の
 *       対数に対する区間付き Newton 法を用いる。結果は両側の裾で相対精度を
 *       保ち、倍精度の限界に近い確率でも同様である。正の最小の double より
 *       小さい分位点は 0 を返す。
 */
inline double betaincinv(double a, double b, double p)
{
    // 引数が NaN なら R の qbeta() と同じく NaN を返す(docs-ja/NAN_POLICY.md)
    if (std::isnan(a) || std::isnan(b) || std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a <= 0.0 || b <= 0.0) {
        throw std::domain_error("statcpp::betaincinv: parameters must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::domain_error("statcpp::betaincinv: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return 1.0;

    return detail::betaincinv_pair(a, b, p).first;
}

// ============================================================================
// Error Function (erf / erfc)
// ============================================================================

/**
 * @brief 誤差関数 (Error function)
 *
 * 誤差関数 erf(x) を計算します。
 * Computes the error function erf(x).
 *
 * @param x 引数 (argument)
 * @return erf(x)
 *
 * @note C++標準ライブラリの std::erf を使用（完全精度）
 */
inline double erf(double x)
{
    return std::erf(x);
}

/**
 * @brief 相補誤差関数 (Complementary error function)
 *
 * 相補誤差関数 erfc(x) = 1 - erf(x) を計算します。
 * Computes the complementary error function erfc(x) = 1 - erf(x).
 *
 * @param x 引数 (argument)
 * @return erfc(x)
 *
 * @note C++標準ライブラリの std::erfc を使用（桁落ちを回避）
 */
inline double erfc(double x)
{
    return std::erfc(x);
}

// ============================================================================
// Normal Distribution CDF and Quantile (Φ and Φ⁻¹)
// ============================================================================

/**
 * @brief 標準正規分布の累積分布関数 (Standard normal CDF)
 *
 * 標準正規分布の累積分布関数 Φ(x) を計算します。
 * Computes the cumulative distribution function Φ(x) of the standard normal distribution.
 *
 * @param x 引数 (argument)
 * @return Φ(x) = P(Z ≤ x) where Z ~ N(0, 1)
 */
inline double norm_cdf(double x)
{
    // Evaluated through erfc rather than as 0.5 (1 + erf(x / sqrt(2))). In the
    // left tail erf approaches -1, so that sum cancels catastrophically: it loses
    // all significance below x = -5.8 and underflows to exactly zero below
    // x = -8.33, where the true value is still far inside the representable
    // range. The complementary form is computed directly by std::erfc and stays
    // accurate over the whole domain.
    return 0.5 * erfc(-x / sqrt_2);
}

/**
 * @brief 標準正規分布の上側確率 (Standard normal survival function)
 *
 * Z ~ N(0, 1) に対する上側確率 P(Z > x) を計算します。
 *
 * @param x 引数 (argument)
 * @return P(Z > x)
 *
 * @note 数学的には 1 - norm_cdf(x) と同じですが、引き算で補数を作ると上側の裾で
 *       有効数字を失います。x = 8 の時点で既に 7% ずれ、x = 8.30 以降は厳密に 0 を
 *       返します（真の値はまだ十分表現可能な範囲にあります）。erfc を直接評価する
 *       ことで 1e-299 程度まで精度を保ちます。
 * @note z 統計量から p 値を作る場合など、上側確率が必要な場面では
 *       1 - norm_cdf(x) ではなく本関数を使用してください。
 */
inline double norm_sf(double x)
{
    return 0.5 * erfc(x / sqrt_2);
}

/**
 * @brief 標準正規分布の逆累積分布関数 (Standard normal quantile function)
 *
 * 標準正規分布の分位点関数 Φ⁻¹(p) を計算します。
 * Computes the quantile function Φ⁻¹(p) of the standard normal distribution.
 *
 * @param p 確率値 (probability, must be in (0, 1))
 * @return x such that Φ(x) = p
 *
 * @note Reference: https://home.online.no/~pjacklam/notes/invnorm/
 * @note Acklam のアルゴリズムによる有理関数近似 (Rational approximation by Acklam's algorithm)
 */
inline double norm_quantile(double p)
{
    if (p <= 0.0) {
        return -std::numeric_limits<double>::infinity();
    }
    if (p >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }

    // Coefficients for rational approximation
    static const double a[6] = {
        -3.969683028665376e+01,
         2.209460984245205e+02,
        -2.759285104469687e+02,
         1.383577518672690e+02,
        -3.066479806614716e+01,
         2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,
         1.615858368580409e+02,
        -1.556989798598866e+02,
         6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
         4.374664141464968e+00,
         2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,
         3.224671290700398e-01,
         2.445134137142996e+00,
         3.754408661907416e+00
    };

    const double p_low  = 0.02425;
    const double p_high = 1.0 - p_low;

    double q, r;

    if (p < p_low) {
        // Rational approximation for lower region
        q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    } else if (p <= p_high) {
        // Rational approximation for central region
        q = p - 0.5;
        r = q * q;
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
    } else {
        // Rational approximation for upper region
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
    }
}

// ============================================================================
// Lower Incomplete Gamma Function (for chi-square, gamma distributions)
// ============================================================================

namespace detail {

/// 対数前因子に Stirling 級数を使う形状の下限(打ち切り誤差は 1e-17 未満)
inline constexpr double kGammaincStirlingMinShape = 20.0;
/// t - log(1 + t) をべき級数で足し上げる |t| の上限
inline constexpr double kLog1pmxSeriesLimit = 0.1;
/// どの形状にも許す反復回数
inline constexpr double kGammaincBaseIterations = 200.0;
/// sqrt(a) あたりの追加反復回数: x = a のすぐ下では級数が約 9 sqrt(a) 項を要する
inline constexpr double kGammaincIterationsPerSqrtShape = 20.0;
/// 反復回数の絶対上限. 形状が約 1e12 を超えると級数が到達し得る
inline constexpr double kGammaincMaxIterations = 1e7;
/// 連分数の収束判定(数 ulp. 丸め誤差で判定が成立しなくなるのを防ぐ)
inline constexpr double kGammaincCfTol = 4.0 * std::numeric_limits<double>::epsilon();

/**
 * @brief Stirling 補正項 lgamma(a) - ((a - 0.5) log(a) - a + log(sqrt(2 pi)))
 *
 * 漸近級数の5項を使う. a >= kGammaincStirlingMinShape では,
 * 最初に省いた項は 1e-17 未満になる.
 *
 * @param a 引数(a >= kGammaincStirlingMinShape)
 * @return 補正項
 */
inline double stirling_correction(double a)
{
    const double r = 1.0 / a;
    const double r2 = r * r;
    return r * (1.0 / 12.0 - r2 * (1.0 / 360.0 - r2 * (1.0 / 1260.0 - r2 * (1.0 / 1680.0 - r2 / 1188.0))));
}

/**
 * @brief log(x^a e^(-x) / Gamma(a)). 不完全ガンマ関数の両展開に共通の前因子
 *
 * そのまま書くと3つの項はそれぞれ約 a log(a) で, 打ち消し合って約 log(a) / 2 になるため,
 * 約 a * eps の絶対誤差が残る(a = 1e6 で 1e-10). kGammaincStirlingMinShape 以上では,
 * t = (x - a) / a として
 * -a (t - log(1 + t)) + log(a) / 2 - log(sqrt(2 pi)) - stirling_correction(a)
 * の形で計算し, この打ち消しを避ける. |t| が小さいとき t - log(1 + t) は級数で足す.
 *
 * @param a 形状パラメータ(正の有限値)
 * @param x 評価点(正の有限値)
 * @return 対数前因子(-infinity になり得る)
 */
inline double gammainc_log_prefactor(double a, double x)
{
    if (a < kGammaincStirlingMinShape) {
        return a * std::log(x) - x - lgamma(a);
    }

    const double t = (x - a) / a;
    double t_minus_log1p = 0.0;
    if (std::abs(t) < kLog1pmxSeriesLimit) {
        // t - log(1 + t) = t^2/2 - t^3/3 + t^4/4 - ...
        const double eps = std::numeric_limits<double>::epsilon();
        double power = -t;
        for (int k = 2; k < 64; ++k) {
            power *= -t;
            const double term = power / static_cast<double>(k);
            t_minus_log1p += term;
            if (std::abs(term) <= eps * std::abs(t_minus_log1p)) {
                break;
            }
        }
    } else {
        // x / a が 0 に近くても log(x / a) は相対精度を保つ
        t_minus_log1p = t - std::log(x / a);
    }
    return -a * t_minus_log1p + 0.5 * std::log(a) - log_sqrt_2_pi - stirling_correction(a);
}

/**
 * @brief 下側・上側の正則化不完全ガンマ関数 {P(a, x), Q(a, x)}
 *
 * Numerical Recipes と同じく, x < a + 1 では級数, それ以外では連分数を使う.
 * 選んだ展開が直接計算する側の確率は完全な相対精度を保ち, 他方はその補数になる.
 * x = a のすぐ下では級数が O(sqrt(a)) 項を要するため, 反復回数の上限を sqrt(a) に比例して増やす.
 * 連分数は通常数項で収束するが, 2^53 以上の形状で x ≈ a では破綻する(a + 1 が a に丸められる.
 * 0.7.0 レビューの課題 R28). どちらの展開でも非有限値が出たら, NaN を返さずに例外を送出する(v0.8.0 から).
 *
 * @param a 形状パラメータ(正であること)
 * @param x 評価点(正であること)
 * @return {P(a, x), Q(a, x)}. a か x が NaN または無限大なら両方 NaN
 * @throws std::runtime_error x = a 付近で不完全ガンマ関数を評価できない場合. 級数が収束しない(形状が約 1e12 超)か,
 *         連分数が破綻する(形状が 2^53 ≈ 9e15 以上)
 */
inline std::pair<double, double> gammainc_tails(double a, double x)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(a) || !std::isfinite(x)) {
        return {nan, nan};
    }

    const double eps = std::numeric_limits<double>::epsilon();
    const double budget = std::min(kGammaincBaseIterations + kGammaincIterationsPerSqrtShape * std::sqrt(a),
                                   kGammaincMaxIterations);
    const long long max_iter = static_cast<long long>(budget);
    const double log_prefactor = gammainc_log_prefactor(a, x);

    if (x < a + 1.0) {
        // 級数: P(a, x) = x^a e^(-x) / Gamma(a) * sum_n x^n / (a (a + 1) ... (a + n))
        double term = 1.0 / a;
        double sum = term;
        bool converged = false;
        for (long long n = 1; n <= max_iter; ++n) {
            term *= x / (a + static_cast<double>(n));
            sum += term;
            if (term < eps * sum) {
                converged = true;
                break;
            }
        }
        if (!converged || !std::isfinite(sum)) {
            // 非有限の和は確率になりえない. NaN を返さずに報告する
            throw std::runtime_error("statcpp::gammainc: series did not converge");
        }
        const double lower = sum * std::exp(log_prefactor);
        return {lower, 1.0 - lower};
    }

    // Q(a, x) の連分数(修正 Lentz 法)
    const double tiny = std::numeric_limits<double>::min();
    double b = x + 1.0 - a;
    double c = 1.0 / tiny;
    double d = 1.0 / b;
    double h = d;
    bool converged = false;
    for (long long i = 1; i <= max_iter; ++i) {
        const double di = static_cast<double>(i);
        const double an = -di * (di - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < tiny) d = tiny;
        c = b + an / c;
        if (std::abs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        // 形状が 2^53 以上では a + 1 が a に丸められ, b が 0 になって漸化式が Inf や NaN を生む.
        // 下の収束判定ではそれを検出できない(レビュー R28)
        if (!std::isfinite(h)) {
            break;
        }
        if (std::abs(del - 1.0) < kGammaincCfTol) {
            converged = true;
            break;
        }
    }
    if (!converged || !std::isfinite(h)) {
        throw std::runtime_error("statcpp::gammainc: continued fraction did not converge");
    }
    const double upper = std::exp(log_prefactor) * h;
    return {1.0 - upper, upper};
}

/**
 * @brief ガンマ分布の裾の方程式 P(a, x) = q または Q(a, x) = q を解く
 *
 * q は2つの裾確率のうち小さい方なので, どれほど小さくても有効数字を保つ.
 * t = log(x) に対して log(裾確率) の Newton 法を行う. この変数では裾はどちらの方向にも直線に近い.
 * 評価のたびに t の区間を狭め, 区間外に出るステップは二分法に置き換える.
 * 片端がまだ開いている間は区間を広げるので, 反復は発散しない.
 *
 * @param a 形状パラメータ(正の有限値)
 * @param q 目標の裾確率((0, 0.5] の範囲)
 * @param upper_tail true なら Q(a, x) = q を, false なら P(a, x) = q を解く
 * @return x. 下側の根が正の最小の double を下回る場合は 0
 * @throws std::runtime_error 反復が収束しない場合
 */
inline double gammaincinv_tail(double a, double q, bool upper_tail)
{
    constexpr double kTol = 4.0 * std::numeric_limits<double>::epsilon();
    constexpr int kMaxIter = 300;
    constexpr double kWilsonHilfertyMinShape = 1.0;

    // +1: 裾確率は x とともに増える(下側). -1: 減る(上側)
    const double sign = upper_tail ? -1.0 : 1.0;
    const double log_q = std::log(q);
    auto tail_at = [a, upper_tail](double x) {
        if (x <= 0.0) {
            return upper_tail ? 1.0 : 0.0;
        }
        if (!std::isfinite(x)) {
            return upper_tail ? 0.0 : 1.0;
        }
        const std::pair<double, double> tails = gammainc_tails(a, x);
        return upper_tail ? tails.second : tails.first;
    };

    // 根が正の最小の double を下回る: 0 を返す(アンダーフロー扱い)
    if (!upper_tail && tail_at(std::numeric_limits<double>::denorm_min()) >= q) {
        return 0.0;
    }

    // 初期値: a > 1 は Wilson-Hilferty 近似, それ以外は各裾の主要項
    // (x -> 0 で P(a, x) ~ x^a / Gamma(a + 1), a <= 1 かつ x が大きいとき Q(a, x) ~ e^(-x))
    double t = 0.0;
    if (a > kWilsonHilfertyMinShape) {
        const double z = upper_tail ? -norm_quantile(q) : norm_quantile(q);
        const double v = 1.0 - 1.0 / (9.0 * a) + z * std::sqrt(1.0 / (9.0 * a));
        t = v > 0.0 ? std::log(a) + 3.0 * std::log(v) : (log_q + lgamma(a + 1.0)) / a;
    } else {
        t = upper_tail ? std::log(-log_q) : (log_q + lgamma(a + 1.0)) / a;
    }

    double t_lo = -std::numeric_limits<double>::infinity();
    double t_hi = std::numeric_limits<double>::infinity();
    for (int iter = 0; iter < kMaxIter; ++iter) {
        const double x = std::exp(t);
        const double tail = tail_at(x);
        const double log_tail = std::log(tail);
        const double h = log_tail - log_q;
        if (std::abs(h) <= kTol) {
            return x;
        }
        if (sign * h < 0.0) {
            t_lo = t;
        } else {
            t_hi = t;
        }

        // d log(裾確率) / dt = sign * x * pdf(x) / 裾確率. x * pdf(x) = x^a e^(-x) / Gamma(a)
        const double slope = sign * std::exp(gammainc_log_prefactor(a, x) - log_tail);
        double t_new = t - h / slope;
        // 否定形の判定で NaN のステップも捕まえる
        if (!(t_new > t_lo && t_new < t_hi)) {
            if (std::isfinite(t_lo) && std::isfinite(t_hi)) {
                t_new = 0.5 * (t_lo + t_hi);
            } else if (std::isfinite(t_hi)) {
                t_new = t_hi - 2.0 * (std::abs(t_hi) + 1.0);
            } else {
                t_new = t_lo + 2.0 * (std::abs(t_lo) + 1.0);
            }
        }
        // t の変化は x の相対変化に等しい
        const double scale = kTol * std::max(1.0, std::abs(t));
        if (std::abs(t_new - t) <= scale || t_hi - t_lo <= scale) {
            return std::exp(t_new);
        }
        t = t_new;
    }
    throw std::runtime_error("statcpp::gammainc_lower_inv: did not converge");
}

}  // namespace detail

/**
 * @brief 下側正則化不完全ガンマ関数 (Lower regularized incomplete gamma function)
 *
 * 下側正則化不完全ガンマ関数 P(a, x) = γ(a, x) / Γ(a) を計算します。
 * Computes the lower regularized incomplete gamma function P(a, x) = γ(a, x) / Γ(a).
 *
 * @param a 形状パラメータ (shape parameter, must be positive)
 * @param x 積分上限 (upper limit of integration, must be non-negative)
 * @return P(a, x)
 * @throws std::domain_error パラメータが無効な場合 (if parameters are invalid)
 * @throws std::runtime_error x = a 付近で不完全ガンマ関数を評価できない場合. 級数が収束しない(形状が約 1e12 超)か,
 *         連分数が破綻する(形状が 2^53 ≈ 9e15 以上)
 *
 * @note x < a + 1 の場合は級数展開、x ≥ a + 1 の場合は連分数展開を使用
 * Uses series expansion for x < a + 1, continued fraction for x ≥ a + 1
 * @note 反復回数の上限は sqrt(a) に比例し, 前因子は桁落ちなしで計算するため,
 *       大きい形状(x = a での a = 1e6 など)でも精度を保つ
 */
inline double gammainc_lower(double a, double x)
{
    if (a <= 0.0) {
        throw std::domain_error("statcpp::gammainc_lower: a must be positive");
    }
    if (x < 0.0) {
        throw std::domain_error("statcpp::gammainc_lower: x must be non-negative");
    }
    if (x == 0.0) return 0.0;

    return detail::gammainc_tails(a, x).first;
}

/**
 * @brief 上側正則化不完全ガンマ関数 (Upper regularized incomplete gamma function)
 *
 * 上側正則化不完全ガンマ関数 Q(a, x) = Γ(a, x) / Γ(a) = 1 - P(a, x) を計算します。
 * Computes the upper regularized incomplete gamma function Q(a, x) = Γ(a, x) / Γ(a) = 1 - P(a, x).
 *
 * @param a 形状パラメータ (shape parameter, must be positive)
 * @param x 積分下限 (lower limit of integration, must be non-negative)
 * @return Q(a, x)
 * @throws std::domain_error パラメータが無効な場合 (if parameters are invalid)
 * @throws std::runtime_error x = a 付近で不完全ガンマ関数を評価できない場合. 級数が収束しない(形状が約 1e12 超)か,
 *         連分数が破綻する(形状が 2^53 ≈ 9e15 以上)
 * @note 1 - P(a, x) ではなく直接計算するため, 小さい Q も相対精度を保つ
 *       (Q(1, 50) = 1.9e-22. v0.7.0 より前は 0)
 */
inline double gammainc_upper(double a, double x)
{
    if (a <= 0.0) {
        throw std::domain_error("statcpp::gammainc_upper: a must be positive");
    }
    if (x < 0.0) {
        throw std::domain_error("statcpp::gammainc_upper: x must be non-negative");
    }
    if (x == 0.0) return 1.0;

    return detail::gammainc_tails(a, x).second;
}

/**
 * @brief 下側正則化不完全ガンマ関数の逆関数 (Inverse lower regularized incomplete gamma function)
 *
 * P(a, x) = p を満たす x を計算します。
 * Computes x such that P(a, x) = p.
 *
 * @param a 形状パラメータ (shape parameter, must be positive)
 * @param p 確率値 (probability value, must be in [0, 1])
 * @return P(a, x) = p を満たす x. 引数が NaN なら NaN
 * @throws std::domain_error パラメータが無効な場合 (if parameters are invalid)
 * @throws std::runtime_error 反復が収束しない場合
 *
 * @note P(a, x) = p と Q(a, x) = 1 - p のうち確率が小さい方を, log(x) に対する
 *       裾確率の対数の区間付き Newton 法で解く. 結果は両側の裾で要求した確率に
 *       完全な相対精度で一致する. 正の最小の double を下回る分位点は 0 を返す.
 */
inline double gammainc_lower_inv(double a, double p)
{
    // NaN の引数には NaN を返す(R の qgamma() と同じ. docs/NAN_POLICY.md)
    if (std::isnan(a) || std::isnan(p)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a <= 0.0) {
        throw std::domain_error("statcpp::gammainc_lower_inv: a must be positive");
    }
    if (p < 0.0 || p > 1.0) {
        throw std::domain_error("statcpp::gammainc_lower_inv: p must be in [0, 1]");
    }
    if (p == 0.0) return 0.0;
    if (p == 1.0) return std::numeric_limits<double>::infinity();

    constexpr double kHalf = 0.5;
    // 2つの裾確率のうち小さい方を使う. p > 0.5 では 1 - p は厳密
    if (p > kHalf) {
        return detail::gammaincinv_tail(a, 1.0 - p, true);
    }
    return detail::gammaincinv_tail(a, p, false);
}

} // namespace statcpp
