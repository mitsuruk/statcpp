/**
 * @file survival.hpp
 * @brief 生存時間解析の関数
 *
 * Kaplan-Meier推定、Log-rank検定、Nelson-Aalen推定など、
 * 生存時間解析に関する関数を提供します。
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "statcpp/continuous_distributions.hpp"
#include "statcpp/nan_utils.hpp"

namespace statcpp {

// ============================================================================
// Kaplan-Meier Estimator
// ============================================================================

/**
 * @brief Kaplan-Meier 推定の結果
 *
 * 生存曲線の推定結果を保持します。
 */
struct kaplan_meier_result {
    std::vector<double> times;              ///< イベント時刻
    std::vector<double> survival;           ///< 生存確率
    std::vector<double> se;                 ///< 標準誤差（Greenwood の公式）
    std::vector<double> ci_lower;           ///< 95%信頼区間下限
    std::vector<double> ci_upper;           ///< 95%信頼区間上限
    std::vector<std::size_t> n_at_risk;     ///< リスク集合のサイズ
    std::vector<std::size_t> n_events;      ///< 各時点でのイベント数
    std::vector<std::size_t> n_censored;    ///< 各時点での打ち切り数
};

/**
 * @brief Kaplan-Meier 生存曲線を推定
 *
 * 打ち切りデータを含む生存時間データから生存曲線を推定します。
 * Greenwood の公式により標準誤差を計算し、95%信頼区間を提供します。
 *
 * @param times 観測時間のベクトル
 * @param events イベント発生フラグ（true = イベント発生、false = 打ち切り）
 * @return Kaplan-Meier推定の結果
 * @throws std::invalid_argument timesとeventsのサイズが異なる場合、またはデータが空の場合
 *
 * @note R の既定と同じく、NaN を含む組を除去してから計算する(docs-ja/NAN_POLICY.md)。
 * @note 区間は対数区間 exp(log S ± z se/S) で, z は 1.96(両側95%)に固定. R の survfit の既定
 *       conf.type = "log" と同じで, 信頼水準は変えられない. S = 0 または S = 1 では区間が [S, S] になる.
 *       S = 0 で R は NA を返す.
 * @note 結果は原点 t = 0, S = 1 から始まる. 時間は正を想定する. t <= 0 の事象があると時間軸が増加列にならない.
 */
inline kaplan_meier_result kaplan_meier(
    const std::vector<double>& times,
    const std::vector<bool>& events)
{
    if (times.size() != events.size()) {
        throw std::invalid_argument("statcpp::kaplan_meier: times and events must have same length");
    }
    if (times.empty()) {
        throw std::invalid_argument("statcpp::kaplan_meier: empty data");
    }
    if (detail::has_nan(times.begin(), times.end())) {
        // R の survfit(na.omit)と同じく、時刻が NaN の観測を除去する(docs-ja/NAN_POLICY.md)
        const auto [clean_times, clean_events] = detail::drop_nan_pairs(times.begin(), times.end(), events.begin());
        return kaplan_meier(clean_times, clean_events);
    }

    std::size_t n = times.size();

    // インデックスを時間でソート
    std::vector<std::size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
              [&times](std::size_t i, std::size_t j) {
                  return times[i] < times[j];
              });

    kaplan_meier_result result;
    result.times.push_back(0.0);
    result.survival.push_back(1.0);
    result.se.push_back(0.0);
    result.n_at_risk.push_back(n);
    result.n_events.push_back(0);
    result.n_censored.push_back(0);

    double S = 1.0;  // 累積生存確率
    double var_sum = 0.0;  // Greenwood の分散項の累積和
    std::size_t n_risk = n;  // リスク集合のサイズ

    std::size_t i = 0;
    while (i < n) {
        double t = times[indices[i]];

        // この時点でのイベント数と打ち切り数をカウント
        std::size_t d = 0;  // イベント数
        std::size_t c = 0;  // 打ち切り数

        do {  // i の観測は必ず時刻 t に属するので、必ず前進する
            if (events[indices[i]]) {
                d++;
            } else {
                c++;
            }
            i++;
        } while (i < n && times[indices[i]] == t);

        // イベントがあった場合のみ生存確率を更新
        if (d > 0) {
            double q = static_cast<double>(d) / static_cast<double>(n_risk);
            S *= (1.0 - q);

            // Greenwood の分散
            if (n_risk > d) {
                var_sum += static_cast<double>(d) /
                          (static_cast<double>(n_risk) * static_cast<double>(n_risk - d));
            }

            double se = S * std::sqrt(var_sum);

            // 95% 信頼区間（対数変換）
            double z = 1.96;
            double ci_lower, ci_upper;
            if (S > 0 && S < 1) {
                double log_S = std::log(S);
                double se_log = se / S;
                ci_lower = std::exp(log_S - z * se_log);
                ci_upper = std::exp(log_S + z * se_log);
                ci_lower = std::max(0.0, ci_lower);
                ci_upper = std::min(1.0, ci_upper);
            } else {
                ci_lower = S;
                ci_upper = S;
            }

            result.times.push_back(t);
            result.survival.push_back(S);
            result.se.push_back(se);
            result.ci_lower.push_back(ci_lower);
            result.ci_upper.push_back(ci_upper);
            result.n_at_risk.push_back(n_risk);
            result.n_events.push_back(d);
            result.n_censored.push_back(c);
        }

        n_risk -= (d + c);
    }

    // 最初の点の信頼区間を設定
    result.ci_lower.insert(result.ci_lower.begin(), 1.0);
    result.ci_upper.insert(result.ci_upper.begin(), 1.0);

    return result;
}

// ============================================================================
// Log-rank Test
// ============================================================================

/**
 * @brief Log-rank 検定の結果
 *
 * 2群の生存曲線の比較検定の結果を保持します。
 */
struct logrank_result {
    double statistic;     ///< 検定統計量（χ²）
    double p_value;       ///< p値
    std::size_t df;       ///< 自由度
    double expected1;     ///< グループ1の期待イベント数
    double expected2;     ///< グループ2の期待イベント数
    std::size_t observed1; ///< グループ1の観測イベント数
    std::size_t observed2; ///< グループ2の観測イベント数
};

/**
 * @brief Log-rank 検定（2群の生存曲線の比較）
 *
 * 2つのグループの生存曲線が等しいかどうかを検定します。
 * 各時点でのリスク集合を考慮した非パラメトリック検定です。
 *
 * @param times1 グループ1の観測時間
 * @param events1 グループ1のイベント発生フラグ
 * @param times2 グループ2の観測時間
 * @param events2 グループ2のイベント発生フラグ
 * @return Log-rank検定の結果
 * @throws std::invalid_argument timesとeventsのサイズが一致しない場合、またはデータが空の場合
 * @note 時刻が NaN の観測は、R の survdiff と同じく除く（docs-ja/NAN_POLICY.md）。
 */
inline logrank_result logrank_test(
    const std::vector<double>& times1,
    const std::vector<bool>& events1,
    const std::vector<double>& times2,
    const std::vector<bool>& events2)
{
    if (times1.size() != events1.size() || times2.size() != events2.size()) {
        throw std::invalid_argument("statcpp::logrank_test: times and events must have same length");
    }
    if (times1.empty() || times2.empty()) {
        throw std::invalid_argument("statcpp::logrank_test: empty data");
    }
    // 時刻が NaN の観測は、R の survdiff(na.omit)と kaplan_meier() と同じく除く
    //（docs-ja/NAN_POLICY.md）。NaN を含む時刻の並べ替えは未定義動作で、同じ時刻を二重に
    // 数えていた（レビュー R35）
    if (detail::has_nan(times1.begin(), times1.end()) || detail::has_nan(times2.begin(), times2.end())) {
        const auto [clean_times1, clean_events1] =
            detail::drop_nan_pairs(times1.begin(), times1.end(), events1.begin());
        const auto [clean_times2, clean_events2] =
            detail::drop_nan_pairs(times2.begin(), times2.end(), events2.begin());
        return logrank_test(clean_times1, clean_events1, clean_times2, clean_events2);
    }

    // すべてのユニークな時刻を取得してソート
    std::vector<double> all_times;
    all_times.reserve(times1.size() + times2.size());
    for (double t : times1) all_times.push_back(t);
    for (double t : times2) all_times.push_back(t);
    std::sort(all_times.begin(), all_times.end());
    all_times.erase(std::unique(all_times.begin(), all_times.end()), all_times.end());

    // リスク集合とイベント数を時刻ごとに計算
    std::size_t O1 = 0;  // グループ1の観測イベント数
    std::size_t O2 = 0;  // グループ2の観測イベント数
    double E1 = 0.0;     // グループ1の期待イベント数
    double var = 0.0;    // 分散

    // 各時刻でイベントが発生したか
    for (double t : all_times) {
        // この時刻より大きい（または等しい）観測数 = リスク集合
        std::size_t n1_risk = 0;
        std::size_t n2_risk = 0;
        std::size_t d1 = 0;  // グループ1のイベント数
        std::size_t d2 = 0;  // グループ2のイベント数

        for (std::size_t i = 0; i < times1.size(); ++i) {
            if (times1[i] >= t) {
                n1_risk++;
            }
            if (times1[i] == t && events1[i]) {
                d1++;
            }
        }

        for (std::size_t i = 0; i < times2.size(); ++i) {
            if (times2[i] >= t) {
                n2_risk++;
            }
            if (times2[i] == t && events2[i]) {
                d2++;
            }
        }

        std::size_t d = d1 + d2;  // 全イベント数
        std::size_t n_risk = n1_risk + n2_risk;  // 全リスク数

        if (d > 0 && n_risk > 0) {
            O1 += d1;
            O2 += d2;

            double e1 = static_cast<double>(n1_risk) * static_cast<double>(d) /
                       static_cast<double>(n_risk);
            E1 += e1;

            // 分散（超幾何分布の分散）
            if (n_risk > 1) {
                var += static_cast<double>(n1_risk) * static_cast<double>(n2_risk) *
                       static_cast<double>(d) * static_cast<double>(n_risk - d) /
                       (static_cast<double>(n_risk) * static_cast<double>(n_risk) *
                        static_cast<double>(n_risk - 1));
            }
        }
    }

    double E2 = static_cast<double>(O1 + O2) - E1;

    // 検定統計量
    double stat = 0.0;
    if (var > 0) {
        double diff = static_cast<double>(O1) - E1;
        stat = (diff * diff) / var;
    }

    // p値（χ²分布、自由度1）
    double p_value = statcpp::chisq_sf(stat, 1.0);

    return {stat, p_value, 1, E1, E2, O1, O2};
}

// ============================================================================
// Median Survival Time
// ============================================================================

/**
 * @brief 中央生存時間を計算
 *
 * 生存確率が50%となる時刻を返します。
 * 50%に達しない場合はNaNを返します。
 *
 * @param km Kaplan-Meier推定の結果
 * @return 中央生存時間（50%に達しない場合はNaN）
 * @note R の survfit に従う(v0.8.0 から). S(t) がある区間でちょうど 0.5 なら, その区間の中点
 *       (t_i + t_{i+1}) / 2(t_{i+1} は次の事象時刻)を返す. 後に事象がなければ t_i を返す.
 *       一致の判定には R と同じく許容差 sqrt(機械イプシロン) を使う.
 */
inline double median_survival_time(const kaplan_meier_result& km)
{
    // R の survfit と同じく, S(t) が最初に 0.5 を下回る時刻を返す. S(t) が 0.5 にとどまる場合は
    // (積の丸めを許すため sqrt(eps) の許容差で判定), その時刻と次の事象時刻の中点を返す.
    // 後に事象がなければその時刻を返す
    const double tolerance = std::sqrt(std::numeric_limits<double>::epsilon());
    for (std::size_t i = 0; i < km.survival.size(); ++i) {
        if (std::abs(km.survival[i] - 0.5) < tolerance) {
            if (i + 1 < km.survival.size()) {
                return (km.times[i] + km.times[i + 1]) / 2.0;
            }
            return km.times[i];
        }
        if (km.survival[i] < 0.5) {
            return km.times[i];
        }
    }
    // 50% に達しない場合は NaN を返す
    return std::numeric_limits<double>::quiet_NaN();
}

// ============================================================================
// Hazard Rate (Actuarial Method)
// ============================================================================

/**
 * @brief ハザード率の結果
 *
 * 各時点でのハザード率と累積ハザードを保持します。
 */
struct hazard_rate_result {
    std::vector<double> times;          ///< 区間の開始時刻
    std::vector<double> hazard;         ///< ハザード率
    std::vector<double> cumulative_hazard;  ///< 累積ハザード
};

/**
 * @brief Nelson-Aalen 累積ハザード推定
 *
 * Nelson-Aalen推定量を用いて累積ハザード関数 H(t) を推定します。
 * 打ち切りデータを含む生存時間データに対応しています。
 *
 * @note Nelson-Aalen推定量は累積ハザード関数のノンパラメトリック推定量です：
 *       H(t) = Σ_{t_i ≤ t} d_i / n_i
 *       ここで d_i は時点 t_i でのイベント数、n_i はリスク集合のサイズです。
 *
 *       累積ハザードと生存関数の関係：
 *       - S(t) = exp(-H(t)) （指数変換による近似）
 *       - Kaplan-Meier推定量は S(t) = Π(1 - d_i/n_i) を直接推定
 *       - 小さいイベント確率では両者はほぼ一致
 *
 *       Nelson-Aalen推定の利点：
 *       - 信頼区間の構成がより単純（分散は Σd_i/n_i² で推定）
 *       - Cox回帰のベースラインハザード推定（Breslow推定量）と整合的
 *
 * @param times 観測時間のベクトル
 * @param events イベント発生フラグ（true = イベント発生、false = 打ち切り）
 * @return ハザード率の推定結果
 * @throws std::invalid_argument timesとeventsのサイズが異なる場合、またはデータが空の場合
 *
 * @note R の既定と同じく、NaN を含む組を除去してから計算する(docs-ja/NAN_POLICY.md)。
 * @note 結果は原点 t = 0, H = 0 から始まる. 時間は正を想定する. t <= 0 の事象があると時間軸が増加列にならない.
 */
inline hazard_rate_result nelson_aalen(
    const std::vector<double>& times,
    const std::vector<bool>& events)
{
    if (times.size() != events.size()) {
        throw std::invalid_argument("statcpp::nelson_aalen: times and events must have same length");
    }
    if (times.empty()) {
        throw std::invalid_argument("statcpp::nelson_aalen: empty data");
    }
    if (detail::has_nan(times.begin(), times.end())) {
        // R の survfit(na.omit)と同じく、時刻が NaN の観測を除去する(docs-ja/NAN_POLICY.md)
        const auto [clean_times, clean_events] = detail::drop_nan_pairs(times.begin(), times.end(), events.begin());
        return nelson_aalen(clean_times, clean_events);
    }

    std::size_t n = times.size();

    // インデックスを時間でソート
    std::vector<std::size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    std::sort(indices.begin(), indices.end(),
              [&times](std::size_t i, std::size_t j) {
                  return times[i] < times[j];
              });

    hazard_rate_result result;
    result.times.push_back(0.0);
    result.hazard.push_back(0.0);
    result.cumulative_hazard.push_back(0.0);

    double H = 0.0;  // 累積ハザード
    std::size_t n_risk = n;

    std::size_t i = 0;
    while (i < n) {
        double t = times[indices[i]];
        std::size_t d = 0;
        std::size_t c = 0;

        do {  // i の観測は必ず時刻 t に属するので、必ず前進する
            if (events[indices[i]]) {
                d++;
            } else {
                c++;
            }
            i++;
        } while (i < n && times[indices[i]] == t);

        if (d > 0 && n_risk > 0) {
            double h = static_cast<double>(d) / static_cast<double>(n_risk);
            H += h;

            result.times.push_back(t);
            result.hazard.push_back(h);
            result.cumulative_hazard.push_back(H);
        }

        n_risk -= (d + c);
    }

    return result;
}

} // namespace statcpp
