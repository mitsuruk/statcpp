/**
 * @file multivariate.hpp
 * @brief 多変量解析の関数
 *
 * 共分散行列、相関行列、主成分分析（PCA）、データの標準化など、
 * 多変量データの解析に関する関数を提供します。
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "statcpp/nan_utils.hpp"
#include "statcpp/linear_regression.hpp"  // detail::validate_matrix_structure 用

namespace statcpp {

// ============================================================================
// Covariance Matrix
// ============================================================================

/**
 * @brief 標本共分散行列を計算
 *
 * 多変量データの共分散行列を計算します。
 * データは行=観測、列=変数の形式で渡します。
 *
 * @param data 行列データ（行=観測、列=変数）
 * @return 共分散行列（p x p）
 * @throws std::invalid_argument データが空の場合、行の列数が一致しない場合、または観測数が2未満の場合
 */
inline std::vector<std::vector<double>> covariance_matrix(
    const std::vector<std::vector<double>>& data)
{
    // 行列構造の検証（空チェックと列数の一貫性）
    detail::validate_matrix_structure(data, "covariance_matrix");

    std::size_t n = data.size();      // 観測数
    std::size_t p = data[0].size();   // 変数数

    if (n < 2) {
        throw std::invalid_argument("statcpp::covariance_matrix: need at least 2 observations");
    }

    // 各変数の平均を計算
    std::vector<double> means(p, 0.0);
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            means[j] += data[i][j];
        }
        means[j] /= static_cast<double>(n);
    }

    // 共分散行列を計算
    std::vector<std::vector<double>> cov(p, std::vector<double>(p, 0.0));
    for (std::size_t j1 = 0; j1 < p; ++j1) {
        for (std::size_t j2 = j1; j2 < p; ++j2) {
            double sum = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                sum += (data[i][j1] - means[j1]) * (data[i][j2] - means[j2]);
            }
            cov[j1][j2] = sum / static_cast<double>(n - 1);
            cov[j2][j1] = cov[j1][j2];  // 対称行列
        }
    }

    return cov;
}

// ============================================================================
// Correlation Matrix
// ============================================================================

/**
 * @brief ピアソン相関行列を計算
 *
 * 多変量データの相関行列を計算します。
 * 共分散行列を標準化して相関係数を求めます。
 *
 * @param data 行列データ（行=観測、列=変数）
 * @return 相関行列（p x p）
 * @throws std::invalid_argument データが空の場合、行の列数が一致しない場合、観測数が2未満の場合、または分散が0の変数がある場合
 *
 * @note R の cor() と同じく、NaN は要素ごとに伝播し、対角成分は 1 になる(docs-ja/NAN_POLICY.md)。
 * @note R の cor() と同じく, 対角は厳密に 1, 他の要素は [-1, 1] に切り詰める(v0.8.0 から. それより前は
 *       丸めで 1.0000000000000002 になることがあった).
 */
inline std::vector<std::vector<double>> correlation_matrix(
    const std::vector<std::vector<double>>& data)
{
    // 行列構造の検証
    detail::validate_matrix_structure(data, "correlation_matrix");

    std::size_t n = data.size();
    std::size_t p = data[0].size();

    if (n < 2) {
        throw std::invalid_argument("statcpp::correlation_matrix: need at least 2 observations");
    }

    // 共分散行列を計算
    auto cov = covariance_matrix(data);

    // 標準偏差を計算
    std::vector<double> stddevs(p);
    for (std::size_t j = 0; j < p; ++j) {
        stddevs[j] = std::sqrt(cov[j][j]);
        if (stddevs[j] == 0.0) {
            throw std::invalid_argument("statcpp::correlation_matrix: zero variance variable");
        }
    }

    // 相関行列に変換
    std::vector<std::vector<double>> corr(p, std::vector<double>(p, 0.0));
    for (std::size_t j1 = 0; j1 < p; ++j1) {
        for (std::size_t j2 = 0; j2 < p; ++j2) {
            corr[j1][j2] = cov[j1][j2] / (stddevs[j1] * stddevs[j2]);
            if (corr[j1][j2] > 1.0) {
                corr[j1][j2] = 1.0;
            } else if (corr[j1][j2] < -1.0) {
                corr[j1][j2] = -1.0;
            }
        }
    }

    // R の cor() と同じく, 非対角は [-1, 1] に切り詰め, 対角は厳密に 1 とする. var / (sd * sd) は
    // 1 ulp ずれ, 丸めで |r| がわずかに 1 を超えることがある. NaN は NaN のまま. NA を含む変数でも
    // 対角は 1(docs-ja/NAN_POLICY.md)
    for (std::size_t j = 0; j < p; ++j) {
        corr[j][j] = 1.0;
    }

    return corr;
}

// ============================================================================
// Standardization (Z-score)
// ============================================================================

/**
 * @brief Z スコア標準化
 *
 * 各変数を平均0、標準偏差1に標準化します。
 * データは行=観測、列=変数の形式で渡します。
 *
 * @param data 行列データ（行=観測、列=変数）
 * @return 標準化されたデータ
 * @throws std::invalid_argument データが空の場合、行の列数が一致しない場合、観測数が2未満の場合、または分散が0の変数がある場合
 *
 * @note R の scale() と同じく、列の統計量は NaN 以外の値から求め、NaN のセルは NaN のまま残す(docs-ja/NAN_POLICY.md)。
 */
inline std::vector<std::vector<double>> standardize(
    const std::vector<std::vector<double>>& data)
{
    // 行列構造の検証
    detail::validate_matrix_structure(data, "standardize");

    std::size_t n = data.size();
    std::size_t p = data[0].size();

    if (n < 2) {
        throw std::invalid_argument("statcpp::standardize: need at least 2 observations");
    }

    // 各変数の平均と標準偏差を計算
    std::vector<double> means(p, 0.0);
    std::vector<double> stddevs(p, 0.0);

    for (std::size_t j = 0; j < p; ++j) {
        // R の scale() と同じく、列の統計量は NaN 以外の値だけから求め、NaN のセルは
        // 結果でも NaN のままにする(docs-ja/NAN_POLICY.md #11)
        std::size_t n_j = 0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isnan(data[i][j])) {
                means[j] += data[i][j];
                ++n_j;
            }
        }
        if (n_j < 2) {
            // 標準偏差には 2 個以上の値が必要。足りなければ列全体を NaN にする
            means[j] = std::numeric_limits<double>::quiet_NaN();
            stddevs[j] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        means[j] /= static_cast<double>(n_j);

        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isnan(data[i][j])) {
                double diff = data[i][j] - means[j];
                stddevs[j] += diff * diff;
            }
        }
        stddevs[j] = std::sqrt(stddevs[j] / static_cast<double>(n_j - 1));

        if (stddevs[j] == 0.0) {
            throw std::invalid_argument("statcpp::standardize: zero variance variable");
        }
    }

    // 標準化
    std::vector<std::vector<double>> result(n, std::vector<double>(p));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            result[i][j] = (data[i][j] - means[j]) / stddevs[j];
        }
    }

    return result;
}

// ============================================================================
// Min-Max Scaling
// ============================================================================

/**
 * @brief Min-Max 正規化（0-1 スケーリング）
 *
 * 各変数を [0, 1] の範囲にスケーリングします。
 * データは行=観測、列=変数の形式で渡します。
 *
 * @param data 行列データ（行=観測、列=変数）
 * @return スケーリングされたデータ
 * @throws std::invalid_argument データが空の場合、行の列数が一致しない場合、または範囲が0の変数がある場合
 */
inline std::vector<std::vector<double>> min_max_scale(
    const std::vector<std::vector<double>>& data)
{
    // 行列構造の検証
    detail::validate_matrix_structure(data, "min_max_scale");

    std::size_t n = data.size();
    std::size_t p = data[0].size();

    // 各変数の最小値と最大値を計算
    std::vector<double> mins(p, std::numeric_limits<double>::max());
    std::vector<double> maxs(p, std::numeric_limits<double>::lowest());

    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            mins[j] = std::min(mins[j], data[i][j]);
            maxs[j] = std::max(maxs[j], data[i][j]);
        }

        if (maxs[j] == mins[j]) {
            throw std::invalid_argument("statcpp::min_max_scale: zero range variable");
        }
    }

    // スケーリング
    std::vector<std::vector<double>> result(n, std::vector<double>(p));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            result[i][j] = (data[i][j] - mins[j]) / (maxs[j] - mins[j]);
        }
    }

    return result;
}

// ============================================================================
// Principal Component Analysis (PCA)
// ============================================================================

/**
 * @brief PCA の結果
 *
 * 主成分分析の結果を保持します。
 */
struct pca_result {
    std::vector<std::vector<double>> components;  ///< 主成分（固有ベクトル）p x n_components
    std::vector<double> explained_variance;       ///< 説明分散（固有値）
    std::vector<double> explained_variance_ratio; ///< 寄与率
    std::vector<double> mean;                     ///< 訓練データの各変数の平均(pca_transform の入力の中心化に使う)
};

namespace detail {

/// pca() が使う Jacobi 法の最大掃引回数. 実際には約 10 回で収束する
inline constexpr std::size_t kJacobiMaxSweeps = 100;
/// 非対角ノルムが丸め誤差とみなせる下限 n * eps の係数
inline constexpr double kJacobiFloorFactor = 4.0;
/// 丸め誤差として許す非対称性 |a_ij - a_ji| / max|a| の上限
inline constexpr double kSymmetryTol = 1e-10;

/**
 * @brief 巡回 Jacobi 法による対称行列の固有値分解
 *
 * 各掃引ですべての非対角要素の組に平面回転を適用する. どの行列から始めても対角行列へ2次収束する.
 * べき乗法と異なり, 初期ベクトルが最大固有ベクトルと直交する場合や固有値が重複する場合も含め,
 * すべての固有対を求める.
 *
 * @param matrix 対称行列(n x n)
 * @param max_sweeps 最大掃引回数
 * @param tol 非対角部分の Frobenius ノルムの, 行列の Frobenius ノルムに対する収束閾値.
 *            丸め誤差の下限 4 n eps より小さければ下限を使う
 * @param func_name エラーメッセージ用の関数名
 * @return {固有値, 固有ベクトル}. eigenvectors[k] は eigenvalues[k] に対応し, 固有値の降順に並ぶ.
 *         各固有ベクトルは絶対値が最大の成分を正にする(同じ大きさなら最初の成分)
 * @throws std::invalid_argument 行列が正方でない, または対称でない場合
 * @throws std::runtime_error max_sweeps 回の掃引で非対角ノルムが tol に達しない場合
 */
inline std::pair<std::vector<double>, std::vector<std::vector<double>>> symmetric_eigen(
    const std::vector<std::vector<double>>& matrix, std::size_t max_sweeps, double tol, const char* func_name)
{
    const std::size_t n = matrix.size();
    double max_abs = 0.0;
    for (const auto& row : matrix) {
        if (row.size() != n) {
            throw std::invalid_argument(std::string("statcpp::") + func_name + ": matrix must be square");
        }
        for (double value : row) {
            max_abs = std::max(max_abs, std::abs(value));
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            if (std::abs(matrix[i][j] - matrix[j][i]) > kSymmetryTol * max_abs) {
                throw std::invalid_argument(std::string("statcpp::") + func_name + ": matrix must be symmetric");
            }
        }
    }

    // 厳密に対称な部分を扱う. v に回転を累積する
    std::vector<std::vector<double>> a(n, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> v(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            a[i][j] = 0.5 * (matrix[i][j] + matrix[j][i]);
        }
        v[i][i] = 1.0;
    }

    const double floor = kJacobiFloorFactor * static_cast<double>(n) * std::numeric_limits<double>::epsilon();
    const double threshold = std::max(tol, floor);
    for (std::size_t sweep = 0;; ++sweep) {
        double off = 0.0;
        double total = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                total += a[i][j] * a[i][j];
                if (i != j) off += a[i][j] * a[i][j];
            }
        }
        if (off <= threshold * threshold * total) {
            break;
        }
        if (sweep == max_sweeps) {
            throw std::runtime_error(std::string("statcpp::") + func_name + ": Jacobi iteration did not converge");
        }

        for (std::size_t p = 0; p + 1 < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = a[p][q];
                if (apq == 0.0) continue;
                // 回転角 phi は cot(2 phi) = theta を満たす. t = tan(phi) は小さい方の根
                const double theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                // a <- J^T a J, v <- v J. J は (p, q) 平面の回転
                for (std::size_t k = 0; k < n; ++k) {
                    const double akp = a[k][p];
                    const double akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double apk = a[p][k];
                    const double aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = v[k][p];
                    const double vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }

    // 固有値の降順に並べる(安定ソートなので等しい固有値は順序を保つ)
    std::vector<std::size_t> order(n);
    for (std::size_t k = 0; k < n; ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(),
                     [&a](std::size_t i, std::size_t j) { return a[i][i] > a[j][j]; });

    std::vector<double> values(n);
    std::vector<std::vector<double>> vectors(n, std::vector<double>(n));
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t col = order[k];
        values[k] = a[col][col];
        std::size_t largest = 0;
        for (std::size_t i = 0; i < n; ++i) {
            vectors[k][i] = v[i][col];
            if (std::abs(v[i][col]) > std::abs(v[largest][col])) largest = i;
        }
        // 固有ベクトルの符号は任意: 絶対値が最大の成分を正にする
        if (vectors[k][largest] < 0.0) {
            for (double& e : vectors[k]) e = -e;
        }
    }
    return {values, vectors};
}

}  // namespace detail

/**
 * @brief 対称行列の絶対値最大の固有値と固有ベクトルを求める
 *
 * 絶対値が最大の固有値(同じ大きさが2つあれば正の方)と, その単位固有ベクトルを返す.
 * 固有ベクトルは絶対値が最大の成分を正にする. 名前は互換性のために残している.
 * 固定の初期ベクトルによるべき乗法は, 初期ベクトルが最大固有ベクトルと直交すると最大固有値を
 * 取り逃がす({{2, -1}, {-1, 2}} で 3 ではなく 1 を返していた)ため, v0.7.0 から Jacobi 法による
 * 完全な固有値分解で求める.
 *
 * @param matrix 対称行列
 * @param max_iter Jacobi 法の最大掃引回数（デフォルト: 1000）
 * @param tol 非対角ノルムの, 行列のノルムに対する収束閾値（デフォルト: 1e-10）
 * @return (固有値, 固有ベクトル)のペア. 空の行列なら (0, {})
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument tol が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument 行列が正方でない, または対称でない場合
 * @throws std::runtime_error max_iter 回の掃引で収束しない場合
 */
inline std::pair<double, std::vector<double>> power_iteration(
    const std::vector<std::vector<double>>& matrix,
    std::size_t max_iter = 1000,
    double tol = 1e-10)
{
    // NaN はエラーにする(docs-ja/NAN_POLICY.md)
    detail::require_no_nan_matrix(matrix, "power_iteration");
    detail::require_param_not_nan(tol, "power_iteration", "tol");
    if (matrix.empty()) {
        return {0.0, {}};
    }

    const auto [values, vectors] = detail::symmetric_eigen(matrix, max_iter, tol, "power_iteration");
    // 固有値は降順なので, 絶対値最大は先頭か末尾
    const std::size_t last = values.size() - 1;
    const std::size_t k = (std::abs(values[last]) > std::abs(values[0])) ? last : 0;
    return {values[k], vectors[k]};
}

/**
 * @brief 主成分分析
 *
 * 共分散行列の固有値分解により主成分を求めます。
 *
 * @param data 行列データ（行=観測、列=変数）
 * @param n_components 抽出する主成分の数
 * @return PCA の結果
 * @throws std::invalid_argument データが空の場合、または行の列数が一致しない場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::runtime_error 固有値分解が収束しない場合
 *
 * @note 共分散行列を巡回 Jacobi 法で完全に分解し, 大きい固有値の固有ベクトルを主成分とする.
 *       各主成分の符号は, 絶対値が最大の負荷量が正になるように選ぶ(R の prcomp では任意).
 *       丸めで 0 を下回った固有値は 0 とする. v0.7.0 より前はデフレーション付きのべき乗法を使い,
 *       固定の初期ベクトルが最大固有ベクトルと直交すると最大固有値を取り逃がしていた
 *       (完全に逆相関する2変数で (2, 0) ではなく (0, 0) を返していた).
 */
inline pca_result pca(const std::vector<std::vector<double>>& data,
                      std::size_t n_components)
{
    // 行列構造の検証
    detail::validate_matrix_structure(data, "pca");
    // NaN はエラーにする(docs-ja/NAN_POLICY.md)
    detail::require_no_nan_matrix(data, "pca");

    std::size_t p = data[0].size();

    if (n_components > p) {
        n_components = p;
    }

    // 共分散行列を計算
    auto cov = covariance_matrix(data);

    // 各変数の平均。pca_transform は新しいデータをこれで中心化する
    std::vector<double> means(p, 0.0);
    for (const auto& row : data) {
        for (std::size_t j = 0; j < p; ++j) {
            means[j] += row[j];
        }
    }
    for (std::size_t j = 0; j < p; ++j) {
        means[j] /= static_cast<double>(data.size());
    }

    pca_result result;
    result.mean = means;
    result.components.resize(p, std::vector<double>(n_components));
    result.explained_variance.resize(n_components);
    result.explained_variance_ratio.resize(n_components);

    // 総分散（トレース）
    double total_variance = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        total_variance += cov[j][j];
    }

    // 完全な固有値分解. tol = 0 は丸め誤差の下限を使う指定
    const auto [values, vectors] = detail::symmetric_eigen(cov, detail::kJacobiMaxSweeps, 0.0, "pca");

    for (std::size_t k = 0; k < n_components; ++k) {
        // 共分散行列は半正定値なので, 負の固有値は丸め誤差
        const double eigenvalue = std::max(0.0, values[k]);
        result.explained_variance[k] = eigenvalue;
        result.explained_variance_ratio[k] = eigenvalue / total_variance;
        for (std::size_t j = 0; j < p; ++j) {
            result.components[j][k] = vectors[k][j];
        }
    }

    return result;
}

/**
 * @brief データを主成分空間に射影
 *
 * PCAの結果を用いてデータを主成分空間に変換します。
 *
 * @param data 行列データ（行=観測、列=変数）
 * @param pca PCA の結果
 * @return 主成分空間に射影されたデータ（n x n_components）
 * @throws std::invalid_argument データが空の場合、PCAの成分が空の場合、またはデータとPCAの次元が一致しない場合
 * @throws std::invalid_argument pca.mean が変数ごとの平均を保持していない場合
 * @throws std::invalid_argument pca.components の行の幅が異なる場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 *
 * @note データは pca.mean に保存された訓練データの平均で中心化します。そのため、
 *       新しい観測も訓練データと同じ軸に射影されます(R の predict.prcomp と同じ)。
 *       v0.7.0 より前はデータ自身の平均で中心化していたため、新しい観測1つは 0 に
 *       写っていました。
 */
inline std::vector<std::vector<double>> pca_transform(
    const std::vector<std::vector<double>>& data,
    const pca_result& pca)
{
    // 行列構造の検証
    detail::validate_matrix_structure(data, "pca_transform");
    // NaN はエラーにする(docs-ja/NAN_POLICY.md)
    detail::require_no_nan_matrix(data, "pca_transform");

    // PCA components の構造も検証
    if (pca.components.empty() || pca.components[0].empty()) {
        throw std::invalid_argument("statcpp::pca_transform: pca.components is empty");
    }

    std::size_t n = data.size();
    std::size_t p = data[0].size();
    std::size_t n_components = pca.components[0].size();
    // 手で作った成分行列の各行は同じ幅でなければならない。短い行で範囲外を読んでいた
    //（レビュー R38）
    for (const auto& row : pca.components) {
        if (row.size() != n_components) {
            throw std::invalid_argument("statcpp::pca_transform: rows of pca.components differ in width");
        }
    }

    // データとPCA componentsの次元が一致するかチェック
    if (p != pca.components.size()) {
        throw std::invalid_argument("statcpp::pca_transform: dimension mismatch between data and pca.components");
    }

    // R の predict.prcomp と同じく、pca() が保存した訓練データの平均で中心化する
    if (pca.mean.size() != p) {
        throw std::invalid_argument(
            "statcpp::pca_transform: pca.mean must hold the training mean of each variable (use the result of pca())");
    }

    // 射影
    std::vector<std::vector<double>> result(n, std::vector<double>(n_components, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < n_components; ++k) {
            for (std::size_t j = 0; j < p; ++j) {
                result[i][k] += (data[i][j] - pca.mean[j]) * pca.components[j][k];
            }
        }
    }

    return result;
}

} // namespace statcpp
