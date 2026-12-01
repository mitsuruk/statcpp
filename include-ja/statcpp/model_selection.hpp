/**
 * @file model_selection.hpp
 * @brief モデル選択関数
 *
 * AIC、BIC、交差検証、正則化回帰などのモデル選択・評価指標を提供します。
 */

#pragma once

#include "statcpp/basic_statistics.hpp"
#include "statcpp/dispersion_spread.hpp"
#include "statcpp/linear_regression.hpp"
#include "statcpp/random_engine.hpp"
#include "statcpp/nan_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace statcpp {

// ============================================================================
// Model Selection Criteria (モデル選択規準)
// ============================================================================

/**
 * @brief AIC (Akaike Information Criterion) を計算する
 *
 * 赤池情報量規準を計算します。値が小さいほどモデルが良いことを示します。
 *
 * @param log_likelihood 対数尤度
 * @param k パラメータ数
 * @return AIC値
 */
inline double aic(double log_likelihood, std::size_t k)
{
    return -2.0 * log_likelihood + 2.0 * static_cast<double>(k);
}

/**
 * @brief 単回帰モデルからAICを計算する
 *
 * 単回帰結果から対数尤度を計算し、AICを求めます。
 *
 * @param model 単回帰の結果
 * @param n サンプルサイズ
 * @return AIC値
 */
inline double aic_linear(const simple_regression_result& model, std::size_t n)
{
    // σ² = SS_res / n（MLEバージョン）
    double sigma2 = model.ss_residual / static_cast<double>(n);
    double n_d = static_cast<double>(n);

    // 対数尤度: -n/2 * (log(2π) + log(σ²) + 1)
    double ll = -0.5 * n_d * (std::log(2.0 * pi) + std::log(sigma2) + 1.0);

    return aic(ll, 3);  // k = 2 (係数) + 1 (σ²)
}

/**
 * @brief 重回帰モデルからAICを計算する
 *
 * 重回帰結果から対数尤度を計算し、AICを求めます。
 *
 * @param model 重回帰の結果
 * @param n サンプルサイズ
 * @return AIC値
 */
inline double aic_linear(const multiple_regression_result& model, std::size_t n)
{
    double sigma2 = model.ss_residual / static_cast<double>(n);
    double n_d = static_cast<double>(n);

    double ll = -0.5 * n_d * (std::log(2.0 * pi) + std::log(sigma2) + 1.0);

    std::size_t k = model.coefficients.size() + 1;  // 係数 + σ²
    return aic(ll, k);
}

/**
 * @brief AICc (補正AIC) を計算する
 *
 * 小標本向けに補正されたAICを計算します。
 * サンプルサイズがパラメータ数に対して小さい場合に使用します。
 *
 * @param log_likelihood 対数尤度
 * @param n サンプルサイズ
 * @param k パラメータ数
 * @return AICc値
 * @throws std::invalid_argument n <= k + 1 の場合
 */
inline double aicc(double log_likelihood, std::size_t n, std::size_t k)
{
    double n_d = static_cast<double>(n);
    double k_d = static_cast<double>(k);

    if (n_d <= k_d + 1.0) {
        throw std::invalid_argument("statcpp::aicc: n must be greater than k + 1");
    }

    return aic(log_likelihood, k) + (2.0 * k_d * (k_d + 1.0)) / (n_d - k_d - 1.0);
}

/**
 * @brief BIC (Bayesian Information Criterion) を計算する
 *
 * ベイズ情報量規準（シュワルツ規準）を計算します。
 * AICよりも複雑なモデルに対してペナルティが大きくなります。
 *
 * @param log_likelihood 対数尤度
 * @param n サンプルサイズ
 * @param k パラメータ数
 * @return BIC値
 */
inline double bic(double log_likelihood, std::size_t n, std::size_t k)
{
    return -2.0 * log_likelihood + static_cast<double>(k) * std::log(static_cast<double>(n));
}

/**
 * @brief 単回帰モデルからBICを計算する
 *
 * 単回帰結果から対数尤度を計算し、BICを求めます。
 *
 * @param model 単回帰の結果
 * @param n サンプルサイズ
 * @return BIC値
 */
inline double bic_linear(const simple_regression_result& model, std::size_t n)
{
    double sigma2 = model.ss_residual / static_cast<double>(n);
    double n_d = static_cast<double>(n);

    double ll = -0.5 * n_d * (std::log(2.0 * pi) + std::log(sigma2) + 1.0);

    return bic(ll, n, 3);
}

/**
 * @brief 重回帰モデルからBICを計算する
 *
 * 重回帰結果から対数尤度を計算し、BICを求めます。
 *
 * @param model 重回帰の結果
 * @param n サンプルサイズ
 * @return BIC値
 */
inline double bic_linear(const multiple_regression_result& model, std::size_t n)
{
    double sigma2 = model.ss_residual / static_cast<double>(n);
    double n_d = static_cast<double>(n);

    double ll = -0.5 * n_d * (std::log(2.0 * pi) + std::log(sigma2) + 1.0);

    std::size_t k = model.coefficients.size() + 1;
    return bic(ll, n, k);
}

/**
 * @brief PRESS統計量を計算する
 *
 * Prediction Sum of Squares（予測残差平方和）を計算します。
 * Leave-one-out交差検証の効率的な計算に使用されます。
 *
 * @tparam IteratorX 説明変数のイテレータ型
 * @tparam IteratorY 目的変数のイテレータ型
 * @param x_first 説明変数の開始イテレータ
 * @param x_last 説明変数の終了イテレータ
 * @param y_first 目的変数の開始イテレータ
 * @param y_last 目的変数の終了イテレータ
 * @param model 単回帰モデル
 * @return PRESS統計量
 * @throws std::invalid_argument xとyの長さが異なる場合
 *
 * @note R の既定と同じく、NaN を含む組を除去してから計算する(docs-ja/NAN_POLICY.md)。
 */
template <typename IteratorX, typename IteratorY>
double press_statistic(IteratorX x_first, IteratorX x_last,
                        IteratorY y_first, IteratorY y_last,
                        const simple_regression_result& model)
{
    auto n = statcpp::count(x_first, x_last);
    auto n_y = statcpp::count(y_first, y_last);
    if (n != n_y) {
        throw std::invalid_argument("statcpp::press_statistic: x and y must have same length");
    }
    if (detail::has_nan(x_first, x_last) || detail::has_nan(y_first, y_last)) {
        // R の lm (na.action = na.omit) と同じく、欠損を含む観測を除去する(docs-ja/NAN_POLICY.md)
        const auto [x, y] = detail::drop_nan_pairs(x_first, x_last, y_first);
        return press_statistic(x.begin(), x.end(), y.begin(), y.end(), model);
    }

    double n_d = static_cast<double>(n);
    double mean_x = statcpp::mean(x_first, x_last);

    // Sxx を計算
    double sxx = 0.0;
    for (auto it = x_first; it != x_last; ++it) {
        double dx = static_cast<double>(*it) - mean_x;
        sxx += dx * dx;
    }

    double press = 0.0;
    auto it_x = x_first;
    auto it_y = y_first;
    for (; it_x != x_last; ++it_x, ++it_y) {
        double x_i = static_cast<double>(*it_x);
        double y_i = static_cast<double>(*it_y);

        double y_hat = predict(model, x_i);
        double residual = y_i - y_hat;

        // てこ比 h_ii
        double dx = x_i - mean_x;
        double h_ii = 1.0 / n_d + dx * dx / sxx;

        // PRESS残差 = 残差 / (1 - h_ii)
        double press_residual = residual / (1.0 - h_ii);
        press += press_residual * press_residual;
    }

    return press;
}

// ============================================================================
// Cross-Validation (交差検証)
// ============================================================================

/**
 * @brief 交差検証の結果を格納する構造体
 */
struct cv_result {
    double mean_error;              /**< 平均誤差（MSE, MAE等） */
    double se_error;                /**< 誤差の標準誤差 */
    std::vector<double> fold_errors; /**< 各フォールドの誤差 */
    std::size_t n_folds;            /**< フォールド数 */
};

/**
 * @brief k-fold交差検証用のインデックスを生成する
 *
 * データをk個のフォールドに分割するためのインデックスを生成します。
 *
 * @param n データサイズ
 * @param k フォールド数
 * @param shuffle シャッフルするかどうか（デフォルト: true）
 * @return 各フォールドに属するインデックスのベクタ
 * @throws std::invalid_argument kが2未満の場合、またはkがnを超える場合
 */
inline std::vector<std::vector<std::size_t>> create_cv_folds(
    std::size_t n, std::size_t k, bool shuffle = true)
{
    if (k < 2) {
        throw std::invalid_argument("statcpp::create_cv_folds: k must be at least 2");
    }
    if (k > n) {
        throw std::invalid_argument("statcpp::create_cv_folds: k cannot exceed n");
    }

    std::vector<std::size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    if (shuffle) {
        std::shuffle(indices.begin(), indices.end(), get_random_engine());
    }

    std::vector<std::vector<std::size_t>> folds(k);
    std::size_t fold_size = n / k;
    std::size_t remainder = n % k;

    std::size_t current = 0;
    for (std::size_t i = 0; i < k; ++i) {
        std::size_t this_fold_size = fold_size + (i < remainder ? 1 : 0);
        for (std::size_t j = 0; j < this_fold_size; ++j) {
            folds[i].push_back(indices[current++]);
        }
    }

    return folds;
}

/**
 * @brief 重回帰モデルのk-fold交差検証を実行する
 *
 * 指定したフォールド数でデータを分割し、交差検証によりモデルの予測性能を評価します。
 *
 * @param X 説明変数行列（各行が1サンプル）
 * @param y 目的変数ベクタ
 * @param k フォールド数（デフォルト: 5）
 * @param shuffle 分割前にシャッフルするか（デフォルト: true）
 * @return 交差検証の結果
 * @note シャッフルはグローバル乱数エンジンを使用するため、デフォルトでは結果が
 *       再現しません。連続した決定的なフォールドが必要な場合は shuffle = false を
 *       指定してください。
 * @throws std::invalid_argument Xとyのサイズが異なる場合
 *
 * @note R の na.omit と同じく、NaN を含む観測(行)を除去してから計算する(docs-ja/NAN_POLICY.md)。
 */
inline cv_result cross_validate_linear(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    std::size_t k = 5,
    bool shuffle = true)
{
    std::size_t n = X.size();
    if (n != y.size()) {
        throw std::invalid_argument("statcpp::cross_validate_linear: X and y must have same size");
    }
    if (detail::has_nan_rows(X, y)) {
        // R の lm (na.action = na.omit) と同じく、欠損を含む観測を除去する(docs-ja/NAN_POLICY.md)
        const auto [X_clean, y_clean] = detail::drop_nan_rows(X, y);
        return cross_validate_linear(X_clean, y_clean, k, shuffle);
    }

    auto folds = create_cv_folds(n, k, shuffle);
    std::vector<double> fold_errors(k);

    for (std::size_t fold = 0; fold < k; ++fold) {
        // テストセットとトレーニングセットを分離
        std::vector<std::size_t> test_idx = folds[fold];
        std::vector<std::size_t> train_idx;
        for (std::size_t f = 0; f < k; ++f) {
            if (f != fold) {
                train_idx.insert(train_idx.end(), folds[f].begin(), folds[f].end());
            }
        }

        // トレーニングデータ
        std::vector<std::vector<double>> X_train(train_idx.size());
        std::vector<double> y_train(train_idx.size());
        for (std::size_t i = 0; i < train_idx.size(); ++i) {
            X_train[i] = X[train_idx[i]];
            y_train[i] = y[train_idx[i]];
        }

        // テストデータ
        std::vector<std::vector<double>> X_test(test_idx.size());
        std::vector<double> y_test(test_idx.size());
        for (std::size_t i = 0; i < test_idx.size(); ++i) {
            X_test[i] = X[test_idx[i]];
            y_test[i] = y[test_idx[i]];
        }

        // モデルをフィット
        try {
            auto model = multiple_linear_regression(X_train, y_train);

            // テスト誤差を計算
            double mse = 0.0;
            for (std::size_t i = 0; i < test_idx.size(); ++i) {
                double pred = predict(model, X_test[i]);
                double err = y_test[i] - pred;
                mse += err * err;
            }
            fold_errors[fold] = mse / static_cast<double>(test_idx.size());
        } catch (...) {
            fold_errors[fold] = std::numeric_limits<double>::infinity();
        }
    }

    double mean_error = statcpp::mean(fold_errors.begin(), fold_errors.end());
    double se_error = statcpp::sample_stddev(fold_errors.begin(), fold_errors.end())
                    / std::sqrt(static_cast<double>(k));

    return {mean_error, se_error, fold_errors, k};
}

/**
 * @brief Leave-one-out交差検証を実行する
 *
 * 各サンプルを1つずつテストデータとして使用する交差検証を実行します。
 *
 * @param X 説明変数行列（各行が1サンプル）
 * @param y 目的変数ベクタ
 * @return 交差検証の結果
 *
 * @note R の na.omit と同じく、NaN を含む観測(行)を除去してから計算する(docs-ja/NAN_POLICY.md)。
 */
inline cv_result loocv_linear(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y)
{
    if (X.size() == y.size() && detail::has_nan_rows(X, y)) {
        // 欠損のない観測ごとに 1 つの fold を作るため、先に欠損を含む観測を除去する
        // (docs-ja/NAN_POLICY.md)
        const auto [X_clean, y_clean] = detail::drop_nan_rows(X, y);
        return loocv_linear(X_clean, y_clean);
    }
    return cross_validate_linear(X, y, X.size());
}

// ============================================================================
// Regularized Regression (正則化回帰)
// ============================================================================

/**
 * @brief 正則化回帰の結果を格納する構造体
 */
struct regularized_regression_result {
    std::vector<double> coefficients;   /**< 回帰係数（切片を含む） */
    double lambda;                      /**< 正則化パラメータ */
    double mse;                         /**< 平均二乗誤差 */
    std::size_t iterations;             /**< 反復回数 */
    bool converged;                     /**< 収束フラグ */
};

namespace detail {

/**
 * @brief 特徴量を平均0に中心化し、指定があれば標準偏差1に尺度変換する
 *
 * 中心化は常に行う。切片は罰則を受けず平均から復元するため、中心化しない X では切片と傾きが偏る。
 */
inline void standardize_features(
    const std::vector<std::vector<double>>& X,
    std::vector<std::vector<double>>& X_scaled,
    std::vector<double>& X_mean,
    std::vector<double>& X_std,
    std::size_t n, std::size_t p, bool scale)
{
    for (std::size_t j = 0; j < p; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            sum += X[i][j];
        }
        X_mean[j] = sum / static_cast<double>(n);

        X_std[j] = 1.0;
        if (scale) {
            double ss = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                double d = X[i][j] - X_mean[j];
                ss += d * d;
            }
            X_std[j] = std::sqrt(ss / static_cast<double>(n));
            // 厳密に定数の列だけ尺度を 1 のままにする. 絶対しきい値では小さい単位の列が標準化されなかった
            if (X_std[j] == 0.0) X_std[j] = 1.0;
        }

        for (std::size_t i = 0; i < n; ++i) {
            X_scaled[i][j] = (X[i][j] - X_mean[j]) / X_std[j];
        }
    }
}

/**
 * @brief 中心化(・尺度変換)した特徴量の係数を元のスケールに逆変換する
 */
inline std::vector<double> rescale_coefficients(
    const std::vector<double>& beta,
    const std::vector<double>& X_mean,
    const std::vector<double>& X_std,
    double y_mean, std::size_t p)
{
    std::vector<double> coefficients(p + 1);
    coefficients[0] = y_mean;
    for (std::size_t j = 0; j < p; ++j) {
        coefficients[j + 1] = beta[j] / X_std[j];
        coefficients[0] -= coefficients[j + 1] * X_mean[j];
    }
    return coefficients;
}

} // namespace detail

/**
 * @brief Ridge回帰（L2正則化）を実行する
 *
 * 座標降下法によりRidge回帰を解きます。
 * L2ペナルティにより係数を縮小し、多重共線性に対処します。
 *
 * @param X 説明変数行列（各行が1サンプル、切片列を含まない）
 * @param y 目的変数ベクタ
 * @param lambda 正則化パラメータ（>= 0）
 * @param standardize X を標準偏差1に尺度変換するかどうか（デフォルト: true）。X は常に中心化する
 * @param max_iter 最大反復回数（デフォルト: 1000）
 * @param tol 収束判定の許容誤差. max_j sqrt(x_j'x_j) |beta_j の変化| を ||y - mean(y)|| と比べる相対値
 *            (デフォルト: 1e-6. v0.8.0 から尺度に依存しない. それより前は係数の変化の絶対値だった)
 * @return 正則化回帰の結果
 * @throws std::invalid_argument lambdaが負の場合、データが空の場合、Xとyのサイズが異なる場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument lambda、tol が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument X の行ごとに列数が異なる場合
 */
inline regularized_regression_result ridge_regression(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    double lambda,
    bool standardize = true,
    std::size_t max_iter = 1000,
    double tol = 1e-6)
{
    // X に切片列が含まれていないことを確認（linear_regression.hppから）
    statcpp::detail::validate_no_intercept_column(X, "ridge_regression");
    detail::require_param_not_nan(lambda, "ridge_regression", "lambda");
    detail::require_param_not_nan(tol, "ridge_regression", "tol");
    // glmnet と同じく NaN はエラーにする。正則化回帰では除去しない(docs-ja/NAN_POLICY.md)
    detail::require_no_nan_matrix(X, "ridge_regression");
    detail::require_no_nan(y.begin(), y.end(), "ridge_regression");

    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::ridge_regression: lambda must be non-negative");
    }

    std::size_t n = X.size();
    if (n == 0) {
        throw std::invalid_argument("statcpp::ridge_regression: empty data");
    }
    if (n != y.size()) {
        throw std::invalid_argument("statcpp::ridge_regression: X and y must have same size");
    }

    std::size_t p = X[0].size();
    // すべての行が p 列であること。短い行は末尾を越えて読まれていた
    for (const auto& row : X) {
        if (row.size() != p) {
            throw std::invalid_argument("statcpp::ridge_regression: inconsistent number of predictors");
        }
    }

    // データの標準化
    std::vector<double> X_mean(p, 0.0);
    std::vector<double> X_std(p, 1.0);
    double y_mean = statcpp::mean(y.begin(), y.end());

    std::vector<std::vector<double>> X_scaled = X;
    std::vector<double> y_centered(n);

    // glmnet の standardize = FALSE と同じく、標準化しない場合も X は中心化する
    detail::standardize_features(X, X_scaled, X_mean, X_std, n, p, standardize);

    for (std::size_t i = 0; i < n; ++i) {
        y_centered[i] = y[i] - y_mean;
    }
    // 中心化した応答の広がり. 収束判定の尺度
    double y_norm = 0.0;
    for (double v : y_centered) {
        y_norm += v * v;
    }
    y_norm = std::sqrt(y_norm);

    // Ridge閉形式解: β = (X'X + λI)^{-1} X'y
    // 座標降下法で解く
    std::vector<double> beta(p, 0.0);
    std::vector<double> residuals = y_centered;

    std::size_t iter = 0;
    bool converged = false;

    for (iter = 0; iter < max_iter; ++iter) {
        double max_change = 0.0;
        bool finite = true;

        for (std::size_t j = 0; j < p; ++j) {
            // 現在の残差にこの変数の寄与を足し戻す
            for (std::size_t i = 0; i < n; ++i) {
                residuals[i] += X_scaled[i][j] * beta[j];
            }

            // X_j'r を計算
            double xr = 0.0;
            double xx = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                xr += X_scaled[i][j] * residuals[i];
                xx += X_scaled[i][j] * X_scaled[i][j];
            }

            // Ridge更新
            double beta_new = xr / (xx + lambda);
            // 中心化後に定数の列(xx = 0)は情報を持たない. glmnet と同じく係数を 0 とする.
            // 0 / 0 で NaN の係数を収束扱いで返していた(レビュー R51)
            if (xx == 0.0) {
                beta_new = 0.0;
            }
            if (!std::isfinite(beta_new)) {
                finite = false;
            }
            // 変化量は当てはめ値の変化 sqrt(xx) |delta beta| で測り, y の広がりと比べる. このため判定が
            // X や y の単位に依存しない(レビュー R52)
            double change = std::sqrt(xx) * std::abs(beta_new - beta[j]);
            max_change = std::max(max_change, change);

            beta[j] = beta_new;

            // 残差を更新
            for (std::size_t i = 0; i < n; ++i) {
                residuals[i] -= X_scaled[i][j] * beta[j];
            }
        }

        if (!finite) {
            ++iter;
            break;  // 係数が有限でない. 未収束
        }
        if (max_change <= tol * y_norm) {
            converged = true;
            ++iter;
            break;
        }
    }

    // 係数を元のスケールに戻す
    auto coefficients = detail::rescale_coefficients(beta, X_mean, X_std, y_mean, p);

    // MSEを計算
    double mse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double pred = coefficients[0];
        for (std::size_t j = 0; j < p; ++j) {
            pred += coefficients[j + 1] * X[i][j];
        }
        double err = y[i] - pred;
        mse += err * err;
    }
    mse /= static_cast<double>(n);

    return {coefficients, lambda, mse, iter, converged};
}

/**
 * @brief Lasso回帰（L1正則化）を実行する
 *
 * 座標降下法によりLasso回帰を解きます。
 * L1ペナルティにより一部の係数を完全に0にし、変数選択を行います。
 *
 * @param X 説明変数行列（各行が1サンプル、切片列を含まない）
 * @param y 目的変数ベクタ
 * @param lambda 正則化パラメータ（>= 0）
 * @param standardize X を標準偏差1に尺度変換するかどうか（デフォルト: true）。X は常に中心化する
 * @param max_iter 最大反復回数（デフォルト: 1000）
 * @param tol 収束判定の許容誤差. max_j sqrt(x_j'x_j) |beta_j の変化| を ||y - mean(y)|| と比べる相対値
 *            (デフォルト: 1e-6. v0.8.0 から尺度に依存しない. それより前は係数の変化の絶対値だった)
 * @return 正則化回帰の結果
 * @throws std::invalid_argument lambdaが負の場合、データが空の場合、Xとyのサイズが異なる場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument lambda、tol が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument X の行ごとに列数が異なる場合
 */
inline regularized_regression_result lasso_regression(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    double lambda,
    bool standardize = true,
    std::size_t max_iter = 1000,
    double tol = 1e-6)
{
    // X に切片列が含まれていないことを確認
    statcpp::detail::validate_no_intercept_column(X, "lasso_regression");
    detail::require_param_not_nan(lambda, "lasso_regression", "lambda");
    detail::require_param_not_nan(tol, "lasso_regression", "tol");
    // glmnet と同じく NaN はエラーにする。正則化回帰では除去しない(docs-ja/NAN_POLICY.md)
    detail::require_no_nan_matrix(X, "lasso_regression");
    detail::require_no_nan(y.begin(), y.end(), "lasso_regression");

    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::lasso_regression: lambda must be non-negative");
    }

    std::size_t n = X.size();
    if (n == 0) {
        throw std::invalid_argument("statcpp::lasso_regression: empty data");
    }
    if (n != y.size()) {
        throw std::invalid_argument("statcpp::lasso_regression: X and y must have same size");
    }

    std::size_t p = X[0].size();
    // すべての行が p 列であること。短い行は末尾を越えて読まれていた
    for (const auto& row : X) {
        if (row.size() != p) {
            throw std::invalid_argument("statcpp::lasso_regression: inconsistent number of predictors");
        }
    }

    // データの標準化
    std::vector<double> X_mean(p, 0.0);
    std::vector<double> X_std(p, 1.0);
    double y_mean = statcpp::mean(y.begin(), y.end());

    std::vector<std::vector<double>> X_scaled = X;
    std::vector<double> y_centered(n);

    // glmnet の standardize = FALSE と同じく、標準化しない場合も X は中心化する
    detail::standardize_features(X, X_scaled, X_mean, X_std, n, p, standardize);

    for (std::size_t i = 0; i < n; ++i) {
        y_centered[i] = y[i] - y_mean;
    }
    // 中心化した応答の広がり. 収束判定の尺度
    double y_norm = 0.0;
    for (double v : y_centered) {
        y_norm += v * v;
    }
    y_norm = std::sqrt(y_norm);

    // 座標降下法
    std::vector<double> beta(p, 0.0);
    std::vector<double> residuals = y_centered;

    // Soft thresholding関数
    auto soft_threshold = [](double x, double t) -> double {
        if (x > t) return x - t;
        if (x < -t) return x + t;
        return 0.0;
    };

    std::size_t iter = 0;
    bool converged = false;

    for (iter = 0; iter < max_iter; ++iter) {
        double max_change = 0.0;
        bool finite = true;

        for (std::size_t j = 0; j < p; ++j) {
            // 現在の残差にこの変数の寄与を足し戻す
            for (std::size_t i = 0; i < n; ++i) {
                residuals[i] += X_scaled[i][j] * beta[j];
            }

            // X_j'r を計算
            double xr = 0.0;
            double xx = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                xr += X_scaled[i][j] * residuals[i];
                xx += X_scaled[i][j] * X_scaled[i][j];
            }

            // Lasso更新（soft thresholding）
            double beta_new = soft_threshold(xr, lambda) / xx;
            // 中心化後に定数の列(xx = 0)は情報を持たない. glmnet と同じく係数を 0 とする.
            // 0 / 0 で NaN の係数を収束扱いで返していた(レビュー R51)
            if (xx == 0.0) {
                beta_new = 0.0;
            }
            if (!std::isfinite(beta_new)) {
                finite = false;
            }
            // 変化量は当てはめ値の変化 sqrt(xx) |delta beta| で測り, y の広がりと比べる. このため判定が
            // X や y の単位に依存しない(レビュー R52)
            double change = std::sqrt(xx) * std::abs(beta_new - beta[j]);
            max_change = std::max(max_change, change);

            beta[j] = beta_new;

            // 残差を更新
            for (std::size_t i = 0; i < n; ++i) {
                residuals[i] -= X_scaled[i][j] * beta[j];
            }
        }

        if (!finite) {
            ++iter;
            break;  // 係数が有限でない. 未収束
        }
        if (max_change <= tol * y_norm) {
            converged = true;
            ++iter;
            break;
        }
    }

    // 係数を元のスケールに戻す
    auto coefficients = detail::rescale_coefficients(beta, X_mean, X_std, y_mean, p);

    // MSEを計算
    double mse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double pred = coefficients[0];
        for (std::size_t j = 0; j < p; ++j) {
            pred += coefficients[j + 1] * X[i][j];
        }
        double err = y[i] - pred;
        mse += err * err;
    }
    mse /= static_cast<double>(n);

    return {coefficients, lambda, mse, iter, converged};
}

/**
 * @brief Elastic Net回帰（L1 + L2正則化）を実行する
 *
 * 座標降下法によりElastic Net回帰を解きます。
 * L1とL2ペナルティを組み合わせ、Lassoの変数選択とRidgeの安定性を両立します。
 *
 * @param X 説明変数行列（各行が1サンプル、切片列を含まない）
 * @param y 目的変数ベクタ
 * @param lambda 正則化パラメータ（>= 0）
 * @param alpha L1ペナルティの比率（0 = Ridge, 1 = Lasso、デフォルト: 0.5）
 * @param standardize X を標準偏差1に尺度変換するかどうか（デフォルト: true）。X は常に中心化する
 * @param max_iter 最大反復回数（デフォルト: 1000）
 * @param tol 収束判定の許容誤差. max_j sqrt(x_j'x_j) |beta_j の変化| を ||y - mean(y)|| と比べる相対値
 *            (デフォルト: 1e-6. v0.8.0 から尺度に依存しない. それより前は係数の変化の絶対値だった)
 * @return 正則化回帰の結果
 * @throws std::invalid_argument lambdaが負の場合、alphaが[0,1]の範囲外の場合、データが空の場合、Xとyのサイズが異なる場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument alpha、lambda、tol が NaN の場合(docs-ja/NAN_POLICY.md 第 5 節)
 * @throws std::invalid_argument X の行ごとに列数が異なる場合
 */
inline regularized_regression_result elastic_net_regression(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    double lambda,
    double alpha = 0.5,  // L1の比率 (0 = Ridge, 1 = Lasso)
    bool standardize = true,
    std::size_t max_iter = 1000,
    double tol = 1e-6)
{
    // X に切片列が含まれていないことを確認
    statcpp::detail::validate_no_intercept_column(X, "elastic_net_regression");
    detail::require_param_not_nan(lambda, "elastic_net_regression", "lambda");
    detail::require_param_not_nan(alpha, "elastic_net_regression", "alpha");
    detail::require_param_not_nan(tol, "elastic_net_regression", "tol");
    // glmnet と同じく NaN はエラーにする。正則化回帰では除去しない(docs-ja/NAN_POLICY.md)
    detail::require_no_nan_matrix(X, "elastic_net_regression");
    detail::require_no_nan(y.begin(), y.end(), "elastic_net_regression");

    if (lambda < 0.0) {
        throw std::invalid_argument("statcpp::elastic_net_regression: lambda must be non-negative");
    }
    if (alpha < 0.0 || alpha > 1.0) {
        throw std::invalid_argument("statcpp::elastic_net_regression: alpha must be in [0, 1]");
    }

    std::size_t n = X.size();
    if (n == 0) {
        throw std::invalid_argument("statcpp::elastic_net_regression: empty data");
    }
    if (n != y.size()) {
        throw std::invalid_argument("statcpp::elastic_net_regression: X and y must have same size");
    }

    std::size_t p = X[0].size();
    // すべての行が p 列であること。短い行は末尾を越えて読まれていた
    for (const auto& row : X) {
        if (row.size() != p) {
            throw std::invalid_argument("statcpp::elastic_net_regression: inconsistent number of predictors");
        }
    }

    // データの標準化
    std::vector<double> X_mean(p, 0.0);
    std::vector<double> X_std(p, 1.0);
    double y_mean = statcpp::mean(y.begin(), y.end());

    std::vector<std::vector<double>> X_scaled = X;
    std::vector<double> y_centered(n);

    // glmnet の standardize = FALSE と同じく、標準化しない場合も X は中心化する
    detail::standardize_features(X, X_scaled, X_mean, X_std, n, p, standardize);

    for (std::size_t i = 0; i < n; ++i) {
        y_centered[i] = y[i] - y_mean;
    }
    // 中心化した応答の広がり. 収束判定の尺度
    double y_norm = 0.0;
    for (double v : y_centered) {
        y_norm += v * v;
    }
    y_norm = std::sqrt(y_norm);

    // 座標降下法
    std::vector<double> beta(p, 0.0);
    std::vector<double> residuals = y_centered;

    auto soft_threshold = [](double x, double t) -> double {
        if (x > t) return x - t;
        if (x < -t) return x + t;
        return 0.0;
    };

    double lambda1 = alpha * lambda;        // L1ペナルティ
    double lambda2 = (1.0 - alpha) * lambda; // L2ペナルティ

    std::size_t iter = 0;
    bool converged = false;

    for (iter = 0; iter < max_iter; ++iter) {
        double max_change = 0.0;
        bool finite = true;

        for (std::size_t j = 0; j < p; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                residuals[i] += X_scaled[i][j] * beta[j];
            }

            double xr = 0.0;
            double xx = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                xr += X_scaled[i][j] * residuals[i];
                xx += X_scaled[i][j] * X_scaled[i][j];
            }

            // Elastic Net更新
            double beta_new = soft_threshold(xr, lambda1) / (xx + lambda2);
            // 中心化後に定数の列(xx = 0)は情報を持たない. glmnet と同じく係数を 0 とする.
            // 0 / 0 で NaN の係数を収束扱いで返していた(レビュー R51)
            if (xx == 0.0) {
                beta_new = 0.0;
            }
            if (!std::isfinite(beta_new)) {
                finite = false;
            }
            // 変化量は当てはめ値の変化 sqrt(xx) |delta beta| で測り, y の広がりと比べる. このため判定が
            // X や y の単位に依存しない(レビュー R52)
            double change = std::sqrt(xx) * std::abs(beta_new - beta[j]);
            max_change = std::max(max_change, change);

            beta[j] = beta_new;

            for (std::size_t i = 0; i < n; ++i) {
                residuals[i] -= X_scaled[i][j] * beta[j];
            }
        }

        if (!finite) {
            ++iter;
            break;  // 係数が有限でない. 未収束
        }
        if (max_change <= tol * y_norm) {
            converged = true;
            ++iter;
            break;
        }
    }

    // 係数を元のスケールに戻す
    auto coefficients = detail::rescale_coefficients(beta, X_mean, X_std, y_mean, p);

    // MSEを計算
    double mse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double pred = coefficients[0];
        for (std::size_t j = 0; j < p; ++j) {
            pred += coefficients[j + 1] * X[i][j];
        }
        double err = y[i] - pred;
        mse += err * err;
    }
    mse /= static_cast<double>(n);

    return {coefficients, lambda, mse, iter, converged};
}

// ============================================================================
// Lambda Selection (正則化パラメータの選択)
// ============================================================================

namespace detail {

/**
 * @brief cv_ridge() / cv_lasso() の入力を検査する
 *
 * 当てはめ関数は学習行しか検査しないため、幅の違うテスト行、X より短い y、空の
 * lambda の格子で範囲外を読んでいた（レビュー R38）。
 *
 * @param X 説明変数行列（各行が1標本）
 * @param y 応答変数ベクトル
 * @param lambda_grid lambda の値のベクトル
 * @param function_name 例外メッセージに使う関数名
 * @throws std::invalid_argument X が空、行の幅が異なる、y の長さが X と異なる、
 *         または lambda_grid が空の場合
 */
inline void require_cv_inputs(const std::vector<std::vector<double>>& X,
                              const std::vector<double>& y,
                              const std::vector<double>& lambda_grid,
                              const char* function_name)
{
    const std::string name = std::string("statcpp::") + function_name;
    if (X.empty()) {
        throw std::invalid_argument(name + ": empty data");
    }
    if (X.size() != y.size()) {
        throw std::invalid_argument(name + ": X and y must have same size");
    }
    for (const auto& row : X) {
        if (row.size() != X[0].size()) {
            throw std::invalid_argument(name + ": inconsistent number of predictors");
        }
    }
    if (lambda_grid.empty()) {
        throw std::invalid_argument(name + ": lambda_grid is empty");
    }
}

} // namespace detail

/**
 * @brief 交差検証によりRidge回帰の最適なlambdaを選択する
 *
 * 指定したlambdaのグリッドに対してk-fold交差検証を行い、
 * 最小の交差検証誤差を与えるlambdaを選択します。
 *
 * @param X 説明変数行列（各行が1サンプル）
 * @param y 目的変数ベクタ
 * @param lambda_grid 評価するlambda値のベクタ
 * @param k フォールド数（デフォルト: 5）
 * @return 最適なlambdaと各lambdaに対する交差検証誤差のペア
 * @throws std::invalid_argument X が空、行の幅が異なる、y の長さが X と異なる、または
 *         lambda_grid が空の場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 */
inline std::pair<double, std::vector<double>> cv_ridge(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<double>& lambda_grid,
    std::size_t k = 5,
    bool shuffle = true)
{
    // glmnet と同じく NaN はエラーにする。正則化回帰では除去しない(docs-ja/NAN_POLICY.md)
    detail::require_cv_inputs(X, y, lambda_grid, "cv_ridge");
    detail::require_no_nan_matrix(X, "cv_ridge");
    detail::require_no_nan(y.begin(), y.end(), "cv_ridge");
    if (detail::has_nan(lambda_grid.begin(), lambda_grid.end())) {
        throw std::invalid_argument("statcpp::cv_ridge: lambda_grid contains NaN");
    }
    std::vector<double> cv_errors(lambda_grid.size());

    // 分割は 1 回だけ作り, すべての lambda で共有する(cv.glmnet の foldid と同じ). これで lambda 間の誤差が
    // 比較可能になる. lambda ごとに分割を作ると, 選ばれる lambda が乱数に依存していた(レビュー R56)
    const auto folds = create_cv_folds(X.size(), k, shuffle);
    for (std::size_t l = 0; l < lambda_grid.size(); ++l) {
        double lambda = lambda_grid[l];

        double total_error = 0.0;
        for (std::size_t fold = 0; fold < k; ++fold) {
            std::vector<std::size_t> test_idx = folds[fold];
            std::vector<std::size_t> train_idx;
            for (std::size_t f = 0; f < k; ++f) {
                if (f != fold) {
                    train_idx.insert(train_idx.end(), folds[f].begin(), folds[f].end());
                }
            }

            std::vector<std::vector<double>> X_train(train_idx.size());
            std::vector<double> y_train(train_idx.size());
            for (std::size_t i = 0; i < train_idx.size(); ++i) {
                X_train[i] = X[train_idx[i]];
                y_train[i] = y[train_idx[i]];
            }

            try {
                auto model = ridge_regression(X_train, y_train, lambda);

                double mse = 0.0;
                for (std::size_t i : test_idx) {
                    double pred = model.coefficients[0];
                    for (std::size_t j = 0; j < X[i].size(); ++j) {
                        pred += model.coefficients[j + 1] * X[i][j];
                    }
                    double err = y[i] - pred;
                    mse += err * err;
                }
                total_error += mse / static_cast<double>(test_idx.size());
            } catch (...) {
                total_error += std::numeric_limits<double>::infinity();
            }
        }
        cv_errors[l] = total_error / static_cast<double>(k);
    }

    // 最小誤差のlambdaを選択
    auto min_it = std::min_element(cv_errors.begin(), cv_errors.end());
    double best_lambda = lambda_grid[std::distance(cv_errors.begin(), min_it)];

    return {best_lambda, cv_errors};
}

/**
 * @brief 交差検証によりLasso回帰の最適なlambdaを選択する
 *
 * 指定したlambdaのグリッドに対してk-fold交差検証を行い、
 * 最小の交差検証誤差を与えるlambdaを選択します。
 *
 * @param X 説明変数行列（各行が1サンプル）
 * @param y 目的変数ベクタ
 * @param lambda_grid 評価するlambda値のベクタ
 * @param k フォールド数（デフォルト: 5）
 * @return 最適なlambdaと各lambdaに対する交差検証誤差のペア
 * @throws std::invalid_argument X が空、行の幅が異なる、y の長さが X と異なる、または
 *         lambda_grid が空の場合
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 */
inline std::pair<double, std::vector<double>> cv_lasso(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<double>& lambda_grid,
    std::size_t k = 5,
    bool shuffle = true)
{
    // glmnet と同じく NaN はエラーにする。正則化回帰では除去しない(docs-ja/NAN_POLICY.md)
    detail::require_cv_inputs(X, y, lambda_grid, "cv_lasso");
    detail::require_no_nan_matrix(X, "cv_lasso");
    detail::require_no_nan(y.begin(), y.end(), "cv_lasso");
    if (detail::has_nan(lambda_grid.begin(), lambda_grid.end())) {
        throw std::invalid_argument("statcpp::cv_lasso: lambda_grid contains NaN");
    }
    std::vector<double> cv_errors(lambda_grid.size());

    // 分割は 1 回だけ作り, すべての lambda で共有する(cv.glmnet の foldid と同じ). これで lambda 間の誤差が
    // 比較可能になる. lambda ごとに分割を作ると, 選ばれる lambda が乱数に依存していた(レビュー R56)
    const auto folds = create_cv_folds(X.size(), k, shuffle);
    for (std::size_t l = 0; l < lambda_grid.size(); ++l) {
        double lambda = lambda_grid[l];

        double total_error = 0.0;
        for (std::size_t fold = 0; fold < k; ++fold) {
            std::vector<std::size_t> test_idx = folds[fold];
            std::vector<std::size_t> train_idx;
            for (std::size_t f = 0; f < k; ++f) {
                if (f != fold) {
                    train_idx.insert(train_idx.end(), folds[f].begin(), folds[f].end());
                }
            }

            std::vector<std::vector<double>> X_train(train_idx.size());
            std::vector<double> y_train(train_idx.size());
            for (std::size_t i = 0; i < train_idx.size(); ++i) {
                X_train[i] = X[train_idx[i]];
                y_train[i] = y[train_idx[i]];
            }

            try {
                auto model = lasso_regression(X_train, y_train, lambda);

                double mse = 0.0;
                for (std::size_t i : test_idx) {
                    double pred = model.coefficients[0];
                    for (std::size_t j = 0; j < X[i].size(); ++j) {
                        pred += model.coefficients[j + 1] * X[i][j];
                    }
                    double err = y[i] - pred;
                    mse += err * err;
                }
                total_error += mse / static_cast<double>(test_idx.size());
            } catch (...) {
                total_error += std::numeric_limits<double>::infinity();
            }
        }
        cv_errors[l] = total_error / static_cast<double>(k);
    }

    auto min_it = std::min_element(cv_errors.begin(), cv_errors.end());
    double best_lambda = lambda_grid[std::distance(cv_errors.begin(), min_it)];

    return {best_lambda, cv_errors};
}

/**
 * @brief 正則化回帰用のlambdaグリッドを自動生成する
 *
 * データに基づいてlambdaの最大値を計算し、
 * 対数スケールでlambdaのグリッドを生成します。
 *
 * @param X 説明変数行列（各行が1サンプル）
 * @param y 目的変数ベクタ
 * @param n_lambda グリッドのサイズ（デフォルト: 100）
 * @param lambda_min_ratio lambda_maxに対するlambda_minの比率（デフォルト: 0.0001）
 * @return 対数スケールで等間隔に配置されたlambda値のベクタ
 * @throws std::invalid_argument データが NaN を含む場合(docs-ja/NAN_POLICY.md)
 * @throws std::invalid_argument X が空、X と y のサイズが異なる、または X の行ごとに列数が異なる場合
 * @throws std::invalid_argument lambda_min_ratio が NaN か (0, 1) の外の場合
 * @note lambda_max は lasso_regression()(standardize = true)がすべての係数を 0 にする最小の lambda で,
 *       母標準偏差で中心化・標準化した X について max_j |x~_j' (y - mean(y))| である(v0.8.0 から).
 *       statcpp の lambda は RSS / (2n) でなく (1/2) RSS に対する罰則なので, glmnet の lambda の n 倍になる.
 *       v0.8.0 より前は元の X で計算して n で割っていたため, grid[0] で係数が 0 にならなかった.
 */
inline std::vector<double> generate_lambda_grid(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    std::size_t n_lambda = 100,
    double lambda_min_ratio = 0.0001)
{
    // glmnet と同じく NaN はエラーにする。正則化回帰では除去しない(docs-ja/NAN_POLICY.md)
    detail::require_no_nan_matrix(X, "generate_lambda_grid");
    detail::require_no_nan(y.begin(), y.end(), "generate_lambda_grid");
    detail::require_param_not_nan(lambda_min_ratio, "generate_lambda_grid", "lambda_min_ratio");
    // (0, 1) の外の比では空か逆順のグリッドになる
    if (!(lambda_min_ratio > 0.0 && lambda_min_ratio < 1.0)) {
        throw std::invalid_argument("statcpp::generate_lambda_grid: lambda_min_ratio must be in (0, 1)");
    }
    std::size_t n = X.size();
    if (n == 0) {
        throw std::invalid_argument("statcpp::generate_lambda_grid: empty data");
    }
    if (n != y.size()) {
        throw std::invalid_argument("statcpp::generate_lambda_grid: X and y must have same size");
    }
    std::size_t p = X[0].size();
    // すべての行が p 列であること。短い行は末尾を越えて読まれていた
    for (const auto& row : X) {
        if (row.size() != p) {
            throw std::invalid_argument("statcpp::generate_lambda_grid: inconsistent number of predictors");
        }
    }

    // y を中心化
    double y_mean = statcpp::mean(y.begin(), y.end());

    // lasso_regression() は母標準偏差で中心化・標準化した X で (1/2) RSS + lambda ||b||_1 を最小化する.
    // このため lambda >= max_j |x~_j' (y - mean(y))| のとき, ちょうどすべての係数が 0 になる.
    // 以前の式は元の X と 1/n の係数を使い, grid[0] で係数が 0 にならなかった
    // (n = 200 で 283 倍小さい. レビュー R53)
    std::vector<std::vector<double>> X_scaled = X;
    std::vector<double> X_mean(p, 0.0);
    std::vector<double> X_std(p, 1.0);
    detail::standardize_features(X, X_scaled, X_mean, X_std, n, p, true);
    double lambda_max = 0.0;
    for (std::size_t j = 0; j < p; ++j) {
        double xy = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            xy += X_scaled[i][j] * (y[i] - y_mean);
        }
        lambda_max = std::max(lambda_max, std::abs(xy));
    }

    if (lambda_max <= 0.0) {
        throw std::invalid_argument(
            "statcpp::generate_lambda_grid: lambda_max must be positive (data may be constant)");
    }

    if (n_lambda <= 1) {
        return {lambda_max};
    }

    double lambda_min = lambda_max * lambda_min_ratio;

    // 対数スケールでグリッドを生成
    std::vector<double> grid(n_lambda);
    double log_max = std::log(lambda_max);
    double log_min = std::log(lambda_min);
    double step = (log_max - log_min) / static_cast<double>(n_lambda - 1);

    for (std::size_t i = 0; i < n_lambda; ++i) {
        grid[i] = std::exp(log_max - static_cast<double>(i) * step);
    }

    return grid;
}

} // namespace statcpp
