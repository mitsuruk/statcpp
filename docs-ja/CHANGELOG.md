# 変更履歴

statcpp ライブラリの変更履歴を記録します.

このプロジェクトは [Semantic Versioning](https://semver.org/) に従います.

## [Unreleased]

### ドキュメント

- **動作確認環境** (`README.ja.md`,`docs-ja/INSTALLATION.md`,`docs-ja/BUILDING.md` と英語版):
  Apple clang 21.0.0 (clang-2100.4.1.1),Homebrew GCC 16.2.0 (g++-16),Ubuntu 24.04 の GCC 13.3.0
  (g++-13) に更新し,コンパイラのバージョン文字列を完全な形で記載した. 以前は Apple Clang 17.0.0,
  GCC 15,GCC 13.3.0 だった.
- **謝辞** (`README.ja.md` と英語版の `README.md`,`docs/README.md`): AI 利用の記述を書き直した.
  Claude Code for VS Code Opus 5.5 Medium と OpenAI ChatGPT 6.2 Sol を挙げ,その用途を列挙する.
  ChatGPT 5.2,Claude Code Opus 4.5,LM Studio gemma-2-27b,llama.cpp の項目は削除し,R 4.4.2 の項目は残した.

## [0.8.1] - 2026-12-12

libstdc++ (GCC) での `geometric_rand()` と `nbinom_rand()` の修正. **公開シグネチャの変更はない.**

### 修正

- **libstdc++ での小さな p の `geometric_rand()`**: `std::geometric_distribution` を呼んでおり,
  libstdc++ はこれを `log(1.0 - p)` から計算する. p が倍精度の計算機イプシロン(約 1.1e-16)未満だと
  `1.0 - p` が 1 に丸められ,すべての乱数が -inf / 0 の整数変換という未定義動作になっていた
  (`geometric_rand(2.2e-18)` が arm64 では 0,x86-64 では INT64_MAX を超える値). p = 1e-16 付近でも
  丸めにより平均が理論値の 0.90 倍,分散が 0.80 倍になっていた. 逆関数法 `floor(log(U) / log1p(-p))`
  で生成するよう変更し,小さな p でも精度を保つ. libc++ (Apple Clang) は影響を受けていなかった.
- **libstdc++ で `nbinom_rand()` が戻らない**: ガンマ乱数を作り,それを平均とするポアソン乱数を返す.
  平均 r (1 - p) / p < 2^63 の上限はガンマ乱数を抑えず,上限付近の r = 1(`nbinom_rand(1, 1.087e-19)`)
  では確率 13% で 2^64 以上になる. そのとき libstdc++ の `std::poisson_distribution` はすべての候補を
  棄却し続けて戻らず,libc++ は UINT64_MAX に飽和していた. `poisson_rand()` と同じ上限 2^63 以上の
  ガンマ乱数で "result is too large to represent" の例外を投げるようにした. 通常の引数の乱数は変わらない.

### 変更

- **`geometric_rand()` の乱数列**: 実装依存の `std::geometric_distribution` のアルゴリズムを逆関数法に
  置き換えたため,同じ種でも 0.8.0 とは乱数列が異なる(`set_seed(1)`,p = 0.3 で 5 5 2 10 2 0).
  libstdc++ と libc++ で同じ乱数列になった(以前はそれぞれ 0 0 1 0 1 6 と 0 0 1 3 2 2).
  `examples-ja/example_discrete_distributions.cpp` の出力もこれに伴い変わる.

## [0.8.0] - 2026-11-30

0.7.0 の全体レビューによる修正. 対象は重要度「高」の R29-R39,「中」の R40,R42,R45-R49,R51-R53,R55-R63,
R65-R68,「低」の R72,R78,R81,R92,R98,R100,R102,R103,R106,R109-R111 と既知の課題 R28. 以下の入力で
結果が変わる. 各事例は R 4.4.2,mpmath または厳密な計算で確認した. **API の変更**: `sum()` は `double` を
返し,`kmeans()` と正則化回帰の `tol` は相対値になった(アップグレード時の注意を参照). シグネチャは変えていない.

### Fixed (修正)

- **`mean()` と,それで中心化するすべての関数**(分散,標準偏差,変動係数,平均絶対偏差,加重分散,
  歪度,尖度,Pearson 相関,t 検定,効果量,正規性検定,自己相関): `mean()` は1回の総和を割るだけで,
  丸め誤差を除いていなかった. {0.1, 0.1, 0.1} のように値が厳密に表せない定数データでは平均が1 ulp
  ずれ,偏差がすべて同じ微小な非0の値になって分散0の検査をすり抜けた: `population_skewness()` は -1,
  {1, 2, 3} との `pearson_correlation()` は 0,`t_test()` は例外ではなく t = 1.0e16,p = 9.6e-33 を
  返した. 大きな共通のオフセットがあると誤差が約 n delta^2 として分散に入り,1.7e15 付近の
  タイムスタンプ 1e5 個の標本分散が 837.9 ではなく 4415281 になった. `mean()` は R の
  `mean.default` と同じ補正の走査を行うようになった.
- **`t_test()`,`t_test_paired()`,`t_test_two_sample()`,`t_test_welch()`**: 丸め誤差を除いて定数の
  データは,R の `t.test()` と同じ基準(標準誤差が平均の絶対値の 10 eps 倍未満)で
  `std::invalid_argument` を送出する. {1.1, 2.2, 3.3, 4.4} - {1.0, 2.1, 3.2, 4.3} のように差が数 ulp
  しか違わない対応のあるデータは t = 5.5e14 を返していた.
- **`logrank_test()`**: `kaplan_meier()`,`nelson_aalen()` と違い,時刻が NaN の観測を除いていなかった.
  NaN を含んだまま時刻を並べ替えるため未定義動作で,同じ時刻を二重に処理した: 群1に NaN が1つある例で,
  統計量は R の 0.961 ではなく 1.501,観測事象数は 4 ではなく 6 だった. R の `survdiff()`(na.omit)と
  同じく,群ごとに NaN の組を除くようになった.
- **`bin_equal_freq()`**: 順位 i をビン i / ceil(n / n_bins) に入れていたため,不足分がすべて末尾の
  ビンに寄って空のビンが生じた: n = 9,4ビンで度数は 3 3 3 0,n = 100,30ビンでは5ビンが空だった.
  順位 i をビン floor(i n_bins / n) に入れるようにし,ビンの度数の差は高々1になった(R の
  `cut(rank(x, ties.method = "first"), 4)` と同じく 3 2 2 2). `n_bins` が値の数を超える場合,
  ビン番号は 0 .. n - 1 ではなく 0 .. n_bins - 1 に分散する.
- **`weighted_median()` / `weighted_percentile()`**(8オーバーロードすべて): 文書にある「累積重みが
  ちょうど一致したら平均する」判定を,累積が目標に達した後だけ,許容差 1 eps で行っていた. 別々に
  丸めた2つの和はそれ以上ずれることが多く,通常の重みでも一致を取りこぼした: 重み0.1が14個で7.5では
  なく8,重み1/n では1000以下の偶数 n の500件中436件で中央値が誤り,1..4 に {0.3, 0.4, 0.4, 0.3} で
  2.5ではなく3. 一致を先に,重みの合計の n eps 倍の許容差で判定するようにした. 単位重みは影響しない.
- **`permutation_test_two_sample()`,`permutation_test_paired()`,`permutation_test_correlation()`**:
  観測統計量は入力順,置換後の統計量は並べ替えた順で総和を取るため,数学的に同点の置換が数 ulp 小さく
  なり数えられなかった. 通常の小数データで p 値が過小になった: {0.2, 0.3, 0.1} 対 {0.4, 0.5, 0.6} で
  厳密値 0.100 ではなく 0.034,10対10の例で 0.066 ではなく 0.048(0.05 で判定が逆転). 観測値から相対
  1e-12 以内の置換統計量を同点として数えるようにした. 整数データは影響しない.
- **`binomial_quantile()`,`poisson_quantile()`,`nbinom_quantile()`,`hypergeom_quantile()`,
  `geometric_quantile()`**: CDF がわずかに段差を下回るため,段差ちょうどの確率で次の値を返していた:
  `binomial_quantile(0.5, 7, 0.5)` は 3 ではなく 4,101 以下の奇数 n の51個中38個で Bin(n, 0.5) の
  中央値が誤り,`geometric_quantile(1 - 0.75^3, 0.25)` は 3,`poisson_quantile(exp(-1), 1)` は 1.
  探索では確率を左連続のための fuzz(1024 eps min(p, 1 - p),0.5 超ではさらに 4 eps)だけ下げ,
  `hypergeom_quantile()` は 0.5 超で上側の裾を上から探索し,`geometric_quantile()` は R の式を
  `log1p` で使うようにした. 53 以下の n の Bin(n, 0.5) のすべての段差と,約3万件の格子での R の
  段差は,負の二項分布の 1 - 2e-15 より先の裾を除いて R と一致する. `hypergeom_cdf()` は平均より上を
  1 - P(X > k) で求め,`geometric_cdf()` は `expm1`/`log1p` を使う(`UINT64_MAX` での k + 1 の巻き戻りも
  解消).
- **`studentized_range_quantile()` と `tukey_hsd()`**: Newton 法の初期値が大きい k で低すぎ,計算上の
  CDF がちょうど1になる q に飛んで導関数0で止まり,未収束の値をエラーなしで返した: (0.95, 20, 1000) で
  R の `qtukey()` の 5.025 ではなく 26.67. そのため 51観測×20群の `tukey_hsd()` は190組中153組ではなく
  36組だけを有意とし,信頼区間は5.3倍の幅だった. 上限を倍々に広げて分位点を区間で挟み,Illinois 法で
  相対幅 1e-12 まで解くようにした. 失敗は `std::runtime_error` を送出する. CDF から求める
  `tukey_hsd()` の p 値は変わらない.
- **`betainc()` とそれを使う関数**(`beta_cdf()`,`f_cdf()`,`f_sf()`,`t_cdf()`,`t_sf()`,
  `binomial_cdf()`,`nbinom_cdf()`,`f_test()`,分散分析・回帰の p 値): 連分数を200回で打ち切って途中の
  結果を返したため,大きい形状では中心でも誤った: `beta_cdf(0.5, 1e8, 1e8)` は 1.31,
  `f_cdf(1, 9999999, 9999999)` は 0.528,`binomial_cdf(5e6, 1e7, 0.5)` は 0.473(R は 0.500),
  1e7 個ずつの等分散の2標本の `f_test()` の両側 p 値は 1.056. 0.7.0 の不完全ガンマ関数と同じく反復の
  予算を sqrt(max(a, b)) に比例させ,収束しない連分数は `std::runtime_error` を送出するようにした.
  非常に大きい形状では前因子の精度が落ちる(相対誤差は 1e8 で約 2e-7,1e10 で 3e-5). `betainc()` に記載した.
- **`glm_fit()`**: Gamma と正規族が link(mean(y)) ではなく eta = mean(y) から始まっていた. 正準の
  逆数リンクでは初期の平均が 1 / mean(y) になり,mean(y) が約1.4を超えると発散し(R は4回で収束するのに
  係数は約 -1.6e22),log リンクでは初期の平均が exp(mean(y)) になって mean(y) が約100から失敗した.
  すべての分布族で初期値をリンク関数に通し,線形予測子が分布族とリンクに対して不正になる刻みは R の
  `glm.fit()` と同じく半分にするようにした.
- **`sum()`**(API の変更): 要素の型(または射影の結果の型)で累積していたため,小さい整数型は
  巻き戻り(`uint8_t` {200, 100} が 44),`bool` は1で飽和し,`int` はあふれ(未定義動作),float は誤差が
  たまった(0.1 の float 1e7 個が 1087937). `mean()` は同じ理由で 0.2.0 から double で累積している.
  `sum()` も double で累積して `double` を返すようにした.
- **範囲外を読み書きしていた,またはハングしていた不正な入力**は `std::invalid_argument` を送出する:
  空の lambda の格子,`X` と長さの違う `y`,幅の違う行を渡した `cv_ridge()` / `cv_lasso()`
  (0.5.1 の検査は学習行だけだった). カテゴリ符号 `SIZE_MAX` で表の大きさが0に巻き戻った
  `contingency_table()`. 空のデータ,`k = 0`,点の数を超える `k` の `kmeans_plusplus_init()`.
  `max_iter = 0` の `kmeans()`. 成分行列の行の幅が異なる `pca_transform()`. 無限大の `r` の
  `nbinom_rand()` と,`n` が 2^53 を超える `binomial_rand()`(どちらも戻らなかった). 結果を表現
  できない `poisson_rand()`,`geometric_rand()`,`nbinom_rand()`(黙って `UINT64_MAX` に飽和していた).
  `binomial_rand()`,`geometric_rand()`,`nbinom_rand()` は p = 0, 1 で 0 または `n` を直接返す.

- **`t_quantile()`**(それを使う信頼区間,臨界値,検出力の計算すべて): CDF に対する Newton 法が確率の
  絶対誤差 1e-10 で止まり,裾に相対精度がなかった. `t_quantile(1e-12, 10)` は -40.53 ではなく -26.33,
  df = 30 の p = 2.5e-8 は相対 1.9e-4 ずれた. `f_quantile()` と同じく,不完全ベータ関数の逆関数
  P(T <= -t) = I_x(df / 2, 1 / 2) / 2 から求め,両方の裾で完全な相対精度を持つ. 中央部も末尾の桁が変わる
  ことがある.
- **`nbinom_quantile()`**: 正規近似から1歩ずつ進む探索が 1e6 歩で止まり,未収束の値を返した.
  (0.001, 10, 10 / (10 + 1e7)) は R の 2960517 ではなく 1227822. 倍々の歩幅で挟んで二分法で求める.
- **`lilliefors_test()`**: n > 100 では Dallal と Wilkinson は D を (n / 100)^0.49 倍して n = 100 で式を
  評価する(`nortest::lillie.test` と同じ). statcpp は n をそのまま使い,大標本の p 値が小さすぎた
  (n = 1000 で 5% 水準の第1種の誤りが 5.95%).
- **`shapiro_wilk_test()`,`lilliefors_test()`**: 無限大の値やオーバーフローする平方和で統計量が NaN に
  なり,切り詰めで W = 1, p = 1(または D = 0, p = 1)となって正規と報告していた. 無限大を含むデータは
  `std::invalid_argument` を送出する. データは先に 2 のべき乗で尺度を変えるため,W と D はビット単位で
  変わらず,1e300 や 1e-200 付近のデータでもオーバー・アンダーフローしない.
- **`levene_test()`**: 絶対偏差に群内変動がない場合(例: 全群が2値)は,群がどれほど違っても F = 0, p = 1
  を返した. 偏差の群平均が異なれば `one_way_anova()` と同じく F = Inf, p = 0 を返す.
- **`percentile()`,`quartiles()`,`iqr()`,`five_number_summary()`,`detect_outliers_iqr()`,
  `interpolate_at()`**: 無限大の隣の順序統計量ちょうどの位置で Inf * 0 = NaN になった.
  `percentile({1, 2, Inf}, 0.5)` は 2 ではなく NaN. R の `quantile()` と同じく,順序統計量ちょうどの位置と
  等しい両隣はその値を返す.
- **`weighted_mean()`**: 重み 0 の無限大や NaN が 0 * Inf で結果を NaN にした. R の `weighted.mean()` と
  同じく重み 0 の項を除く.
- **`kendall_tau()`**: 同順位を差が 0 かで判定したため,等しい無限大同士(Inf - Inf = NaN)を不一致と数えた.
  {1, 2, 3, Inf, Inf} は 0.9487 ではなく 0.8.
- **`rolling_sum()`,`rolling_mean()`**: 無限大が窓から出るときに累積和から Inf - Inf = NaN を引き,以後の
  窓がすべて NaN になった. {1, Inf, 2, 3, 4, 5},窓 2 は Inf Inf 5 7 9 ではなく Inf Inf NaN NaN NaN.
  NaN,+Inf,-Inf は加算せず個数で数える(`zoo::rollsum` 自体も累積和の差で計算し,+Inf と -Inf の
  両方が現れた後はすべて NaN になる. statcpp は `zoo::rollapply` と一致する).
- **`median_survival_time()`**: S(t) がある区間でちょうど 0.5 のとき,R の `survfit` は次の事象時刻との
  中点を取る. statcpp は S(t) <= 0.5 となる最初の時刻を返した. 1..4 の全事象 n = 4 は 2.5 ではなく 2.
- **`correlation_matrix_pairwise()`**: 共通ケースで一方の変数が定数の組があると全体が例外になった.
  `cor(use = "pairwise.complete.obs")` と同じく,そのセルだけを NA にする.
- **`pearson_correlation()`,`correlation_matrix()`**: sxx * syy がオーバー・アンダーフローし(1e100 付近の
  データで r = 0),丸めで |r| = 1.0000000000000002 になり,行列の対角が厳密に 1 でなかった. 必要なときだけ
  積を安全に求め,R の `cor()` と同じく r を [-1, 1] に切り詰め,対角を 1 にする. 通常のデータは従来と
  ビット単位で同じ.
- **`mad()`,`hodges_lehmann()`**: 偏差や Walsh 平均を NaN にする無限大で,NaN を `std::sort` に渡していた
  (未定義動作). R と同じく結果を NaN にする.
- **パラメータが NaN の分布関数**(`uniform_cdf`,`normal_quantile`,指数・ガンマ・ベータ・カイ二乗・F・
  対数正規・Weibull の各関数,`binomial_pmf/cdf`,`bernoulli_pmf/cdf`): x が台の外(または p が 0 か 1)だと,
  パラメータを見る前に固定値 0,1,Inf を返した. R と同じく NaN のパラメータは NaN を返す.
- **`compute_glm_residuals()`**: 当てはめ値が y と丸め誤差の範囲で等しいと単位逸脱度がわずかに負になり,
  逸脱度残差が NaN になった(Poisson の 40 例中 24 例). R の `residuals.glm` と同じく sqrt(max(d, 0)) とする.
- **`minkowski_distance()`** の p = Inf は入力によらず 1 を返した(pow(sum, 1 / Inf)). 極限 p -> Inf の
  Chebyshev 距離を返す(R の `dist()` は p = Inf を拒否する).
- **`mahalanobis_distance()`**: 特異性の判定が絶対値 det < 1e-10 で diag(1e-6, 1e-6) を拒否し,不定値の
  行列では負の二次形式を 0 にしていた. 行列は正定値でなければならず,特異性は尺度に相対的に判定する.
- **`hierarchical_clustering()`**: 無限大やオーバーフローする距離では初期の最小値を下回る組がなく,
  クラスタ 0 を自分自身と併合して不正な樹形図を返した. `std::invalid_argument` を送出する.
- **`silhouette_score()`**: クラスタ数を最大ラベル + 1 としたため,全ラベルが 1 なら 1,0 なら 0 を返し,
  大きなラベルでは O(n^2 x ラベル) かかった. クラスタは異なるラベルで決まり,2 種類未満は
  `std::invalid_argument` を送出する(R は NA).
- **`kmeans()`**: 重心の移動量の許容差が絶対値で,1e-7 倍したデータは 1 回の反復で止まり劣った分割を
  返した. 割り当てが変わらなくなったとき,または移動量がデータの広がりの `tol` 倍以下になったときに止める.
- **`ridge_regression()`,`lasso_regression()`,`elastic_net_regression()`,`cv_ridge()`,`cv_lasso()`,
  `generate_lambda_grid()`**: 定数の説明変数で 0 / 0 = NaN の係数を収束扱いで返した. glmnet と同じく係数を
  0 とする. 収束判定は係数の変化の絶対値 1e-6 で,y を 1e-5 倍すると 2 回の走査で誤った係数のまま止まった.
  y の広がりに対する相対判定にした. `generate_lambda_grid()` は元の X と 1/n で lambda_max を求め,最初の
  lambda で係数が 0 にならなかった(n = 200 で 283 倍小さい). 係数を 0 にする lambda(glmnet の lambda.max
  の n 倍)にし,(0, 1) の外の `lambda_min_ratio` は例外にする. `cv_ridge()` と `cv_lasso()` は lambda ごとに
  分割を作り直し,選ばれる lambda が乱数に依存した. cv.glmnet の `foldid` と同じく分割を共有する.
- **`impute_conditional_mean()`,`multiple_imputation_pmm()`,`multiple_imputation_bootstrap()`,
  `test_mcar_simple()`**: 絶対しきい値 1e-10 のため,小さい単位の説明変数の傾きを 0 にし,プールした分散が
  小さいと `fraction_missing_info` を 0 に固定し,標準誤差が小さい検定を飛ばしていた. 退化はちょうど 0 の
  場合だけとする.
- **`argsort()`**: 同値の順序が未規定だった(`std::sort`). R の `order()` と同じく,昇順・降順とも元の順序を
  保つ. `bin_equal_freq()` の同値の割り当てもこれに従う.
- **`ci_proportion_diff()`,`margin_of_error_proportion()`,`margin_of_error_proportion_worst_case()`,
  `odds_ratios_ci()`,`exponential_moving_average()`**: NaN の信頼水準や平滑化パラメータが範囲の検査を
  通過した(`ci_proportion_diff()` は 0.6.0 の切り詰め以降 [-1, 1] を返した). NAN_POLICY 第5節のとおり
  `std::invalid_argument` を送出する.
- **`gammainc_lower()`,`gammainc_upper()` と,それを使うガンマ・カイ二乗・Poisson の関数**(0.7.0 の既知の
  課題 R28): 形状が 2^53 以上では a + 1 が a に丸められ,x が a に近いと連分数が破綻して例外なしに NaN を
  返した(a = 1e16 から 1e18). どちらの展開でも非有限値は `std::runtime_error` を送出する. 平均から標準偏差
  1 つ分離れていれば,少なくとも a = 1e20 まで R と一致する.

### Documentation (文書)

- `weighted_covariance()` は信頼度重み(R の `cov.wt(method = "unbiased")`)を使う. API_REFERENCE の
  頻度重みという記述は誤り.
- `bin_equal_width()` のビンは左閉じ [a, b). 0.5.1 の項と NAN_INVENTORY は,右閉じの R の `cut()` と同じと
  していた.
- `set_seed()` と `randomize_seed()` は大域ではなく,呼び出したスレッドのエンジンに作用する.
- イテレータ引数は USAGE のとおりランダムアクセスイテレータを要求する. 形状・検定・再標本化の関数の
  Doxygen は「入力イテレータ」としていた.
- 多重代入の結果の `fraction_missing_info` は lambda = (1 + 1/m) B / T で,Rubin の FMI ではない.
- Kaplan-Meier の区間は z = 1.96 の対数区間. testWithR の注記は plain としていた.
- METHODOLOGY: ロジスティック回帰の標準誤差の差 3.2e-05 は未収束の R 参照値によるもの(`epsilon = 1e-14`
  で作り直し,6.2e-11). Hedges の g の差 1e-4 は df = 18 のときだけ(df = 2 で 1.3%). API_REFERENCE は
  `cohens_d()` のオーバーロードを 3 つとしていたが 2 つ.

### アップグレード時の注意

- `sum()` は要素の型ではなく `double` を返す. 結果を整数に格納するコードや,`double` に変換できない型を
  合計していたコードは修正が必要.
- `mean()` と上記の関数は,通常のデータでも末尾の桁が変わることがある.
- 厳密に表せない値の定数データは,厳密な定数で例外を送出していた関数で `std::invalid_argument` を
  送出するようになった.
- `kmeans()`,`ridge_regression()`,`lasso_regression()`,`elastic_net_regression()` の `tol` は,データ
  または y の広がりに対する相対値になった. 既定値 1e-6 は単位程度の尺度のデータで同程度の精度を保つが,
  反復回数と結果の末尾の桁は変わる.
- `generate_lambda_grid()` は別のグリッドを返し(最初の値で lasso の係数が 0 になる),`cv_ridge()` と
  `cv_lasso()` は共有した分割の誤差から選ぶため,選ばれる lambda が変わることがある.
- 新しい例外: 単一クラスタの `silhouette_score()`,正定値でない行列の `mahalanobis_distance()`,
  非有限の距離の `hierarchical_clustering()`,無限大を含むデータの `shapiro_wilk_test()` /
  `lilliefors_test()`,上記の関数での NaN の信頼水準や `alpha`,(0, 1) の外の `lambda_min_ratio` の
  `generate_lambda_grid()`,x = a 付近で形状 2^53 以上の不完全ガンマ関数(`std::runtime_error`.
  例: `poisson_quantile(0.5, 1.2e19)`).
- `argsort()`(と `bin_equal_freq()` の同値の割り当て)は決定的になった. `t_quantile()` とそれを使う関数は
  末尾の桁が変わることがある.

## [0.7.0] - 2026-11-27

0.6.0 に続く統計的な正しさの修正と, t 分布・F 分布・カイ二乗分布・ガンマ分布の生存関数の追加.
次の入力で結果が変わる. 各ケースは R 4.4.2 と照合した. **API の追加**: メンバ `pca_result::mean` と,
関数 `t_sf()`, `f_sf()`, `chisq_sf()`, `gamma_sf()`.

### Fixed (修正)

- **`betaincinv()` / `beta_quantile()` / `f_quantile()`**: 逆関数の反復を絶対許容差 1e-10 で止めていたため,
  裾の分位点が相対精度を失っていた. `beta_quantile(0.025, 0.01, 0.01)` で 7.8e-131 ではなく 3.9e-31 を返し,
  上側の裾では途中で止まり(`beta_quantile(0.99, 2, 0.1)` で 1 ではなく, CDF が 0.896 の 0.99999999994),
  `f_quantile(0.99, 1, 0.1)` で 2.7e38 ではなく 9.6e14 を返していた. x と 1 - x の小さい方を, 小さい方の
  裾確率に対して, 裾確率の対数に対する区間付き Newton 法で解くようにし, `f_quantile()` は x と 1 - x の
  両方をそこから得る. R と相対誤差 1e-12 程度で一致する. 正の最小の double より小さい分位点は 0 を返し,
  `betaincinv()` の引数が NaN なら NaN を返す. 反復が収束しなければ, 未収束の値を返さず
  `std::runtime_error` を送出する.
- **`gammainc_lower()` / `gamma_cdf()` / `chisq_cdf()`**: 級数と連分数を 200 項で打ち切り, 途中の結果を
  返していたため, 大きい形状では中心でも誤っていた. `gamma_cdf(1e4, 1e4)` で 0.501 ではなく 0.479,
  `gamma_cdf(1e6, 1e6)` で 0.500 ではなく 0.080 を返していた(`chisq_cdf(2e4, 2e4)` も同様). 反復回数の
  上限を形状の平方根に比例させ, 前因子を a log(a) の項の打ち消しなしで計算するようにした. 級数が収束しない
  場合(形状が約 1e12 を超える場合)は `std::runtime_error` を送出する. 形状 1e10 まで R の `pgamma()` と
  相対誤差 3e-12 程度で一致する.
- **`gammainc_lower_inv()` / `gamma_quantile()` / `chisq_quantile()`**: `betaincinv()` と同じく, 逆関数の
  反復を絶対許容差 1e-10 で止めていたため, `gamma_quantile(1e-12, 2)` が R の `qgamma()` の 7.7 倍に
  なっていた. 小さい方の裾確率の対数に対する同じ区間付き Newton 法を使うようにし, R と相対誤差 1e-14
  程度で一致する. 正の最小の double より小さい分位点は 0 を返し, 引数が NaN なら NaN を返す. 反復が
  収束しなければ `std::runtime_error` を送出する.
- **上側確率の p 値**(`t_test()`, `t_test_two_sample()`, `t_test_welch()`, `f_test()`, `chisq_test_gof()`,
  `chisq_test_gof_uniform()`, `chisq_test_independence()`, `levene_test()`, `bartlett_test()`,
  `kruskal_wallis_test()`, `logrank_test()`, `one_way_anova()`, `two_way_anova()`, `one_way_ancova()`,
  t 分布による事後比較, `simple_linear_regression()`, `multiple_linear_regression()`): p 値を 1 - CDF で
  求めていたため, CDF が 1 に丸められると 0 になり, その手前でも相対精度を失っていた(`1 - t_cdf(40, 10)` は
  相対誤差 7e-6). 新しい生存関数を使うようにした. 例えば {{500, 10}, {10, 500}} のカイ二乗独立性検定は
  0 ではなく 9.0e-207 を返す. Tukey HSD の p 値は, R の `ptukey(lower.tail = FALSE)` と同じく
  1 - `studentized_range_cdf()` のままにした.
- **`gammainc_upper()` / `poisson_cdf()`**: Q(a, x) を 1 - P(a, x) で求めていたため, 小さい値が失われていた.
  `poisson_cdf(0, 50)` で 1.9e-22 ではなく 0 を返していた. Q を連分数から直接得るようにした.
- **`shapiro_wilk_test()`**: n <= 5 の係数に, Royston (1992) の近似ではなく正規化した順序統計量の期待値を
  使い, n = 3 の p 値に n <= 11 用の正規化変換を使っていた. n = 4, 5 で W が, n = 3, 4, 5 で p 値が
  誤っていた. `{1, 2, 4}` で p = 0.637 ではなく 0.755, `{1, 2, 3, 4, 12}` で W = 0.787, p = 0.063 では
  なく 0.771, 0.046 を返していた. R の `shapiro.test()` と同じく, n = 3 は厳密な係数と厳密な p 値,
  n = 4, 5 は a_n に Royston の多項式を使う. n >= 6 の結果は変わらない.
- **`glm_fit()`**(正規分布族とガンマ分布族)**/ `pseudo_r_squared_mcfadden()` / `pseudo_r_squared_nagelkerke()`**:
  帰無モデルの対数尤度が, 正規分布族では -RSS/2, ガンマ分布族では -逸脱度/2 で, どちらも対数尤度では
  なかった. ガンマ分布族の対数尤度は分散に 逸脱度 / (n - p) を使い, AIC と BIC は分散パラメータを
  数えていなかった. `pseudo_r_squared_nagelkerke()` も正規分布族の帰無対数尤度を -帰無逸脱度 / 2 と
  していた. そのため疑似決定係数が誤り, ガンマ分布族では負になっていた(testWithR のケースで McFadden が
  0.26 ではなく -7.9). どちらの対数尤度も R の `logLik()` に従い(ガンマ分布族は形状 n / 逸脱度),
  AIC と BIC は正規分布族とガンマ分布族で分散パラメータを数え, `pseudo_r_squared_nagelkerke()` は
  保存した対数尤度を使うようにした. 二項分布族とポアソン分布族の結果は変わらない.
- **`dffits()`**: 観測を除いた残差分散 s_(i)^2 = ((n - p) mse - e_i^2 / (1 - h_i)) / (n - p - 1) の代わりに
  全標本の mse を使っていた. そのため, 検出すべき影響の大きい観測ほど DFFITS を過小評価していた
  (てこ比 0.79 の点で, R の `dffits()` の -27.6 ではなく -2.07). シグネチャは変えず, p をハット値の和から
  求める. `mse` は SSE / (n - p) でなければならない.
- **`pca_transform()`**: 訓練データの平均ではなくデータ自身の平均で中心化していたため, 新しい観測は
  ずれた軸に射影され, 新しい観測1つは常に 0 になっていた(testWithR のケースの `{4, 4}` で, R の
  `predict(prcomp)` のスコアではなく 0). `pca()` が訓練データの平均を新しいメンバ `pca_result::mean` に
  保存し, `pca_transform()` はそれで中心化するようにした. 訓練データ自身のスコアは変わらない.
- **`pca()` / `power_iteration()`**: べき乗法を固定のベクトル (1, ..., 1) / sqrt(p) から始めていたため, この
  ベクトルが最大固有値の固有ベクトルと直交すると最大固有値を取り逃がし, デフレーションでは重複する固有値を
  失っていた. `power_iteration({{2, -1}, {-1, 2}})` で 3 ではなく 1, 完全に逆相関する2変数の `pca()` で
  説明分散 (2, 0) ではなく (0, 0), 共分散 (2/3) I で (2/3, 2/3) ではなく (2/3, 0) を返していた. どちらも
  巡回 Jacobi 法による完全な固有値分解を使うようにした. 主成分は R の `prcomp()` と相対誤差 5e-15 程度で
  一致し(以前は 1.8e-7), 丸めで 0 を下回る固有値は 0 とする.
- **`impute_conditional_mean()`**: 観測値が1つもない対象列を, データに根拠のない 0 で埋めていた.
  欠損値を NaN のまま残すようにした(docs-ja/NAN_POLICY.md).

### Changed (変更)

次の変更は既存のコードに影響し得る.

- **`dffits()`**: s_(i) の自由度が残らない n <= p + 1 の場合と, 1つの最小二乗の当てはめから得られたもので
  ありえない入力(`mse` が許すより大きい残差があり, s_(i)^2 が負になる).
- **`pca_result`** にメンバ `mean` を追加した(既存のメンバの後ろに置くので, 最初の3つを設定するコードは
  そのままコンパイルできる). **`pca_transform()`** は, `mean` が変数ごとに1つの値を持たない場合に
  例外を送出する. `mean` を設定せずに手で作った `pca_result` がこれにあたる. `pca()` の結果を使うこと.
- **`power_iteration()`**: 正方でない行列と対称でない行列(以前は任意の正方行列で反復していた), および
  `max_iter` 回の掃引で収束しない分解(`std::runtime_error`). 絶対値が最大の固有値(負にもなり得る)を返し,
  固有ベクトルは絶対値が最大の成分を正にする. `pca()` の主成分も同じ符号の規則に従うため, 以前の版と比べて
  主成分の符号が反転することがある.

### Added (追加)

- **`t_sf()`, `f_sf()`, `chisq_sf()`, `gamma_sf()`**: t 分布, F 分布, カイ二乗分布, ガンマ分布の生存関数
  P(X > x). 正規分布の `norm_sf()` と同じく, 1 - CDF の引き算をせずに評価する. testWithR のケースでは
  1e-208 までの確率について, R の `p*(lower.tail = FALSE)` と相対誤差 7e-13 以下で一致する.

### Documentation (ドキュメント)

- **欠損データ**(`missing_data.hpp`): 簡易な手法の限界を `@warning` と API_REFERENCE に明記した.
  名前と結果は変えていない. `test_mcar_simple()` は Little の検定ではなく, p 値は校正されていない.
  `diagnose_missing_mechanism()` は欠損メカニズムを識別しない. `multiple_imputation_pmm()` は回帰
  パラメータを抽出しない. `multiple_imputation_bootstrap()` は列ごとに独立に生成する.
  `impute_conditional_mean()` は先頭の予測変数だけを使う. `sensitivity_analysis_selection_model()` は
  選択モデルを当てはめず, 欠損値の平均を標準偏差の 0.5 phi 倍だけずらす. その `interpretation` の
  文字列もそう説明するようにした.
- **サンプル**(`examples/`, `examples-ja/`): `example_robust` は Cook's distance と DFFITS に, どの
  最小二乗の当てはめからも得られない架空の残差とハット値を使っていた(`dffits()` はこれを拒否するように
  なった). てこ比の大きい点を1つ含む単回帰の診断結果を使うようにした.
- **testWithR**: 修正した入力について, R 4.4.2 との比較を15件追加した(裾の `qbeta` と `qf`, 形状 1e10
  までの `pgamma`, 裾の `qgamma`, `pt`, `pf`, `pchisq`, `pgamma`, `ppois` の裾, `t.test`, `aov`,
  `chisq.test`, `lm` の微小な p 値, 逆相関するデータ・重複する固有値・負の絶対値最大固有値の `prcomp` と
  `eigen`, n = 3, 4, 5 の `shapiro.test`, 正規分布族とガンマ分布族の GLM の `logLik`, `AIC`, `BIC`,
  `predict(prcomp, newdata)`). 影響度のケースは, 実際の `lm` の当てはめについて R の `cooks.distance()`
  と `dffits()` と比べるようにした. `GammaincUpper`, PCA, Shapiro-Wilk のケースは, 現在の一致の程度まで
  許容差を締めた. `testWithR/METHODOLOGY.md` を参照.

### アップグレード時の注意

- 反復が収束しない場合がある関数では `std::runtime_error` を捕捉する. 対象は `betaincinv()`,
  `gammainc_lower()`, `gammainc_upper()`, `gammainc_lower_inv()`, ガンマ分布・カイ二乗分布の CDF と
  分位点, ベータ分布・F 分布の分位点, `pca()`, `power_iteration()`. 実際には, 不完全ガンマ関数が送出するのは
  形状が約 1e12 を超える場合だけである.
- 厳密に 0 だった p 値が小さい正の値になる. `p == 0` を判定するコードは挙動が変わる.
- 主成分と `power_iteration()` の固有ベクトルの符号が変わることがある. どちらも絶対値が最大の成分を正にする.
- 手で組み立てた `pca_result` は, `pca_transform()` に渡す前に `mean` を設定する.
- 0.7.0 は 0.6.0 の変更をすべて含む. 0.6.0 ではなく 0.7.0 を使う(下記の既知の問題を参照).

## [0.6.0] - 2026-11-27

統計的な正しさの修正(その1). 次の入力で結果が変わる. 各ケースは R 4.4.2 と照合した.

### 既知の問題

- `v0.6.0` タグの `CMakeLists.txt` は `project(statcpp VERSION 0.5.1)` のままなので, インストールした
  パッケージは 0.5.1 を名乗り, `find_package(statcpp 0.6.0)` はこれを受け付けない. 以下の変更をすべて含む
  0.7.0 を使う.

### Fixed (修正)

- **`fisher_exact_test()`**: 両側 p 値を `p <= p_obs + 1e-10` で集計していた. `p_obs` が微小だと
  はるかに確率の高い表まで数えるため, `{{100,0},{0,100}}` で 2.2e-59 ではなく 9.3e-11 を返していた.
  R と同じ相対許容差(1 + 1e-7)を対数で比較するようにした.
- **`mann_whitney_u_test()`**: 片側検定の連続補正を, 対立仮説ではなく観測差の符号で決めていた.
  R の `wilcox.test()` に合わせた.
- **`wilcoxon_signed_rank_test()`**: 両側検定で統計量が帰無平均と一致しても 0.5 の補正をしていたため,
  `{1, -1}` で p = 1 ではなく 0.637 を返していた.
- **`weighted_percentile()`**(4つのオーバーロードすべて): 重み0の観測が結果を動かしていた.
  `{1, 2, 3}` と重み `{1, 0, 1}` で 2(`weighted_median()` の値)ではなく 1.5 を返し,
  p = 0, 1 では重み0の最小値・最大値を返していた. 重み0の観測を無視するようにした.
- **`ci_proportion_diff()`**: R の `prop.test()` と同じく, 区間を [-1, 1] に切り詰めるようにした.
- **`silhouette_score()`**: 自クラスタと最近傍クラスタまでの距離がともに0の点があると,
  全体が NaN になっていた. R の `cluster::silhouette()` と同じく 0 として数える.
- **`multiple_imputation_pmm()` / `multiple_imputation_bootstrap()`**: Rubin 則で, データの分散 s² を
  代入内分散として統合していた. 平均の分散 s² / n を統合するようにした. `within_vars` と `pooled_vars` は
  統合した平均の分散になる. 欠損のないデータ {1, 2, 3} で 1 ではなく 1/3 を返す.
- **`ridge_regression()` / `lasso_regression()` / `elastic_net_regression()`**: `standardize = false` のとき,
  切片を平均から求めるのに X を中心化していなかったため, `lambda = 0` でも最小二乗法と一致しなかった
  (X = y = {1, 2, 3} で切片0, 傾き1ではなく切片2, 傾き0.143). glmnet と同じく X を常に中心化し,
  `standardize` は尺度変換だけを切り替えるようにした.

### Changed (変更)

次の入力は, もっともらしい値を返していたが, `std::invalid_argument` を送出するようになった.

- **`permutation_test_correlation()`**: 定数の変数. 相関は定義されないが, 取りうる最小の p 値
  1 / (置換回数 + 1) を返していた.
- **`kendall_tau()`**(2つのオーバーロード): いずれかの変数の値がすべて同順位. tau-b は 0/0 だが,
  無相関に見える 0 を返していた. `pearson_correlation()`, `spearman_correlation()` と同じ扱いにした.
- **`chisq_test_independence()`**: 合計が0の行または列. 自由度を表全体の大きさから求めていたため,
  p 値が誤っていた.
- **`sample_size_t_test_one_sample()` / `sample_size_t_test_two_sample()` / `sample_size_prop_test()`**
  (ラッパーを含む): 効果と逆向きの片側の対立仮説(目標の検出力に届く標本数がなく, 検出力がほぼ0の
  125, 150, 177 を返していた)と, 目標の検出力に届かずに探索が終わった場合.

### Documentation (ドキュメント)

- **サンプル**(`examples/`, `examples-ja/`): `example_power_analysis` は正の効果で "less" の標本数を求め,
  検出力がほぼ0の n = 125 を表示していた. 上記の検査により異常終了するようになったため, d = -0.5 を使い,
  逆向きの場合に例外になる理由を説明するようにした. `example_missing_data` は統合した分散を
  統合した平均の分散と表示し, `example_model_selection` は `cv_ridge()` の結果の2番目の要素を
  「最適係数」ではなく各λの交差検証誤差と表示するようにした.
- **testWithR**: 修正した入力について, R 4.4.2 との比較を8件追加した(`fisher.test`, 対立仮説ごとの
  `wilcox.test`, `chisq.test`, `prop.test`, `cluster::silhouette`, `glmnet(standardize = FALSE)`).
  `testWithR/METHODOLOGY.md` を参照.

## [0.5.1] - 2026-10-29

セキュリティ修正. メモリを範囲外まで読む, 未定義動作になる, 終わらない入力は, `std::invalid_argument` を送出するか
正しい値を返すようになった. 各ケースは修正前に AddressSanitizer / UndefinedBehaviorSanitizer で再現を確認した.
**公開シグネチャの変更はなく, 正当な入力に対する結果も変わらない.**

### Fixed (修正)

- **行の長さが不揃いな行列での範囲外読み取り**: `compute_vif()`, `correlation_matrix_determinant()`,
  `multicollinearity_score()`, `ridge_regression()`, `lasso_regression()`, `elastic_net_regression()`
  (したがって `cv_ridge()` / `cv_lasso()` も), `generate_lambda_grid()`, `correlation_matrix_pairwise()`,
  `compute_residual_diagnostics()` が短い行の末尾を越えて読んでいた. 例外を送出するようにした.
- **引数の不整合による範囲外読み取り**: `compute_glm_residuals()` と `overdispersion_test()` は, X の列がモデルより多い
  場合や係数のないモデルで `model.coefficients` の末尾を越えて読んでいた. `compute_residual_diagnostics()` と
  `generate_lambda_grid()` は空行列の `X[0]` を読み, `generate_lambda_grid()` は X と y のサイズが異なると `y` の
  末尾も越えて読んでいた. `impute_conditional_mean()` はデータに無い列番号を, `cut_dendrogram()` はデンドログラムの
  ノード番号を検査せずに使い, 公開関数 `interpolate_at()` は空の範囲と [0, 1] 外の p を受け付け, 事後検定
  (`tukey_hsd()`, `bonferroni_posthoc()`, `dunnett_posthoc()`, `scheffe_posthoc()`)は `one_way_anova_result` の
  ベクトルサイズを信用していた. いずれも例外を送出するようにした.
- **double から整数への変換の未定義動作**: `sample_size_for_moe_mean()`, `sample_size_for_moe_proportion()`,
  `sample_size_t_test_one_sample()`, `sample_size_t_test_two_sample()`, `sample_size_prop_test()`,
  `poisson_quantile()`, `nbinom_quantile()` が整数型を超える結果(例: 誤差幅 1e-12 で 9.6e23)や Inf を変換していた.
  "result is too large to represent" を送出し, 無限大の `sigma`, `lambda`, `r` を拒否するようにした.
  `poisson_quantile(p, Inf)` は 0 を返していた.
- **`bin_equal_width()`**: 無限大を含むデータを NaN 経由でビン番号に変換していた. R の `cut()` と同じく例外を送出する.
  範囲があふれる有限のデータ(例: -1e308 と 1e308)は R の `cut()` と同じく正しくビン分けし, 巨大な `n_bins` でも
  変換があふれないようにした.
- **`bin_equal_freq()`**: 巨大な `n_bins` でビンサイズが一周して 0 になり, 0 除算していた.
- **離散一様分布の符号付きオーバーフロー**: `discrete_uniform_pmf()`, `discrete_uniform_cdf()`,
  `discrete_uniform_quantile()` が b - a + 1 を `std::int64_t` で計算しており, INT64_MAX より広い範囲であふれていた.
  正しい結果を返すようにした(分位点は 2^53 を超える範囲では double の精度).
- **`beta_rand()` の無限ループ**: 極端に小さい形状パラメータ(1e-300 など)では両方のガンマ変量が 0 にアンダーフローし,
  再抽選のループが終わらなかった. 対数から比を求め, R の `rbeta()` と同じく alpha / (alpha + beta) に近い確率で 0 か 1 を
  返すようにした. 乱数列が変わるのはこの場合だけ.
- **`examples/example_power_analysis.cpp`**: 表の先頭の行で, まだ 0 のベースラインで割り, 無限大の結果を `int` に変換していた.

### Added (追加)

- **`nan_utils.hpp`**: 上記の修正で使う内部ヘルパ `detail::checked_unsigned_cast()` と `detail::require_param_finite()`.
- **単体テスト**: 影響を受ける各モジュールのテストに v0.5.1 の入力検証の節を追加. v0.5.0 のヘッダに対して
  サニタイザ付きで実行すると, すべて失敗するか終わらない. 単体テスト 999 件と R 検証テスト 187 件, 計 1186 件.

### Documentation (ドキュメント)

- 修正した関数の Doxygen コメント(英語版と日本語版のヘッダ)に, 新たな例外を `@throws` で明記.
- [NAN_POLICY.md](NAN_POLICY.md) 第 8 節に, ±Inf を通常の値として扱う方針の2つめの例外として `bin_equal_width()` を追記.
- **`lgamma()` / `tgamma()`**: Γ(x) < 0 となる負の非整数 x((-1, 0), (-3, -2), ...)で, どちらも NaN を返すことを明記.
  原因は, `lgamma_impl()` の反射公式がこの区間で負の数の対数を取ることと, `tgamma()` を exp(`lgamma()`) で
  計算していること. 動作は変更していない. Doxygen コメントと [API_REFERENCE.md](API_REFERENCE.md) に注記した.

### アップグレード時の注意

- **ソース互換性**: 公開関数の追加, 削除, 改名はなく, シグネチャも変わらない.
- **結果の互換性**: 影響するのは, これまで範囲外を読む, 未定義動作になる, 終わらない入力だけ. 新たな例外はすべて
  `std::invalid_argument` なので, すでにこれを捕捉しているコードは変更不要.

## [0.5.0] - 2026-10-07

欠損値の扱いをライブラリ全体で統一. 全公開関数が, 対応する R の関数を既定の引数で呼んだときと同じように NaN を
扱う([docs-ja/NAN_POLICY.md](NAN_POLICY.md)). v0.4.0 にはこの方針がなく, 全 391 関数を実測したところ, 153 関数が
R と異なる値を返し(多くは黙って誤った値), 22 関数が未定義動作, 16 関数が無限ループになった. この 191 関数を
すべて修正した. **公開シグネチャの変更はない**が, NaN を含む入力では結果が変わる. 末尾の「アップグレード時の注意」を参照.

### Fixed (修正)

- **無限ループ(16 関数)**: 同値をまとめるループが, `NaN == NaN` が偽のため NaN で前進しなかった.
  `spearman_correlation()`, `mann_whitney_u_test()`, `wilcoxon_signed_rank_test()`, `kruskal_wallis_test()`,
  `kaplan_meier()`, `nelson_aalen()` は NaN が 1 つでもあると停止しなかった. `gamma_rand()`, `poisson_rand()` など
  乱数 8 関数は, NaN のパラメータを `std::*_distribution` に渡して停止しなかった.
- **未定義動作(22 関数)**: NaN を整数にキャストしていた(`percentile()`, `trimmed_mean()`, `bootstrap` 系,
  `bin_equal_width()`, `stratified_sample()`, `sample_size_for_moe_*()`, `discrete_uniform_quantile()`). または,
  NaN を含むと strict weak ordering にならない `operator<` でソートしていた(`minimum()`, `maximum()`, `range()`,
  `mad()`, `weighted_median()`, `holm_correction()`, `sort_values()`, `argsort()`).
- **黙って誤った結論を返していた関数**: NaN が 1 つあると, `permutation_test_two_sample()`,
  `permutation_test_paired()`, `permutation_test_correlation()` が p = 1/(B+1)(B = 500 で 0.002)を返し,
  偽の有意になっていた. `shapiro_wilk_test()` は W = 1, p = 1, `lilliefors_test()` は D = 0, p = 1,
  `chisq_test_independence()` は χ² = 0, p = 1, `tukey_hsd()` は p = 2.4e-14 を返していた.
  `detect_outliers_iqr()` は全点を外れ値と判定し, GLM 系は係数が NaN や無意味な deviance のまま `converged = true` を返していた.
- **推測統計は R と同じく NaN を除いて計算する**: t 検定, F 検定, Wilcoxon, Mann-Whitney, Kruskal-Wallis,
  Shapiro-Wilk, Levene, Bartlett, 分散分析と共分散分析, 効果量, 信頼区間, Kaplan-Meier と Nelson-Aalen,
  回帰, GLM, 交差検証. 対応のある関数は対ごとに, モデルは行ごとに除く(`na.omit`).
- **記述統計は R と同じく NaN を返す**: `median()`, `minimum()`, `maximum()`, `range()`, `mad()`, `kendall_tau()`,
  `spearman_correlation()`, `r_squared()` など. `r_squared()` は, 定数の応答と NaN の予測値の組で 1 を返していた.
- **`data_wrangling.hpp` — `fillna_median()`**: ソート済みの入力を前提とする `median()` に未ソートの観測値を渡し,
  誤った中央値で補完していた. `{9, NaN, 1, 5, 3}` を 3 で補完していたが, 4 で補完するようにした.
- **`time_series.hpp` — `moving_average()`**: NaN があると以降の窓がすべて NaN になっていた. Inf も累積和で
  Inf − Inf が NaN になり同じ結果になっていた. R の `stats::filter` と同じく, その値を含む窓だけを NaN や Inf にした.
- **`data_wrangling.hpp` — `rolling_min()` / `rolling_max()`**: NaN を含む窓の結果が NaN の位置で変わっていた.
  NaN を含む窓は NaN にした.
- **`missing_data.hpp` — `multiple_imputation_bootstrap()`**: ブートストラップ標本に観測値がない列を黙って 0 で
  補完していた. 元データの観測値から補完し, 列全体が欠損なら NaN のまま残すようにした.

### Changed (変更)

各関数は R の既定の NA 処理に従う. R から自明に決まらない判断と, R と意図的に異なる扱いは
`docs-ja/NAN_POLICY.md` の第 5 節と第 9 節に載せた. 概要は次のとおり.

- **NaN で `std::invalid_argument` を送出する**: 整数や列挙を返す関数(`value_counts()`, `label_encode()`,
  `one_hot_encode()`, `bin_equal_*()`, `frequency_*()`, 離散分布の分位点と乱数, `sample_size_*()`, `interpret_*()`,
  外れ値検出). R がエラーにする関数(`percentile()`, `iqr()`, `quartiles()` など `quantile` 系, `weighted_variance()`,
  `weighted_covariance()`, `acf()`, `pacf()`, `chisq_*()`, 正則化回帰, `cv_ridge()`, `cv_lasso()`, `pca()`,
  クラスタリング). 範囲検査のあるパラメータ(信頼水準, `alpha`, `tol`, `lambda`, `mu0` など)が NaN の場合.
- **距離は R の `dist()` に従う**: `euclidean_distance()`, `manhattan_distance()`, `minkowski_distance()` は NaN の座標を
  除き, 和を n / n_used 倍に補正する. コサイン系は NaN を含む組を除く.
- **並べ替えと重複**: `sort_values()` は NaN を除く(R の `sort`). `argsort()` は NaN を末尾に置く(R の `order`).
  `drop_duplicates()` と `get_duplicates()` は NaN 同士を同じ値とみなす(R の `unique`). `group_*()` はキーが NaN の行を除く
  (R の `split`).
- **要素ごとの結果**: 多重比較の補正は NaN の p 値を NaN のまま残し, 検定数に数えない(R の `p.adjust`).
  `standardize()` は列の統計量を NaN 以外から求める(R の `scale`). `correlation_matrix()` は対角を 1 に保つ
  (R の `cor`). `clamp()` はどの引数が NaN でも NaN を返す.

### Added (追加)

- **`nan_utils.hpp`**: 方針を実装する `statcpp::detail` の補助関数(判定, 除去, NaN を末尾に置く順序, 拒否,
  行列の行単位の処理). 内部用で, 公開 API には含まない.
- **`testWithR/test_vs_r_nan.cpp`**: NA を含む入力に対する R 照合 23 ケース. 参照値は `r_reference_nan.hpp` に生成する.
  v0.4.0 のヘッダで実行すると, すべて失敗または停止する.
- **単体テスト**: 各モジュールのテストに「NaN Handling (v0.5.0)」の節を追加. 単体テスト 974 件と R 照合テスト
  187 件, 合計 1161 件.

### Documentation (ドキュメント)

- `docs-ja/NAN_POLICY.md` と `docs-ja/NAN_INVENTORY.md`(および英語版)を追加. 方針, 準拠する R の挙動, 関数ごとの
  v0.4.0 の挙動と v0.5.0 の挙動の対応表を載せた.
- 挙動が変わった 257 個のオーバーロードについて, Doxygen コメント(英語版・日本語版ヘッダの両方)に
  `@throws` と `@note` で NaN の扱いを明記した.

### アップグレード時の注意

- **ソース互換性**: 公開関数の追加, 削除, 改名はなく, シグネチャも変わらない.
- **結果の互換性**: 結果が変わるのは NaN を含む入力だけ(加えて Inf を含む `moving_average()` と, NaN を含む入力を
  前提とする `fillna_median()`). 検定やモデルから NaN が伝播することを前提にしていたコードは, 残りのデータでの
  結果を受け取る. 整数を返す関数に NaN を渡すコードや, NaN のパラメータを渡すコードは `std::invalid_argument` を受け取る.
- **長さの変化**: NaN を除く関数のうち観測ごとの結果を返すもの(`compute_residual_diagnostics()`,
  `compute_glm_residuals()` など)は, R の `na.omit` と同じく除去後の長さのベクトルを返す.

## [0.4.0] - 2026-09-08

ライブラリ全体を R 4.4.2 と照合して発見した数値の是正. 0.3.0 の公開シグネチャは
すべてそのままコンパイルできる(API の変更は新規関数 1 つと末尾のデフォルト引数のみ).
ただし **`lilliefors_test()` の挙動は大きく変わる**ため, 下流の結果は変化する.
詳細は末尾の「アップグレード時の注意」を参照.

### Fixed (修正)

- **`nonparametric_tests.hpp` — `lilliefors_test()` / `ks_test_normal()`**: p 値を Dallal & Wilkinson (1986) の解析的近似に是正.
  従来の `p = 2·exp(-2·d_adj²)` は裾用の式を全域に適用しており, `nortest::lillie.test` と全域で乖離していた. 正規に近い標本で R が 0.729 を返すところ 0.0295 を返し,
  **α = 0.05 で正規性を誤って棄却**していた. 新しい式は p ≤ 0.05 の範囲で R と完全一致(723/723 標本)し, 2,400 標本において α = 0.05 / 0.01 の棄却判定の不一致は 0 件.
  p > 0.10 は公表された適用範囲外であり, 正規性と矛盾しないことを示すのみ. D 統計量は不変.
- **`special_functions.hpp` — `norm_cdf()`**: `0.5·(1 + erf(x/√2))` から `0.5·erfc(-x/√2)` に変更. 従来の形は左裾で桁落ちし, x = -8.25
  で既に 40% ずれ, x = -8.327 以降は厳密に 0 を返していた(真の値はまだ十分表現可能な範囲にある). 新しい形は x = -37.5 まで R と相対誤差 1.9e-13 で一致し, 中央域も 2.2e-14 から
  1.7e-15 に改善. `normal_cdf()` と `lognormal_cdf()` も同時に是正される.
- **`parametric_tests.hpp`, `nonparametric_tests.hpp`, `glm.hpp`, `power_analysis.hpp` — 上側 p 値**: p 値を
  `1 - norm_cdf(z)` の形で求めていた 19 箇所を `norm_sf(z)` に変更. 従来は `|z| ≥ 8.30` で厳密に 0 を返していた. ポアソン回帰の切片 p 値は 0 から 1.2688719e-117
  になり, R の 1.2688719e-117 と一致. `z_test()`, `z_test_proportion()`, `z_test_proportion_two_sample()`,
  `mann_whitney_u_test()`, `wilcoxon_signed_rank_test()`, GLM の Wald p 値, 検出力関数が対象.

### Added (追加)

- **`special_functions.hpp` — `norm_sf()`**: 標準正規分布の上側確率 `P(Z > x)` を `erfc` 経由で計算. 上側確率が必要な場面では `1 - norm_cdf(x)` ではなく本関数を使用すること.
- **`model_selection.hpp` — `cross_validate_linear()` / `cv_ridge()` / `cv_lasso()`**: 末尾に `bool shuffle = true` を追加し
  `create_cv_folds()` へ委譲. `false` を渡すと連続ブロックの決定的な fold となり, 交差検証が再現可能になる. 既定値は 0.3.0 と同じ挙動.

### Changed (変更)

- **`testWithR/`**: 単独プログラム `verify_vs_r`(57 関数を対象に 167 個の期待値を手作業で転記)を廃止し, 期待値を R から生成する Google Test 群に置き換え. **R
  と照合可能な公開関数 321 個すべて**を 164 テストで網羅し, 48,598 個の数値を突き合わせる. R は生成時に別プロセスとして実行するだけでリンクしないため, statcpp とテストバイナリは MIT
  ライセンスのまま.
- **`testWithR/VERIFIED_FUNCTIONS.md`, `testWithR/NON_VERIFIABLE_FUNCTIONS.md`**:
  `R_VERIFICATION_INVENTORY.ja.md`(全公開関数の分類)と `VERIFICATION_CHECKLIST.ja.md`(関数単位の進捗)に置き換え.

### Documentation (ドキュメント)

- `README.md`, `README.ja.md`, 両 `API_REFERENCE.md` の公開関数数を是正: ユニーク名 386 個, オーバーロードを含めて 538 個. 従来の 524 という数値は, それが記載されたコミットを含めどのコミットのコードとも一致しなかった.
- テスト数を 793 から, 単体テスト 857 件 + 照合テスト 164 件に是正.
- 両 API リファレンスに `norm_sf` を追加し, `betainc_impl` / `lgamma_impl` を公開インターフェースとして意図されていない実装補助関数として明記.
- 実装されていない Cauchy 分布への言及を削除(英語版 API リファレンスのみ).
- `testWithR/METHODOLOGY.md` を全面改訂. 分位数の type, `mad()` と平均絶対偏差の別物問題, `fivenum()` と type 7 分位数, 重み付き分散の意味論,
  `odds_ratios()` の切片の扱いなど, 実測した R との定義差 22 項目を記録.

### アップグレード時の注意

- **ソース互換性**: 削除・改名は一切なし. 既知の下流プロジェクトが参照する 302 個の `statcpp::` シンボルはすべて存在する.
- **結果の互換性**: `lilliefors_test()` は多くの入力で結論が変わる. 3,000 標本のうち α = 0.05 で 61.6% の棄却判定が反転し, そのすべてが 0.3.0 側の誤った棄却だった. 旧 p 値を固定していたゴールデンファイルや照合の許容誤差は再生成が必要.
- それ以外の変化は, 0.3.0 が厳密に 0 を返していた遠方の裾に限られる. `power_t_test_one_sample()`, `power_t_test_two_sample()`, `power_prop_test()`
  の変化は最大 2e-15, `sample_size_*` 5 関数は 3,653 ケースすべてで同一の整数を返した.

## [0.3.0] - 2026-07-09

全モジュールの計算手法レビューに基づく正確性・境界安全性の修正. 公開シグネチャは
すべて不変だが, 一部の関数は是正された値を返すようになる.

### Fixed (修正)

- **`linear_regression.hpp` — `compute_residual_diagnostics()`**: Cook's 距離の分母を英語版ヘッダで `(1-h)` から `(1-h)²` に是正(日本語版は
  0.2.0 で修正済み. `include/` と `include-ja/` の同期ずれを解消). 高レバレッジ点で最大約6倍の過小評価だった.
- **`discrete_distributions.hpp` — `poisson_quantile()` / `geometric_quantile()` / `nbinom_quantile()`**: `prob == 1.0`
  のガードを追加. 従来は `+inf` を `uint64` へキャスト(未定義動作). 無限台のため `std::numeric_limits<uint64_t>::max()` を返す.
- **`continuous_distributions.hpp` — `beta_rand()`**: 極小 shape(例 α=β=0.001)で両 gamma 変量が 0 にアンダーフローした場合に再抽選. 従来は無警告で NaN
  を返していた.
- **`data_wrangling.hpp` — `rolling_mean()` / `rolling_sum()`**: NaN は実際に含む窓のみを NaN にする. 従来は差分更新の和が一度 NaN になると以降すべて NaN
  だった. `rolling_std/min/max` と整合.
- **`glm.hpp` — `glm_fit()` の係数 SE**: 係数共分散に分散 φ を適用(`φ·(XᵀWX)⁻¹`). φ は binomial/poisson で 1 固定, gaussian/gamma は
  Pearson 統計量 / 残差df で推定(R の `summary.glm` と同じ). gaussian の SE が OLS と一致し, z 統計量・p 値も連動して是正.
- **`glm.hpp` — Poisson の null 対数尤度**: 欠落していた `-lgamma(y+1)` 項を追加. McFadden 擬似 R² が null とモデルで整合.
- **`glm.hpp` — gamma の対数尤度**: 厳密な gamma(shape=ν, mean=μ) 密度 `ν·log(ν/μ) − logΓ(ν) + (ν−1)·log(y) − ν·y/μ` に是正(従来は
  `ν·log ν` 項が欠落し `log y` の係数が `2ν−2`). gamma の AIC/BIC に影響.
- **`nonparametric_tests.hpp` — `kruskal_wallis_test()`**: 全同値入力で tie 補正の除数が 0 となり `-inf`/NaN を返していた. H=0, p=1 を返すよう是正.
- **`nonparametric_tests.hpp` — `shapiro_wilk_test()`**: W ≥ 1(最も正規的, 例: 完全等間隔データ)で p 値が約 0.001(正規性を強く棄却)だったのを約 1 に是正.

## [0.2.0] - 2026-03-13

### Added (追加)

- **`nonparametric_tests.hpp` — `mann_whitney_u_test()`**: 連続性補正パラメータ `correct=true` を追加(R の `wilcox.test` と同等).
- **`basic_statistics.hpp`, `dispersion_spread.hpp`, `order_statistics.hpp`**: 明示的な `WeightIterator` パラメータを持つ新しい重み付き API
  オーバーロードを追加. 旧 3 引数オーバーロードは `[[deprecated]]` に.
- **`basic_statistics.hpp`, `order_statistics.hpp`**: ランダムアクセスイテレータ要件の `static_assert` を追加.
- **`dispersion_spread.hpp` — `weighted_variance()` / `weighted_stddev()`**: 信頼性重み(reliability weights)セマンティクスの新オーバーロードを追加.

### Fixed (修正)

- **`robust.hpp` — `biweight_midvariance()`**: 分母の重み関数を `(1-u²)²` から `(1-u²)` に修正.
- **`order_statistics.hpp` — `weighted_median()` / `weighted_percentile()`**: 累積重みが境界に達した際に重み 0 の要素をスキップして次の正重み要素を探すように修正.
- **`special_functions.hpp` — `erf()` / `erfc()`**: カスタム近似を `std::erf()` / `std::erfc()` に置換. 完全精度に改善.
- **`discrete_distributions.hpp` — `discrete_uniform_quantile()`**: 計算を `floor(p * range)` から `ceil(p * range - 1)` に修正.
- **`linear_regression.hpp` — `cook_distance()`**: 分母を `(1-h)` から `(1-h)²` に修正(単回帰・重回帰の両方).
- **`glm.hpp` — `glm_fit()`**: binomial/poisson で `y_mean` クリッピング前の値を保持し,ヌル逸脱度計算に使用.
- **`clustering.hpp` — `kmeans()`**: K-means++ 初期化で `total_dist=0` 時のフォールバックを追加. 空クラスタの最遠点再初期化を追加.
- **`power_analysis.hpp` — `power_prop_test()`**: 比率検定の検出力計算を 2 段階方式に修正.
- **`data_wrangling.hpp` — `rank_transform()`**: NaN を含むデータに対応. NaN 位置には NaN 順位を割り当て.
- **`basic_statistics.hpp` — `weighted_harmonic_mean()`**: ゼロ近傍値判定を `harmonic_mean` と統一.
- **`continuous_distributions.hpp` — `beta_pdf()` / `gamma_pdf()`**: 境界値処理を修正.
- **`missing_data.hpp`**: `m >= 2` の入力検証と行長一致検証を追加.
- **`basic_statistics.hpp` — `mean()`**: 内部累積を `double` に変更し整数オーバーフローを防止.
- **`glm.hpp` — `glm_fit()`**: Gaussian AIC/BIC で σ² を推定パラメータとしてカウントするよう修正.
- **`order_statistics.hpp` — `weighted_percentile()`**: 厳密比較を許容誤差付き比較に変更.
- **`resampling.hpp`**: `n_bootstrap < 2` バリデーションと BCa インデックスクランプを追加.

### Changed (変更)

- **`nonparametric_tests.hpp` — `ks_test_normal()`**: `lilliefors_test()` にリネーム. 旧名は `[[deprecated]]` エイリアスとして保持.
- **`missing_data.hpp` — `test_mcar_simple()`**: 「Little の MCAR 検定」を「MCAR 簡易検定(平均差ベース)」に緩和.
- **`dispersion_spread.hpp` — `weighted_variance()`**: 重みのセマンティクスを「信頼性重み(reliability weights)」として文書化.
- **ヘッダーガード**: 全ヘッダーを `#pragma once` に統一.
- **`model_selection.hpp`**: `detail::standardize_features()` と `detail::rescale_coefficients()` ヘルパーを抽出し,コード重複を削減.
- **`estimation.hpp` — `ci_mean_diff_pooled()`**: `ci_mean_diff()` に委譲するよう簡略化(同一ロジック).

### Tests (テスト)

- Google Test による 847 件の単体テスト(v0.1.0 時点で 758 件)
- R 4.4.2 に対する 167 件の数値検証チェック
- `test_distance_metrics.cpp` 追加(41 テスト)
- erf/erfc NIST 精度テスト追加(5 テスト)
- 重み付き分散/標準偏差テスト追加(8 テスト)

### Documentation (ドキュメント)

- サンプルコードの `q.Q1`/`q.Q3` を `q.q1`/`q.q3` に修正.
- 該当しない機能(ジャックナイフ,反復測定 ANOVA)を機能一覧から削除.
- `github.com/yourusername/statcpp` プレースホルダを `github.com/mitsuruk/statcpp` に置換.
- 動作確認環境に `macOS + GCC 15 (Homebrew)` を追記.
- `distance_metrics.hpp` のコメントを日本語に翻訳(JA 版).
