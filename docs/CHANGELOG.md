# Changelog

This document records the change history of the statcpp library.

This project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Documentation

- **Tested environments** (`README.md`, `docs/README.md`, `docs/INSTALLATION.md`,
  `docs/BUILDING.md` and their Japanese versions): Updated to Apple clang 21.0.0
  (clang-2100.4.1.1), Homebrew GCC 16.2.0 (g++-16) and Ubuntu 24.04 GCC 13.3.0 (g++-13), with
  the full compiler version strings. They were Apple Clang 17.0.0, GCC 15 and GCC 13.3.0.
- **Acknowledgments** (`README.md`, `docs/README.md` and `README.ja.md`): Rewrote the description of AI
  use. It now names Claude Code for VS Code Opus 5.5 Medium and OpenAI ChatGPT 6.2 Sol and lists what
  they were used for. The ChatGPT 5.2, Claude Code Opus 4.5, LM Studio gemma-2-27b and llama.cpp entries
  were removed; the R 4.4.2 entry is kept.

## [0.8.1] - 2026-12-12

Fixes `geometric_rand()` and `nbinom_rand()` under libstdc++ (GCC). **No public signature
changes.**

### Fixed

- **`geometric_rand()` for small p under libstdc++**: The function called
  `std::geometric_distribution`, which libstdc++ computes from `log(1.0 - p)`. For p below
  the double epsilon (about 1.1e-16) `1.0 - p` rounds to 1, so every draw was -inf / 0
  converted to an integer: undefined behaviour that gave 0 on arm64 and values above
  INT64_MAX on x86-64 (`geometric_rand(2.2e-18)`). Near p = 1e-16 the rounding gave a mean
  0.90 and a variance 0.80 of the theoretical ones. The function now draws by inversion,
  `floor(log(U) / log1p(-p))`, which keeps the accuracy for small p. libc++ (Apple Clang)
  was not affected.
- **`nbinom_rand()` never returned under libstdc++**: The function draws a gamma value and
  then a Poisson value with that mean. The limit on the mean r (1 - p) / p < 2^63 does not
  bound the gamma draw: for r = 1 near the limit (`nbinom_rand(1, 1.087e-19)`) it is 2^64
  or more with probability 13%. libstdc++'s `std::poisson_distribution` then rejected every
  candidate and never returned, and libc++ saturated at UINT64_MAX. A gamma draw of 2^63
  or more, the limit of `poisson_rand()`, now throws "result is too large to represent".
  Draws for ordinary parameters are unchanged.

### Changed

- **`geometric_rand()` draws**: The inversion replaces the implementation-defined
  algorithm of `std::geometric_distribution`, so a seeded sequence differs from 0.8.0
  (`set_seed(1)` and p = 0.3 give 5 5 2 10 2 0). It is now the same under libstdc++ and
  libc++, which gave 0 0 1 0 1 6 and 0 0 1 3 2 2 before. The output of
  `examples/example_discrete_distributions.cpp` changes accordingly.

## [0.8.0] - 2026-11-30

Corrections from the full review of 0.7.0: the high-priority items R29-R39, the medium items
R40, R42, R45-R49, R51-R53, R55-R63 and R65-R68, the low items R72, R78, R81, R92, R98, R100,
R102, R103, R106 and R109-R111, and the known issue R28. Results change for the inputs
below; each case was checked against R 4.4.2, mpmath or exact arithmetic. **API change**: `sum()`
returns `double`, and the `tol` of `kmeans()` and of the regularized regressions is now relative
(see the upgrade notes). No signature changed.

### Fixed

- **`mean()` and everything centred on it** (variances, standard deviations, coefficient of
  variation, mean absolute deviation, weighted variance, skewness, kurtosis, Pearson
  correlation, t-tests, effect sizes, normality tests, autocorrelation): `mean()` summed once
  and divided, so its rounding error was never removed. Constant data whose value is not
  representable, such as {0.1, 0.1, 0.1}, got a mean one ulp off; every deviation was then
  the same tiny non-zero number and passed the zero-variance checks: `population_skewness()`
  returned -1, `pearson_correlation()` with {1, 2, 3} returned 0, and `t_test()` returned
  t = 1.0e16, p = 9.6e-33 instead of throwing. With a large common offset the error entered
  the variance as about n delta^2: 1e5 timestamps near 1.7e15 gave a sample variance of
  4415281 instead of 837.9. `mean()` now adds a refinement pass, as R's `mean.default` does.
- **`t_test()`, `t_test_paired()`, `t_test_two_sample()`, `t_test_welch()`**: Data that are
  constant up to rounding now throw `std::invalid_argument`, using R's `t.test()` criterion
  (standard error below 10 eps times the absolute mean). Paired differences such as
  {1.1, 2.2, 3.3, 4.4} - {1.0, 2.1, 3.2, 4.3}, which differ only by a few ulp, gave
  t = 5.5e14.
- **`logrank_test()`**: Observations with a NaN time were not removed, unlike `kaplan_meier()`
  and `nelson_aalen()`. The times were sorted with NaN present, which is undefined behaviour,
  and tied times were processed twice: with one NaN in group 1 the statistic was 1.501 with
  6 observed events (the group has 4) instead of R's 0.961. NaN pairs are now removed per
  group, as R's `survdiff()` does with `na.omit`.
- **`bin_equal_freq()`**: Rank i went to bin i / ceil(n / n_bins), so the whole shortfall fell
  on the last bins and some stayed empty: n = 9 with 4 bins gave sizes 3 3 3 0, and n = 100
  with 30 bins left five bins empty. Rank i now goes to bin floor(i n_bins / n), so bin sizes
  differ by at most one (R's `cut(rank(x, ties.method = "first"), 4)` gives 3 2 2 2, as
  statcpp now does). When `n_bins` exceeds the number of values the bins are spread over
  0 .. n_bins - 1 instead of being numbered 0 .. n - 1.
- **`weighted_median()` / `weighted_percentile()`** (all eight overloads): The documented
  averaging at an exact cumulative-weight hit was tested only after the running total reached
  the target, with a tolerance of one eps. Two separately rounded sums often differ by more, so
  ordinary weights missed the hit: fourteen weights of 0.1 gave 8 instead of 7.5, normalised
  weights 1/n gave the wrong median for 436 of the 500 even n up to 1000, and
  {0.3, 0.4, 0.4, 0.3} on 1..4 gave 3 instead of 2.5. The hit is now tested first, with a
  tolerance of n eps times the total weight. Unit weights were not affected.
- **`permutation_test_two_sample()`, `permutation_test_paired()`,
  `permutation_test_correlation()`**: The observed statistic was summed in input order and each
  permuted statistic in shuffled order, so permutations that tie mathematically came out a few
  ulp smaller and were not counted. p-values were too small for ordinary decimal data:
  {0.2, 0.3, 0.1} against {0.4, 0.5, 0.6} gave 0.034 instead of the exact 0.100, and a
  10-versus-10 example gave 0.048 instead of 0.066, flipping the decision at 0.05. Permuted
  statistics within a relative 1e-12 of the observed one now count as ties. Integer data were
  not affected.
- **`binomial_quantile()`, `poisson_quantile()`, `nbinom_quantile()`, `hypergeom_quantile()`,
  `geometric_quantile()`**: A probability that is exactly a CDF step returned the next value,
  because the CDF came out a little below the step: `binomial_quantile(0.5, 7, 0.5)` gave 4
  instead of 3, 38 of the 51 odd n up to 101 had a wrong median of Bin(n, 0.5),
  `geometric_quantile(1 - 0.75^3, 0.25)` gave 3 and `poisson_quantile(exp(-1), 1)` gave 1. The
  searches now lower the probability by a left-continuity fuzz (1024 eps min(p, 1 - p), plus
  4 eps above 0.5), `hypergeom_quantile()` searches the upper tail from the top above 0.5, and
  `geometric_quantile()` uses R's formula with `log1p`. All steps of Bin(n, 0.5) for n up to 53
  and all of R's steps in a grid of about 30,000 cases now agree with R, except in the negative
  binomial tail beyond 1 - 2e-15. `hypergeom_cdf()` computes the part above the mean as
  1 - P(X > k), and `geometric_cdf()` uses `expm1`/`log1p`, which also fixes the wrap-around of
  k + 1 at `UINT64_MAX`.
- **`studentized_range_quantile()` and `tukey_hsd()`**: The Newton iteration started far too low
  for larger k, jumped to a q where the computed CDF is exactly 1, stopped on a zero derivative
  and returned the unconverged value without an error: (0.95, 20, 1000) gave 26.67 instead of
  5.025 (R's `qtukey()`), so `tukey_hsd()` with 20 groups of 51 flagged 36 of 190 pairs instead
  of 153 and its intervals were 5.3 times too wide. The quantile is now bracketed by doubling an
  upper bound and solved by the Illinois method to a relative width of 1e-12; failure throws
  `std::runtime_error`. `tukey_hsd()` p-values, which come from the CDF, are unchanged.
- **`betainc()` and everything built on it** (`beta_cdf()`, `f_cdf()`, `f_sf()`, `t_cdf()`,
  `t_sf()`, `binomial_cdf()`, `nbinom_cdf()`, `f_test()`, ANOVA and regression p-values): The
  continued fraction stopped after 200 iterations and returned the partial result, so large
  shapes were wrong even at the centre: `beta_cdf(0.5, 1e8, 1e8)` was 1.31, `f_cdf(1, 9999999,
  9999999)` 0.528, `binomial_cdf(5e6, 1e7, 0.5)` 0.473 (R: 0.500) and the two-sided `f_test()`
  p-value of two equal-variance samples of 1e7 was 1.056. The iteration budget now grows with
  sqrt(max(a, b)), as for the incomplete gamma function in 0.7.0, and a continued fraction that
  does not converge throws `std::runtime_error`. The prefactor still loses accuracy for very
  large shapes (relative error about 2e-7 at 1e8 and 3e-5 at 1e10); this is documented on
  `betainc()`.
- **`glm_fit()`**: The Gamma and Gaussian families started from eta = mean(y) instead of
  link(mean(y)). With the canonical inverse link the start mean was 1 / mean(y) and the fit
  diverged for any mean(y) above about 1.4 (coefficients near -1.6e22 where R converges in four
  iterations), and with the log link the start mean was exp(mean(y)), so fits failed from
  mean(y) of about 100. The start now passes through the link for every family, and a step
  whose linear predictor is invalid for the family and link is halved, as in R's `glm.fit()`.
- **`sum()`** (API change): The sum was accumulated in the element type (or the projection's
  result type), so small integer types wrapped around (`uint8_t` {200, 100} gave 44), `bool`
  saturated at 1, `int` overflowed (undefined behaviour) and floats drifted (1e7 floats of 0.1
  gave 1087937). `mean()` had switched to double accumulation in 0.2.0 for the same reason.
  `sum()` now accumulates in double and returns `double`.
- **Invalid inputs that were read out of bounds or hung** now throw `std::invalid_argument`:
  `cv_ridge()` / `cv_lasso()` with an empty lambda grid, a `y` of another length than `X` or rows
  of different widths (the 0.5.1 checks covered the training rows only);
  `contingency_table()` with a category code of `SIZE_MAX`, which made the table size wrap to 0;
  `kmeans_plusplus_init()` with empty data, `k = 0` or `k` above the number of points;
  `kmeans()` with `max_iter = 0`; `pca_transform()` with component rows of different widths;
  `nbinom_rand()` with an infinite `r` and `binomial_rand()` with `n` above 2^53 (both never
  returned); `poisson_rand()`, `geometric_rand()` and `nbinom_rand()` whose result cannot be
  represented (they saturated silently at `UINT64_MAX`). `binomial_rand()`, `geometric_rand()`
  and `nbinom_rand()` now return 0 or `n` directly for p = 0 or 1.

- **`t_quantile()`** (and every confidence interval, critical value and power calculation that
  uses it): Newton's method on the CDF stopped at an absolute error of 1e-10 in the probability,
  so the tails had no relative accuracy: `t_quantile(1e-12, 10)` was -26.33 instead of -40.53, and
  p = 2.5e-8 with df = 30 was off by 1.9e-4 relative. The quantile is now obtained from the
  incomplete beta inverse, P(T <= -t) = I_x(df / 2, 1 / 2) / 2, as `f_quantile()` does, with full
  relative precision in both tails. Central values may change in the last digits.
- **`nbinom_quantile()`**: A search of single steps from a normal approximation stopped after 1e6
  steps and returned the unconverged value: (0.001, 10, 10 / (10 + 1e7)) gave 1227822 instead of
  R's 2960517. The quantile is now bracketed with doubling steps and bisected.
- **`lilliefors_test()`**: For n > 100 Dallal and Wilkinson evaluate their formula at n = 100 with
  D scaled by (n / 100)^0.49, as `nortest::lillie.test` does; statcpp used n itself, so the
  p-values of large samples were too small (the type I error at 5% was 5.95% for n = 1000).
- **`shapiro_wilk_test()`, `lilliefors_test()`**: An infinite value, or a sum of squares that
  overflowed, made the statistic NaN, which the clamping turned into W = 1, p = 1 (or D = 0, p = 1):
  such data were reported as normal. Infinite data now throw `std::invalid_argument`, and the data
  are rescaled by a power of two first, which leaves W and D bit-for-bit unchanged but keeps data
  near 1e300 or 1e-200 from overflowing or underflowing.
- **`levene_test()`**: Without within-group spread of the absolute deviations (for example, when
  every group has two values) the test returned F = 0, p = 1 however different the groups were. It
  now returns F = Inf, p = 0 when the group means of the deviations differ, as `one_way_anova()`
  does.
- **`percentile()`, `quartiles()`, `iqr()`, `five_number_summary()`, `detect_outliers_iqr()`,
  `interpolate_at()`**: A position exactly on an order statistic next to an infinite value gave
  Inf * 0 = NaN: `percentile({1, 2, Inf}, 0.5)` was NaN instead of 2. As in R's `quantile()`, an
  exact order statistic or two equal neighbours are now returned as is.
- **`weighted_mean()`**: An infinite or NaN value with zero weight made the result NaN through
  0 * Inf; terms with zero weight are now left out, as in R's `weighted.mean()`.
- **`kendall_tau()`**: Ties were detected by a zero difference, so two equal infinite values
  (Inf - Inf = NaN) counted as discordant: {1, 2, 3, Inf, Inf} gave 0.8 instead of 0.9487.
- **`rolling_sum()`, `rolling_mean()`**: An infinite value leaving the window subtracted
  Inf - Inf = NaN from the running sum, so every later window was NaN: {1, Inf, 2, 3, 4, 5} with
  window 2 gave Inf Inf NaN NaN NaN instead of Inf Inf 5 7 9. NaN, +Inf and -Inf are now counted
  instead of summed. (`zoo::rollsum` itself differences a cumulative sum and also turns every
  window into NaN once both +Inf and -Inf have appeared; statcpp matches `zoo::rollapply`.)
- **`median_survival_time()`**: Where S(t) is exactly 0.5 on an interval, R's `survfit` takes the
  midpoint to the next event time; statcpp returned the first time with S(t) <= 0.5: n = 4 events
  at 1..4 gave 2 instead of 2.5.
- **`correlation_matrix_pairwise()`**: A pair whose common cases are constant in one variable made
  the whole call throw; that cell alone is now NA, as with `cor(use = "pairwise.complete.obs")`.
- **`pearson_correlation()`, `correlation_matrix()`**: sxx * syy could overflow or underflow (data
  near 1e100 gave r = 0), rounding could give |r| = 1.0000000000000002, and the diagonal of the
  matrix was not exactly 1. The product is now formed safely when needed, r is clamped to
  [-1, 1] and the diagonal is 1, as in R's `cor()`. Ordinary data give the same bits as before.
- **`mad()`, `hodges_lehmann()`**: Infinite values that made a deviation or a Walsh average NaN
  passed NaN to `std::sort` (undefined behaviour); the result is now NaN, as in R.
- **Distribution functions with a NaN parameter** (`uniform_cdf`, `normal_quantile`, the
  exponential, gamma, beta, chi-square, F, lognormal and Weibull functions, `binomial_pmf/cdf`,
  `bernoulli_pmf/cdf`): Where x lay outside the support (or p was 0 or 1) a fixed value 0, 1 or Inf
  was returned before the parameters were looked at; NaN parameters now give NaN, as in R.
- **`compute_glm_residuals()`**: Where the fitted mean equals y up to rounding the unit deviance
  came out slightly negative and the deviance residual was NaN (24 of 40 Poisson cases); it is now
  sqrt(max(d, 0)), as in R's `residuals.glm`.
- **`minkowski_distance()`** with p = Inf returned 1 for any input (pow(sum, 1 / Inf)); it now
  returns the Chebyshev distance, the limit p -> Inf (R's `dist()` rejects p = Inf).
- **`mahalanobis_distance()`**: Singularity was an absolute det < 1e-10, which rejected
  diag(1e-6, 1e-6), and an indefinite matrix gave a negative quadratic form that was set to 0. The
  matrix must now be positive definite, and singularity is judged relative to its scale.
- **`hierarchical_clustering()`**: Infinite or overflowing distances left no pair below the initial
  minimum, and cluster 0 was merged with itself into an invalid dendrogram; they now throw
  `std::invalid_argument`.
- **`silhouette_score()`**: The number of clusters was taken as the largest label + 1, so labels
  all equal to 1 gave 1, labels all 0 gave 0 and large labels cost O(n^2 x label). The clusters are
  now the distinct labels, and fewer than two throw `std::invalid_argument` (R gives NA).
- **`kmeans()`**: The tolerance on the centroid shift was absolute, so data scaled by 1e-7 stopped
  after one iteration with a poorer partition. The iteration now stops when no assignment changes,
  or when the shift is at most `tol` times the spread of the data.
- **`ridge_regression()`, `lasso_regression()`, `elastic_net_regression()`, `cv_ridge()`,
  `cv_lasso()`, `generate_lambda_grid()`**: A constant predictor gave 0 / 0 = NaN coefficients
  reported as converged; it now gets coefficient 0, as in glmnet. Convergence was an absolute change
  of 1e-6 in the coefficients, so y scaled by 1e-5 stopped after two sweeps with wrong coefficients;
  it is now relative to the spread of y. `generate_lambda_grid()` computed lambda_max on the raw X
  with a factor 1/n, so its first lambda did not zero the coefficients (283 times too small for
  n = 200); it is now the lambda that does (n times glmnet's lambda.max), and `lambda_min_ratio`
  outside (0, 1) throws. `cv_ridge()` and `cv_lasso()` drew new folds for every lambda, so the
  chosen lambda depended on the draw; the folds are now shared, as with cv.glmnet's `foldid`.
- **`impute_conditional_mean()`, `multiple_imputation_pmm()`, `multiple_imputation_bootstrap()`,
  `test_mcar_simple()`**: Absolute thresholds of 1e-10 set the slope of a predictor in small units
  to 0, fixed `fraction_missing_info` at 0 when the pooled variance was small, and skipped tests
  with a small standard error; only exact zeros are degenerate now.
- **`argsort()`**: Ties were left in an unspecified order (`std::sort`); they now keep their original
  order in both directions, as R's `order()` does. `bin_equal_freq()` assigns ties accordingly.
- **`ci_proportion_diff()`, `margin_of_error_proportion()`,
  `margin_of_error_proportion_worst_case()`, `odds_ratios_ci()`, `exponential_moving_average()`**:
  A NaN confidence level or smoothing parameter passed the range checks (`ci_proportion_diff()`
  returned [-1, 1] since the 0.6.0 clipping); it now throws `std::invalid_argument`, as NAN_POLICY
  section 5 requires.
- **`gammainc_lower()`, `gammainc_upper()` and the gamma, chi-square and Poisson functions built on
  them** (known issue R28 of 0.7.0): For shapes of 2^53 or more, a + 1 rounds to a and at x near a
  the continued fraction broke down and returned NaN without an exception (a = 1e16 to 1e18). A
  non-finite value in either expansion now throws `std::runtime_error`. One standard deviation away
  from the mean the functions still agree with R up to at least a = 1e20.

### Documentation

- `weighted_covariance()` uses reliability weights (R's `cov.wt(method = "unbiased")`), not
  frequency weights as API_REFERENCE stated.
- `bin_equal_width()` closes its bins on the left, [a, b); the 0.5.1 entry and NAN_INVENTORY
  described it as R's `cut()`, which closes them on the right.
- `set_seed()` and `randomize_seed()` act on the calling thread's engine, not a global one.
- The iterator parameters require random access iterators, as USAGE states; the Doxygen of the
  shape, test and resampling functions said "input iterator".
- `fraction_missing_info` of the multiple imputation results is lambda = (1 + 1/m) B / T, not
  Rubin's FMI.
- The Kaplan-Meier interval is the log interval with z = 1.96; the testWithR note called it plain.
- METHODOLOGY: the 3.2e-05 gap of the logistic standard errors came from the unconverged R
  reference (now built with `epsilon = 1e-14`; 6.2e-11); the Hedges g difference is 1e-4 only at
  df = 18 (1.3% at df = 2). API_REFERENCE listed three overloads of `cohens_d()`; there are two.

### Upgrade notes

- `sum()` now returns `double` instead of the element type. Code that stored the result in an
  integer, or summed a type that does not convert to `double`, must be adapted.
- `mean()` and the functions above may change in the last digits for ordinary data.
- Constant data that are not exactly representable now throw `std::invalid_argument` in the
  functions that already threw for exactly constant data.
- `tol` of `kmeans()`, `ridge_regression()`, `lasso_regression()` and `elastic_net_regression()` is
  now relative to the spread of the data or of y. The default 1e-6 keeps a similar accuracy for data
  of unit scale; the iteration counts and the last digits of the results change.
- `generate_lambda_grid()` returns a different grid (its first value now zeroes the lasso
  coefficients), and `cv_ridge()` / `cv_lasso()` choose from errors on shared folds, so the selected
  lambda can change.
- New exceptions: `silhouette_score()` with a single cluster, `mahalanobis_distance()` with a matrix
  that is not positive definite, `hierarchical_clustering()` with non-finite distances,
  `shapiro_wilk_test()` / `lilliefors_test()` with infinite data, a NaN confidence level or `alpha`
  in the functions listed above, `generate_lambda_grid()` with `lambda_min_ratio` outside (0, 1), and
  the incomplete gamma function for shapes of 2^53 or more near x = a (`std::runtime_error`; for
  example `poisson_quantile(0.5, 1.2e19)`).
- `argsort()` (and the tie assignment of `bin_equal_freq()`) is now deterministic; `t_quantile()` and
  the functions built on it may change in the last digits.

## [0.7.0] - 2026-11-27

Statistical corrections, continued from 0.6.0, and survival functions for the t, F, chi-square
and gamma distributions. Results change for the inputs below; each case was checked against
R 4.4.2. **API additions**: the member `pca_result::mean` and the functions `t_sf()`, `f_sf()`,
`chisq_sf()` and `gamma_sf()`.

### Fixed

- **`betaincinv()` / `beta_quantile()` / `f_quantile()`**: The inversion stopped on an
  absolute tolerance of 1e-10, so tail quantiles lost their relative precision:
  `beta_quantile(0.025, 0.01, 0.01)` gave 3.9e-31 instead of 7.8e-131, the upper tail stopped
  short (`beta_quantile(0.99, 2, 0.1)` gave 0.99999999994, whose CDF is 0.896, instead of 1),
  and `f_quantile(0.99, 1, 0.1)` gave 9.6e14 instead of 2.7e38. The inverse now solves for the
  smaller of x and 1 - x against the smaller tail probability, with a bracketed Newton
  iteration on the logarithm of the tail, and `f_quantile()` takes both x and 1 - x from it.
  Results now agree with R to about 1e-12 relative. A quantile below the smallest positive
  double is returned as 0, a NaN argument of `betaincinv()` gives NaN, and an iteration that
  does not converge throws `std::runtime_error` instead of returning an unconverged value.
- **`gammainc_lower()` / `gamma_cdf()` / `chisq_cdf()`**: The series and the continued fraction
  stopped after 200 terms and returned the partial result, so large shapes were wrong even at
  the centre: `gamma_cdf(1e4, 1e4)` gave 0.479 and `gamma_cdf(1e6, 1e6)` 0.080 instead of
  0.501 and 0.500 (`chisq_cdf(2e4, 2e4)` likewise). The iteration budget now grows with the
  square root of the shape, the prefactor is computed without the cancellation of its
  a log(a) terms, and a series that does not converge (shapes above about 1e12) throws
  `std::runtime_error`. Results agree with R's `pgamma()` to about 3e-12 relative up to shape
  1e10.
- **`gammainc_lower_inv()` / `gamma_quantile()` / `chisq_quantile()`**: The inversion stopped
  on an absolute tolerance of 1e-10, as `betaincinv()` did, so `gamma_quantile(1e-12, 2)`
  was 7.7 times R's `qgamma()`. It now uses the same bracketed Newton iteration on the
  logarithm of the smaller tail, and agrees with R to about 1e-14 relative. A quantile below
  the smallest positive double is returned as 0, a NaN argument gives NaN, and an iteration
  that does not converge throws `std::runtime_error`.
- **Upper-tail p-values** (`t_test()`, `t_test_two_sample()`, `t_test_welch()`, `f_test()`,
  `chisq_test_gof()`, `chisq_test_gof_uniform()`, `chisq_test_independence()`,
  `levene_test()`, `bartlett_test()`, `kruskal_wallis_test()`, `logrank_test()`,
  `one_way_anova()`, `two_way_anova()`, `one_way_ancova()`, the t-based post-hoc comparisons,
  `simple_linear_regression()` and `multiple_linear_regression()`): p-values were formed as
  1 - CDF, which cancels to 0 once the CDF rounds to 1, and loses relative precision before
  that (`1 - t_cdf(40, 10)` is off by 7e-6). They now use the new survival functions; for
  example a chi-square test of independence on {{500, 10}, {10, 500}} gives 9.0e-207 instead
  of 0. The Tukey HSD p-value still uses 1 - `studentized_range_cdf()`, as R's
  `ptukey(lower.tail = FALSE)` does.
- **`gammainc_upper()` / `poisson_cdf()`**: Q(a, x) was 1 - P(a, x), so small values were lost:
  `poisson_cdf(0, 50)` gave 0 instead of 1.9e-22. Q is now taken directly from the
  continued fraction.
- **`shapiro_wilk_test()`**: For n <= 5 the coefficients were the normalized expected order
  statistics instead of Royston's (1992) approximation, and n = 3 used the n <= 11
  normalizing transform for its p-value. W was wrong for n = 4 and 5 and the p-value for
  n = 3, 4 and 5: `{1, 2, 4}` gave p = 0.755 instead of 0.637, and `{1, 2, 3, 4, 12}` gave
  W = 0.771 and p = 0.046 instead of 0.787 and 0.063. n = 3 now uses the exact coefficients
  and the exact p-value, and n = 4, 5 use Royston's polynomial for a_n, as R's
  `shapiro.test()` does. Results for n >= 6 are unchanged.
- **`glm_fit()`** (Gaussian and Gamma families) **/ `pseudo_r_squared_mcfadden()` /
  `pseudo_r_squared_nagelkerke()`**: The null log-likelihood of a Gaussian model was -RSS/2
  and that of a Gamma model -deviance/2, neither of which is a log-likelihood; the Gamma
  log-likelihood used the dispersion deviance / (n - p), and its AIC and BIC did not count the
  dispersion parameter. `pseudo_r_squared_nagelkerke()` also took the Gaussian null
  log-likelihood to be -null deviance / 2. The pseudo R-squared values were therefore wrong,
  negative for Gamma models (McFadden -7.9 instead of 0.26 in the testWithR case). Both
  log-likelihoods now follow R's `logLik()` (Gamma with shape n / deviance), the AIC and BIC
  count the dispersion for Gaussian and Gamma, and `pseudo_r_squared_nagelkerke()` uses the
  stored log-likelihoods. Binomial and Poisson results are unchanged.
- **`dffits()`**: The full-sample mse was used in place of the residual variance with the
  observation deleted, s_(i)^2 = ((n - p) mse - e_i^2 / (1 - h_i)) / (n - p - 1). This
  understates DFFITS most for the influential observations it is meant to flag: a point of
  leverage 0.79 gave -2.07 instead of R's `dffits()` value -27.6. The signature is unchanged;
  p is taken from the sum of the hat values, and `mse` must be SSE / (n - p).
- **`pca_transform()`**: The data were centered with their own mean instead of the training
  mean, so new observations were projected onto shifted axes and a single new observation
  always gave 0 (`{4, 4}` in the testWithR case gave 0 instead of R's
  `predict(prcomp)` score). `pca()` now stores the training mean in the new member
  `pca_result::mean`, and `pca_transform()` centers with it. Scores of the training data
  itself are unchanged.
- **`pca()` / `power_iteration()`**: Power iteration started from the fixed vector
  (1, ..., 1) / sqrt(p), so it missed the largest eigenvalue whenever that vector was
  orthogonal to its eigenvector, and deflation lost a repeated eigenvalue:
  `power_iteration({{2, -1}, {-1, 2}})` gave 1 instead of 3, `pca()` of two perfectly
  anti-correlated variables gave explained variances (0, 0) instead of (2, 0), and a
  covariance of (2/3) I gave (2/3, 0). Both now use a full cyclic Jacobi eigendecomposition.
  Components agree with R's `prcomp()` to about 5e-15 relative (1.8e-7 before), and an
  eigenvalue that rounds below 0 is reported as 0.
- **`impute_conditional_mean()`**: A target column with no observed value was filled with 0,
  a value with no basis in the data. Its missing values now stay NaN (docs/NAN_POLICY.md).

### Changed

Existing code can be affected by the changes below.

- **`dffits()`**: n <= p + 1, which leaves no degrees of freedom for s_(i), and inputs that
  cannot come from one least-squares fit (residuals larger than `mse` allows, for which
  s_(i)^2 would be negative).
- **`pca_result`** gains the member `mean` (after the existing members, so code that sets
  the first three keeps compiling). **`pca_transform()`** throws when `mean` does not hold
  one value per variable, which is the case for a `pca_result` built by hand without it;
  use the result of `pca()`.
- **`power_iteration()`**: A matrix that is not square or not symmetric (it used to iterate on
  any square matrix), and a decomposition that does not converge within `max_iter` sweeps
  (`std::runtime_error`). It now returns the eigenvalue of largest magnitude, which may be
  negative, with its largest-magnitude entry positive; `pca()` components follow the same sign
  convention, so a component can change sign compared with earlier versions.

### Added

- **`t_sf()`, `f_sf()`, `chisq_sf()`, `gamma_sf()`**: Survival functions P(X > x) of the t, F,
  chi-square and gamma distributions, evaluated without the subtraction 1 - CDF, as `norm_sf()`
  is for the normal distribution. They agree with R's `p*(lower.tail = FALSE)` to 7e-13
  relative or better, for probabilities down to 1e-208 in the testWithR case.

### Documentation

- **Missing data** (`missing_data.hpp`): The simplified methods now state their limits in a
  `@warning` and in API_REFERENCE; their names and results are unchanged.
  `test_mcar_simple()` is not Little's test and its p-value is not calibrated;
  `diagnose_missing_mechanism()` does not identify the mechanism; `multiple_imputation_pmm()`
  does not draw the regression parameters; `multiple_imputation_bootstrap()` draws each column
  independently; `impute_conditional_mean()` uses only the first predictor; and
  `sensitivity_analysis_selection_model()` fits no selection model but shifts the mean of the
  missing values by 0.5 phi standard deviations. Its `interpretation` string now says so.
- **Examples** (`examples/`, `examples-ja/`): `example_robust` took made-up residuals and hat
  values for Cook's distance and DFFITS, which no least-squares fit can produce (`dffits()` now
  rejects them); it now uses the diagnostics of a simple regression with one high-leverage
  point.
- **testWithR**: Fifteen comparisons with R 4.4.2 cover the corrected inputs (`qbeta` and `qf`
  in the tails, `pgamma` for shapes up to 1e10, `qgamma` in the tails, upper tails of `pt`,
  `pf`, `pchisq`, `pgamma` and `ppois`, tiny p-values of `t.test`, `aov`, `chisq.test` and
  `lm`, `prcomp` and `eigen` for anti-correlated data, a repeated eigenvalue and a negative
  dominant eigenvalue, `shapiro.test` for n = 3, 4, 5, `logLik`, `AIC` and `BIC` of Gaussian
  and Gamma GLMs, and `predict(prcomp, newdata)`). The influence case now compares with R's
  `cooks.distance()` and `dffits()` on a real `lm` fit, and the `GammaincUpper`, PCA and
  Shapiro-Wilk cases were tightened to the agreement now reached; see
  `testWithR/METHODOLOGY.md`.

### Upgrade notes

- Catch `std::runtime_error` where an iteration may not converge: `betaincinv()`,
  `gammainc_lower()`, `gammainc_upper()`, `gammainc_lower_inv()`, the gamma and chi-square
  CDFs and quantiles, the beta and F quantiles, `pca()` and `power_iteration()`. In practice the
  incomplete gamma function throws only for shapes above about 1e12.
- p-values that used to be exactly 0 are now small positive numbers; code that tests
  `p == 0` changes behaviour.
- A principal component, and the eigenvector from `power_iteration()`, can change sign:
  both now have their largest-magnitude entry positive.
- A `pca_result` built by hand must set `mean` before it is passed to `pca_transform()`.
- 0.7.0 contains every change of 0.6.0. Use it instead of 0.6.0 (see the known issue below).

## [0.6.0] - 2026-11-27

Statistical corrections, part 1. Results change for the inputs below; each case was checked
against R 4.4.2.

### Known issues

- The `v0.6.0` tag still declares `project(statcpp VERSION 0.5.1)` in `CMakeLists.txt`, so
  the installed package reports 0.5.1 and `find_package(statcpp 0.6.0)` rejects it. Use
  0.7.0, which contains all of the changes below.

### Fixed

- **`fisher_exact_test()`**: The two-sided p-value summed the tables with
  `p <= p_obs + 1e-10`. For a tiny `p_obs` this counted far more probable tables, so
  `{{100,0},{0,100}}` gave 9.3e-11 instead of 2.2e-59. It now uses R's relative tolerance
  (1 + 1e-7), compared in log space.
- **`mann_whitney_u_test()`**: A one-sided test chose the continuity correction from the sign
  of the observed difference instead of the alternative. It now follows R's `wilcox.test()`.
- **`wilcoxon_signed_rank_test()`**: A two-sided statistic exactly at its null mean was still
  corrected by 0.5, so `{1, -1}` gave p = 0.637 instead of 1.
- **`weighted_percentile()`** (all four overloads): An observation of zero weight moved the
  result: `{1, 2, 3}` with weights `{1, 0, 1}` gave 1.5 instead of 2 (the `weighted_median()`
  value), and a zero-weight minimum or maximum was returned for p = 0 or 1. Zero-weight
  observations are now ignored.
- **`ci_proportion_diff()`**: The interval is now clipped to [-1, 1], as R's `prop.test()` does.
- **`silhouette_score()`**: A point whose own cluster and nearest cluster are both at distance
  0 gave NaN for the whole score. It now counts 0, as R's `cluster::silhouette()` does.
- **`multiple_imputation_pmm()` / `multiple_imputation_bootstrap()`**: Rubin's rules pooled the
  data variance s² as the within-imputation variance. They now pool the variance of the mean,
  s² / n, so `within_vars` and `pooled_vars` are the variances of the pooled means; complete
  data {1, 2, 3} now gives 1/3 instead of 1.
- **`ridge_regression()` / `lasso_regression()` / `elastic_net_regression()`**: With
  `standardize = false`, X was not centered although the intercept was taken from the means,
  so even `lambda = 0` did not match least squares (intercept 2 and slope 0.143 instead of 0
  and 1 for X = y = {1, 2, 3}). X is now always centered, as glmnet does; `standardize` only
  controls the scaling.

### Changed

These inputs used to return a value that looked valid; they now throw `std::invalid_argument`.

- **`permutation_test_correlation()`**: A constant variable. The correlation is undefined, and
  the test used to report the smallest possible p-value, 1 / (n_permutations + 1).
- **`kendall_tau()`** (both overloads): All values of either variable tied. tau-b is 0/0; it
  used to return 0, which looks like no association. This matches `pearson_correlation()` and
  `spearman_correlation()`.
- **`chisq_test_independence()`**: A row or column whose total is 0. The degrees of freedom
  were taken from the full table size, so the p-value was wrong.
- **`sample_size_t_test_one_sample()` / `sample_size_t_test_two_sample()` /
  `sample_size_prop_test()`** (and their wrappers): A one-sided alternative opposite to the
  effect, for which no sample size reaches the target power (they returned 125, 150 and 177
  with powers near 0), and a search that ends below the target power.

### Documentation

- **Examples** (`examples/`, `examples-ja/`): `example_power_analysis` computed a "less"
  sample size for a positive effect and printed n = 125, whose power is near 0; with the
  check above it aborted. It now uses d = -0.5 and explains why the opposite direction
  throws. `example_missing_data` labels the pooled variance as the variance of the pooled
  mean, and `example_model_selection` labels the second member of the `cv_ridge()` result
  as the CV error for each lambda instead of "Optimal coefficients".
- **testWithR**: Eight comparisons with R 4.4.2 cover the corrected inputs (`fisher.test`,
  `wilcox.test` for each alternative, `chisq.test`, `prop.test`, `cluster::silhouette` and
  `glmnet(standardize = FALSE)`); see `testWithR/METHODOLOGY.md`.

## [0.5.1] - 2026-10-29

Security fixes. Inputs that read memory out of bounds, invoked undefined behaviour or
never returned now throw `std::invalid_argument` or return the correct value. Each case
was reproduced with AddressSanitizer / UndefinedBehaviorSanitizer before the fix.
**No public signature changes, and results for valid input are unchanged.**

### Fixed

- **Out-of-bounds reads on matrices whose rows differ in length**: `compute_vif()`,
  `correlation_matrix_determinant()`, `multicollinearity_score()`, `ridge_regression()`,
  `lasso_regression()`, `elastic_net_regression()` (and so `cv_ridge()` / `cv_lasso()`),
  `generate_lambda_grid()`, `correlation_matrix_pairwise()` and
  `compute_residual_diagnostics()` read a short row past its end. They now throw.
- **Out-of-bounds reads on inconsistent arguments**: `compute_glm_residuals()` and
  `overdispersion_test()` read past `model.coefficients` when X had more columns than the
  model, or the model had no coefficients. `compute_residual_diagnostics()` and
  `generate_lambda_grid()` read `X[0]` of an empty matrix; `generate_lambda_grid()` also
  read past `y` when X and y differed in size. `impute_conditional_mean()` used column
  indices outside the data, `cut_dendrogram()` used node indices from the dendrogram
  unchecked, `interpolate_at()` (public) accepted an empty range and p outside [0, 1], and
  the post-hoc tests (`tukey_hsd()`, `bonferroni_posthoc()`, `dunnett_posthoc()`,
  `scheffe_posthoc()`) trusted the vector sizes of `one_way_anova_result`. All now throw.
- **Undefined behaviour converting a double to an integer**: `sample_size_for_moe_mean()`,
  `sample_size_for_moe_proportion()`, `sample_size_t_test_one_sample()`,
  `sample_size_t_test_two_sample()`, `sample_size_prop_test()`, `poisson_quantile()` and
  `nbinom_quantile()` converted results beyond the integer type (for example 9.6e23 for a
  margin of error of 1e-12) or Inf. They now throw "result is too large to represent", and
  an infinite `sigma`, `lambda` or `r` is rejected. `poisson_quantile(p, Inf)` returned 0.
- **`bin_equal_width()`**: Infinite data was converted to a bin number through NaN; it now
  throws, as R's `cut()` does. Finite data whose range overflows (for example -1e308 and
  1e308) is now binned correctly, as R's `cut()` bins it, and a huge `n_bins` no longer
  overflows the conversion.
- **`bin_equal_freq()`**: A huge `n_bins` wrapped the bin size to 0 and divided by zero.
- **Signed overflow in the discrete uniform distribution**: `discrete_uniform_pmf()`,
  `discrete_uniform_cdf()` and `discrete_uniform_quantile()` computed b - a + 1 in
  `std::int64_t`, which overflowed for ranges wider than INT64_MAX. They now return the
  correct result (the quantile to double precision above 2^53).
- **Infinite loop in `beta_rand()`**: With extremely small shapes (such as 1e-300) both
  gamma variates underflow to 0 and the re-draw loop never ended. The ratio is now
  computed from their logs, giving 0 or 1 with probabilities near alpha / (alpha + beta)
  as R's `rbeta()` does. The random sequence changes only in this case.
- **`examples/example_power_analysis.cpp`**: The table divided by a baseline that was still
  0 for its first rows and converted the infinite result to `int`.

### Added

- **`nan_utils.hpp`**: `detail::checked_unsigned_cast()` and `detail::require_param_finite()`,
  internal helpers used by the fixes above.
- **Unit tests**: a v0.5.1 validation section in the tests of each affected module. Run
  against the v0.5.0 headers under the sanitizers, every one fails or hangs. 999 unit
  tests plus 187 R verification tests, 1186 in total.

### Documentation

- **`lgamma()` / `tgamma()`**: Documented that both return NaN for negative non-integer x
  where Gamma(x) < 0, i.e. x in (-1, 0), (-3, -2), ... The cause is the reflection
  formula in `lgamma_impl()`, which takes the log of a negative number on those intervals,
  and `tgamma()` being computed as exp(`lgamma()`). The behaviour is unchanged; the note
  was added to the Doxygen comments and to [API_REFERENCE.md](API_REFERENCE.md).
- The Doxygen comments of the fixed functions (in both the English and the Japanese
  headers) state the new exceptions with `@throws`.
- [NAN_POLICY.md](NAN_POLICY.md) section 8 lists `bin_equal_width()` as a second exception
  to treating ±Inf as an ordinary value.

### Upgrade notes

- **Source compatibility**: no public function was added, removed or renamed, and no
  signature changed.
- **Result compatibility**: only inputs that previously read out of bounds, invoked
  undefined behaviour or hung are affected. Every new exception is a
  `std::invalid_argument`, so code that already catches it needs no change.

## [0.5.0] - 2026-10-07

A library-wide policy for missing values. Every public function now handles NaN the
way its R counterpart does with default arguments ([docs/NAN_POLICY.md](NAN_POLICY.md)).
v0.4.0 had no such policy: measured over all 391 functions, 153 returned a value that
differed from R (mostly silently wrong), 22 invoked undefined behaviour and 16 never
returned. All 191 are fixed. **No public signature changes**, but results change for any
input containing NaN; see the upgrade notes below.

### Fixed

- **Infinite loops (16 functions)**: Loops that group tied values never advanced on NaN,
  because `NaN == NaN` is false. `spearman_correlation()`, `mann_whitney_u_test()`,
  `wilcoxon_signed_rank_test()`, `kruskal_wallis_test()`, `kaplan_meier()` and
  `nelson_aalen()` hung on any NaN. `gamma_rand()`, `poisson_rand()` and six other random
  generators hung on a NaN parameter, which they passed to `std::*_distribution`.
- **Undefined behaviour (22 functions)**: NaN was cast to an integer (`percentile()`,
  `trimmed_mean()`, the `bootstrap` family, `bin_equal_width()`, `stratified_sample()`,
  `sample_size_for_moe_*()`, `discrete_uniform_quantile()`) or sorted with `operator<`,
  which is not a strict weak ordering with NaN (`minimum()`, `maximum()`, `range()`,
  `mad()`, `weighted_median()`, `holm_correction()`, `sort_values()`, `argsort()`).
- **Silently wrong conclusions**: With one NaN, `permutation_test_two_sample()`,
  `permutation_test_paired()` and `permutation_test_correlation()` returned
  p = 1/(B+1) (0.002 for B = 500), a false positive. `shapiro_wilk_test()` returned
  W = 1, p = 1; `lilliefors_test()` returned D = 0, p = 1; `chisq_test_independence()`
  returned χ² = 0, p = 1; `tukey_hsd()` returned p = 2.4e-14; `detect_outliers_iqr()`
  flagged every point; the GLM functions reported `converged = true` with NaN
  coefficients or a meaningless deviance.
- **Inferential functions now remove NaN, as R does**: the t, F, Wilcoxon,
  Mann-Whitney, Kruskal-Wallis, Shapiro-Wilk, Levene and Bartlett tests, ANOVA and
  ANCOVA, effect sizes, confidence intervals, the Kaplan-Meier and Nelson-Aalen
  estimators, regression, GLM and cross-validation. Paired functions remove incomplete
  pairs; models remove incomplete rows (`na.omit`).
- **Descriptive statistics now return NaN, as R does**: `median()`, `minimum()`,
  `maximum()`, `range()`, `mad()`, `kendall_tau()`, `spearman_correlation()`,
  `r_squared()` and others. `r_squared()` returned 1 for a constant response with a NaN
  prediction.
- **`data_wrangling.hpp` — `fillna_median()`**: Filled with the median of the unsorted
  observed values, because `median()` expects sorted input. `{9, NaN, 1, 5, 3}` was
  filled with 3; it is now filled with 4.
- **`time_series.hpp` — `moving_average()`**: A NaN made every later window NaN, and so
  did Inf through Inf - Inf in the running sum. Windows are now NaN or Inf only when they
  contain such a value, as R's `stats::filter` gives.
- **`data_wrangling.hpp` — `rolling_min()` / `rolling_max()`**: The result for a window
  containing NaN depended on the position of the NaN; such a window is now NaN.
- **`missing_data.hpp` — `multiple_imputation_bootstrap()`**: A column with no observed
  value in a bootstrap sample was silently imputed with 0. It is now imputed from the
  observed values of the original data, and an entirely missing column stays NaN.

### Changed

Functions follow R's default NA handling. The decisions that are not obvious from R,
and the deliberate differences from R, are listed in `docs/NAN_POLICY.md` sections 5
and 9. In summary:

- **Throws `std::invalid_argument` on NaN**: functions returning integers or enums
  (`value_counts()`, `label_encode()`, `one_hot_encode()`, `bin_equal_*()`,
  `frequency_*()`, discrete quantiles and random generators, `sample_size_*()`,
  `interpret_*()`, outlier detection); functions whose R counterpart errors
  (`quantile`-based functions such as `percentile()`, `iqr()` and `quartiles()`,
  `weighted_variance()`, `weighted_covariance()`, `acf()`, `pacf()`, `chisq_*()`,
  regularized regression, `cv_ridge()`, `cv_lasso()`, `pca()`, clustering); and any NaN
  range-checked parameter (confidence level, `alpha`, `tol`, `lambda`, `mu0` and so on).
- **Distances follow R's `dist()`**: `euclidean_distance()`, `manhattan_distance()` and
  `minkowski_distance()` skip NaN coordinates and scale the sum by n / n_used. The cosine
  measures drop pairs containing NaN.
- **Sorting and duplicates**: `sort_values()` drops NaN (R `sort`); `argsort()` places NaN
  last (R `order`); `drop_duplicates()` and `get_duplicates()` treat NaN values as equal
  (R `unique`); the `group_*()` functions drop rows with a NaN key (R `split`).
- **Element-wise results**: the multiplicity corrections keep NaN p-values as NaN and do
  not count them (R `p.adjust`); `standardize()` computes column statistics from the
  non-NaN values (R `scale`); `correlation_matrix()` keeps a diagonal of 1 (R `cor`);
  `clamp()` returns NaN for any NaN argument.

### Added

- **`nan_utils.hpp`**: Helpers in `statcpp::detail` that implement the policy (detection,
  removal, NaN-last ordering, rejection, and row-wise handling of matrices). They are
  internal and not part of the public API.
- **`testWithR/test_vs_r_nan.cpp`**: 23 R verification cases on inputs containing NA,
  generated into `r_reference_nan.hpp`. Run against the v0.4.0 headers, every one fails or
  hangs.
- **Unit tests**: a "NaN Handling (v0.5.0)" section in each module's tests. 974 unit tests
  plus 187 R verification tests, 1161 in total.

### Documentation

- Added `docs/NAN_POLICY.md` and `docs/NAN_INVENTORY.md` (and their Japanese versions): the
  policy, the R behaviour it follows, and a per-function table of the v0.4.0 behaviour and
  the v0.5.0 behaviour.
- The Doxygen comments of the 257 affected overloads (in both the English and the Japanese
  headers) now state their NaN handling with `@throws` and `@note`.

### Upgrade notes

- **Source compatibility**: no public function was added, removed or renamed, and no
  signature changed.
- **Result compatibility**: results change only for input containing NaN (and for
  `moving_average()` with Inf, and `fillna_median()`, which is meant for input with NaN).
  Code that relied on NaN propagating out of a test or a model now gets the result on
  the remaining data; code that passes NaN to an integer-valued function or with a NaN
  parameter now gets `std::invalid_argument`.
- **Length changes**: functions that remove NaN return vectors of the reduced length where
  the result is per observation (for example `compute_residual_diagnostics()` and
  `compute_glm_residuals()`), as R's `na.omit` does.

## [0.4.0] - 2026-09-08

Numerical corrections found by cross-verifying the whole library against R 4.4.2.
Every public signature from 0.3.0 still compiles: the only API changes are one new
function and trailing defaulted parameters. **The behaviour of `lilliefors_test()`
changes substantially**, so downstream results will differ; see the upgrade note
below.

### Fixed

- **`nonparametric_tests.hpp` — `lilliefors_test()` / `ks_test_normal()`**: The p-value now uses the Dallal & Wilkinson
  (1986) analytic approximation. The previous `p = 2·exp(-2·d_adj²)` tail formula was applied over the whole range and
  disagreed with `nortest::lillie.test` everywhere: for a near-normal sample it returned 0.0295 where R returns 0.729,
  **falsely rejecting normality at α = 0.05**. The new form reproduces R exactly for p ≤ 0.05 (723 of 723 samples) and
  produced no disagreement in the reject/accept decision at α = 0.05 or 0.01 over 2,400 samples. Above p = 0.10 the
  approximation is outside its published range and only indicates consistency with normality. The D statistic is
  unchanged.
- **`special_functions.hpp` — `norm_cdf()`**: Evaluated as `0.5·erfc(-x/√2)` instead of `0.5·(1 + erf(x/√2))`. The old
  form cancelled catastrophically in the left tail: it was already 40% wrong at x = -8.25 and returned exactly zero from
  x = -8.327, where the true value is still far inside the representable range. The new form agrees with R to 1.9e-13
  relative down to x = -37.5, and also improves the centre from 2.2e-14 to 1.7e-15. `normal_cdf()` and `lognormal_cdf()`
  inherit the fix.
- **`parametric_tests.hpp`, `nonparametric_tests.hpp`, `glm.hpp`, `power_analysis.hpp` — upper-tail p-values**: Nineteen
  sites that formed a p-value as `1 - norm_cdf(z)` now use `norm_sf(z)`. The old form returned exactly zero for
  `|z| ≥ 8.30`. A Poisson regression intercept p-value went from 0 to 1.2688719e-117 against R's 1.2688719e-117. Affects
  `z_test()`, `z_test_proportion()`, `z_test_proportion_two_sample()`, `mann_whitney_u_test()`,
  `wilcoxon_signed_rank_test()`, GLM Wald p-values and the power functions.

### Added

- **`special_functions.hpp` — `norm_sf()`**: Standard normal survival function `P(Z > x)`, evaluated through `erfc`. Use
  it instead of `1 - norm_cdf(x)` whenever an upper tail probability is needed.
- **`model_selection.hpp` — `cross_validate_linear()` / `cv_ridge()` / `cv_lasso()`**: Added a trailing
  `bool shuffle = true` parameter, forwarded to `create_cv_folds()`. Passing `false` produces contiguous, deterministic
  folds, making cross-validation reproducible. The default preserves 0.3.0 behaviour.

### Changed

- **`testWithR/`**: The standalone `verify_vs_r` program (167 hand-transcribed reference values covering 57 functions)
  has been removed and replaced by a Google Test suite whose reference values are generated from R. It covers **all 321
  R-comparable public functions** in 164 tests, comparing 48,598 values. R runs as a separate process at generation time
  and is not linked, so statcpp and the test binary remain MIT licensed.
- **`testWithR/VERIFIED_FUNCTIONS.md`, `testWithR/NON_VERIFIABLE_FUNCTIONS.md`**: Replaced by
  `R_VERIFICATION_INVENTORY.ja.md` (full classification of all public functions) and `VERIFICATION_CHECKLIST.ja.md`
  (per-function progress).

### Documentation

- Corrected the public function count in `README.md`, `README.ja.md` and both `API_REFERENCE.md` files: 386 unique
  names, 538 including overloads. The previous figure of 524 did not match the code at any commit, including the one
  that introduced it.
- Corrected the test count from 793 to 857 unit tests plus 164 verification tests.
- Added `norm_sf` to both API references, and documented `betainc_impl` / `lgamma_impl` as implementation helpers that
  are not part of the intended public interface.
- Removed an incorrect reference to a Cauchy distribution, which the library does not provide (English API reference only).
- Rewrote `testWithR/METHODOLOGY.md`, which now records 22 measured definition differences against R, including the
  quantile type, `mad()` versus mean absolute deviation, `fivenum()` versus type 7 quantiles, weighted variance
  semantics, and the intercept handling of `odds_ratios()`.

### Upgrade notes

- **Source compatibility**: nothing was removed or renamed. All 302 `statcpp::` symbols referenced by the known
  downstream projects still exist.
- **Result compatibility**: `lilliefors_test()` changes its conclusion for a large fraction of inputs. Over 3,000 random
  samples the reject/accept decision flipped for 61.6% at α = 0.05, and in every case the 0.3.0 result was a false
  rejection. Golden files and cross-validation tolerances that pinned the old p-value need regenerating.
- Everything else changes only in the far tail, where 0.3.0 returned exactly zero. `power_t_test_one_sample()`,
  `power_t_test_two_sample()` and `power_prop_test()` change by at most 2e-15, and the five `sample_size_*` functions
  returned identical integers across 3,653 checked cases.

## [0.3.0] - 2026-07-09

Correctness and boundary-safety fixes from a full-library computation review. All
public signatures are unchanged, but several functions now return corrected values.

### Fixed

- **`linear_regression.hpp` — `compute_residual_diagnostics()`**: Cook's distance denominator corrected from `(1-h)` to
  `(1-h)²` in the English header (the Japanese header was already correct in 0.2.0; this resolves an `include/` vs
  `include-ja/` drift). High-leverage points were under-reported by up to ~6x.
- **`discrete_distributions.hpp` — `poisson_quantile()` / `geometric_quantile()` / `nbinom_quantile()`**: Added
  `prob == 1.0` guard. Previously cast `+inf` to `uint64` (undefined behavior); now returns
  `std::numeric_limits<uint64_t>::max()` for these infinite-support distributions.
- **`continuous_distributions.hpp` — `beta_rand()`**: Re-draw when both gamma variates underflow to 0 (extremely small
  shapes, e.g. α=β=0.001), which previously produced silent NaN.
- **`data_wrangling.hpp` — `rolling_mean()` / `rolling_sum()`**: A NaN now contaminates only the windows that actually
  contain it. The incremental sum previously stayed NaN for all subsequent windows. Now consistent with
  `rolling_std/min/max`.
- **`glm.hpp` — `glm_fit()` coefficient SE**: Apply the dispersion φ to the coefficient covariance (`φ·(XᵀWX)⁻¹`). φ is
  fixed at 1 for binomial/poisson and estimated by the Pearson statistic / residual df for gaussian/gamma (as in R's
  `summary.glm`). Gaussian SEs now match OLS; z-statistics and p-values follow.
- **`glm.hpp` — Poisson null log-likelihood**: Added the missing `-lgamma(y+1)` term so McFadden's pseudo-R² is
  consistent between the null and fitted models.
- **`glm.hpp` — gamma log-likelihood**: Corrected to the exact gamma(shape=ν, mean=μ) density
  `ν·log(ν/μ) − logΓ(ν) + (ν−1)·log(y) − ν·y/μ` (previously missing the `ν·log ν` term and using a `2ν−2` coefficient on
  `log y`). Affects gamma AIC/BIC.
- **`nonparametric_tests.hpp` — `kruskal_wallis_test()`**: All-tied input previously divided by a zero tie-correction
  factor, giving `-inf`/NaN. Now returns H=0, p=1.
- **`nonparametric_tests.hpp` — `shapiro_wilk_test()`**: For W ≥ 1 (maximally normal, e.g. perfectly equispaced data)
  the p-value was ~0.001 (strongly rejecting normality); it is now ~1.

## [0.2.0] - 2026-03-13

### Added

- **`nonparametric_tests.hpp` — `mann_whitney_u_test()`**: Added `bool correct = true` parameter for continuity
  correction (matches R's `wilcox.test` default).
- **`basic_statistics.hpp`, `dispersion_spread.hpp`, `order_statistics.hpp`**: Added new weight API overloads with
  explicit `WeightIterator` parameters. Old 3-argument overloads marked `[[deprecated]]`.
- **`basic_statistics.hpp`, `order_statistics.hpp`**: Added `static_assert` for random access iterator requirement.
- **`dispersion_spread.hpp` — `weighted_variance()` / `weighted_stddev()`**: Added new overloads accepting separate
  weight iterators with reliability weights semantics.

### Fixed

- **`robust.hpp` — `biweight_midvariance()`**: Fixed denominator weight function from `(1-u²)²` to `(1-u²)`.
- **`order_statistics.hpp` — `weighted_median()` / `weighted_percentile()`**: Skip zero-weight elements when cumulative
  weight reaches the boundary, finding the next positive-weight element.
- **`special_functions.hpp` — `erf()` / `erfc()`**: Replaced custom approximation (Abramowitz & Stegun, ~1.5e-7
  precision) with `std::erf()` / `std::erfc()`.
- **`discrete_distributions.hpp` — `discrete_uniform_quantile()`**: Changed calculation from `floor(p * range)` to
  `ceil(p * range - 1)`.
- **`linear_regression.hpp` — `cook_distance()`**: Fixed denominator from `(1-h)` to `(1-h)²` (both simple and multiple
  regression).
- **`glm.hpp` — `glm_fit()`**: Preserved original `y_mean` before clipping for binomial/poisson null deviance calculation.
- **`clustering.hpp` — `kmeans()`**: Added fallback for `total_dist=0` in K-means++ initialization. Added farthest-point
  reinitialization for empty clusters.
- **`power_analysis.hpp` — `power_prop_test()`**: Rewrote to 2-stage method: `se_null` for rejection boundary, `se_alt`
  for power.
- **`data_wrangling.hpp` — `rank_transform()`**: Handle NaN values by assigning NaN ranks and computing ranks only for
  non-NaN elements.
- **`basic_statistics.hpp` — `weighted_harmonic_mean()`**: Unified near-zero detection with `harmonic_mean`.
- **`continuous_distributions.hpp` — `beta_pdf()` / `gamma_pdf()`**: Fixed boundary value handling.
- **`missing_data.hpp`**: Added `m >= 2` validation and row-length consistency checks.
- **`basic_statistics.hpp` — `mean()`**: Changed internal accumulation to `double` to prevent integer overflow.
- **`glm.hpp` — `glm_fit()`**: Fixed Gaussian AIC/BIC to count sigma² as estimated parameter.
- **`order_statistics.hpp` — `weighted_percentile()`**: Replaced exact floating-point comparison with tolerance-based comparison.
- **`resampling.hpp`**: Added `n_bootstrap < 2` validation and BCa index clamping.

### Changed

- **`nonparametric_tests.hpp` — `ks_test_normal()`**: Renamed to `lilliefors_test()`. Old name retained as
  `[[deprecated]]` alias.
- **`missing_data.hpp` — `test_mcar_simple()`**: Softened naming from "Little's MCAR test" to "Simple MCAR test
  (mean-difference based)".
- **`dispersion_spread.hpp` — `weighted_variance()`**: Documented as "reliability weights" (previously undocumented
  weight semantics).
- **Header guards**: Unified all headers to `#pragma once`.
- **`model_selection.hpp`**: Extracted `detail::standardize_features()` and `detail::rescale_coefficients()` helpers to
  reduce code duplication.
- **`estimation.hpp` — `ci_mean_diff_pooled()`**: Simplified to delegate to `ci_mean_diff()` (identical logic).

### Tests

- 847 unit tests with Google Test (758 at v0.1.0)
- 167 numerical verification checks against R 4.4.2
- Added `test_distance_metrics.cpp` (41 tests)
- Added erf/erfc NIST precision tests (5 tests)
- Added weighted variance/stddev tests (8 tests)

### Documentation

- Fixed `q.Q1`/`q.Q3` to `q.q1`/`q.q3` in sample code.
- Removed "Jackknife" and "Repeated Measures ANOVA" from feature lists where not applicable.
- Replaced `github.com/yourusername/statcpp` placeholder with `github.com/mitsuruk/statcpp`.
- Added `macOS + GCC 15 (Homebrew)` to verified environments.
- Translated `distance_metrics.hpp` comments to Japanese (JA version).
