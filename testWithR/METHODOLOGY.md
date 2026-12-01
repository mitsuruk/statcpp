# Cross-Verification with R — Methodology

## Scope

Every one of the 325 R-comparable public functions is compared against R 4.4.2.
The remaining public functions are not comparable for the reasons recorded in
`R_VERIFICATION_INVENTORY.md`: they are non-deterministic, they are container
utilities rather than statistics, or R has no counterpart.

The earlier standalone `verify_vs_r` program, which hard-coded 167 reference
values for 57 functions, has been removed: this system covers everything it did
and generates its reference values instead of transcribing them.

## GTest system

### Pipeline

```text
generate_r_reference.R          R owns both the input data and the expected results
        |  Rscript (development only, macOS)
        v
r_reference_*.hpp               generated, committed, hexadecimal float literals
        |
        v
test_vs_r_*.cpp (Google Test)   R is not needed to build or run
```

R is the single source of truth for the input data as well as the expected
values, so there is no manual transcription step and the two sides cannot drift
apart. The generated headers are committed, so neither building nor running the
tests requires R.

### Licensing

statcpp is MIT licensed; R and the R packages used here are under GPL-family
licenses. R is never linked into the test binary — it runs as a separate process
at generation time and only numbers cross the boundary, which does not create a
derivative work. The one thing that would contaminate the license is porting R's
source or algorithms into statcpp, which is not done.

### Exact value transfer

Reference values are written with R's `sprintf("%a", x)` and read back as C++17
hexadecimal floating-point literals, so the constants are bit-identical to the
values R computed:

```text
sprintf("%a",    qnorm(0.975))  ->  0x1.f5c0331eeff82p+0   exact
sprintf("%.15g", qnorm(0.975))  ->  1.95996398454005       lossy
```

Any difference a test reports is therefore a genuine algorithmic difference
between statcpp and R, not an artefact of writing the number down.

### Tolerances

Comparison uses a combined bound, `|actual - expected| <= atol + rtol * |expected|`.
A pure relative bound is not usable: `pnorm(37.10, log.p = TRUE)` is about
-1.4e-301, so an absolute difference of 3e-308 shows up as a relative error of
2.3e-07.

Each generated case carries two relative tolerances:

|Constant|Default|Applies to|
|---|---|---|
|`kRtol`|1e-12|plain arithmetic: statistics, sums of squares, degrees of freedom|
|`kPRtol`|1e-8|values passing through statcpp's own distribution functions|

The p-value tier is looser because statcpp implements its own incomplete beta
and incomplete gamma functions. 1e-8 is calibrated from the largest deviation
actually observed in this suite (2.1e-09, the ANCOVA covariate p-value).

Cases that need a wider bound record the reason in the generated struct's
Doxygen comment rather than at the call site.

### Degenerate reference values

A reference value of exactly zero cannot be matched under a relative bound, so
input data must be chosen to avoid it. Two cases in this suite were rebuilt for
that reason: the ANOVA groups have identical spreads, which makes both the
Bartlett and Levene statistics exactly zero, and an additive two-way layout
makes the interaction sum of squares exactly zero.

### Missing values

Since v0.5.0 statcpp follows the default NA handling of each function's R
counterpart (`docs/NAN_POLICY.md`), and `r_reference_nan.hpp` checks that
mechanically. Its 23 cases feed NA to R with the default arguments and pass the
same inputs to statcpp, where NA becomes NaN:

|Class|R functions used for the reference|
|---|---|
|NA removed before computing|`t.test` (one-sample, pooled, Welch, paired), `var.test`, `wilcox.test`, `kruskal.test`, `shapiro.test`, `aov`, `survfit`|
|NA propagated to the result|`mean`, `var`, `sd`, `median`, `range`, `cor` (Pearson, Spearman, Kendall)|
|NA kept element-wise|`p.adjust` (Bonferroni, Holm, BH), `scale`, `stats::filter`|
|NA coordinates skipped and the sum rescaled|`dist` (Euclidean, Manhattan, Minkowski)|
|Incomplete rows removed (`na.omit`)|`lm` (simple and multiple), `glm` (binomial, Poisson)|
|Ordering and duplicates|`sort`, `order`, `rank(na.last = "keep")`, `unique`|

NaN in a reference matches NaN in the result (`RClose`). Functions that throw on
NaN have no R value to compare against and are covered by the Google Test suite
in `test/`.

Run against the v0.4.0 headers, every one of the 23 cases fails, and six of them
(`wilcox.test`, `kruskal.test`, `survfit`, Spearman's `cor` and the signed-rank and
Mann-Whitney tests) hang or crash. So the cases do detect the problems they guard
against.

The only exact zeros among the expected values are structural ones that are
matched exactly: zero-based indices, the origin of the Kaplan-Meier curve, a
survival estimate that reaches zero and the silhouette width of duplicate points.

### Statistical corrections (v0.6.0 and v0.7.0)

The statistical corrections of v0.6.0 and v0.7.0 added cases at the inputs where statcpp
disagreed with R:

|Case|R reference|Disagreement before the fix|Fixed in|
|---|---|---|---|
|`FisherExactTinyP100`, `FisherExactTinyP50`|`fisher.test`|absolute tolerance 1e-10 instead of R's relative 1 + 1e-7|v0.6.0|
|`MannWhitneySeparated`, `MannWhitneyTies`|`wilcox.test(x, y, alternative)`|one-sided correction by the sign of the difference|v0.6.0|
|`WilcoxonSignedRankCentre`|`wilcox.test(c(1, -1))`|correction of a statistic at its null mean|v0.6.0|
|`CiProportionDiff*Clipped`|`prop.test(correct = FALSE)$conf.int`|interval outside [-1, 1]|v0.6.0|
|`SilhouetteDuplicatePoints`|`cluster::silhouette`|NaN for a = b = 0|v0.6.0|
|`LassoRegressionUnstandardized`|`glmnet(standardize = FALSE)`, `lm`|X not centred without standardization|v0.6.0|
|`BetaQuantileTails`, `FQuantileTails`|`qbeta`, `qf`|inversion stopped on an absolute tolerance; upper tail stopped short|v0.7.0|
|`GammaCdfLargeShape`|`pgamma` for shapes 1e2 to 1e10|series and continued fraction stopped after 200 terms|v0.7.0|
|`GammaQuantileTails`|`qgamma`|inversion stopped on an absolute tolerance|v0.7.0|
|`UpperTailProbabilities`|`pt`, `pf`, `pchisq`, `pgamma` with `lower.tail = FALSE`; `ppois`|upper tails formed as 1 - CDF|v0.7.0|
|`TTestTwoSampleTinyP`, `OneWayAnovaTinyP`, `ChisqTestIndependenceTinyP`, `SimpleLinearRegressionTinyP`|`t.test`, `aov`, `chisq.test`, `lm`|p-values formed as 1 - CDF|v0.7.0|
|`PcaDegenerateEigenvalues`, `PcaAntiCorrelated`, `PowerIterationDominant`|`prcomp`, `eigen`|power iteration from a fixed start missed the largest and repeated eigenvalues|v0.7.0|
|`ShapiroWilkSmallN3`, `N4`, `N5`|`shapiro.test`|coefficients for n <= 5 and the n = 3 p-value|v0.7.0|
|`GaussianGlmLikelihood`, `GammaGlmLikelihood`|`logLik`, `AIC`, `BIC` of `glm` and `glm(y ~ 1)`|null log-likelihood; Gamma dispersion and parameter count|v0.7.0|
|`Influence` (replaced)|`cooks.distance(lm)`, `dffits(lm)`|full-sample mse instead of the deleted-observation variance|v0.7.0|
|`PcaTransformNewData`|`predict(prcomp(x), newdata)`|new data centred with their own mean|v0.7.0|

`WilcoxonSignedRankAlternatives` and `ChisqTestIndependenceReduced` cover inputs whose
results did not change. Run against the v0.5.1 headers, twenty other tests fail, and so does
the replaced `Influence` case; `UpperTailProbabilities` calls the survival functions added in
v0.7.0 and does not compile against them. That case used made-up residuals and hat values and compared
DFFITS with the same full-sample-mse approximation statcpp computed, so it could not detect
the error; it now uses a real `lm` fit and R's own `cooks.distance()` and `dffits()`.
The existing `ShapiroWilk` and `NaShapiroWilk` cases were tightened from 1e-6 (W) and
5e-2 (p-value) to 1e-8: statcpp and R use the same Royston (1992) approximation, and the
looser bounds rested on the mistaken assumption that the polynomials differed.
The existing `GammaincUpper` case was tightened from 1e-6 to 1e-12: its far upper tail
agreed only to 3.1e-7 because Q was formed as 1 - P. `Multivariate`, `PcaTransform` and
`PcaTransformNewData` were tightened from 1e-6 and 1e-5 to 1e-12 once PCA used a full
eigendecomposition.

### Statistical corrections (v0.8.0)

The corrections from the full review of v0.7.0 added these cases:

|Case|R reference|Disagreement before the fix|Review item|
|---|---|---|---|
|`StudentizedRangeQuantileK20Df1000`, `K50Df100`|`ptukey` inverted by `uniroot`|Newton iteration returned unconverged values|R31|
|`GlmGammaStartThroughLink`|`glm(family = Gamma)` with `epsilon = 1e-16`|start not passed through the link; the fit diverged|R37|
|`NaLogrank`|`survdiff` with NA times|NaN not removed before sorting|R35|
|`TQuantileTails`|`qt`|inversion stopped on an absolute tolerance of 1e-10|R40|
|`NbinomQuantileLarge`|`qnbinom`|search of single steps stopped after 1e6 steps|R42|
|`LillieforsTestLargeN`|`nortest::lillie.test`, n = 300 and 1000|no (n / 100)^0.49 scaling for n > 100|R47|
|`PercentileInfinite`|`quantile(type = 7)` with -Inf and Inf|Inf * 0 = NaN at exact order statistics|R46|
|`WeightedMeanZeroWeight`|`weighted.mean`|0 * Inf at zero weight|R45|
|`KendallInfinite`|`cor(method = "kendall")`|ties of infinite values counted as discordant|R58|
|`RollingInfinite`|`zoo::rollapply` with `sum` and `mean`|Inf - Inf spread NaN through the running sum|R63|
|`MedianSurvivalFlat`|`summary(survfit)$table["median"]`|no midpoint on a flat at S = 0.5|R65|
|`PairwiseCorrelationConstant`|`cor(use = "pairwise.complete.obs")`|a constant pair threw for the whole matrix|R68|
|`ArgsortTies`|`order`, `order(decreasing = TRUE)`|unspecified order of ties|R102|
|`MahalanobisSmallScale`|`mahalanobis`|absolute singularity threshold 1e-10|R60|
|`LassoConstantColumn`|`glmnet`, `glmnet(...)$lambda[1]`|NaN coefficient of a constant predictor; lambda_max on the raw X|R51, R53|
|`GammaincUpperHugeShape`|`pgamma(lower.tail = FALSE)` for shapes 1e16 to 1e19|none (it checks that the R28 fix keeps these values)|R28|

Run against the v0.7.0 headers every case fails except `GammaincUpperHugeShape`, which records
values that v0.7.0 already computed correctly. The existing `LogisticRegression` case was rebuilt with
`glm.control(epsilon = 1e-14)` and tightened from 1e-7 / 1e-4 to 1e-12 / 2e-9 (see the table of known differences).

R's own `qbeta` and `qf` are wrong for some extreme arguments (for example
`qf(0.025, 0.2, 0.2)` misses its probability by 4e-7, and `qbeta(1e-300, 1e4, 30)`
returns 1.1e-308 with an underflow warning). The tail cases therefore use only points
whose R quantile round-trips through `pbeta` on the tail that carries the probability,
to within 1e-11 in log space, and the script stops if one does not. `GammaQuantileTails`
checks `qgamma` through `pgamma` in the same way, with the log error divided by the
condition number x f(x) / tail (which reaches 3e4 for shape 1e8) and bounded by 1e-12;
`qgamma(1 - 1e-12, a)` fails that check (by about 2e-11 for a = 2 and 100) and is not used.
`TQuantileTails` (v0.8.0) checks `qt` through `pt` in the same way. R's `qt` is wrong in some
far tails of df < 2: `qt(1 - 1e-15, 0.1)` is 2.14e146 and `qt(1e-300, 1.5)` is -5.27e199, where
mpmath (60 digits) and statcpp give 1.6173e146 and -5.2195e199; such points are not used.
Inputs that v0.6.0 and v0.7.0 reject (a constant variable, an empty row or column, a one-sided
alternative opposite to the effect) have no R value and are covered in `test/`.

### Regenerating

```bash
Rscript generate_r_reference.R      # or: cmake --build <dir> --target regenerate_r_reference
```

Requires R 4.4.2 with `nortest`, `car`, `effectsize`, `e1071`, `proxy`, `performance`,
`survival`, `cluster`, `zoo`, `glmnet`, `mice` and `naniar`. The output is
deterministic: re-running must not change the generated headers.

### Definition differences found so far

|Function|Difference|
|---|---|
|`lilliefors_test`, `ks_test_normal`|Resolved. statcpp now uses the Dallal and Wilkinson (1986) approximation and reproduces `nortest::lillie.test` for p <= 0.10; since v0.8.0 also for n > 100, where the authors scale D by (n / 100)^0.49 (`LillieforsTestLargeN`). Above that level the approximation is out of its published range, so that case asserts only that the p-value stays above every conventional significance level.|
|`one_way_ancova`|statcpp reports partial (type II) sums of squares, so the reference is `car::Anova(type = 2)`, not R's sequential `summary(aov(y ~ x + g))`.|
|`scheffe_posthoc`|`posthoc_comparison::statistic` holds the signed t statistic; `F = t^2 / df_between` is used only for the p-value.|
|`dunnett_posthoc`|Applies a Bonferroni approximation rather than the classical Dunnett procedure, so it does not match `multcomp::glht(..., mcp(g = "Dunnett"))`.|
|`tukey_hsd`|`TukeyHSD` reports `mean[j] - mean[i]`; statcpp reports `mean[i] - mean[j]`, so signs are flipped and interval bounds swapped.|
|`ks_test_normal`|Deprecated in statcpp; it forwards to `lilliefors_test`.|
|`var`, `stdev`|Their ddof argument defaults to 0, so the bare call is the population form. R's `var`/`sd` are the sample form.|
|`mean_absolute_deviation`|Mean absolute deviation about the mean. R's `mad()` is the median absolute deviation, a different statistic.|
|`five_number_summary`|Uses type 7 quantiles, not R's `fivenum()`, which reports Tukey hinges.|
|`weighted_variance`, `weighted_covariance`|Reliability-weight estimators, matching `cov.wt(method = "unbiased")`. They differ from `Hmisc::wtd.var`, which treats weights as frequencies.|
|`weighted_percentile`|A step function with averaging at exact cumulative-weight hits. With unit weights it coincides with `quantile(type = 2)`. Observations of zero weight are ignored (since v0.6.0).|
|`mahalanobis_distance`|Supports two dimensions only (documented) and returns the distance, whereas R's `mahalanobis()` returns the squared distance.|
|`mode`|Resolves ties to the smallest value, since it iterates an ordered map.|
|p-values from z statistics|Resolved. Previously formed as `2 (1 - norm_cdf(abs(z)))`, which cancelled in the upper tail and returned exactly zero once abs(z) reached 8.30. statcpp now provides `norm_sf`, the survival function evaluated through erfc, and uses it at every upper-tail site. It agrees with R to 1.9e-13 relative out to x = 37.5. The Poisson intercept p-value went from 0 to 1.2688719e-117 against R 1.2688719e-117.|
|`power_t_test_*`|Documented normal approximation, not the noncentral t distribution R's `power.t.test` uses. Here 0.7819 against R's 0.7540, and a required n of 32 against 34.|
|`ci_mean_diff`|Delegates to the pooled, equal-variance interval. `ci_mean_diff_welch` is the separate-variance form.|
|`odds_ratios`, `odds_ratios_ci`, `incidence_rate_ratios`|Exclude the intercept.|
|`hedges_g`|Uses the `1 - 3/(4 df - 1)` approximation; the effectsize package uses the exact gamma-based factor. The relative difference is about 1e-04 at df = 18 but grows as df falls: 1.3% at df = 2 (a one-sample n = 3).|
|`standardized_residuals`|Divides by sigma alone. `studentized_residuals` is R's `rstandard`; statcpp has no externally studentized residual.|
|`cross_validate_linear`, `cv_ridge`, `cv_lasso`|Shuffle folds with the global RNG by default. A `shuffle` argument was added so that passing `false` produces contiguous, reproducible folds; the tests use that.|
|`lasso_regression`|Matches `glmnet` exactly once the penalty is mapped as `s = lambda / n`: glmnet scales the residual sum of squares by 1/(2n) and statcpp by 1/2.|
|`elastic_net_regression`|Does NOT map onto glmnet the same way; its ridge term is applied on a different scale. Compared against an independent solution of the objective statcpp defines.|
|`test_mcar_simple`|Not Little's MCAR test. It accumulates a Welch statistic over ordered column pairs and converts the total with a Wilson-Hilferty approximation, so it does not match `naniar::mcar_test`.|
|`impute_conditional_mean`|Takes a vector of predictor columns but uses only its first element, fitting a simple linear regression. The complete-case filter still requires every listed predictor to be present.|
|`nelson_aalen`|Accumulates d/n directly. R's `type = "fh"` applies the Fleming-Harrington tie correction, so the two differ wherever events are tied.|
|`kaplan_meier`|Prepends the origin, so its first row is t = 0 with S = 1.|
|`label_encode`, `one_hot_encode`|Assign codes and columns in order of first appearance, not by sorted level.|
|`get_duplicates`|Returns its values in unspecified order.|
|`pacf`|Reports PACF(0) = 1; R's `pacf` starts at lag 1.|
|`odds_ratio`, `relative_risk`, `risk_difference` intervals|Use a hard-coded z = 1.96 rather than the exact 0.975 quantile 1.959964, moving the bounds by about 1.3e-05 relative.|
|`pca`|Resolved in v0.7.0. Components were obtained by power iteration with deflation, agreeing with `prcomp` to about 1.8e-07 (scores 1.8e-06); a full Jacobi eigendecomposition now agrees to 5e-15. Eigenvector signs are arbitrary and are normalised on both sides.|
|`mahalanobis_distance`|Supports two dimensions only (documented) and returns the distance, not the squared distance R returns.|
|logistic `coefficient_se`|Resolved in v0.8.0 (the reference, not statcpp). The reference was built with R's default `epsilon = 1e-8`, which leaves R's own coefficients about 1e-8 from the optimum; the 3.2e-05 difference in the standard errors came from there. With `glm.control(epsilon = 1e-14)` the standard errors agree to 6.2e-11 and every field to 9.7e-10.|
|`norm_cdf`, `normal_cdf`|Resolved. Previously evaluated as `0.5 (1 + erf(x / sqrt(2)))`, which cancelled catastrophically in the left tail: the result was exactly zero below x = -8.327. Now evaluated as `0.5 erfc(-x / sqrt(2))`, which agrees with R to 1.9e-13 relative down to x = -37.5 and also improves the centre from 2.2e-14 to 1.7e-15.|
|`normal_quantile`|Agrees with R to 7.1e-08 relative, one tier looser than the 1e-8 default.|
|`studentized_range_quantile`|Inverted by root finding; agrees with R to 4.3e-07 relative.|
|`gammainc_upper`|Far upper tail computed by continued fraction; agrees with R to 3.1e-07 relative.|
