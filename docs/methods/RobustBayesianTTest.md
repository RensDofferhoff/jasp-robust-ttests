# Methods Card: Robust Bayesian Model-Averaged T-Tests (`jaspRobustTTestsNeo`)

> **Tier 2 Analysis Specification** — Maps upstream `jaspRobustTTests` QML options, prior specification parsing, factor-level ordering, truncation rules, tables, plots, and footnotes in standalone `jasp-robust-ttests` (`src/jasp_robust_ttests/robtt_core.py`, `_common.py`, `plots.py`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 13: Robust Bayesian Model-Averaged T-Test (`RoBTT`)](../../../../../tmp/jaspbayes-rs/docs/methods/13-robtt.md)) and shared Bayesian workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis IDs:** `BayesianModelAveragedTTest`, `RobustBayesianModelAveragedTTest`, `TruncatedBayesianModelAveragedTTest` (module `jaspRobustTTestsNeo`, package `jasp_robust_ttests`)
- **Source:** `python/modules/jasp-robust-ttests/src/jasp_robust_ttests/robtt_core.py`, `_common.py`, `plots.py`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`: `robtt_fit_ensemble`, `robtt_fit_model`, `robtt_prior_logpdf`) — Chapter 13 Equations `(0.1)`–`(0.4)`, `(1.1)`–`(1.11)`, `(2.1)`–`(2.6)`, `(3.1)`–`(3.4)`
- **Reference R Implementation:** `jaspRobustTTests` (`R/robttcommon.R`, `inst/qml/*.qml`) + `RoBTT 1.4.0` (`RoBTT 1.3.1` Stan models), `BayesTools 0.4.0`, `bridgesampling 1.1-2`, `rstan`

---

## 1. Statistical Model Ensemble & Sign Convention

All three analyses evaluate Bayesian model-averaged ensembles of two-sample location-scale models over independent observations from Group 1 ($y_1$) and Group 2 ($y_2$) (Chapter 13, Eq. `(0.1)`). To preserve JASP's Group 1 minus Group 2 convention, Group 2 is passed as internal sample `x1` and Group 1 as internal sample `x2`, so that:

```math
\delta = \frac{\mu_{\mathrm{Group\,1}} - \mu_{\mathrm{Group\,2}}}{\sigma_{\mathrm{pool}}},
\qquad
\mathrm{SDR} = \frac{\sigma_{\mathrm{Group\,1}}}{\sigma_{\mathrm{Group\,2}}} = \sqrt{\frac{\rho}{1 - \rho}},
\qquad
\ln(\mathrm{SDR}) = \frac{1}{2}\ln\!\left(\frac{\rho}{1 - \rho}\right).
```

Model grids are formed as the Cartesian product $\delta \text{ (null, alt)} \times \rho \text{ (null, alt)} \times \nu \text{ (null, alt)}$ with multiplicative prior model weights $w_m = w_\delta w_\rho w_\nu$ (Chapter 13, Eq. `(3.4)`):

- **`BayesianModelAveragedTTest` (4 default models):** Normal likelihoods crossing $\delta \in \lbrace \mathrm{Spike}(0), \mathcal{N}(0, 1) \rbrace$ and $\rho \in \lbrace \mathrm{Spike}(0.5), \mathrm{Beta}(1, 1) \rbrace$, with improper Jeffreys nuisance priors on $(\mu, \sigma^2)$ (Chapter 13, Eqs. `(1.10)`–`(1.11)`, `(2.1)`–`(2.2)`).
- **`RobustBayesianModelAveragedTTest` (8 default models):** Extends the 4 Normal models with 4 heavy-tailed Student $t$ models placing $\nu_p = \nu - 2 \sim \mathrm{Exp}(1)$ ($\nu > 2$, Chapter 13, Eq. `(2.4)`).
- **`TruncatedBayesianModelAveragedTTest` (4 default models):** Truncated Normal likelihoods (Chapter 13, Eq. `(2.3)`) over user-specified standard-deviation or explicit bounds, with proper common nuisance priors $\mu \sim \mathrm{Cauchy}(0, 1)$ and $\sigma^2 \sim \mathrm{Exp}(1)$.

Each component model is fitted in parallel via `nuts-rs` HMC and Meng–Wong Warp-III / Normal bridge sampling (Chapter 13, Eqs. `(3.1)`–`(3.4)`).

---

## 2. QML Option Mapping & Defaults (`jaspRobustTTests` 1:1 Contract)

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `dependent`, `group` | `dependent`, `group` | `[]`, `""` | Scale outcome(s) and 2-level grouping factor; unassigned state displays Model Preview tables. Optional programmatic summary inputs (`mean1`, `mean2`, `sd1`, `sd2`, `n1`, `n2`) map directly to Eq. `(2.2)`. |
| `priorDistributionPlot` | `prior_distribution_plot` | `False` | Renders standalone prior plots via `robtt_prior_logpdf` for each active null/alternative prior slot. |
| `truncation`, `truncationStandardDeviation*`, `truncationBounds*` | `truncation`, `truncation_sd_*`, `truncation_bounds_*` | `"truncationStandardDeviation"`, `"perSample"`, `3`, `[-3, 3]` | Truncated analysis only. Computes per-sample or pooled $\bar{x} \pm k s$ (`ddof = 1`) or explicit `[lower, upper]` windows; Sample 1 maps to `trunc2` (Group 1) and Sample 2 maps to `trunc1` (Group 2). |
| `modelsEffect`, `modelsEffectNull` | `models_effect`, `models_effect_null` | `Normal(0, 1)`, `Spike(0)` | Effect-size ($\delta$) alternative and null prior lists (all 12 QML types, AST-evaluated formulas, truncation bounds, and weights). |
| `modelsUnequalVariances`, `modelsUnequalVariancesNull` | `models_unequal_variances`, `models_unequal_variances_null` | `Beta(1, 1)`, `Spike(0.5)` | Precision-allocation ($\rho \in (0, 1)$) priors; continuous bounds automatically intersected with $[0, 1]$. |
| `modelsOutliers`, `modelsOutliersNull` | `models_outliers`, `models_outliers_null` | `Exp(1)`, `None` | Robust analysis only. Continuous priors on $\nu_p = \nu - 2 > 0$; `None` or `Spike(Inf)` selects Normal likelihood; finite `Spike(x0)` fixes $\nu = x_0 + 2$. |
| `modelCommonMean`, `modelCommonVariance` | `model_common_mean`, `model_common_variance` | `Cauchy(0, 1)`, `Exp(1)` | Truncated analysis only. Proper common priors on $(\mu, \sigma^2)$ replacing Jeffreys priors. |
| `bayesFactorType`, `inferenceCiWidth` | `bayes_factor_type`, `inference_ci_width` | `"BF10"`, `0.95` | Display scale (`BF10`, `BF01`, `LogBF10`) and equal-tailed Type-7 credible interval width (applied post-fit from cached draws). |
| `inferenceConditionalParameterEstimates`, `inferenceModelsOverview*`, `inferenceIndividualModels*` | `inference_conditional`, `inference_models_overview*`, `inference_individual_models*` | `True`, `False`, `False` | Controls Conditional Estimates, Models Overview (sorted by model number, `log(MargLik)`, or `P(M \| data)`, with `inclusion`, `best`, or `previous` BF comparison), and Individual Models summaries + forest plots. |
| `inferenceShortenPriorName`, `inferencePrecisionAllocationAsStandardDeviationRatio` | `inference_shorten_prior_name`, `inference_sdr` | `False`, `True` | Shortens prior labels (`N(0, 1)`, `S(0)`, `B(1, 1)`) and transforms $\rho$ into standard deviation ratio $\mathrm{SDR}$ in tables and $\ln(\mathrm{SDR})$ in plots. |
| `plotsPooledEstimates*` | `plots_pooled_*` | `False`, `"averaged"`, prior `True` | Prior & posterior density plots with spike-and-slab point masses and CrI bars for $\delta$, $\rho$ / $\ln(\mathrm{SDR})$, and $\nu$. |
| `mcmcDiagnosticsOverviewTable`, `mcmcDiagnosticsPlot*` | `mcmc_diag_*` | `False` | Per-model min ESS, max $\widehat{R}$, divergences, bridge $\widehat{\mathrm{RE}}^2$, and per-chain trace, autocorrelation (lags 0–30), and chain-density plots. |
| `advancedMcmcAdaptation`, `advancedMcmcSamples`, `advancedMcmcChains`, `advancedMcmcThin`, `setSeed`, `seed` | `mcmc_*`, `set_seed`, `seed` | `5000`, `5000`, `4`, `1`, `False`, `1` | Sampler settings passed to `robtt_fit_ensemble` (default `adaptDelta = 0.90`, `maxTreedepth = 12`, `bridgeMethod = "warp3"`). |

---

## 3. Data Preprocessing, Level Ordering & Guardrails

1. **Factor-level ordering (`ordered_group_levels`):** Preserves explicit `pl.Enum` / `pl.Categorical` level order via `jasp.factor_levels(..., observed_only=True)` before row filtering, ensuring Group 1 minus Group 2 matches dataset factor definitions rather than alphabetical sorting.
2. **Missing and non-finite values:** Rows with missing or non-finite values in `dependent` or missing `group` are dropped before fitting, and the exact removed count is reported in a `Model Summary` footnote.
3. **Validation guardrails:** Rejects grouping variables without exactly 2 levels, groups with fewer than 2 finite observations, zero variance in both groups, empty required prior slots, invalid AST formula expressions, invalid truncation intervals (`lower >= upper` or non-positive SD multipliers), and out-of-range single-model indices with explicit error callouts.
4. **Content-addressed caching (`@jasp.step(cache="auto")`):** `prepare_robtt_data_step` projects only `[dep, group]` (looping outside the step if multiple dependents are supplied). `fit_robtt_ensemble_step` caches at fixed `ci_level = 0.95` and excludes all display toggles (`bayesFactorType`, `inferenceCiWidth`, conditional/overview/individual toggles, SDR transform, prior/posterior plots), so UI changes hit CAS immediately. Per-chain diagnostic draws are fetched lazily per model via `fit_robtt_model_chains_step` using the exact ensemble-derived seed `(seed + m_idx * 0x9E3779B97F4A7C15) mod 2^64`.

---

## 4. Tables, Plots & Auxiliary Formulas

- **Model Summary (`model_summary`):** Component rows (`Effect`, `Unequal variances`, and `Outliers` for Robust) reporting active model fraction, $P(M)$, $P(M \mid \mathrm{data})$, and transformed Inclusion/Exclusion/log Inclusion BF, with footnotes for missing-value exclusions, truncated observations, and convergence warnings ($\widehat{R} > 1.05$, $\mathrm{ESS} < 500$, divergences $> 0$, or bridge $\widehat{\mathrm{RE}}^2 > 0.05$).
- **Model Averaged & Conditional Estimates (`averaged_estimates`, `conditional_estimates`):** Mean, Median, and equal-tailed R Type-7 CrIs computed directly from cached mixture draws; when `inferencePrecisionAllocationAsStandardDeviationRatio` is enabled, $\mathrm{SDR}$ mean is averaged over $\sqrt{\rho^{(s)} / (1 - \rho^{(s)})}$ while median and CrIs transform $\rho$ quantiles monotonically. Model-averaged $\nu$ retains $+\infty$ draws from Normal models cleanly as `"Inf"`.
- **Models Overview & Individual Models (`models_overview`, `individual_models`):** Displays distribution label (`truncated normal` when truncated), formatted priors, $P(M)$, $P(M \mid \mathrm{data})$, $\ln(\mathrm{MargLik})$, BF comparison, $\max(\widehat{R})$, $\min(\mathrm{ESS})$, bridge $\widehat{\mathrm{RE}}^2$, per-model parameter tables, and horizontal forest plots comparing individual models against the model-averaged estimate.
- **Prior, Posterior & MCMC Diagnostic Plots:** Theme-free Vega-Lite v6 charts. For $\ln(\mathrm{SDR})$, the transformed prior density applies the exact Jacobian $p_Z(z) = p_\rho(\mathrm{sigmoid}(2z)) \cdot 2\rho(1 - \rho)$; for $\nu$, continuous priors on $\nu_p$ shift linearly by $+2$. Posterior curves combine boundary-reflected Silverman Gaussian KDEs with exact point-mass spike bars when null models carry mass.

---

## 5. Known Differences vs. `jaspRobustTTests` R & `RoBTT 1.4.0`

| Area | `jaspRobustTTests` R + `RoBTT 1.4.0` (`rstan` / `bridgesampling`) | `jasp-robust-ttests` (`jaspRobustTTestsNeo`) + `jaspBayesCore` |
|---|---|---|
| **Truncated Student $t$ CDF scale** | Upstream `RoBTT 1.4.0` (`inst/stan/t.stan`) passes $\sigma_i$ instead of the PDF scale $s_i = \sigma_i\sqrt{(\nu - 2)/\nu}$ into `student_t_lcdf`, leaving truncated Student $t$ densities unnormalized (Chapter 13, Section 6). | Uses exact scale $s_i$ in both `student_t_lpdf` and `log_student_t_interval`, guaranteeing $\int_{l_i}^{u_i} p_t(x \mid \theta) dx = 1$. |
| **QML `"acrossSamples"` truncation & Cauchy `x0`** | `robttcommon.R` checks `"bothSamples"` (mismatching QML's `"acrossSamples"`) and reads `mu` instead of `x0` for Cauchy priors. | Accepts both `"acrossSamples"` and `"bothSamples"` for truncation grouping and reads Cauchy location from `x0` (falling back to `mu`). |
| **HMC & Bridge Engine** | `rstan` diagonal mass matrix + `bridgesampling` + `coda::spectrum0.ar` with C++ Stan runtimes. | Pure-Rust `nuts-rs` low-rank/diagonal HMC, exact $O(1)$ sufficient statistics, log-space Meng–Wong Warp-III bridge sampling, and multi-chain Geyer $\hat{\tau}$ for $\widehat{\mathrm{RE}}^2$. |
| **Caching & Interactivity** | Re-evaluates R `jaspResults` containers in-session and renders static `ggplot2` PNGs. | Disk-backed `@jasp.step(cache="auto")` with zero refits across display toggles and interactive theme-free Vega-Lite v6 charts (including per-model forest plots). |
