"""Core options, cached `jaspbayes_rs` steps, report builder, and all 3 NEO analyses for `jaspRobustTTestsNeo`."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

import jasp
import jasp_graphs as jg
import jaspbayes_rs as jb

from ._common import (
    AnalysisKind,
    build_ensemble_model_grid,
    coerce_bool,
    coerce_float,
    coerce_int,
    coerce_single_str,
    coerce_str_list,
    compute_truncation_bounds,
    format_prior_label,
    normalize_ci_level,
    ordered_group_levels,
    parse_prior_item,
    rho_to_logsdr,
    rho_to_sdr,
    summarize_draws,
    unwrap_qml,
)
from .plots import (
    individual_models_forest_plot,
    mcmc_acf_plot,
    mcmc_chain_density_plot,
    mcmc_trace_plot,
    parameter_axis_label,
    posterior_and_prior_plot,
    prior_distribution_plot,
)

# ── Default Prior Items (1:1 Match to `ModelAveragedTTestPriors.qml`) ────────


def _default_effect_alt() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "normal", "mu": "0", "sigma": "1", "truncationLower": "-Inf", "truncationUpper": "Inf", "priorWeight": "1"}]


def _default_effect_null() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "spike", "x0": "0", "priorWeight": "1"}]


def _default_hetero_alt() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "beta", "alpha": "1", "beta": "1", "truncationLower": "0", "truncationUpper": "1", "priorWeight": "1"}]


def _default_hetero_null() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "spike", "x0": "0.5", "priorWeight": "1"}]


def _default_outliers_alt() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "exponential", "lambda": "1", "truncationLower": "0", "truncationUpper": "Inf", "priorWeight": "1"}]


def _default_outliers_null() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "none", "priorWeight": "1"}]


def _default_common_mean() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "cauchy", "x0": "0", "theta": "1", "truncationLower": "-Inf", "truncationUpper": "Inf", "priorWeight": "1"}]


def _default_common_variance() -> list[dict[str, Any]]:
    return [{"name": "#", "type": "exponential", "lambda": "1", "truncationLower": "0", "truncationUpper": "Inf", "priorWeight": "1"}]


def _coerce_prior_list(raw: Any) -> list[dict[str, Any]]:
    v = unwrap_qml(raw)
    if v is None:
        return []
    if isinstance(v, Mapping):
        return [dict(v)]
    if isinstance(v, list):
        out: list[dict[str, Any]] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, Mapping):
                out.append(dict(u))
        return out
    return []


# ── Pydantic Options Models (1:1 QML Contract Across All 3 Analyses) ─────────


class _BaseRobttOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # Input (`ModelAveragedTTestInput.qml`)
    dependent: list[str] = Field(default_factory=list, alias="dependent")
    group: str = Field(default="", alias="group")
    prior_distribution_plot: bool = Field(default=False, alias="priorDistributionPlot")

    # Truncation controls (`ModelAveragedTTestInput.qml`)
    truncation: str = Field(default="truncationStandardDeviation", alias="truncation")
    truncation_sd_grouping: str = Field(default="perSample", alias="truncationStandardDeviationGrouping")
    truncation_sd_sample1: Any = Field(default="3", alias="truncationStandardDeviationSample1")
    truncation_sd_sample2: Any = Field(default="3", alias="truncationStandardDeviationSample2")
    truncation_sd_both: Any = Field(default="3", alias="truncationStandardDeviationBothSamples")
    truncation_bounds_grouping: str = Field(default="perSample", alias="truncationBoundsGrouping")
    truncation_bounds_s1_lo: Any = Field(default="-3", alias="truncationBoundsSample1Lower")
    truncation_bounds_s1_hi: Any = Field(default="3", alias="truncationBoundsSample1Upper")
    truncation_bounds_s2_lo: Any = Field(default="-3", alias="truncationBoundsSample2Lower")
    truncation_bounds_s2_hi: Any = Field(default="3", alias="truncationBoundsSample2Upper")
    truncation_bounds_both_lo: Any = Field(default="-3", alias="truncationBoundsBothSamplesLower")
    truncation_bounds_both_hi: Any = Field(default="3", alias="truncationBoundsBothSamplesUpper")

    # Inference (`ModelAveragedTTestInference.qml`)
    inference_conditional: bool = Field(default=True, alias="inferenceConditionalParameterEstimates")
    inference_models_overview: bool = Field(default=False, alias="inferenceModelsOverview")
    inference_models_overview_bf: str = Field(default="inclusion", alias="inferenceModelsOverviewBfComparison")
    inference_models_overview_order: str = Field(default="modelNumber", alias="inferenceModelsOverviewOrder")
    inference_individual_models: bool = Field(default=False, alias="inferenceIndividualModels")
    inference_individual_single: bool = Field(default=False, alias="inferenceIndividualModelsSingleModel")
    inference_individual_single_num: int = Field(default=1, alias="inferenceIndividualModelsSingleModelNumber")
    bayes_factor_type: str = Field(default="BF10", alias="bayesFactorType")
    inference_ci_width: float = Field(default=0.95, alias="inferenceCiWidth")
    inference_shorten_prior_name: bool = Field(default=False, alias="inferenceShortenPriorName")
    inference_sdr: bool = Field(default=True, alias="inferencePrecisionAllocationAsStandardDeviationRatio")

    # Plots (`ModelAveragedTTestPlots.qml`)
    plots_pooled_effect: bool = Field(default=False, alias="plotsPooledEstimatesEffect")
    plots_pooled_heterogeneity: bool = Field(default=False, alias="plotsPooledEstimatesUnequalVariances")
    plots_pooled_outliers: bool = Field(default=False, alias="plotsPooledEstimatesOutliers")
    plots_pooled_type: str = Field(default="averaged", alias="plotsPooledEstimatesType")
    plots_pooled_prior: bool = Field(default=True, alias="plotsPooledEstimatesPriorDistribution")
    plot_height: int = Field(default=340, alias="plotHeight")
    plot_width: int = Field(default=420, alias="plotWidth")

    # MCMC Diagnostics (`ModelAveragedTTestMcmcDiagnostics.qml`)
    mcmc_diag_overview_table: bool = Field(default=False, alias="mcmcDiagnosticsOverviewTable")
    mcmc_diag_plot_effect: bool = Field(default=False, alias="mcmcDiagnosticsPlotEffect")
    mcmc_diag_plot_heterogeneity: bool = Field(default=False, alias="mcmcDiagnosticsPlotUnequalVariances")
    mcmc_diag_plot_outliers: bool = Field(default=False, alias="mcmcDiagnosticsPlotOutliers")
    mcmc_diag_type_trace: bool = Field(default=False, alias="mcmcDiagnosticsPlotTypeTrace")
    mcmc_diag_type_acf: bool = Field(default=False, alias="mcmcDiagnosticsPlotTypeAutocorrelation")
    mcmc_diag_type_density: bool = Field(default=False, alias="mcmcDiagnosticsPlotTypePosteriorSamplesDensity")
    mcmc_diag_single_model: bool = Field(default=False, alias="mcmcDiagnosticsPlotSingleModel")
    mcmc_diag_single_model_num: int = Field(default=1, alias="mcmcDiagnosticsPlotSingleModelNumber")

    # Priors (`ModelAveragedTTestPriors.qml` + main forms)
    priors_null: bool = Field(default=False, alias="priorsNull")
    priors_common: bool = Field(default=False, alias="priorsCommon")
    models_effect: list[dict[str, Any]] = Field(default_factory=_default_effect_alt, alias="modelsEffect")
    models_effect_null: list[dict[str, Any]] = Field(default_factory=_default_effect_null, alias="modelsEffectNull")
    models_unequal_variances: list[dict[str, Any]] = Field(default_factory=_default_hetero_alt, alias="modelsUnequalVariances")
    models_unequal_variances_null: list[dict[str, Any]] = Field(default_factory=_default_hetero_null, alias="modelsUnequalVariancesNull")
    models_outliers: list[dict[str, Any]] = Field(default_factory=_default_outliers_alt, alias="modelsOutliers")
    models_outliers_null: list[dict[str, Any]] = Field(default_factory=_default_outliers_null, alias="modelsOutliersNull")
    model_common_mean: list[dict[str, Any]] = Field(default_factory=_default_common_mean, alias="modelCommonMean")
    model_common_variance: list[dict[str, Any]] = Field(default_factory=_default_common_variance, alias="modelCommonVariance")

    # Advanced (`ModelAveragedTTestAdvanced.qml`)
    mcmc_adaptation: int = Field(default=5000, alias="advancedMcmcAdaptation")
    mcmc_samples: int = Field(default=5000, alias="advancedMcmcSamples")
    mcmc_chains: int = Field(default=4, alias="advancedMcmcChains")
    mcmc_thin: int = Field(default=1, alias="advancedMcmcThin")
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = Field(default=1, alias="seed")

    # Optional engine / summary-statistics overrides (programmatic & API support)
    adapt_delta: float = Field(default=0.90, alias="adaptDelta")
    max_treedepth: int = Field(default=12, alias="maxTreedepth")
    bridge_method: str = Field(default="warp3", alias="bridgeMethod")
    max_rhat: float = Field(default=1.05, alias="maxRhat")
    min_ess: float = Field(default=500.0, alias="minEss")
    max_bridge_re2: float = Field(default=0.05, alias="maxBridgeRe2")
    likelihood_override: str | None = Field(default=None, alias="likelihoodOverride")

    # Optional summary-statistics mode (Group 1 = Sample 1, Group 2 = Sample 2)
    mean1: float | None = Field(default=None, alias="mean1")
    mean2: float | None = Field(default=None, alias="mean2")
    sd1: float | None = Field(default=None, alias="sd1")
    sd2: float | None = Field(default=None, alias="sd2")
    n1: int | None = Field(default=None, alias="n1")
    n2: int | None = Field(default=None, alias="n2")
    group1_label: str = Field(default="Group 1", alias="group1Label")
    group2_label: str = Field(default="Group 2", alias="group2Label")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_qml_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        out = dict(data)

        if "dependent" in out:
            out["dependent"] = coerce_str_list(out["dependent"])
        if "group" in out:
            out["group"] = coerce_single_str(out["group"], "")

        for bk in (
            "priorDistributionPlot",
            "prior_distribution_plot",
            "inferenceConditionalParameterEstimates",
            "inference_conditional",
            "inferenceModelsOverview",
            "inference_models_overview",
            "inferenceIndividualModels",
            "inference_individual_models",
            "inferenceIndividualModelsSingleModel",
            "inference_individual_single",
            "inferenceShortenPriorName",
            "inference_shorten_prior_name",
            "inferencePrecisionAllocationAsStandardDeviationRatio",
            "inference_sdr",
            "plotsPooledEstimatesEffect",
            "plots_pooled_effect",
            "plotsPooledEstimatesUnequalVariances",
            "plots_pooled_heterogeneity",
            "plotsPooledEstimatesOutliers",
            "plots_pooled_outliers",
            "plotsPooledEstimatesPriorDistribution",
            "plots_pooled_prior",
            "mcmcDiagnosticsOverviewTable",
            "mcmc_diag_overview_table",
            "mcmcDiagnosticsPlotEffect",
            "mcmc_diag_plot_effect",
            "mcmcDiagnosticsPlotUnequalVariances",
            "mcmc_diag_plot_heterogeneity",
            "mcmcDiagnosticsPlotOutliers",
            "mcmc_diag_plot_outliers",
            "mcmcDiagnosticsPlotTypeTrace",
            "mcmc_diag_type_trace",
            "mcmcDiagnosticsPlotTypeAutocorrelation",
            "mcmc_diag_type_acf",
            "mcmcDiagnosticsPlotTypePosteriorSamplesDensity",
            "mcmc_diag_type_density",
            "mcmcDiagnosticsPlotSingleModel",
            "mcmc_diag_single_model",
            "priorsNull",
            "priors_null",
            "priorsCommon",
            "priors_common",
            "setSeed",
            "set_seed",
        ):
            if bk in out:
                out[bk] = coerce_bool(out[bk])

        for sk in (
            "truncation",
            "truncationStandardDeviationGrouping",
            "truncationBoundsGrouping",
            "inferenceModelsOverviewBfComparison",
            "inferenceModelsOverviewOrder",
            "bayesFactorType",
            "plotsPooledEstimatesType",
            "bridgeMethod",
            "group1Label",
            "group2Label",
        ):
            if sk in out:
                out[sk] = coerce_single_str(out[sk])

        for ik, dv in (
            ("inferenceIndividualModelsSingleModelNumber", 1),
            ("mcmcDiagnosticsPlotSingleModelNumber", 1),
            ("advancedMcmcAdaptation", 5000),
            ("advancedMcmcSamples", 5000),
            ("advancedMcmcChains", 4),
            ("advancedMcmcThin", 1),
            ("seed", 1),
            ("plotHeight", 340),
            ("plotWidth", 420),
            ("maxTreedepth", 12),
        ):
            if ik in out:
                out[ik] = coerce_int(out[ik], dv)

        for ck in ("inferenceCiWidth", "inference_ci_width"):
            if ck in out:
                out[ck] = normalize_ci_level(out[ck], 0.95)

        for fk, dv in (
            ("adaptDelta", 0.90),
            ("maxRhat", 1.05),
            ("minEss", 500.0),
            ("maxBridgeRe2", 0.05),
        ):
            if fk in out:
                out[fk] = coerce_float(out[fk], dv)

        for pk in (
            "modelsEffect",
            "models_effect",
            "modelsEffectNull",
            "models_effect_null",
            "modelsUnequalVariances",
            "models_unequal_variances",
            "modelsUnequalVariancesNull",
            "models_unequal_variances_null",
            "modelsOutliers",
            "models_outliers",
            "modelsOutliersNull",
            "models_outliers_null",
            "modelCommonMean",
            "model_common_mean",
            "modelCommonVariance",
            "model_common_variance",
        ):
            if pk in out:
                out[pk] = _coerce_prior_list(out[pk])

        return out

    def has_summary_stats(self) -> bool:
        return all(v is not None for v in (self.mean1, self.mean2, self.sd1, self.sd2, self.n1, self.n2))

    def effective_seed(self) -> int:
        # Always use a deterministic non-negative seed so CAS caches reliably
        raw = int(self.seed) if self.set_seed else int(self.seed or 1)
        return abs(raw)

    def effective_bf_type(self) -> jg.BFType:
        s = self.bayes_factor_type.strip()
        if s == "BF01":
            return "BF01"
        if s == "LogBF10":
            return "LogBF10"
        return "BF10"


class BayesianModelAveragedTTestOptions(_BaseRobttOptions):
    """Options for `BayesianModelAveragedTTest` (4-model default Normal equal/unequal variance ensemble)."""


class RobustBayesianModelAveragedTTestOptions(_BaseRobttOptions):
    """Options for `RobustBayesianModelAveragedTTest` (8-model default Normal + Student-t ensemble)."""


class TruncatedBayesianModelAveragedTTestOptions(_BaseRobttOptions):
    """Options for `TruncatedBayesianModelAveragedTTest` (4-model default truncated Normal ensemble)."""


# ── Granular `@jasp.step(cache="auto")` Data & Engine Steps ──────────────────


@jasp.step(cache="auto")
def prepare_robtt_data_step(
    sub: jasp.DatasetView,
    dep: str,
    group: str,
) -> dict[str, Any]:
    """Extract cleaned two-group vectors preserving non-alphabetical factor level order."""
    df = sub.to_polars()
    dep_disp = sub.display_name(dep)
    grp_disp = sub.display_name(group)

    if df.height == 0:
        return {"error": f"No observations found in '{dep_disp}'."}

    grp_series = df.get_column(group)
    dep_series = df.get_column(dep).cast(pl.Float64, strict=False)

    # Preserve full factor ordering before row filtering
    full_levels = ordered_group_levels(grp_series)
    if len(full_levels) != 2:
        return {
            "error": (
                f"Grouping variable '{grp_disp}' must have exactly 2 levels "
                f"(found {len(full_levels)})."
            )
        }

    grp_str = grp_series.cast(pl.String)
    dep_vals = dep_series.to_list()
    grp_vals = grp_str.to_list()

    lvl1, lvl2 = full_levels[0], full_levels[1]
    vals1: list[float] = []
    vals2: list[float] = []
    n_removed = 0

    for yv, gv in zip(dep_vals, grp_vals):
        if yv is None or gv is None:
            n_removed += 1
            continue
        fy = float(yv)
        if not math.isfinite(fy):
            n_removed += 1
            continue
        if gv == lvl1:
            vals1.append(fy)
        elif gv == lvl2:
            vals2.append(fy)
        else:
            n_removed += 1

    if len(vals1) < 2 or len(vals2) < 2:
        return {
            "error": (
                f"Each group of '{grp_disp}' must contain at least 2 finite observations in '{dep_disp}' "
                f"(found {len(vals1)} in '{lvl1}' and {len(vals2)} in '{lvl2}')."
            )
        }

    arr1 = np.asarray(vals1, dtype=np.float64)
    arr2 = np.asarray(vals2, dtype=np.float64)
    sd1 = float(np.std(arr1, ddof=1))
    sd2 = float(np.std(arr2, ddof=1))
    if sd1 == 0.0 and sd2 == 0.0:
        return {
            "error": f"The variance in '{dep_disp}' is equal to 0 in both groups of '{grp_disp}'."
        }

    return {
        "error": None,
        "vals_grp1": vals1,
        "vals_grp2": vals2,
        "group_levels": [lvl1, lvl2],
        "n_removed": n_removed,
    }


@jasp.step(cache="auto")
def fit_robtt_ensemble_step(
    x1: list[float] | None,
    x2: list[float] | None,
    trunc1: tuple[float, float] | None,
    trunc2: tuple[float, float] | None,
    summary_stats: dict[str, Any] | None,
    engine_models: list[dict[str, Any]],
    chains: int,
    warmup: int,
    draws: int,
    thin: int,
    seed: int,
    bridge_method: str,
    adapt_delta: float,
    max_treedepth: int,
) -> dict[str, Any]:
    """Fit the full RoBTT BMA ensemble in Rust via `jaspbayes_rs.robtt_fit_ensemble`.

    Display-only options (`bayesFactorType`, `inferenceCiWidth`, plot toggles, table toggles)
    are intentionally excluded from the arguments so UI changes hit CAS in milliseconds.
    """
    jasp.check_cancelled()
    data_dict: dict[str, Any] = {}
    if summary_stats is not None:
        data_dict.update(summary_stats)
    else:
        data_dict["x1"] = list(x1 or [])
        data_dict["x2"] = list(x2 or [])
    if trunc1 is not None and trunc2 is not None:
        data_dict["trunc1"] = [float(trunc1[0]), float(trunc1[1])]
        data_dict["trunc2"] = [float(trunc2[0]), float(trunc2[1])]

    try:
        res = jb.robtt_fit_ensemble(
            data_dict,
            engine_models,
            chains=int(chains),
            warmup=int(warmup),
            draws=int(draws),
            seed=int(seed),
            bridge_method=str(bridge_method),
            ci_level=0.95,
            adapt_delta=float(adapt_delta),
            max_treedepth=int(max_treedepth),
            thin=int(thin),
        )
        return {"error": None, "result": res}
    except Exception as exc:
        return {"error": str(exc), "result": None}


@jasp.step(cache="auto")
def fit_robtt_model_chains_step(
    x1: list[float] | None,
    x2: list[float] | None,
    trunc1: tuple[float, float] | None,
    trunc2: tuple[float, float] | None,
    summary_stats: dict[str, Any] | None,
    model_spec: dict[str, Any],
    model_index: int,
    chains: int,
    warmup: int,
    draws: int,
    thin: int,
    seed: int,
    bridge_method: str,
    adapt_delta: float,
    max_treedepth: int,
) -> dict[str, Any]:
    """Fit one individual RoBTT model with exact ensemble-derived seed to retrieve per-chain MCMC draws."""
    jasp.check_cancelled()
    data_dict: dict[str, Any] = {}
    if summary_stats is not None:
        data_dict.update(summary_stats)
    else:
        data_dict["x1"] = list(x1 or [])
        data_dict["x2"] = list(x2 or [])
    if trunc1 is not None and trunc2 is not None:
        data_dict["trunc1"] = [float(trunc1[0]), float(trunc1[1])]
        data_dict["trunc2"] = [float(trunc2[0]), float(trunc2[1])]

    # Exact bit-identical per-model derived seed from `robtt/ensemble.rs::fit_robtt_ensemble`
    derived_seed = (int(seed) + int(model_index) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    try:
        fit = jb.robtt_fit_model(
            data_dict,
            model_spec,
            chains=int(chains),
            warmup=int(warmup),
            draws=int(draws),
            seed=int(derived_seed),
            bridge_method=str(bridge_method),
            adapt_delta=float(adapt_delta),
            max_treedepth=int(max_treedepth),
            thin=int(thin),
            ci_level=0.95,
        )
        return {
            "error": None,
            "chains": int(fit["chains"]),
            "draws_per_chain": int(fit["draws_per_chain"]),
            "draws": {
                "delta": fit["draws"]["delta"],
                "rho": fit["draws"]["rho"],
                "nu": fit["draws"]["nu"],
            },
        }
    except Exception as exc:
        return {"error": str(exc), "chains": 0, "draws_per_chain": 0, "draws": {}}


# ── Report Assembly Helpers ──────────────────────────────────────────────────


def _bf_column_title(bf_type: jg.BFType, comparison: str = "inclusion") -> str:
    if comparison == "inclusion":
        if bf_type == "BF01":
            return "Exclusion BF"
        if bf_type == "LogBF10":
            return "log(Inclusion BF)"
        return "Inclusion BF"
    if bf_type == "BF01":
        return "BF₀₁"
    if bf_type == "LogBF10":
        return "log(BF₁₀)"
    return "BF₁₀"


def _coef_label(param: str, *, sdr: bool) -> str:
    if param == "delta":
        return "Effect size (δ)"
    if param == "rho":
        return "Standard deviation ratio" if sdr else "Precision allocation (ρ)"
    if param == "nu":
        return "Degrees of freedom (ν)"
    return param


def _emit_prior_plots(
    report: jasp.Report,
    opts: _BaseRobttOptions,
    analysis: AnalysisKind,
    *,
    id_prefix: str = "",
) -> None:
    """Emit standalone Prior Distribution Plots when `priorDistributionPlot=True`."""
    slots: list[tuple[str, str, list[tuple[str, str, Sequence[Mapping[str, Any]]]]]] = [
        (
            "delta",
            "Effect",
            [("null", "Null", opts.models_effect_null), ("alternative", "Alternative", opts.models_effect)],
        ),
        (
            "rho",
            "Unequal variances",
            [
                ("null", "Null", opts.models_unequal_variances_null),
                ("alternative", "Alternative", opts.models_unequal_variances),
            ],
        ),
    ]
    if analysis == "robust":
        slots.append(
            (
                "nu",
                "Outliers",
                [("null", "Null", opts.models_outliers_null), ("alternative", "Alternative", opts.models_outliers)],
            )
        )

    prior_rep = jasp.Report()
    for role, param_title, branches in slots:
        for branch_key, branch_title, items in branches:
            for item_idx, item in enumerate(items):
                try:
                    pspec = parse_prior_item(item, role)  # type: ignore[arg-type]
                except ValueError as exc:
                    prior_rep.callout(
                        f"{id_prefix}prior_plot_err_{role}_{branch_key}_{item_idx}",
                        str(exc),
                        level="error",
                        title=f"{param_title} ({branch_title})",
                    )
                    continue
                if pspec["distribution"] == "none":
                    continue
                lbl = format_prior_label(pspec, short=opts.inference_shorten_prior_name)
                suffix = f" #{item_idx + 1}" if len(items) > 1 else ""
                chart = prior_distribution_plot(
                    pspec,
                    parameter=role,
                    transform_rho=opts.inference_sdr,
                    label_text=lbl,
                    width=max(320, int(opts.plot_width)),
                    height=max(240, int(opts.plot_height)),
                )
                prior_rep.plot(
                    f"{id_prefix}prior_plot_{role}_{branch_key}" + (f"_{item_idx}" if item_idx > 0 else ""),
                    f"{param_title} — {branch_title}{suffix}: {lbl}",
                    chart,
                    width=max(320, int(opts.plot_width)),
                    height=max(240, int(opts.plot_height)),
                )

    nodes = prior_rep.to_document().nodes
    if nodes:
        report.section(f"{id_prefix}prior_plots", "Prior Plots", nodes)


def _emit_model_preview(
    report: jasp.Report,
    opts: _BaseRobttOptions,
    analysis: AnalysisKind,
    meta_models: list[dict[str, Any]],
) -> None:
    """Emit Model Summary & Model Specification Preview before data variables are assigned."""
    n_models = len(meta_models)
    weights = np.array([float(m["prior_weight"]) for m in meta_models], dtype=np.float64)
    probs = weights / weights.sum() if weights.sum() > 0 else np.ones(n_models) / max(n_models, 1)

    comp_specs = [
        ("Effect", [not m["is_delta_null"] for m in meta_models]),
        ("Unequal variances", [not m["is_rho_null"] for m in meta_models]),
    ]
    if analysis == "robust":
        comp_specs.append(("Outliers", [not m["is_nu_null"] for m in meta_models]))

    comp_rows = []
    for cname, mask in comp_specs:
        n_act = sum(1 for b in mask if b)
        p_prior = float(sum(p for p, b in zip(probs.tolist(), mask) if b))
        comp_rows.append({"terms": cname, "models": f"{n_act}/{n_models}", "priorProb": p_prior})

    preview_rep = jasp.Report()
    preview_rep.table(
        "preview_model_summary",
        "Model Summary",
        columns=[
            jasp.TableColumn(key="terms", label="", type="string"),
            jasp.TableColumn(key="models", label="Models", type="string"),
            jasp.TableColumn(key="priorProb", label="P(M)", type="number"),
        ],
        rows=comp_rows,
        footnotes=[
            jasp.Footnote(
                id="fn_preview_mcmc",
                text="This analysis uses MCMC and might require a prolonged time to complete.",
            )
        ],
    )

    short = opts.inference_shorten_prior_name
    spec_cols = [
        jasp.TableColumn(key="number", label="#", type="int"),
        jasp.TableColumn(key="distribution", label="Distribution", type="string"),
        jasp.TableColumn(key="priorEffect", label="Effect", overtitle="Prior Distribution", type="string"),
        jasp.TableColumn(key="priorHeterogeneity", label="Unequal variances", overtitle="Prior Distribution", type="string"),
    ]
    if analysis == "robust":
        spec_cols.append(
            jasp.TableColumn(key="priorOutliers", label="Outliers", overtitle="Prior Distribution", type="string")
        )
    spec_cols.append(jasp.TableColumn(key="priorProb", label="P(M)", type="number"))

    spec_rows = []
    for m, pr in zip(meta_models, probs.tolist()):
        dist_lbl = f"truncated {m['likelihood']}" if analysis == "truncated" else m["likelihood"]
        row: dict[str, Any] = {
            "number": int(m["number"]),
            "distribution": dist_lbl,
            "priorEffect": format_prior_label(m["prior_delta"], short=short),
            "priorHeterogeneity": format_prior_label(m["prior_rho"], short=short),
            "priorProb": float(pr),
        }
        if analysis == "robust":
            row["priorOutliers"] = format_prior_label(m["prior_nu"], short=short)
        spec_rows.append(row)

    preview_rep.table(
        "preview_models_spec",
        "Model Specification Preview",
        columns=spec_cols,
        rows=spec_rows,
        footnotes=[
            jasp.Footnote(
                id="fn_preview_spec",
                text="The analysis will estimate multiple models using MCMC and might require a prolonged time to complete.",
            )
        ],
    )
    report.section("model_preview", "Model Preview", preview_rep.to_document().nodes)


def _direction_footnotes(
    id_prefix: str,
    group_levels: tuple[str, str],
    *,
    has_delta: bool,
    has_rho: bool,
    sdr: bool,
    n_truncated_removed: int = 0,
) -> list[jasp.Footnote]:
    grp1, grp2 = group_levels
    fns: list[jasp.Footnote] = []
    if n_truncated_removed > 0:
        fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_trunc",
                text=f"{n_truncated_removed} observation(s) were truncated.",
            )
        )
    if has_delta:
        fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_dir_delta",
                text=f"The effect size corresponds to the standardized mean difference of group '{grp1}' - '{grp2}'.",
            )
        )
    if has_rho:
        if sdr:
            fns.append(
                jasp.Footnote(
                    id=f"{id_prefix}fn_dir_sdr",
                    text=f"The standard deviation ratio corresponds to the ratio of standard deviations of group '{grp1}' / '{grp2}'.",
                )
            )
        else:
            fns.append(
                jasp.Footnote(
                    id=f"{id_prefix}fn_dir_rho",
                    text=f"The precision allocation ρ satisfies SD('{grp1}') / SD('{grp2}') = √(ρ / (1 − ρ)).",
                )
            )
    return fns


def _emit_single_variable_results(
    target_report: jasp.Report,
    *,
    analysis: AnalysisKind,
    opts: _BaseRobttOptions,
    engine_models: list[dict[str, Any]],
    meta_models: list[dict[str, Any]],
    prior_warnings: list[str],
    x1: list[float] | None,
    x2: list[float] | None,
    trunc1: tuple[float, float] | None,
    trunc2: tuple[float, float] | None,
    summary_stats: dict[str, Any] | None,
    group_levels: tuple[str, str],
    n_removed: int,
    id_prefix: str = "",
) -> None:
    """Fit and render all tables & plots for a single dependent variable (or summary-stats dataset)."""
    # Validate MCMC parameters
    if opts.mcmc_chains < 1 or opts.mcmc_adaptation < 50 or opts.mcmc_samples < 50 or opts.mcmc_thin < 1:
        target_report.callout(
            f"{id_prefix}mcmc_cfg_err",
            "MCMC settings require Chains >= 1, Adaptation >= 50, Samples >= 50, and Thin >= 1.",
            level="error",
            title="Invalid MCMC Settings",
        )
        return
    if opts.mcmc_thin > opts.mcmc_samples:
        target_report.callout(
            f"{id_prefix}mcmc_thin_err",
            f"Thin ({opts.mcmc_thin}) cannot exceed Samples ({opts.mcmc_samples}).",
            level="error",
            title="Invalid MCMC Settings",
        )
        return

    seed = opts.effective_seed()
    fit_out = fit_robtt_ensemble_step(
        x1,
        x2,
        trunc1,
        trunc2,
        summary_stats,
        engine_models,
        opts.mcmc_chains,
        opts.mcmc_adaptation,
        opts.mcmc_samples,
        opts.mcmc_thin,
        seed,
        opts.bridge_method,
        opts.adapt_delta,
        opts.max_treedepth,
    )
    if fit_out["error"] is not None:
        target_report.callout(
            f"{id_prefix}fit_err",
            str(fit_out["error"]),
            level="error",
            title="Robust T-Test Fitting Error",
        )
        return

    ens = fit_out["result"]
    models_res: list[dict[str, Any]] = ens["models"]
    comp_by_name: dict[str, dict[str, Any]] = ens["components_by_name"]
    n_models = len(models_res)
    n_trunc_removed = int(ens.get("n_truncated_removed", 0))
    bf_type = opts.effective_bf_type()
    ci_w = opts.inference_ci_width
    ci_pct = int(round(ci_w * 100))
    ci_over = f"{ci_pct}% CI"
    sdr = opts.inference_sdr
    short = opts.inference_shorten_prior_name
    is_trunc = analysis == "truncated" or (trunc1 is not None and trunc2 is not None)

    # ── 1. Summary Section (Model Summary + Averaged + Conditional + Overview) ──
    summary_rep = jasp.Report()

    # 1a. Model Summary (Components table)
    comp_defs: list[tuple[str, str]] = [
        ("Effect", "Effect"),
        ("Heterogeneity", "Unequal variances"),
    ]
    if analysis == "robust":
        comp_defs.append(("Outliers", "Outliers"))

    comp_rows: list[dict[str, Any]] = []
    for eng_name, disp_name in comp_defs:
        if eng_name in comp_by_name:
            c = comp_by_name[eng_name]
            bf_val = jg.bf_display_value(
                float(c["bf_incl"]),
                bf_type,
                log_bf10=float(c["log_bf_incl"]),
                allow_nan=True,
            )
            comp_rows.append(
                {
                    "terms": disp_name,
                    "models": f"{int(c['n_models'])}/{n_models}",
                    "priorProb": float(c["prior_prob"]),
                    "postProb": float(c["post_prob"]),
                    "BF": bf_val,
                }
            )
        else:
            # All models in ensemble are null for this component
            comp_rows.append(
                {
                    "terms": disp_name,
                    "models": f"0/{n_models}",
                    "priorProb": 0.0,
                    "postProb": 0.0,
                    "BF": None,
                }
            )

    summary_fns: list[jasp.Footnote] = []
    for w_idx, wtxt in enumerate(prior_warnings):
        summary_fns.append(jasp.Footnote(id=f"{id_prefix}fn_pw_{w_idx}", text=f"Warning: {wtxt}"))
    if n_removed > 0:
        summary_fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_na_removed",
                text=f"{n_removed} observation(s) were removed due to missing or non-finite values.",
            )
        )
    if n_trunc_removed > 0:
        summary_fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_trunc_removed",
                text=f"{n_trunc_removed} observation(s) were truncated.",
            )
        )

    # Convergence diagnostics warnings
    failed_models = [i + 1 for i, m in enumerate(models_res) if not m["converged"]]
    high_rhat = [i + 1 for i, m in enumerate(models_res) if math.isfinite(m["rhat_max"]) and m["rhat_max"] > opts.max_rhat]
    low_ess = [i + 1 for i, m in enumerate(models_res) if math.isfinite(m["ess_min"]) and m["ess_min"] < opts.min_ess]
    total_div = sum(int(m["divergences"]) for m in models_res)
    high_re2 = [i + 1 for i, m in enumerate(models_res) if math.isfinite(m["re2"]) and m["re2"] > opts.max_bridge_re2]

    if failed_models:
        summary_fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_conv_fail",
                text=f"Warning: {len(failed_models)} model(s) failed to converge ({', '.join(map(str, failed_models))}).",
            )
        )
    if high_rhat:
        summary_fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_rhat",
                text=f"Warning: Maximum R-hat exceeded {opts.max_rhat:.2f} in model(s) {', '.join(map(str, high_rhat))}.",
            )
        )
    if low_ess:
        summary_fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_ess",
                text=f"Warning: Minimum ESS was below {int(opts.min_ess)} in model(s) {', '.join(map(str, low_ess))}.",
            )
        )
    if total_div > 0:
        summary_fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_div",
                text=f"Warning: {total_div} divergent HMC transition(s) occurred across the ensemble.",
            )
        )
    if high_re2:
        summary_fns.append(
            jasp.Footnote(
                id=f"{id_prefix}fn_re2",
                text=f"Warning: Bridge sampling relative MSE (RE²) exceeded {opts.max_bridge_re2:.3g} in model(s) {', '.join(map(str, high_re2))}.",
            )
        )

    summary_rep.table(
        f"{id_prefix}model_summary",
        "Model Summary",
        columns=[
            jasp.TableColumn(key="terms", label="", type="string"),
            jasp.TableColumn(key="models", label="Models", type="string"),
            jasp.TableColumn(key="priorProb", label="P(M)", type="number"),
            jasp.TableColumn(key="postProb", label="P(M|data)", type="number"),
            jasp.TableColumn(key="BF", label=_bf_column_title(bf_type, "inclusion"), type="number"),
        ],
        rows=comp_rows,
        footnotes=summary_fns,
    )

    # 1b. Model-Averaged Estimates (computed directly from cached draws for arbitrary CI width!)
    coef_cols = [
        jasp.TableColumn(key="terms", label="", type="string"),
        jasp.TableColumn(key="mean", label="Mean", type="number"),
        jasp.TableColumn(key="median", label="Median", type="number"),
        jasp.TableColumn(key="lowerCI", label="Lower", overtitle=ci_over, type="number"),
        jasp.TableColumn(key="upperCI", label="Upper", overtitle=ci_over, type="number"),
    ]
    avg_draws = ens["averaged_draws"]
    params_to_report = ["delta", "rho", "nu"] if analysis == "robust" else ["delta", "rho"]

    avg_rows: list[dict[str, Any]] = []
    for p in params_to_report:
        s = summarize_draws(
            avg_draws[p],
            ci_w,
            allow_inf=(p == "nu"),
            transform_sdr=(p == "rho" and sdr),
        )
        avg_rows.append(
            {
                "terms": _coef_label(p, sdr=sdr),
                "mean": s["mean"],
                "median": s["median"],
                "lowerCI": s["ci_lower"],
                "upperCI": s["ci_upper"],
            }
        )

    summary_rep.table(
        f"{id_prefix}averaged_estimates",
        "Model Averaged Estimates",
        columns=coef_cols,
        rows=avg_rows,
        footnotes=_direction_footnotes(
            f"{id_prefix}avg_",
            group_levels,
            has_delta=True,
            has_rho=True,
            sdr=sdr,
            n_truncated_removed=n_trunc_removed,
        ),
    )

    # 1c. Conditional Estimates
    if opts.inference_conditional:
        cond_draws = ens["conditional_draws"]
        cond_rows: list[dict[str, Any]] = []
        has_cond_delta = False
        has_cond_rho = False
        for p in params_to_report:
            cd = cond_draws.get(p)
            if cd is None or len(cd) == 0:
                continue
            if p == "delta":
                has_cond_delta = True
            if p == "rho":
                has_cond_rho = True
            s = summarize_draws(
                cd,
                ci_w,
                allow_inf=(p == "nu"),
                transform_sdr=(p == "rho" and sdr),
            )
            cond_rows.append(
                {
                    "terms": _coef_label(p, sdr=sdr),
                    "mean": s["mean"],
                    "median": s["median"],
                    "lowerCI": s["ci_lower"],
                    "upperCI": s["ci_upper"],
                }
            )
        summary_rep.table(
            f"{id_prefix}conditional_estimates",
            "Conditional Estimates",
            columns=coef_cols,
            rows=cond_rows,
            footnotes=_direction_footnotes(
                f"{id_prefix}cond_",
                group_levels,
                has_delta=has_cond_delta,
                has_rho=has_cond_rho,
                sdr=sdr,
                n_truncated_removed=n_trunc_removed,
            ),
        )

    # 1d. Models Overview Table
    if opts.inference_models_overview:
        order_mode = opts.inference_models_overview_order
        bf_comp = opts.inference_models_overview_bf

        indices = list(range(n_models))
        if order_mode == "marginalLikelihood":
            indices.sort(key=lambda i: float(models_res[i]["log_ml"]), reverse=True)
        elif order_mode == "posteriorProbability":
            indices.sort(key=lambda i: float(models_res[i]["post_prob"]), reverse=True)

        max_lml = max((float(models_res[i]["log_ml"]) for i in indices if math.isfinite(models_res[i]["log_ml"])), default=0.0)
        ov_cols = [
            jasp.TableColumn(key="number", label="#", type="int"),
            jasp.TableColumn(key="distribution", label="Distribution", type="string"),
            jasp.TableColumn(key="priorEffect", label="Effect", overtitle="Prior Distribution", type="string"),
            jasp.TableColumn(key="priorHeterogeneity", label="Unequal variances", overtitle="Prior Distribution", type="string"),
        ]
        if analysis == "robust":
            ov_cols.append(
                jasp.TableColumn(key="priorOutliers", label="Outliers", overtitle="Prior Distribution", type="string")
            )
        ov_cols.extend(
            [
                jasp.TableColumn(key="priorProb", label="P(M)", type="number"),
                jasp.TableColumn(key="postProb", label="P(M|data)", type="number"),
                jasp.TableColumn(key="marglik", label="log(MargLik)", type="number"),
                jasp.TableColumn(key="BF", label=_bf_column_title(bf_type, bf_comp), type="number"),
                jasp.TableColumn(key="rHat", label="max(R-hat)", type="number"),
                jasp.TableColumn(key="ess", label="min(ESS)", type="int"),
                jasp.TableColumn(key="re2", label="Bridge RE²", type="number"),
            ]
        )

        ov_rows: list[dict[str, Any]] = []
        for pos, idx in enumerate(indices):
            mr = models_res[idx]
            mm = meta_models[idx]
            lml = float(mr["log_ml"])
            if bf_comp == "best":
                log_bf = lml - max_lml
                bf_val = jg.bf_display_value(math.nan, bf_type, log_bf10=log_bf, allow_nan=True)
            elif bf_comp == "previous":
                if pos == 0:
                    log_bf = 0.0
                else:
                    prev_lml = float(models_res[indices[pos - 1]]["log_ml"])
                    log_bf = lml - prev_lml
                bf_val = jg.bf_display_value(math.nan, bf_type, log_bf10=log_bf, allow_nan=True)
            else:
                bf_val = jg.bf_display_value(
                    float(mr["bf_m"]),
                    bf_type,
                    log_bf10=float(mr["log_bf_m"]),
                    allow_nan=True,
                )

            dist_lbl = f"truncated {mr['likelihood']}" if is_trunc else str(mr["likelihood"])
            row = {
                "number": int(mm["number"]),
                "distribution": dist_lbl,
                "priorEffect": format_prior_label(mm["prior_delta"], short=short),
                "priorHeterogeneity": format_prior_label(mm["prior_rho"], short=short),
                "priorProb": float(mr["prior_prob"]),
                "postProb": float(mr["post_prob"]),
                "marglik": lml,
                "BF": bf_val,
                "rHat": float(mr["rhat_max"]),
                "ess": int(round(mr["ess_min"])) if math.isfinite(mr["ess_min"]) else None,
                "re2": float(mr["re2"]),
            }
            if analysis == "robust":
                row["priorOutliers"] = format_prior_label(mm["prior_nu"], short=short)
            ov_rows.append(row)

        summary_rep.table(
            f"{id_prefix}models_overview",
            "Models Overview",
            columns=ov_cols,
            rows=ov_rows,
        )

    target_report.section(f"{id_prefix}summary", "Summary", summary_rep.to_document().nodes)

    # Helper to lazily fetch cached per-model chains only when needed
    _model_chains_cache: dict[int, dict[str, Any]] = {}

    def _get_model_chains(m_idx: int) -> dict[str, Any]:
        if m_idx not in _model_chains_cache:
            _model_chains_cache[m_idx] = fit_robtt_model_chains_step(
                x1,
                x2,
                trunc1,
                trunc2,
                summary_stats,
                engine_models[m_idx],
                m_idx,
                opts.mcmc_chains,
                opts.mcmc_adaptation,
                opts.mcmc_samples,
                opts.mcmc_thin,
                seed,
                opts.bridge_method,
                opts.adapt_delta,
                opts.max_treedepth,
            )
        return _model_chains_cache[m_idx]

    # ── 2. Individual Models Summary Section (+ Forest Plots!) ────────────────
    if opts.inference_individual_models:
        indiv_rep = jasp.Report()
        if opts.inference_individual_single:
            m_num = opts.inference_individual_single_num
            if m_num < 1 or m_num > n_models:
                indiv_rep.callout(
                    f"{id_prefix}indiv_model_oob",
                    f"Model {m_num} does not exist. Select one of the models between 1 and {n_models}.",
                    level="error",
                    title=f"Model {m_num}",
                )
                selected_indices: list[int] = []
            else:
                selected_indices = [m_num - 1]
        else:
            selected_indices = list(range(n_models))

        need_custom_ci = abs(ci_w - 0.95) > 1e-6

        # Forest plot data collectors (across displayed models + Model-Averaged)
        forest_rows_by_param: dict[str, list[dict[str, Any]]] = {p: [] for p in params_to_report}

        for m_idx in selected_indices:
            mr = models_res[m_idx]
            mm = meta_models[m_idx]
            m_num = int(mm["number"])
            m_rep = jasp.Report()

            # Priors table
            p_cols = [
                jasp.TableColumn(key="priorDelta", label="Effect", type="string"),
                jasp.TableColumn(key="priorRho", label="Unequal variances", type="string"),
            ]
            p_row: dict[str, Any] = {
                "priorDelta": format_prior_label(mm["prior_delta"], short=short),
                "priorRho": format_prior_label(mm["prior_rho"], short=short),
            }
            if analysis == "robust":
                p_cols.append(jasp.TableColumn(key="priorNu", label="Outliers", type="string"))
                p_row["priorNu"] = format_prior_label(mm["prior_nu"], short=short)
            m_rep.table(f"{id_prefix}model_{m_num}_priors", "Priors", columns=p_cols, rows=[p_row])

            # Information table
            dist_lbl = f"truncated {mr['likelihood']}" if is_trunc else str(mr["likelihood"])
            m_bf = jg.bf_display_value(
                float(mr["bf_m"]), bf_type, log_bf10=float(mr["log_bf_m"]), allow_nan=True
            )
            m_rep.table(
                f"{id_prefix}model_{m_num}_info",
                "Information",
                columns=[
                    jasp.TableColumn(key="distribution", label="Distribution", type="string"),
                    jasp.TableColumn(key="priorProb", label="P(M)", type="number"),
                    jasp.TableColumn(key="postProb", label="P(M|data)", type="number"),
                    jasp.TableColumn(key="marglik", label="log(MargLik)", type="number"),
                    jasp.TableColumn(key="BF", label=_bf_column_title(bf_type, "inclusion"), type="number"),
                    jasp.TableColumn(key="re2", label="Bridge RE²", type="number"),
                ],
                rows=[
                    {
                        "distribution": dist_lbl,
                        "priorProb": float(mr["prior_prob"]),
                        "postProb": float(mr["post_prob"]),
                        "marglik": float(mr["log_ml"]),
                        "BF": m_bf,
                        "re2": float(mr["re2"]),
                    }
                ],
            )

            # Model Estimates table
            ps_map = {p["name"]: p for p in mr["param_summaries"]}
            est_cols = [
                jasp.TableColumn(key="terms", label="", type="string"),
                jasp.TableColumn(key="mean", label="Mean", type="number"),
                jasp.TableColumn(key="median", label="Median", type="number"),
                jasp.TableColumn(key="lowerCI", label="Lower", overtitle=ci_over, type="number"),
                jasp.TableColumn(key="upperCI", label="Upper", overtitle=ci_over, type="number"),
                jasp.TableColumn(key="ess", label="ESS", type="int"),
                jasp.TableColumn(key="rHat", label="R-hat", type="number"),
            ]
            est_rows: list[dict[str, Any]] = []
            chains_data = _get_model_chains(m_idx) if (need_custom_ci and any(p in ps_map for p in params_to_report)) else None

            for p in params_to_report:
                if p not in ps_map:
                    continue
                ps = ps_map[p]
                if chains_data is not None and chains_data["error"] is None and p in chains_data["draws"]:
                    summ = summarize_draws(
                        chains_data["draws"][p],
                        ci_w,
                        allow_inf=(p == "nu"),
                        transform_sdr=(p == "rho" and sdr),
                    )
                    mean_v = None if (p == "rho" and sdr) else summ["mean"]
                    med_v = summ["median"]
                    lo_v = summ["ci_lower"]
                    hi_v = summ["ci_upper"]
                else:
                    if p == "rho" and sdr:
                        # Exact monotone transform matching robttcommon.R (mean is blank on individual SDR row)
                        mean_v = None
                        med_v = float(rho_to_sdr(ps["median"]))
                        lo_v = float(rho_to_sdr(ps["ci_lower"]))
                        hi_v = float(rho_to_sdr(ps["ci_upper"]))
                    else:
                        mean_v = float(ps["mean"])
                        med_v = float(ps["median"])
                        lo_v = float(ps["ci_lower"])
                        hi_v = float(ps["ci_upper"])

                est_rows.append(
                    {
                        "terms": _coef_label(p, sdr=sdr),
                        "mean": mean_v,
                        "median": med_v,
                        "lowerCI": lo_v,
                        "upperCI": hi_v,
                        "ess": int(round(ps["ess_bulk"])) if math.isfinite(ps["ess_bulk"]) else None,
                        "rHat": float(ps["rhat"]),
                    }
                )
                if math.isfinite(med_v) and math.isfinite(lo_v) and math.isfinite(hi_v):
                    forest_rows_by_param[p].append(
                        {
                            "label": f"Model {m_num}",
                            "estimate": med_v,
                            "ci_lo": lo_v,
                            "ci_hi": hi_v,
                            "post_prob": float(mr["post_prob"]),
                            "kind": "Individual Model",
                        }
                    )

            m_rep.table(
                f"{id_prefix}model_{m_num}_estimates",
                "Model Estimates",
                columns=est_cols,
                rows=est_rows,
                footnotes=[
                    jasp.Footnote(
                        id=f"{id_prefix}fn_m{m_num}_fixed",
                        text="This model fixes all focal parameters (δ, ρ, ν) to point null values.",
                    )
                ]
                if not est_rows
                else [],
            )
            indiv_rep.section(f"{id_prefix}model_{m_num}", f"Model {m_num}", m_rep.to_document().nodes)

        # Emit Individual Models Forest Plot(s) when >= 1 active models were displayed
        if not opts.inference_individual_single:
            for p in params_to_report:
                frows = list(forest_rows_by_param[p])
                if not frows:
                    continue
                # Append Model-Averaged estimate at bottom if finite
                avg_s = summarize_draws(
                    avg_draws[p],
                    ci_w,
                    allow_inf=(p == "nu"),
                    transform_sdr=(p == "rho" and sdr),
                )
                if (
                    math.isfinite(avg_s["median"])
                    and math.isfinite(avg_s["ci_lower"])
                    and math.isfinite(avg_s["ci_upper"])
                ):
                    frows.append(
                        {
                            "label": "Model-Averaged",
                            "estimate": avg_s["median"],
                            "ci_lo": avg_s["ci_lower"],
                            "ci_hi": avg_s["ci_upper"],
                            "post_prob": 1.0,
                            "kind": "Model-Averaged",
                        }
                    )
                ref_val = 0.0 if p == "delta" else (1.0 if (p == "rho" and sdr) else (0.5 if p == "rho" else 2.0))
                fchart = individual_models_forest_plot(
                    frows,
                    parameter_label=_coef_label(p, sdr=sdr),
                    reference_value=ref_val,
                    ci_width=ci_w,
                    width=max(420, int(opts.plot_width)),
                )
                indiv_rep.plot(
                    f"{id_prefix}individual_forest_{p}",
                    f"Individual Models — {_coef_label(p, sdr=sdr)}",
                    fchart,
                    width=max(420, int(opts.plot_width)),
                    height=max(200, min(560, 38 * len(frows) + 64)),
                )

        target_report.section(
            f"{id_prefix}individual_models",
            "Individual Models Summary",
            indiv_rep.to_document().nodes,
        )

    # ── 3. Posterior Distribution Plots Section ──────────────────────────────
    plot_flags: list[tuple[str, str, bool]] = [
        ("delta", "Effect Size Estimate", opts.plots_pooled_effect),
        (
            "rho",
            "Heterogeneity Estimate (Standard Deviation Ratio)"
            if sdr
            else "Heterogeneity Estimate (Precision Allocation)",
            opts.plots_pooled_heterogeneity,
        ),
    ]
    if analysis == "robust":
        plot_flags.append(("nu", "Outliers Estimate (Degrees of Freedom)", opts.plots_pooled_outliers))

    if any(flag for _, _, flag in plot_flags):
        is_cond_plot = opts.plots_pooled_type.strip().lower() == "conditional"
        prefix_lbl = "Conditional" if is_cond_plot else "Model Averaged"
        post_rep = jasp.Report()
        for par, par_title, enabled in plot_flags:
            if not enabled:
                continue
            p_draws = ens["conditional_draws"].get(par) if is_cond_plot else ens["averaged_draws"].get(par)
            if p_draws is None or len(p_draws) == 0:
                post_rep.callout(
                    f"{id_prefix}posterior_plot_empty_{par}",
                    f"The ensemble does not contain any conditional posterior samples for {par}.",
                    level="warning",
                    title=f"{prefix_lbl} {par_title}",
                )
                continue
            chart = posterior_and_prior_plot(
                p_draws,
                meta_models,
                models_res,
                parameter=par,
                conditional=is_cond_plot,
                show_prior=opts.plots_pooled_prior,
                transform_rho=sdr,
                ci_width=ci_w,
                width=max(460, int(opts.plot_width)),
                height=max(300, int(opts.plot_height)),
            )
            post_rep.plot(
                f"{id_prefix}posterior_plot_{par}",
                f"{prefix_lbl} {par_title}",
                chart,
                width=max(460, int(opts.plot_width)),
                height=max(300, int(opts.plot_height)),
            )
        target_report.section(
            f"{id_prefix}posterior_plots",
            "Posterior Distribution Plots",
            post_rep.to_document().nodes,
        )

    # ── 4. MCMC Diagnostics Section ──────────────────────────────────────────
    diag_params: list[str] = []
    if opts.mcmc_diag_plot_effect:
        diag_params.append("delta")
    if opts.mcmc_diag_plot_heterogeneity:
        diag_params.append("rho")
    if analysis == "robust" and opts.mcmc_diag_plot_outliers:
        diag_params.append("nu")

    any_diag_type = opts.mcmc_diag_type_trace or opts.mcmc_diag_type_acf or opts.mcmc_diag_type_density
    any_diag_plot_opt = bool(diag_params) or any_diag_type

    if opts.mcmc_diag_overview_table or any_diag_plot_opt:
        diag_rep = jasp.Report()

        # 4a. Overview table
        if opts.mcmc_diag_overview_table:
            d_cols = [
                jasp.TableColumn(key="number", label="#", type="int"),
                jasp.TableColumn(key="distribution", label="Distribution", type="string"),
                jasp.TableColumn(key="priorEffect", label="Effect", overtitle="Prior Distribution", type="string"),
                jasp.TableColumn(key="priorHeterogeneity", label="Unequal variances", overtitle="Prior Distribution", type="string"),
            ]
            if analysis == "robust":
                d_cols.append(
                    jasp.TableColumn(key="priorOutliers", label="Outliers", overtitle="Prior Distribution", type="string")
                )
            d_cols.extend(
                [
                    jasp.TableColumn(key="ess", label="min(ESS)", type="int"),
                    jasp.TableColumn(key="rHat", label="max(R-hat)", type="number"),
                    jasp.TableColumn(key="divergences", label="Divergences", type="int"),
                    jasp.TableColumn(key="re2", label="Bridge RE²", type="number"),
                ]
            )
            d_rows: list[dict[str, Any]] = []
            for mr, mm in zip(models_res, meta_models):
                dist_lbl = f"truncated {mr['likelihood']}" if is_trunc else str(mr["likelihood"])
                row = {
                    "number": int(mm["number"]),
                    "distribution": dist_lbl,
                    "priorEffect": format_prior_label(mm["prior_delta"], short=short),
                    "priorHeterogeneity": format_prior_label(mm["prior_rho"], short=short),
                    "ess": int(round(mr["ess_min"])) if math.isfinite(mr["ess_min"]) else None,
                    "rHat": float(mr["rhat_max"]),
                    "divergences": int(mr["divergences"]),
                    "re2": float(mr["re2"]),
                }
                if analysis == "robust":
                    row["priorOutliers"] = format_prior_label(mm["prior_nu"], short=short)
                d_rows.append(row)
            diag_rep.table(f"{id_prefix}diagnostics_overview", "Models Diagnostics Overview", columns=d_cols, rows=d_rows)

        # 4b. Diagnostic plots
        if any_diag_plot_opt:
            if not (diag_params and any_diag_type):
                diag_rep.callout(
                    f"{id_prefix}diagnostics_wait",
                    "MCMC Diagnostics plots are created once both the plotted parameter ('Plot') and the plot type ('Type') options are selected.",
                    level="info",
                    title="MCMC Diagnostics Plots",
                )
            else:
                if opts.mcmc_diag_single_model:
                    dm_num = opts.mcmc_diag_single_model_num
                    if dm_num < 1 or dm_num > n_models:
                        diag_rep.callout(
                            f"{id_prefix}diag_model_oob",
                            f"Model {dm_num} does not exist. Select one of the models between 1 and {n_models}.",
                            level="error",
                            title=f"Model {dm_num}",
                        )
                        diag_indices: list[int] = []
                    else:
                        diag_indices = [dm_num - 1]
                else:
                    diag_indices = list(range(n_models))

                for m_idx in diag_indices:
                    mr = models_res[m_idx]
                    mm = meta_models[m_idx]
                    m_num = int(mm["number"])
                    active_names = {p["name"] for p in mr["param_summaries"]}
                    active_requested = [p for p in diag_params if p in active_names]

                    if not active_requested:
                        if opts.mcmc_diag_single_model:
                            diag_rep.callout(
                                f"{id_prefix}diag_m{m_num}_nopars",
                                f"Model {m_num} does not contain any of the selected parameters.",
                                level="warning",
                                title=f"Model {m_num}",
                            )
                        continue

                    cd = _get_model_chains(m_idx)
                    if cd["error"] is not None:
                        diag_rep.callout(
                            f"{id_prefix}diag_m{m_num}_err",
                            str(cd["error"]),
                            level="error",
                            title=f"Model {m_num} Diagnostics",
                        )
                        continue

                    n_ch = int(cd["chains"])
                    d_pc = int(cd["draws_per_chain"])
                    m_diag_rep = jasp.Report()

                    for par in active_requested:
                        flat = np.asarray(cd["draws"][par], dtype=np.float64)
                        if flat.size != n_ch * d_pc or n_ch < 1 or d_pc < 2:
                            continue
                        chains_2d = flat.reshape((n_ch, d_pc))
                        if par == "rho" and sdr:
                            chains_plot = np.asarray(rho_to_logsdr(chains_2d), dtype=np.float64)
                            par_lbl = parameter_axis_label("rho", transform_rho=True)
                            lb, ub = None, None
                        elif par == "rho":
                            chains_plot = chains_2d
                            par_lbl = parameter_axis_label("rho", transform_rho=False)
                            lb, ub = 0.0, 1.0
                        elif par == "nu":
                            chains_plot = chains_2d
                            par_lbl = parameter_axis_label("nu")
                            lb, ub = 2.0, None
                        else:
                            chains_plot = chains_2d
                            par_lbl = parameter_axis_label("delta")
                            lb, ub = None, None

                        par_rep = jasp.Report()
                        pw = max(400, int(opts.plot_width))
                        ph = max(260, int(round(pw * 0.65)))
                        if opts.mcmc_diag_type_trace:
                            par_rep.plot(
                                f"{id_prefix}diag_m{m_num}_{par}_trace",
                                "Trace plots",
                                mcmc_trace_plot(chains_plot, parameter_label=par_lbl, width=pw, height=ph),
                                width=pw,
                                height=ph,
                            )
                        if opts.mcmc_diag_type_acf:
                            par_rep.plot(
                                f"{id_prefix}diag_m{m_num}_{par}_acf",
                                "Average autocorrelations",
                                mcmc_acf_plot(chains_plot, parameter_label=par_lbl, max_lag=30, width=pw, height=ph),
                                width=pw,
                                height=ph,
                            )
                        if opts.mcmc_diag_type_density:
                            par_rep.plot(
                                f"{id_prefix}diag_m{m_num}_{par}_density",
                                "Posterior samples densities",
                                mcmc_chain_density_plot(
                                    chains_plot,
                                    parameter_label=par_lbl,
                                    lower_bound=lb,
                                    upper_bound=ub,
                                    width=pw,
                                    height=ph,
                                ),
                                width=pw,
                                height=ph,
                            )
                        par_nodes = par_rep.to_document().nodes
                        if par_nodes:
                            sec_title = {
                                "delta": "Effect",
                                "rho": "Heterogeneity (Standard Deviation Ratio)" if sdr else "Heterogeneity (Precision Allocation)",
                                "nu": "Outliers (Degrees of Freedom)",
                            }[par]
                            m_diag_rep.section(f"{id_prefix}diag_m{m_num}_{par}", sec_title, par_nodes)

                    m_nodes = m_diag_rep.to_document().nodes
                    if m_nodes:
                        diag_rep.section(f"{id_prefix}diag_m{m_num}", f"Model {m_num}", m_nodes)

        target_report.section(f"{id_prefix}diagnostics", "Diagnostics", diag_rep.to_document().nodes)


# ── Shared Entry Dispatcher for All 3 Analyses ───────────────────────────────


def _run_robtt_common(
    data: jasp.Dataset,
    opts: _BaseRobttOptions,
    analysis: AnalysisKind,
) -> jasp.Report:
    report = jasp.Report()

    # 1. Build and validate the model grid from priors
    try:
        engine_models, meta_models, prior_warnings = build_ensemble_model_grid(
            analysis=analysis,
            effect_alt=opts.models_effect,
            effect_null=opts.models_effect_null,
            hetero_alt=opts.models_unequal_variances,
            hetero_null=opts.models_unequal_variances_null,
            outliers_alt=opts.models_outliers if analysis == "robust" else [],
            outliers_null=opts.models_outliers_null if analysis == "robust" else [],
            common_mean=opts.model_common_mean if analysis == "truncated" else [],
            common_variance=opts.model_common_variance if analysis == "truncated" else [],
            likelihood_override=opts.likelihood_override,
        )
    except ValueError as exc:
        report.callout("priors_error", str(exc), level="error", title="Model Specification")
        return report

    # 2. Prior distribution plots (available even before variables are assigned)
    if opts.prior_distribution_plot:
        _emit_prior_plots(report, opts, analysis)

    # 3. Check summary-statistics mode vs raw-data mode
    if opts.has_summary_stats():
        # Validate summary statistics
        m1, m2 = float(opts.mean1), float(opts.mean2)  # type: ignore[arg-type]
        s1, s2 = float(opts.sd1), float(opts.sd2)  # type: ignore[arg-type]
        n1, n2 = int(opts.n1), int(opts.n2)  # type: ignore[arg-type]
        if not (math.isfinite(m1) and math.isfinite(m2) and math.isfinite(s1) and math.isfinite(s2)):
            report.callout("summary_stats_err", "Summary statistics must be finite real numbers.", level="error", title="Input Error")
            return report
        if s1 <= 0.0 or s2 <= 0.0 or n1 < 2 or n2 < 2:
            report.callout(
                "summary_stats_err",
                "Summary statistics require sd1 > 0, sd2 > 0, n1 >= 2, and n2 >= 2.",
                level="error",
                title="Input Error",
            )
            return report
        # Group 1 = Sample 1 -> x2; Group 2 = Sample 2 -> x1 (matching JASP sign convention!)
        ss_dict = {
            "mean1": m2,
            "mean2": m1,
            "sd1": s2,
            "sd2": s1,
            "n1": n2,
            "n2": n1,
        }
        trunc1 = trunc2 = None
        if analysis == "truncated":
            if opts.truncation == "truncationStandardDeviation":
                report.callout(
                    "trunc_ss_err",
                    "Standard-deviation truncation is not supported for summary statistics input; use explicit bounds instead.",
                    level="error",
                    title="Truncation Error",
                )
                return report
            try:
                trunc1, trunc2 = compute_truncation_bounds(
                    np.array([]),
                    np.array([]),
                    truncation_mode="truncationBounds",
                    sd_grouping=opts.truncation_sd_grouping,
                    sd_sample1=opts.truncation_sd_sample1,
                    sd_sample2=opts.truncation_sd_sample2,
                    sd_both=opts.truncation_sd_both,
                    bounds_grouping=opts.truncation_bounds_grouping,
                    b_s1_lo=opts.truncation_bounds_s1_lo,
                    b_s1_hi=opts.truncation_bounds_s1_hi,
                    b_s2_lo=opts.truncation_bounds_s2_lo,
                    b_s2_hi=opts.truncation_bounds_s2_hi,
                    b_both_lo=opts.truncation_bounds_both_lo,
                    b_both_hi=opts.truncation_bounds_both_hi,
                )
            except ValueError as exc:
                report.callout("trunc_bounds_err", str(exc), level="error", title="Truncation Error")
                return report

        _emit_single_variable_results(
            report,
            analysis=analysis,
            opts=opts,
            engine_models=engine_models,
            meta_models=meta_models,
            prior_warnings=prior_warnings,
            x1=None,
            x2=None,
            trunc1=trunc1,
            trunc2=trunc2,
            summary_stats=ss_dict,
            group_levels=(opts.group1_label, opts.group2_label),
            n_removed=0,
        )
        return report

    # 4. Raw-data mode: if dependent or group not yet assigned, emit Model Preview
    if not opts.dependent or not opts.group:
        _emit_model_preview(report, opts, analysis, meta_models)
        return report

    # 5. Loop OUTSIDE `@jasp.step` over dependent variables (supports both single QML var and programmatic multi-var!)
    multi_dep = len(opts.dependent) > 1
    for dep_idx, dep_col in enumerate(opts.dependent):
        jasp.check_cancelled()
        dep_disp = data.display_name(dep_col)
        id_prefix = f"{jasp.slug_node_id(f'v{dep_idx}_{dep_disp}')}_" if multi_dep else ""
        sub_report = jasp.Report() if multi_dep else report

        sub = data.select([dep_col, opts.group])
        prep = prepare_robtt_data_step(sub, dep_col, opts.group)
        if prep["error"] is not None:
            sub_report.callout(
                f"{id_prefix}data_err",
                str(prep["error"]),
                level="error",
                title=dep_disp if multi_dep else "Data Validation",
            )
            if multi_dep:
                report.section(jasp.slug_node_id(f"var_{dep_idx}_{dep_disp}"), dep_disp, sub_report.to_document().nodes)
            continue

        vals_grp1 = prep["vals_grp1"]
        vals_grp2 = prep["vals_grp2"]
        grp_levels = (str(prep["group_levels"][0]), str(prep["group_levels"][1]))
        n_removed = int(prep["n_removed"])

        # Compute truncation bounds if TruncatedBayesianModelAveragedTTest
        trunc1 = trunc2 = None
        if analysis == "truncated":
            try:
                trunc1, trunc2 = compute_truncation_bounds(
                    np.asarray(vals_grp1, dtype=np.float64),
                    np.asarray(vals_grp2, dtype=np.float64),
                    truncation_mode=opts.truncation,
                    sd_grouping=opts.truncation_sd_grouping,
                    sd_sample1=opts.truncation_sd_sample1,
                    sd_sample2=opts.truncation_sd_sample2,
                    sd_both=opts.truncation_sd_both,
                    bounds_grouping=opts.truncation_bounds_grouping,
                    b_s1_lo=opts.truncation_bounds_s1_lo,
                    b_s1_hi=opts.truncation_bounds_s1_hi,
                    b_s2_lo=opts.truncation_bounds_s2_lo,
                    b_s2_hi=opts.truncation_bounds_s2_hi,
                    b_both_lo=opts.truncation_bounds_both_lo,
                    b_both_hi=opts.truncation_bounds_both_hi,
                )
            except ValueError as exc:
                sub_report.callout(f"{id_prefix}trunc_err", str(exc), level="error", title="Truncation Error")
                if multi_dep:
                    report.section(jasp.slug_node_id(f"var_{dep_idx}_{dep_disp}"), dep_disp, sub_report.to_document().nodes)
                continue

        # JASP sign convention: Group 1 = vals_grp1 -> x2; Group 2 = vals_grp2 -> x1
        _emit_single_variable_results(
            sub_report,
            analysis=analysis,
            opts=opts,
            engine_models=engine_models,
            meta_models=meta_models,
            prior_warnings=prior_warnings,
            x1=vals_grp2,
            x2=vals_grp1,
            trunc1=trunc1,
            trunc2=trunc2,
            summary_stats=None,
            group_levels=grp_levels,
            n_removed=n_removed,
            id_prefix=id_prefix,
        )

        if multi_dep:
            report.section(jasp.slug_node_id(f"var_{dep_idx}_{dep_disp}"), dep_disp, sub_report.to_document().nodes)

    return report


# ── Registered `@jasp.analysis` Entrypoints ──────────────────────────────────


@jasp.analysis("BayesianModelAveragedTTest")
def bayesian_model_averaged_ttest(
    data: jasp.Dataset,
    opts: BayesianModelAveragedTTestOptions,
) -> jasp.Report:
    """Bayesian Model-Averaged T-Test (Normal equal vs. unequal variance ensemble)."""
    return _run_robtt_common(data, opts, "averaged")


@jasp.analysis("RobustBayesianModelAveragedTTest")
def robust_bayesian_model_averaged_ttest(
    data: jasp.Dataset,
    opts: RobustBayesianModelAveragedTTestOptions,
) -> jasp.Report:
    """Robust Bayesian Model-Averaged T-Test (Normal + Student-t ensemble for effect, variance heterogeneity, and outliers)."""
    return _run_robtt_common(data, opts, "robust")


@jasp.analysis("TruncatedBayesianModelAveragedTTest")
def truncated_bayesian_model_averaged_ttest(
    data: jasp.Dataset,
    opts: TruncatedBayesianModelAveragedTTestOptions,
) -> jasp.Report:
    """Truncated Bayesian Model-Averaged T-Test (truncated Normal ensemble with SD or explicit bounds)."""
    return _run_robtt_common(data, opts, "truncated")
