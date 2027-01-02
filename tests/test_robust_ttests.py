"""Comprehensive 4-layer verification suite for standalone `jaspRobustTTestsNeo` (`jasp_robust_ttests`).

Covers:
- Layer 0: Manifest, Description.qml, verbatim upstream QML <-> Pydantic contract (`check_qml_options=True`),
           and full 58-option coverage across all 3 main QMLs and 6 common QMLs.
- Layer 1: Exact numerical parity tests against `classic_robust_ttests_oracle.json`:
           - Equal-variance Normal BMA t-test matches exact JZS `BayesFactor::ttestBF` / `jaspbayes_rs.ttest_bf`
             to `< 1%` on BFs and posterior mean/SD/median/CrI (both two-sided and custom truncated one-sided Cauchy!).
           - Robust BMA t-test detects heavy-tailed outliers (`BF_outliers >> 10`) while recovering effect size.
           - Unequal-variance data yields `BF_heterogeneity >> 10` and recovers SDR > 1 matching Group 1 / Group 2 sign.
           - Truncated BMA t-test removes out-of-bounds observations (`n_truncated_removed == 2`) and recovers
             the true effect size without truncation bias (both `truncationBounds` and `truncationStandardDeviation`,
             `perSample` and `acrossSamples`).
           - Summary-statistics input matches raw-data input.
           - Non-alphabetical `pl.Enum` factor level ordering preserved accurately.
- Layer 2: `@jasp.step(cache="auto")` warm CAS hit assertions (`LocalDiskCas`, `cas_threshold_ms=0`)
           confirming toggling `BF10`<->`BF01`<->`LogBF10`, CI width, conditional estimates, models overview,
           individual models table, prior plots, posterior plots, and diagnostics overview table triggers 0 refits.
- Layer 3: D11 `_end` encoded dataset (`make_encoded_dataset` with Unicode/space headers + integer `0`/`1` factor),
           QML `{value, types}` envelopes, `assert_valid_document()`, `assert_no_leaked_tokens(..., check_ids=True)`,
           ALL plot types (prior, posterior averaged/conditional with/without prior, SDR vs rho, nu, forest plot,
           MCMC trace/ACF/density), and graceful edge-case guardrails.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.testing as jt

from jasp_robust_ttests import (
    MODULE,
    BayesianModelAveragedTTestOptions,
    RobustBayesianModelAveragedTTestOptions,
    TruncatedBayesianModelAveragedTTestOptions,
    bayesian_model_averaged_ttest,
    robust_bayesian_model_averaged_ttest,
    truncated_bayesian_model_averaged_ttest,
)
from jasp_robust_ttests._common import safe_eval_formula

_ORACLE_PATH = Path(__file__).parent / "fixtures" / "classic_robust_ttests_oracle.json"


@pytest.fixture(scope="module")
def oracle() -> dict[str, Any]:
    return json.loads(_ORACLE_PATH.read_text(encoding="utf-8"))


def _make_two_group_df(
    grp1: list[float],
    grp2: list[float],
    *,
    dep_name: str = "y",
    grp_name: str = "g",
    lvl1: str = "A",
    lvl2: str = "B",
    enum_order: list[str] | None = None,
) -> pl.DataFrame:
    order = enum_order if enum_order is not None else [lvl1, lvl2]
    return pl.DataFrame(
        {
            dep_name: list(grp1) + list(grp2),
            grp_name: pl.Series(grp_name, [lvl1] * len(grp1) + [lvl2] * len(grp2)).cast(pl.Enum(order)),
        }
    )


def _row_by_term(table: jasp.TableNode, term: str) -> dict[str, Any]:
    assert table.rows is not None
    for row in table.rows:
        if row["terms"] == term:
            return row
    raise KeyError(f"Term {term!r} not found in table {table.id} (terms={[r['terms'] for r in table.rows]})")


# ── Layer 0: Module, Manifest, QML Contract & Formula Evaluator ──────────────


def test_layer0_module_qml_contract_and_formula_eval() -> None:
    warns = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected QML/module warnings: {warns}"
    assert set(MODULE.analyses.keys()) == {
        "BayesianModelAveragedTTest",
        "RobustBayesianModelAveragedTTest",
        "TruncatedBayesianModelAveragedTTest",
    }

    # Verify QML FormulaField expressions evaluate cleanly via safe AST evaluator
    assert math.isclose(safe_eval_formula("1/sqrt(2)"), math.sqrt(0.5), rel_tol=1e-12)
    assert math.isclose(safe_eval_formula("sqrt(2)/2"), math.sqrt(0.5), rel_tol=1e-12)
    assert math.isclose(safe_eval_formula("2^3 + 1"), 9.0, rel_tol=1e-12)
    assert math.isinf(safe_eval_formula("Inf")) and safe_eval_formula("Inf") > 0
    assert math.isinf(safe_eval_formula("-Inf")) and safe_eval_formula("-Inf") < 0
    assert math.isinf(safe_eval_formula({"$jaspFloat": "Inf"}))
    with pytest.raises(ValueError):
        safe_eval_formula("__import__('os').system('echo bad')")

    # Verify Pydantic unwrapping of QML envelopes across all 3 option classes
    for cls in (
        BayesianModelAveragedTTestOptions,
        RobustBayesianModelAveragedTTestOptions,
        TruncatedBayesianModelAveragedTTestOptions,
    ):
        opts = cls.model_validate(
            {
                "dependent": {"value": "score", "types": ["scale"]},
                "group": {"value": "cond", "types": ["nominal"]},
                "inferenceCiWidth": 90,
                "bayesFactorType": "BF01",
                "priorsNull": True,
                "priorsCommon": True,
                "truncation": "truncationBounds",
                "truncationBoundsGrouping": "acrossSamples",
                "advancedMcmcAdaptation": 500,
                "advancedMcmcSamples": 1000,
                "advancedMcmcChains": 2,
            }
        )
        assert opts.dependent == ["score"]
        assert opts.group == "cond"
        assert math.isclose(opts.inference_ci_width, 0.90)
        assert opts.effective_bf_type() == "BF01"


# ── Layer 1: Exact Numerical Parity & Statistical Validation ─────────────────


def test_layer1_equal_var_jzs_exact_parity_and_truncated_prior(oracle: dict[str, Any]) -> None:
    jzs = oracle["jzs_equal_var"]
    df = _make_two_group_df(jzs["grp1"], jzs["grp2"], lvl1="Treatment", lvl2="Control")

    # 1. Equal-variance two-sided Cauchy(0, 1/sqrt(2)) -> exact JZS t-test parity (< 1% on BF, mean & SD!)
    res_two = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {
            "dependent": "y",
            "group": "g",
            "modelsEffect": [{"type": "cauchy", "x0": "0", "theta": "1/sqrt(2)", "truncationLower": "-Inf", "truncationUpper": "Inf", "priorWeight": "1"}],
            "modelsEffectNull": [{"type": "spike", "x0": "0", "priorWeight": "1"}],
            # Equal-variance only: empty unequal-variance alt, spike(0.5) null
            "modelsUnequalVariances": [],
            "modelsUnequalVariancesNull": [{"type": "spike", "x0": "0.5", "priorWeight": "1"}],
            "inferenceConditionalParameterEstimates": True,
            "inferenceModelsOverview": True,
            "advancedMcmcChains": 4,
            "advancedMcmcAdaptation": 1500,
            "advancedMcmcSamples": 3000,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_two.document)

    eff_row = _row_by_term(res_two.table("model_summary"), "Effect")
    ref_two = jzs["exact_jzs_two_sided"]
    ref_r_two = jzs["r_bayesfactor_two_sided"]

    # < 1% parity on BF10 and log(BF10) vs exact JZS & R BayesFactor::ttestBF
    assert math.isclose(eff_row["BF"], ref_two["bf10"], rel_tol=0.01)
    assert math.isclose(eff_row["BF"], ref_r_two["bf10"], rel_tol=0.01)
    assert math.isclose(math.log(eff_row["BF"]), ref_r_two["log_bf10"], rel_tol=0.01)

    cond_delta = _row_by_term(res_two.table("conditional_estimates"), "Effect size (δ)")
    # Exact sign convention: Group 1 ("Treatment") > Group 2 ("Control") -> delta > 0
    assert cond_delta["mean"] > 0.0
    assert math.isclose(cond_delta["mean"], ref_two["delta_mean"], rel_tol=0.01)
    assert math.isclose(cond_delta["median"], ref_two["delta_median"], rel_tol=0.01)
    assert math.isclose(cond_delta["lowerCI"], ref_two["ci_lower"], rel_tol=0.02, abs_tol=0.02)
    assert math.isclose(cond_delta["upperCI"], ref_two["ci_upper"], rel_tol=0.02, abs_tol=0.02)

    # Also verify exact conditional posterior SD < 1% directly against exact JZS quadrature!
    import jaspbayes_rs as jb

    ens_direct = jb.robtt_fit_ensemble(
        {"x1": jzs["grp2"], "x2": jzs["grp1"]},
        [
            {"likelihood": "normal", "prior_delta": {"distribution": "spike", "params": [0.0]}, "prior_rho": {"distribution": "spike", "params": [0.5]}, "prior_weight": 1.0, "is_delta_null": True, "is_rho_null": True, "is_nu_null": True},
            {"likelihood": "normal", "prior_delta": {"distribution": "cauchy", "params": [0.0, math.sqrt(0.5)]}, "prior_rho": {"distribution": "spike", "params": [0.5]}, "prior_weight": 1.0, "is_delta_null": False, "is_rho_null": True, "is_nu_null": True},
        ],
        chains=4,
        warmup=1500,
        draws=3000,
        seed=42,
    )
    assert math.isclose(ens_direct["conditional_summaries"]["delta"]["sd"], ref_two["delta_sd"], rel_tol=0.01)

    # 2. Custom truncated prior: positive one-sided Cauchy(0, 1/sqrt(2))[0, Inf] matches R BayesFactor nullInterval=c(0, Inf)
    res_pos = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {
            "dependent": "y",
            "group": "g",
            "modelsEffect": [{"type": "cauchy", "x0": "0", "theta": "1/sqrt(2)", "truncationLower": "0", "truncationUpper": "Inf", "priorWeight": "1"}],
            "modelsEffectNull": [{"type": "spike", "x0": "0", "priorWeight": "1"}],
            "modelsUnequalVariances": [],
            "modelsUnequalVariancesNull": [{"type": "spike", "x0": "0.5", "priorWeight": "1"}],
            "inferenceModelsOverview": True,
            "advancedMcmcChains": 4,
            "advancedMcmcAdaptation": 1500,
            "advancedMcmcSamples": 3000,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_pos.document)
    eff_pos = _row_by_term(res_pos.table("model_summary"), "Effect")
    ref_r_pos = jzs["r_bayesfactor_positive"]
    assert math.isclose(eff_pos["BF"], ref_r_pos["bf10"], rel_tol=0.01)
    assert math.isclose(math.log(eff_pos["BF"]), ref_r_pos["log_bf10"], rel_tol=0.01)
    # Check truncated prior notation in Models Overview
    ov_rows = res_pos.table("models_overview").rows
    assert ov_rows is not None
    assert "[0, ∞]" in ov_rows[1]["priorEffect"]


def test_layer1_summary_statistics_matches_raw_data(oracle: dict[str, Any]) -> None:
    jzs = oracle["jzs_equal_var"]
    ss = jzs["summary"]
    df = _make_two_group_df(jzs["grp1"], jzs["grp2"], lvl1="A", lvl2="B")

    common_opts = {
        "modelsEffect": [{"type": "normal", "mu": "0", "sigma": "1", "priorWeight": "1"}],
        "modelsEffectNull": [{"type": "spike", "x0": "0", "priorWeight": "1"}],
        "modelsUnequalVariances": [{"type": "beta", "alpha": "1", "beta": "1", "priorWeight": "1"}],
        "modelsUnequalVariancesNull": [{"type": "spike", "x0": "0.5", "priorWeight": "1"}],
        "inferenceConditionalParameterEstimates": True,
        "advancedMcmcChains": 4,
        "advancedMcmcAdaptation": 800,
        "advancedMcmcSamples": 1500,
        "setSeed": True,
        "seed": 123,
    }

    res_raw = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {"dependent": "y", "group": "g", **common_opts},
    )
    res_ss = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {
            "mean1": ss["mean1"],
            "mean2": ss["mean2"],
            "sd1": ss["sd1"],
            "sd2": ss["sd2"],
            "n1": ss["n1"],
            "n2": ss["n2"],
            "group1Label": "A",
            "group2Label": "B",
            **common_opts,
        },
    )
    jt.assert_valid_document(res_raw.document)
    jt.assert_valid_document(res_ss.document)

    # Exact sufficient-statistics identity: identical seed produces matching BFs and posteriors!
    for term in ("Effect", "Unequal variances"):
        r_raw = _row_by_term(res_raw.table("model_summary"), term)
        r_ss = _row_by_term(res_ss.table("model_summary"), term)
        assert math.isclose(r_raw["postProb"], r_ss["postProb"], rel_tol=1e-2, abs_tol=1e-3)
        assert math.isclose(math.log(r_raw["BF"]), math.log(r_ss["BF"]), rel_tol=1e-2, abs_tol=0.05)

    est_raw = _row_by_term(res_raw.table("averaged_estimates"), "Effect size (δ)")
    est_ss = _row_by_term(res_ss.table("averaged_estimates"), "Effect size (δ)")
    assert math.isclose(est_raw["mean"], est_ss["mean"], rel_tol=1e-2, abs_tol=0.02)
    assert math.isclose(est_raw["median"], est_ss["median"], rel_tol=1e-2, abs_tol=0.02)


def test_layer1_robust_outliers_and_unequal_variances(oracle: dict[str, Any]) -> None:
    # 1. Heavy-tailed outlier dataset -> BF_outliers >> 10
    out_data = oracle["robust_outliers"]
    df_out = _make_two_group_df(out_data["grp1"], out_data["grp2"], lvl1="High", lvl2="Low", enum_order=["High", "Low"])
    res_rob = jt.run(
        robust_bayesian_model_averaged_ttest,
        df_out,
        {
            "dependent": "y",
            "group": "g",
            "inferenceConditionalParameterEstimates": True,
            "inferenceModelsOverview": True,
            "inferenceModelsOverviewOrder": "posteriorProbability",
            "inferenceModelsOverviewBfComparison": "best",
            "plotsPooledEstimatesEffect": True,
            "plotsPooledEstimatesUnequalVariances": True,
            "plotsPooledEstimatesOutliers": True,
            "plotsPooledEstimatesType": "conditional",
            "plotsPooledEstimatesPriorDistribution": True,
            "advancedMcmcChains": 4,
            "advancedMcmcAdaptation": 800,
            "advancedMcmcSamples": 1500,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_rob.document)

    ms = res_rob.table("model_summary")
    out_row = _row_by_term(ms, "Outliers")
    eff_row = _row_by_term(ms, "Effect")
    assert out_row["models"] == "4/8"
    assert out_row["BF"] > 100.0, f"Expected BF_outliers >> 10, got {out_row['BF']}"
    assert out_row["postProb"] > 0.99
    assert eff_row["BF"] > 10.0

    # Non-alphabetical Enum order preserved ("High" before "Low"): delta > 0 and footnote says 'High' - 'Low'
    avg_delta = _row_by_term(res_rob.table("averaged_estimates"), "Effect size (δ)")
    assert avg_delta["median"] > 0.5
    avg_fns = " ".join(fn.text for fn in res_rob.table("averaged_estimates").footnotes)
    assert "'High' - 'Low'" in avg_fns

    # All 3 conditional posterior plots emitted cleanly
    for pid in ("posterior_plot_delta", "posterior_plot_rho", "posterior_plot_nu"):
        assert res_rob.plot(pid).spec

    # 2. Variance heterogeneity dataset -> BF_heterogeneity >> 10 and SDR > 2.5
    het_data = oracle["unequal_variances"]
    df_het = _make_two_group_df(het_data["grp1"], het_data["grp2"], lvl1="Wide", lvl2="Narrow", enum_order=["Wide", "Narrow"])
    res_het = jt.run(
        bayesian_model_averaged_ttest,
        df_het,
        {
            "dependent": "y",
            "group": "g",
            "inferencePrecisionAllocationAsStandardDeviationRatio": True,
            "advancedMcmcChains": 4,
            "advancedMcmcAdaptation": 800,
            "advancedMcmcSamples": 1500,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_het.document)
    het_row = _row_by_term(res_het.table("model_summary"), "Unequal variances")
    assert het_row["BF"] > 100.0, f"Expected BF_heterogeneity >> 10, got {het_row['BF']}"
    sdr_row = _row_by_term(res_het.table("averaged_estimates"), "Standard deviation ratio")
    assert sdr_row["median"] > 2.5
    assert math.isclose(sdr_row["median"], het_data["sample_sdr"], rel_tol=0.25)


def test_layer1_truncated_bma_removes_oob_and_recovers_unbiased_effect(oracle: dict[str, Any]) -> None:
    tr = oracle["truncated_normal"]
    df_tr = _make_two_group_df(tr["grp1"], tr["grp2"], lvl1="Grp1", lvl2="Grp2")

    # 1. Explicit bounds truncation [-1.5, 2.5] across samples
    res_tr = jt.run(
        truncated_bayesian_model_averaged_ttest,
        df_tr,
        {
            "dependent": "y",
            "group": "g",
            "truncation": "truncationBounds",
            "truncationBoundsGrouping": "acrossSamples",
            "truncationBoundsBothSamplesLower": str(tr["bounds"][0]),
            "truncationBoundsBothSamplesUpper": str(tr["bounds"][1]),
            "inferenceModelsOverview": True,
            "inferenceModelsOverviewOrder": "marginalLikelihood",
            "inferenceModelsOverviewBfComparison": "previous",
            "advancedMcmcChains": 4,
            "advancedMcmcAdaptation": 800,
            "advancedMcmcSamples": 1500,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res_tr.document)
    ms_fns = " ".join(fn.text for fn in res_tr.table("model_summary").footnotes)
    assert f"{tr['expected_removed']} observation(s) were truncated" in ms_fns

    eff_row = _row_by_term(res_tr.table("model_summary"), "Effect")
    assert eff_row["BF"] > 50.0
    delta_tr = _row_by_term(res_tr.table("averaged_estimates"), "Effect size (δ)")
    # True untruncated delta is 1.4; truncated likelihood corrects truncation compression cleanly!
    assert abs(delta_tr["median"] - tr["true_delta"]) < 0.65

    # Compare vs naive untruncated fit on the in-bounds values (naive fit underestimates delta due to truncation)
    df_inbounds = df_tr.filter((pl.col("y") >= tr["bounds"][0]) & (pl.col("y") <= tr["bounds"][1]))
    res_naive = jt.run(
        bayesian_model_averaged_ttest,
        df_inbounds,
        {
            "dependent": "y",
            "group": "g",
            "advancedMcmcChains": 4,
            "advancedMcmcAdaptation": 600,
            "advancedMcmcSamples": 1000,
            "setSeed": True,
            "seed": 42,
        },
    )
    delta_naive = _row_by_term(res_naive.table("averaged_estimates"), "Effect size (δ)")
    assert abs(delta_tr["median"] - tr["true_delta"]) <= abs(delta_naive["median"] - tr["true_delta"]) + 0.15

    # Check "truncated normal" distribution label in Models Overview
    ov = res_tr.table("models_overview").rows
    assert ov is not None and all(r["distribution"] == "truncated normal" for r in ov)

    # 2. SD-based truncation (perSample) also executes cleanly
    res_sd = jt.run(
        truncated_bayesian_model_averaged_ttest,
        df_tr,
        {
            "dependent": "y",
            "group": "g",
            "truncation": "truncationStandardDeviation",
            "truncationStandardDeviationGrouping": "perSample",
            "truncationStandardDeviationSample1": "2",
            "truncationStandardDeviationSample2": "2",
            "advancedMcmcChains": 2,
            "advancedMcmcAdaptation": 500,
            "advancedMcmcSamples": 800,
            "setSeed": True,
            "seed": 7,
        },
    )
    jt.assert_valid_document(res_sd.document)
    assert len(res_sd.table("model_summary").rows or []) == 2


# ── Layer 2: `@jasp.step(cache="auto")` Warm CAS Hit Assertions ──────────────


def test_layer2_cas_zero_refits_on_bf_ci_tables_and_plots(tmp_path: Path, oracle: dict[str, Any]) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "robtt_cas")
    jzs = oracle["jzs_equal_var"]
    df = _make_two_group_df(jzs["grp1"], jzs["grp2"], lvl1="A", lvl2="B")
    ds = jt.make_dataset(df, tmp_path / "robtt_cas.json", dataset_id="robtt-cas")

    base_fit_opts = {
        "dependent": "y",
        "group": "g",
        "advancedMcmcChains": 2,
        "advancedMcmcAdaptation": 500,
        "advancedMcmcSamples": 800,
        "setSeed": True,
        "seed": 42,
    }

    # Cold run: minimal display options
    r1 = jt.run(
        bayesian_model_averaged_ttest,
        ds,
        {
            **base_fit_opts,
            "bayesFactorType": "BF10",
            "inferenceCiWidth": 0.95,
            "inferenceConditionalParameterEstimates": False,
            "inferenceModelsOverview": False,
            "inferenceIndividualModels": False,
            "plotsPooledEstimatesEffect": False,
            "plotsPooledEstimatesUnequalVariances": False,
            "mcmcDiagnosticsOverviewTable": False,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r1.stats.misses_persisted >= 2  # prepare_robtt_data_step + fit_robtt_ensemble_step

    # Warm run 1: toggle BF10 -> BF01, enable conditional, models overview, individual models (+ forest),
    # prior/posterior plots, diagnostics overview, shorten prior names, rho scale!
    r2 = jt.run(
        bayesian_model_averaged_ttest,
        ds,
        {
            **base_fit_opts,
            "bayesFactorType": "BF01",
            "inferenceCiWidth": 0.95,
            "inferenceConditionalParameterEstimates": True,
            "inferenceModelsOverview": True,
            "inferenceModelsOverviewOrder": "posteriorProbability",
            "inferenceModelsOverviewBfComparison": "inclusion",
            "inferenceIndividualModels": True,
            "inferenceShortenPriorName": True,
            "inferencePrecisionAllocationAsStandardDeviationRatio": False,
            "priorDistributionPlot": True,
            "plotsPooledEstimatesEffect": True,
            "plotsPooledEstimatesUnequalVariances": True,
            "plotsPooledEstimatesType": "averaged",
            "plotsPooledEstimatesPriorDistribution": True,
            "mcmcDiagnosticsOverviewTable": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r2.stats.hits >= 2
    assert r2.stats.misses_persisted == 0, f"Expected 0 refits on warm run, got {r2.stats}"

    # Verify BF01 == 1 / BF10 exactly!
    bf10 = _row_by_term(r1.table("model_summary"), "Effect")["BF"]
    bf01 = _row_by_term(r2.table("model_summary"), "Effect")["BF"]
    assert math.isclose(bf01, 1.0 / bf10, rel_tol=1e-12)
    assert "conditional_estimates" in r2.node_ids
    assert "models_overview" in r2.node_ids
    assert "individual_models" in r2.node_ids
    assert "individual_forest_delta" in r2.node_ids
    assert "posterior_plot_delta" in r2.node_ids
    assert "posterior_plot_rho" in r2.node_ids
    assert "diagnostics_overview" in r2.node_ids

    # Warm run 2: toggle LogBF10 and CI width = 0.80 -> still 0 refits for averaged/conditional!
    r3 = jt.run(
        bayesian_model_averaged_ttest,
        ds,
        {
            **base_fit_opts,
            "bayesFactorType": "LogBF10",
            "inferenceCiWidth": 0.80,
            "inferenceConditionalParameterEstimates": True,
            "inferenceIndividualModels": False,
            "plotsPooledEstimatesEffect": True,
            "plotsPooledEstimatesType": "conditional",
        },
        cache=cas,
        cas_threshold_ms=0.0,
    )
    assert r3.stats.hits >= 2
    assert r3.stats.misses_persisted == 0
    log_bf10 = _row_by_term(r3.table("model_summary"), "Effect")["BF"]
    assert math.isclose(log_bf10, math.log(bf10), rel_tol=1e-12)


# ── Layer 3: D11 `_end` Encoded Dataset + Unicode + Integer Factor + All Plots


def test_layer3_d11_encoded_unicode_int_factor_and_all_mcmc_plots(tmp_path: Path, oracle: dict[str, Any]) -> None:
    jzs = oracle["jzs_equal_var"]
    # Include Unicode column header, special symbols, missing value, and integer 0/1 factor!
    y_vals = list(jzs["grp1"]) + list(jzs["grp2"]) + [None]
    y2_vals = [v * 1.5 + 0.2 if v is not None else None for v in y_vals]
    g_vals = ["0"] * len(jzs["grp1"]) + ["1"] * len(jzs["grp2"]) + ["0"]

    raw_df = pl.DataFrame(
        {
            "점수 (Score A+B)": y_vals,
            "Response (€/hr)": y2_vals,
            "Group 0/1": pl.Series("Group 0/1", g_vals).cast(pl.Enum(["0", "1"])),
        }
    )
    ds_enc, mapping = jt.make_encoded_dataset(raw_df, tmp_path / "robtt_d11", dataset_id="robtt-d11")
    y_tok = mapping["점수 (Score A+B)"]
    y2_tok = mapping["Response (€/hr)"]
    g_tok = mapping["Group 0/1"]

    # 1. Single dependent with ALL tables, ALL posterior plots, forest plots, prior plots, AND MCMC trace/ACF/density!
    res = jt.run(
        robust_bayesian_model_averaged_ttest,
        ds_enc,
        {
            "dependent": {"value": y_tok, "types": ["scale"]},
            "group": {"value": g_tok, "types": ["nominal"]},
            "priorDistributionPlot": True,
            "inferenceConditionalParameterEstimates": True,
            "inferenceModelsOverview": True,
            "inferenceIndividualModels": True,
            "plotsPooledEstimatesEffect": True,
            "plotsPooledEstimatesUnequalVariances": True,
            "plotsPooledEstimatesOutliers": True,
            "plotsPooledEstimatesType": "averaged",
            "plotsPooledEstimatesPriorDistribution": True,
            "mcmcDiagnosticsOverviewTable": True,
            "mcmcDiagnosticsPlotEffect": True,
            "mcmcDiagnosticsPlotUnequalVariances": True,
            "mcmcDiagnosticsPlotOutliers": True,
            "mcmcDiagnosticsPlotTypeTrace": True,
            "mcmcDiagnosticsPlotTypeAutocorrelation": True,
            "mcmcDiagnosticsPlotTypePosteriorSamplesDensity": True,
            "mcmcDiagnosticsPlotSingleModel": True,
            "mcmcDiagnosticsPlotSingleModelNumber": 8,  # Model 8 has all 3 active (delta, rho, nu)
            "advancedMcmcChains": 2,
            "advancedMcmcAdaptation": 500,
            "advancedMcmcSamples": 800,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)

    # Confirm NA removal footnote
    ms_fns = " ".join(fn.text for fn in res.table("model_summary").footnotes)
    assert "1 observation(s) were removed" in ms_fns

    # Confirm MCMC trace, ACF, and chain density plots emitted for all 3 parameters of Model 8
    for par in ("delta", "rho", "nu"):
        for kind in ("trace", "acf", "density"):
            assert res.plot(f"diag_m8_{par}_{kind}").spec

    # Confirm forest plots emitted
    assert res.plot("individual_forest_delta").spec
    assert res.plot("individual_forest_rho").spec
    assert res.plot("individual_forest_nu").spec

    # 2. Programmatic multi-dependent loop outside `@jasp.step` with D11 encoded columns
    res_multi = jt.run(
        bayesian_model_averaged_ttest,
        ds_enc,
        {
            "dependent": [y_tok, y2_tok],
            "group": g_tok,
            "advancedMcmcChains": 2,
            "advancedMcmcAdaptation": 400,
            "advancedMcmcSamples": 600,
            "setSeed": True,
            "seed": 11,
        },
    )
    jt.assert_valid_document(res_multi.document)
    jt.assert_no_leaked_tokens(res_multi.document, check_ids=True)
    # Two top-level sections, one per dependent variable
    assert len(res_multi.document.nodes) == 2


# ── Edge Cases, Preview & Guardrails ─────────────────────────────────────────


def test_edge_cases_preview_and_guardrails(oracle: dict[str, Any]) -> None:
    jzs = oracle["jzs_equal_var"]
    df = _make_two_group_df(jzs["grp1"], jzs["grp2"])

    # 1. Unassigned variables -> Model Preview + Prior Distribution Plots
    r_prev = jt.run(
        robust_bayesian_model_averaged_ttest,
        df,
        {"dependent": "", "group": "", "priorDistributionPlot": True},
    )
    jt.assert_valid_document(r_prev.document)
    assert "preview_model_summary" in r_prev.node_ids
    assert "preview_models_spec" in r_prev.node_ids
    assert len(r_prev.table("preview_models_spec").rows or []) == 8
    assert "prior_plot_delta_alternative" in r_prev.node_ids
    assert "prior_plot_nu_alternative" in r_prev.node_ids

    # 2. Empty required prior slot -> clean error callout
    r_noprior = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {"dependent": "y", "group": "g", "modelsEffect": [], "modelsEffectNull": []},
    )
    assert "priors_error" in r_noprior.node_ids

    # 3. Non-binary grouping variable (3 levels) -> clean error callout
    df_3lvl = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "g": ["A", "A", "B", "B", "C", "C"]})
    r_3lvl = jt.run(bayesian_model_averaged_ttest, df_3lvl, {"dependent": "y", "group": "g"})
    assert "data_err" in r_3lvl.node_ids

    # 4. Insufficient observations (< 2 in one group) -> clean error callout
    df_short = pl.DataFrame({"y": [1.0, 2.0, 3.0], "g": ["A", "B", "B"]})
    r_short = jt.run(bayesian_model_averaged_ttest, df_short, {"dependent": "y", "group": "g"})
    assert "data_err" in r_short.node_ids

    # 5. Zero variance in both groups -> clean error callout
    df_zero = pl.DataFrame({"y": [5.0, 5.0, 5.0, 2.0, 2.0, 2.0], "g": ["A", "A", "A", "B", "B", "B"]})
    r_zero = jt.run(bayesian_model_averaged_ttest, df_zero, {"dependent": "y", "group": "g"})
    assert "data_err" in r_zero.node_ids

    # 6. Invalid truncation bounds (lower >= upper) -> clean error callout
    r_bad_tr = jt.run(
        truncated_bayesian_model_averaged_ttest,
        df,
        {
            "dependent": "y",
            "group": "g",
            "truncation": "truncationBounds",
            "truncationBoundsGrouping": "acrossSamples",
            "truncationBoundsBothSamplesLower": "5",
            "truncationBoundsBothSamplesUpper": "2",
        },
    )
    assert "trunc_err" in r_bad_tr.node_ids

    # 7. Single-model index out of bounds + MCMC diagnostic waiting callout + fixed-only model notice
    r_oob = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {
            "dependent": "y",
            "group": "g",
            "inferenceIndividualModels": True,
            "inferenceIndividualModelsSingleModel": True,
            "inferenceIndividualModelsSingleModelNumber": 99,
            "mcmcDiagnosticsPlotEffect": True,
            "mcmcDiagnosticsPlotTypeTrace": False,
            "advancedMcmcChains": 2,
            "advancedMcmcAdaptation": 300,
            "advancedMcmcSamples": 400,
            "setSeed": True,
            "seed": 1,
        },
    )
    jt.assert_valid_document(r_oob.document)
    assert "indiv_model_oob" in r_oob.node_ids
    assert "diagnostics_wait" in r_oob.node_ids

    # 8. Single model 1 (all point-null) selected for MCMC diagnostic plots -> clean warning
    r_m1_diag = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {
            "dependent": "y",
            "group": "g",
            "mcmcDiagnosticsPlotEffect": True,
            "mcmcDiagnosticsPlotTypeTrace": True,
            "mcmcDiagnosticsPlotSingleModel": True,
            "mcmcDiagnosticsPlotSingleModelNumber": 1,
            "advancedMcmcChains": 2,
            "advancedMcmcAdaptation": 300,
            "advancedMcmcSamples": 400,
            "setSeed": True,
            "seed": 1,
        },
    )
    jt.assert_valid_document(r_m1_diag.document)
    assert "diag_m1_nopars" in r_m1_diag.node_ids


def test_all_twelve_prior_types_custom_ci_and_non_normal_families(oracle: dict[str, Any]) -> None:
    """Verify all 12 QML prior types parse, format, plot, and run cleanly, plus custom CI on individual models and non-Normal families."""
    from jasp_robust_ttests._common import format_prior_label, parse_prior_item
    from jasp_robust_ttests.plots import prior_distribution_plot

    prior_items = [
        ({"type": "normal", "mu": "0", "sigma": "1", "truncationLower": "-2", "truncationUpper": "2"}, "delta"),
        ({"type": "t", "mu": "0", "sigma": "0.707", "nu": "3"}, "delta"),
        ({"type": "cauchy", "x0": "0.2", "theta": "1/sqrt(2)", "truncationLower": "0", "truncationUpper": "Inf"}, "delta"),
        ({"type": "gammaAB", "alpha": "2", "beta": "1.5"}, "delta"),
        ({"type": "gammaK0", "k": "2", "theta": "0.5"}, "delta"),
        ({"type": "invgamma", "alpha": "3", "beta": "2"}, "delta"),
        ({"type": "lognormal", "mu": "0", "sigma": "0.5"}, "delta"),
        ({"type": "beta", "alpha": "2", "beta": "3"}, "rho"),
        ({"type": "uniform", "a": "0.1", "b": "0.9"}, "rho"),
        ({"type": "exponential", "lambda": "1.5"}, "nu"),
        ({"type": "spike", "x0": "5"}, "nu"),
        ({"type": "none"}, "nu"),
    ]
    for raw, role in prior_items:
        spec = parse_prior_item(raw, role)  # type: ignore[arg-type]
        long_lbl = format_prior_label(spec, short=False)
        short_lbl = format_prior_label(spec, short=True)
        if spec["distribution"] != "none":
            assert long_lbl and short_lbl
            chart = prior_distribution_plot(spec, parameter=role, transform_rho=(role == "rho"))
            assert chart.to_dict()

    # Custom CI width (80%) with Individual Models exercises lazy per-model chains path
    jzs = oracle["jzs_equal_var"]
    df = _make_two_group_df(jzs["grp1"], jzs["grp2"])
    r_ci80 = jt.run(
        bayesian_model_averaged_ttest,
        df,
        {
            "dependent": "y",
            "group": "g",
            "inferenceCiWidth": 0.80,
            "inferenceIndividualModels": True,
            "inferenceIndividualModelsSingleModel": True,
            "inferenceIndividualModelsSingleModelNumber": 4,
            "advancedMcmcChains": 2,
            "advancedMcmcAdaptation": 400,
            "advancedMcmcSamples": 600,
            "setSeed": True,
            "seed": 19,
        },
    )
    jt.assert_valid_document(r_ci80.document)
    m4_est = _row_by_term(r_ci80.table("model_4_estimates"), "Effect size (δ)")
    assert m4_est["lowerCI"] < m4_est["median"] < m4_est["upperCI"]

    # Non-Normal likelihood override (Lognormal on strictly positive data)
    df_pos = _make_two_group_df(
        [1.2, 1.8, 2.5, 3.1, 1.9, 2.4, 2.8, 2.1],
        [0.6, 0.9, 1.1, 0.7, 0.8, 1.0, 0.95, 0.85],
    )
    r_ln = jt.run(
        bayesian_model_averaged_ttest,
        df_pos,
        {
            "dependent": "y",
            "group": "g",
            "likelihoodOverride": "lognormal",
            "inferenceModelsOverview": True,
            "advancedMcmcChains": 2,
            "advancedMcmcAdaptation": 400,
            "advancedMcmcSamples": 600,
            "setSeed": True,
            "seed": 5,
        },
    )
    jt.assert_valid_document(r_ln.document)
    ov_ln = r_ln.table("models_overview").rows
    assert ov_ln is not None and all(r["distribution"] == "lognormal" for r in ov_ln)


def test_mcmc_trace_plot_inline_and_non_empty_for_large_chains(tmp_path: Path) -> None:
    """Verify MCMC trace plots stay strictly inline (no .arrow URL sidecar) and preserve spikes for 2x4000 & 4x5000 chains."""
    import jasp
    from jasp_robust_ttests.plots import mcmc_trace_plot

    rng = np.random.default_rng(101)

    # 1. Match bma_clean_full_plots_diag: 2 chains x 4000 draws, warmup=1000, thin=1
    chains_2x4k = rng.normal(0.5, 0.25, size=(2, 4000))
    chains_2x4k[0, 1234] = 3.25
    chains_2x4k[1, 2789] = -2.15
    chart_2x4k = mcmc_trace_plot(
        chains_2x4k,
        parameter_label="Effect size (δ)",
        warmup=1000,
        thin=1,
        width=420,
        height=273,
    )
    rep = jasp.Report()
    rep.plot("diag_m4_delta_trace", "Trace plots", chart_2x4k, width=420, height=273, output_dir=tmp_path)
    doc = rep.to_document()
    jt.assert_valid_document(doc)

    plot_node = next(n for n in doc.nodes if n.id == "diag_m4_delta_trace")
    spec = plot_node.spec
    assert "url" not in spec.get("data", {}), "Trace plot must stay inline and never emit an external .arrow URL"
    datasets = spec.get("datasets") or {}
    assert datasets, "Expected inline datasets in Altair trace spec"
    rows = next(iter(datasets.values()))
    assert 0 < len(rows) <= 2400
    assert spec["encoding"]["x"]["scale"]["zero"] is False
    chains_seen = {r["chain"] for r in rows}
    assert chains_seen == {"Chain 1", "Chain 2"}
    c1_rows = [r for r in rows if r["chain"] == "Chain 1"]
    c2_rows = [r for r in rows if r["chain"] == "Chain 2"]
    assert all(c1_rows[i]["iter"] < c1_rows[i + 1]["iter"] for i in range(len(c1_rows) - 1))
    assert min(r["iter"] for r in rows) >= 1001
    assert max(r["iter"] for r in rows) <= 5000
    assert max(r["value"] for r in c1_rows) == pytest.approx(3.25)
    assert min(r["value"] for r in c2_rows) == pytest.approx(-2.15)
    assert list(tmp_path.glob("plotdata_*.arrow")) == []

    # 2. Default 4 chains x 5000 draws with thin=2 also stays <= 2400 rows inline
    chains_4x5k = rng.normal(0.0, 1.0, size=(4, 5000))
    chart_4x5k = mcmc_trace_plot(chains_4x5k, parameter_label="Effect size (δ)", warmup=500, thin=2)
    rep2 = jasp.Report()
    rep2.plot("diag_4x5k_trace", "Trace plots", chart_4x5k, output_dir=tmp_path)
    doc2 = rep2.to_document()
    spec2 = next(n for n in doc2.nodes if n.id == "diag_4x5k_trace").spec
    assert "url" not in spec2.get("data", {})
    rows2 = next(iter(spec2["datasets"].values()))
    assert 0 < len(rows2) <= 2400
    assert {r["chain"] for r in rows2} == {"Chain 1", "Chain 2", "Chain 3", "Chain 4"}
    assert min(r["iter"] for r in rows2) >= 501
    assert max(r["iter"] for r in rows2) <= 500 + 1 + 4999 * 2
    assert list(tmp_path.glob("plotdata_*.arrow")) == []


def test_wave8_dual_axis_probability_spikes_and_widened_x_domains() -> None:
    """Wave 8 regressions: dual Density+Probability y-axes, widened delta [-2.5,2.5] & logSDR [-3,3], stroke legend."""
    from jasp_robust_ttests.plots import posterior_and_prior_plot

    rng = np.random.default_rng(42)
    meta_models = [
        {
            "is_delta_null": True,
            "is_rho_null": True,
            "is_nu_null": True,
            "prior_delta": {"distribution": "spike", "params": [0.0], "bounds": [-math.inf, math.inf]},
            "prior_rho": {"distribution": "spike", "params": [0.5], "bounds": [0.0, 1.0]},
            "prior_nu": {"distribution": "none", "params": [], "bounds": [0.0, math.inf]},
        },
        {
            "is_delta_null": False,
            "is_rho_null": False,
            "is_nu_null": True,
            "prior_delta": {"distribution": "normal", "params": [0.0, 1.0], "bounds": [-math.inf, math.inf], "bounds_type": [0, 0], "stan_bounds": [999.0, 999.0]},
            "prior_rho": {"distribution": "beta", "params": [1.0, 1.0], "bounds": [0.0, 1.0], "bounds_type": [0, 0], "stan_bounds": [999.0, 999.0]},
            "prior_nu": {"distribution": "none", "params": [], "bounds": [0.0, math.inf]},
        },
    ]
    model_results = [
        {"prior_prob": 0.50, "post_prob": 0.44},
        {"prior_prob": 0.50, "post_prob": 0.56},
    ]

    # 1. Effect size (delta): widened to at least [-2.5, 2.5], dual right-hand Probability axis, triangle-up arrows
    delta_draws = np.concatenate([np.zeros(440), rng.normal(0.55, 0.25, size=560)])
    sp_delta = posterior_and_prior_plot(
        delta_draws, meta_models, model_results, parameter="delta", show_prior=True
    ).to_dict()
    assert sp_delta["resolve"]["scale"]["y"] == "independent"
    dens_line = sp_delta["layer"][0]["layer"][1]
    assert dens_line["encoding"]["x"]["scale"]["domain"][0] <= -2.5
    assert dens_line["encoding"]["x"]["scale"]["domain"][1] >= 2.5
    assert dens_line["encoding"]["x"]["axis"]["tickCount"] == 6
    assert dens_line["encoding"]["color"]["legend"]["symbolType"] == "stroke"
    prob_arrow = sp_delta["layer"][1]["layer"][1]
    assert prob_arrow["mark"]["shape"] == "triangle-up"
    assert prob_arrow["encoding"]["y"]["axis"]["orient"] == "right"
    assert prob_arrow["encoding"]["y"]["axis"]["title"] == "Probability"
    prob_data_name = (prob_arrow.get("data") or sp_delta["layer"][1]["data"])["name"]
    prob_rows = sp_delta["datasets"][prob_data_name]
    by_curve = {r["curve"]: r["prob"] for r in prob_rows}
    assert by_curve["Prior"] == pytest.approx(0.50)
    assert by_curve["Posterior"] == pytest.approx(0.44)

    # 2. Heterogeneity (log SDR): widened to at least [-3.0, 3.0] with dual Probability axis
    rho_draws = np.concatenate([np.full(730, 0.5), rng.beta(12.0, 10.0, size=270)])
    sp_rho = posterior_and_prior_plot(
        rho_draws,
        meta_models,
        [{"prior_prob": 0.50, "post_prob": 0.73}, {"prior_prob": 0.50, "post_prob": 0.27}],
        parameter="rho",
        show_prior=True,
        transform_rho=True,
    ).to_dict()
    assert sp_rho["resolve"]["scale"]["y"] == "independent"
    rho_line = sp_rho["layer"][0]["layer"][1]
    assert rho_line["encoding"]["x"]["scale"]["domain"][0] <= -3.0
    assert rho_line["encoding"]["x"]["scale"]["domain"][1] >= 3.0


def test_wave9_nu_spike_and_slab_zero_point_mass_and_dual_axis() -> None:
    """Wave 9 regression: model-averaged nu includes discrete Normal point-mass spike at nu = 0,
    secondary right-hand Probability y-axis (grid=False), [0, 8+] x-range, and preserved CrI annotation.
    """
    from jasp_robust_ttests.plots import posterior_and_prior_plot

    rng = np.random.default_rng(201)
    meta_models = [
        {
            "is_delta_null": False,
            "is_rho_null": True,
            "is_nu_null": True,
            "prior_delta": {"distribution": "normal", "params": [0.0, 1.0], "bounds": [-math.inf, math.inf]},
            "prior_rho": {"distribution": "spike", "params": [0.5], "bounds": [0.0, 1.0]},
            "prior_nu": {"distribution": "none", "params": [], "bounds": [0.0, math.inf]},
        },
        {
            "is_delta_null": False,
            "is_rho_null": True,
            "is_nu_null": False,
            "prior_delta": {"distribution": "normal", "params": [0.0, 1.0], "bounds": [-math.inf, math.inf]},
            "prior_rho": {"distribution": "spike", "params": [0.5], "bounds": [0.0, 1.0]},
            "prior_nu": {"distribution": "exponential", "params": [1.0], "bounds": [0.0, math.inf], "bounds_type": [1, 0], "stan_bounds": [0.0, 999.0]},
        },
    ]

    # 1. Outlier-dominated averaged nu: prior P(Normal) = 0.50, posterior P(Normal | data) ~ 0.00
    nu_draws_out = 2.0 + rng.exponential(scale=0.45, size=1000)
    sp_out = posterior_and_prior_plot(
        nu_draws_out,
        meta_models,
        [{"prior_prob": 0.50, "post_prob": 0.0}, {"prior_prob": 0.50, "post_prob": 1.0}],
        parameter="nu",
        conditional=False,
        show_prior=True,
    ).to_dict()
    assert sp_out["resolve"]["scale"]["y"] == "independent"
    dens_line = sp_out["layer"][0]["layer"][1]
    assert dens_line["encoding"]["x"]["scale"]["domain"] == [0.0, 8.0]
    assert dens_line["encoding"]["x"]["axis"]["values"] == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert "median =" in sp_out["title"]["text"] and "95% CI:" in sp_out["title"]["text"]

    # Continuous curves stay on [2, 8] anchored at (2.0, 0.0)
    curve_ds = sp_out["datasets"][dens_line["data"]["name"]]
    post_pts = [r for r in curve_ds if r["curve"] == "Posterior"]
    assert post_pts[0]["x"] == pytest.approx(2.0) and post_pts[0]["y"] == pytest.approx(0.0)
    assert all(r["x"] >= 2.0 for r in curve_ds)

    # Spike layer at x = 0 has right-hand Probability axis with grid=False and both Prior (0.5) & Posterior (0.0)
    prob_arrow = sp_out["layer"][1]["layer"][1]
    assert prob_arrow["mark"]["shape"] == "triangle-up"
    assert prob_arrow["encoding"]["y"]["axis"]["orient"] == "right"
    assert prob_arrow["encoding"]["y"]["axis"]["grid"] is False
    assert prob_arrow["encoding"]["y"]["axis"]["title"] == "Probability"
    sp_data_name = (prob_arrow.get("data") or sp_out["layer"][1]["data"])["name"]
    sp_rows = sp_out["datasets"][sp_data_name]
    by_curve = {r["curve"]: r for r in sp_rows}
    assert set(by_curve.keys()) == {"Prior", "Posterior"}
    assert by_curve["Prior"]["x"] == pytest.approx(0.0) and by_curve["Prior"]["prob"] == pytest.approx(0.50)
    assert by_curve["Posterior"]["x"] == pytest.approx(0.0) and by_curve["Posterior"]["prob"] == pytest.approx(0.0)

    # 2. Gaussian-dominated averaged nu: both Prior (0.50) and Posterior (0.78) spikes are nonzero, ordered taller-first
    nu_draws_g = np.concatenate([np.full(780, math.inf), 2.0 + rng.exponential(scale=1.0, size=220)])
    sp_g = posterior_and_prior_plot(
        nu_draws_g,
        meta_models,
        [{"prior_prob": 0.50, "post_prob": 0.78}, {"prior_prob": 0.50, "post_prob": 0.22}],
        parameter="nu",
        conditional=False,
        show_prior=True,
    ).to_dict()
    assert sp_g["resolve"]["scale"]["y"] == "independent"
    g_arrow = sp_g["layer"][1]["layer"][1]
    g_data_name = (g_arrow.get("data") or sp_g["layer"][1]["data"])["name"]
    g_rows = sp_g["datasets"][g_data_name]
    assert [r["curve"] for r in g_rows] == ["Posterior", "Prior"]
    assert g_rows[0]["prob"] == pytest.approx(0.78) and g_rows[1]["prob"] == pytest.approx(0.50)

    # 3. Conditional nu omits the nu = 0 spike and starts at x = 2.0 through >= 8.0
    sp_cond = posterior_and_prior_plot(
        nu_draws_out,
        meta_models,
        [{"prior_prob": 0.50, "post_prob": 0.0}, {"prior_prob": 0.50, "post_prob": 1.0}],
        parameter="nu",
        conditional=True,
        show_prior=True,
    ).to_dict()
    assert sp_cond.get("resolve", {}).get("scale", {}).get("y") != "independent"
    cond_line = sp_cond["layer"][1]
    assert cond_line["encoding"]["x"]["scale"]["domain"][0] == pytest.approx(2.0)
    assert cond_line["encoding"]["x"]["scale"]["domain"][1] >= 8.0

