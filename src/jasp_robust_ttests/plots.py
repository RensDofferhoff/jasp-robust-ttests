"""Theme-free Vega-Lite v6 plots for `jaspRobustTTestsNeo` (prior, posterior, forest, and MCMC diagnostics)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats as sp_stats

import jasp_graphs as jg
import jasp_stats

from ._common import import_jaspbayes, logsdr_to_rho, rho_to_logsdr, sorted_quantile_allow_inf


# ── Bounded-Aware Smooth Gaussian KDE ────────────────────────────────────────


def _smooth_kde(
    draws: np.ndarray,
    grid: np.ndarray,
    *,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> np.ndarray:
    """Evaluate a smooth FFT Gaussian KDE (`jasp_graphs.fft_gaussian_kde`) with boundary reflection."""
    arr = np.asarray(draws, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return np.zeros_like(grid, dtype=np.float64)
    sd = jasp_stats.safe_std(arr, ddof=1)
    if not math.isfinite(sd) or sd <= 1e-12:
        return np.zeros_like(grid, dtype=np.float64)

    x_kde, y_kde, _ = jg.fft_gaussian_kde(arr, n_grid=512, cut=4.0)
    dens = np.interp(grid, x_kde, y_kde, left=0.0, right=0.0)
    if lower_bound is not None and math.isfinite(lower_bound):
        dens = dens + np.interp(2.0 * lower_bound - grid, x_kde, y_kde, left=0.0, right=0.0)
        dens = np.where(grid < lower_bound, 0.0, dens)
    if upper_bound is not None and math.isfinite(upper_bound):
        dens = dens + np.interp(2.0 * upper_bound - grid, x_kde, y_kde, left=0.0, right=0.0)
        dens = np.where(grid > upper_bound, 0.0, dens)
    return np.maximum(dens, 0.0)


# ── Exact Prior Density Evaluation via `jaspbayes_rs.robtt_prior_logpdf` ────


def eval_prior_density_on_grid(
    prior_spec: Mapping[str, Any],
    grid: np.ndarray,
    *,
    parameter: str,
    transform_rho: bool = False,
) -> np.ndarray:
    """Evaluate exact normalized prior density on `grid` using `jaspbayes_rs.robtt_prior_logpdf`."""
    dist = str(prior_spec.get("distribution", "none")).lower()
    if dist in ("none", "spike", "point", "jeffreys_mu", "jeffreys_sigma2"):
        return np.zeros_like(grid, dtype=np.float64)

    jb = import_jaspbayes("Robust Bayesian T-Tests prior density")
    params = [float(p) for p in prior_spec.get("params", [])]
    bt = [int(v) for v in prior_spec.get("bounds_type", [0, 0])]
    sb = [float(v) for v in prior_spec.get("stan_bounds", [999.0, 999.0])]

    out = np.zeros(len(grid), dtype=np.float64)
    for i, x_raw in enumerate(grid.tolist()):
        if parameter == "rho" and transform_rho:
            r_val = float(logsdr_to_rho(x_raw))
            if not (1e-12 < r_val < 1.0 - 1e-12):
                continue
            jac = 2.0 * r_val * (1.0 - r_val)
            try:
                lp = jb.robtt_prior_logpdf(dist, params, bt, sb, r_val)
            except Exception:
                lp = -math.inf
            if math.isfinite(lp):
                out[i] = math.exp(lp) * jac
        elif parameter == "nu":
            nu_p = float(x_raw) - 2.0
            if nu_p <= 1e-12:
                continue
            try:
                lp = jb.robtt_prior_logpdf(dist, params, bt, sb, nu_p)
            except Exception:
                lp = -math.inf
            if math.isfinite(lp):
                out[i] = math.exp(lp)
        else:
            try:
                lp = jb.robtt_prior_logpdf(dist, params, bt, sb, float(x_raw))
            except Exception:
                lp = -math.inf
            if math.isfinite(lp):
                out[i] = math.exp(lp)
    return np.where(np.isfinite(out), np.maximum(out, 0.0), 0.0)


def _prior_default_range(
    prior_spec: Mapping[str, Any],
    *,
    parameter: str,
    transform_rho: bool = False,
) -> tuple[float, float]:
    """Compute a sensible plotting range `(lo, hi)` for a single prior distribution."""
    dist = str(prior_spec.get("distribution", "normal")).lower()
    params = [float(p) for p in prior_spec.get("params", [])]
    bounds = prior_spec.get("bounds", [-math.inf, math.inf])
    b_lo, b_hi = float(bounds[0]), float(bounds[1])

    if parameter == "rho":
        if transform_rho:
            z_lo = float(rho_to_logsdr(max(b_lo, 1e-4))) if b_lo > 0.0 else -3.0
            z_hi = float(rho_to_logsdr(min(b_hi, 1.0 - 1e-4))) if b_hi < 1.0 else 3.0
            lo, hi = max(-4.0, z_lo), min(4.0, z_hi)
            return (lo, hi) if lo < hi else (-3.0, 3.0)
        lo = max(0.0, b_lo) if math.isfinite(b_lo) else 0.0
        hi = min(1.0, b_hi) if math.isfinite(b_hi) else 1.0
        return (lo, hi) if lo < hi else (0.0, 1.0)

    # Estimate rough 0.5% - 99.5% interval for continuous distributions
    if dist == "normal":
        mu, sd = params[0], params[1]
        lo, hi = mu - 3.5 * sd, mu + 3.5 * sd
    elif dist == "cauchy":
        loc, sc = params[0], params[1]
        lo, hi = loc - 6.0 * sc, loc + 6.0 * sc
    elif dist == "t":
        df, loc, sc = params[0], params[1], params[2]
        q = float(sp_stats.t.ppf(0.99, df)) if df > 1.0 else 6.0
        q = min(q, 8.0)
        lo, hi = loc - q * sc, loc + q * sc
    elif dist == "lognormal":
        ml, sl = params[0], params[1]
        lo = max(0.0, math.exp(ml - 2.5 * sl))
        hi = min(math.exp(ml + 2.5 * sl), math.exp(ml) * 20.0 + 1.0)
    elif dist == "gamma":
        shape, rate = params[0], params[1]
        lo = max(0.0, float(sp_stats.gamma.ppf(0.005, a=shape, scale=1.0 / rate)))
        hi = float(sp_stats.gamma.ppf(0.99, a=shape, scale=1.0 / rate))
    elif dist == "invgamma":
        shape, scale = params[0], params[1]
        lo = max(0.0, float(sp_stats.invgamma.ppf(0.01, a=shape, scale=scale)))
        hi = min(float(sp_stats.invgamma.ppf(0.98, a=shape, scale=scale)), scale * 15.0 + 1.0)
    elif dist == "uniform":
        lo, hi = params[0], params[1]
    elif dist == "beta":
        lo, hi = 0.0, 1.0
    elif dist == "exponential":
        rate = params[0]
        lo, hi = 0.0, 5.0 / rate
    elif dist == "spike":
        loc = params[0]
        lo, hi = loc - 1.0, loc + 1.0
    else:
        lo, hi = -3.0, 3.0

    if math.isfinite(b_lo):
        lo = max(lo, b_lo)
    if math.isfinite(b_hi):
        hi = min(hi, b_hi)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        lo, hi = -3.0, 3.0

    if parameter == "nu":
        return (lo + 2.0, hi + 2.0)
    return (lo, hi)


def parameter_axis_label(parameter: str, *, transform_rho: bool = False) -> str:
    if parameter == "delta":
        return "Effect size (δ)"
    if parameter == "rho":
        return "log(Standard deviation ratio)" if transform_rho else "Precision allocation (ρ)"
    if parameter == "nu":
        return "Degrees of freedom (ν)"
    return jg.decode_label(parameter)


# ── 1. Standalone Prior Distribution Plot ────────────────────────────────────


def prior_distribution_plot(
    prior_spec: Mapping[str, Any],
    *,
    parameter: str,
    transform_rho: bool = False,
    label_text: str = "",
    width: int = 420,
    height: int = 280,
) -> alt.LayerChart | alt.Chart:
    """Build a theme-free Vega-Lite v6 prior distribution plot (continuous curve or point-mass spike)."""
    x_title = parameter_axis_label(parameter, transform_rho=transform_rho)
    dist = str(prior_spec.get("distribution", "none")).lower()

    if dist in ("spike", "point"):
        raw_loc = float(prior_spec["params"][0])
        if parameter == "rho" and transform_rho:
            loc = float(rho_to_logsdr(raw_loc))
            lo, hi = min(loc - 1.5, -2.5), max(loc + 1.5, 2.5)
        elif parameter == "rho":
            loc = raw_loc
            lo, hi = 0.0, 1.0
        elif parameter == "nu":
            loc = raw_loc  # already shifted +2 in engine params
            lo, hi = max(2.0, loc - 5.0), loc + 5.0
        else:
            loc = raw_loc
            lo, hi = loc - 1.5, loc + 1.5

        x_enc = alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[lo, hi], zero=False))
        y_enc = alt.Y("prob:Q", title="Probability", scale=alt.Scale(domain=[0.0, 1.1]))
        df_seg = pl.DataFrame({"x": [loc], "y0": [0.0], "prob": [1.0], "label": [label_text or f"Spike({loc:g})"]})
        rule = (
            alt.Chart(df_seg)
            .mark_rule(strokeWidth=2.4, clip=True)
            .encode(x=x_enc, y=alt.Y("y0:Q", title="Probability", scale=alt.Scale(domain=[0.0, 1.1])), y2="prob:Q")
        )
        pt = (
            alt.Chart(df_seg)
            .mark_point(filled=True, size=90, clip=True)
            .encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("label:N", title="Prior"),
                    alt.Tooltip("x:Q", format=".4f", title=x_title),
                    alt.Tooltip("prob:Q", format=".3f", title="Probability"),
                ],
            )
        )
        return alt.layer(rule, pt).properties(width=width, height=height)

    lo, hi = _prior_default_range(prior_spec, parameter=parameter, transform_rho=transform_rho)
    eps = 1e-4 * (hi - lo)
    grid = np.linspace(lo + eps, hi - eps, 300)
    dens = eval_prior_density_on_grid(prior_spec, grid, parameter=parameter, transform_rho=transform_rho)
    peak = float(np.max(dens)) if dens.size > 0 else 1.0
    if not math.isfinite(peak) or peak <= 0.0:
        peak = 1.0

    df = pl.DataFrame({"x": grid.tolist(), "density": dens.tolist()})
    x_enc = alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[lo, hi], zero=False))
    y_enc = alt.Y("density:Q", title="Density", scale=alt.Scale(domain=[0.0, peak * 1.12]))

    area = alt.Chart(df).mark_area(opacity=0.22, clip=True).encode(x=x_enc, y=y_enc)
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("x:Q", format=".4f", title=x_title),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
    )
    return alt.layer(area, line).properties(width=width, height=height)


# ── 2. Model-Averaged / Conditional Prior & Posterior Distribution Plot ──────


def posterior_and_prior_plot(
    draws: Sequence[float] | np.ndarray,
    model_metas: Sequence[Mapping[str, Any]],
    model_results: Sequence[Mapping[str, Any]],
    *,
    parameter: str,
    conditional: bool = False,
    show_prior: bool = True,
    transform_rho: bool = False,
    ci_width: float = 0.95,
    width: int = 520,
    height: int = 320,
) -> alt.LayerChart:
    """Build a theme-free Vega-Lite v6 Prior & Posterior plot supporting spike-and-slab mixtures & CrI bars."""
    x_title = parameter_axis_label(parameter, transform_rho=transform_rho)

    # Filter models relevant to averaged vs conditional
    null_flag_key = {"delta": "is_delta_null", "rho": "is_rho_null", "nu": "is_nu_null"}[parameter]
    prior_key = {"delta": "prior_delta", "rho": "prior_rho", "nu": "prior_nu"}[parameter]

    selected_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for meta, mres in zip(model_metas, model_results):
        if conditional and bool(meta[null_flag_key]):
            continue
        selected_pairs.append((meta, mres))

    # Prior & posterior mixture weights over selected models
    raw_prior_w = np.array([float(mres["prior_prob"]) for _, mres in selected_pairs], dtype=np.float64)
    raw_post_w = np.array([float(mres["post_prob"]) for _, mres in selected_pairs], dtype=np.float64)
    prior_w = raw_prior_w / raw_prior_w.sum() if raw_prior_w.sum() > 0 else np.ones(len(selected_pairs)) / max(len(selected_pairs), 1)
    post_w = raw_post_w / raw_post_w.sum() if raw_post_w.sum() > 0 else prior_w

    # Identify spike locations and continuous vs spike masses
    prior_spikes: dict[float, float] = {}
    post_spikes: dict[float, float] = {}
    prior_cont_models: list[tuple[Mapping[str, Any], float]] = []
    has_nu_normal_spike = False
    post_nu_normal_prob = 0.0

    for (meta, _), pw, postw in zip(selected_pairs, prior_w.tolist(), post_w.tolist()):
        pspec = meta[prior_key]
        dist = str(pspec.get("distribution", "none")).lower()
        if dist == "none":
            if parameter == "nu":
                # Classic RoBTT maps Normal models (nu = +inf) to a discrete spike at nu = 0
                has_nu_normal_spike = True
                prior_spikes[0.0] = prior_spikes.get(0.0, 0.0) + pw
                post_spikes[0.0] = post_spikes.get(0.0, 0.0) + postw
                post_nu_normal_prob += postw
            else:
                prior_spikes[math.inf] = prior_spikes.get(math.inf, 0.0) + pw
                post_spikes[math.inf] = post_spikes.get(math.inf, 0.0) + postw
        elif dist in ("spike", "point"):
            loc = float(pspec["params"][0])
            if parameter == "rho" and transform_rho:
                loc = float(rho_to_logsdr(loc))
            loc_key = round(loc, 9)
            prior_spikes[loc_key] = prior_spikes.get(loc_key, 0.0) + pw
            post_spikes[loc_key] = post_spikes.get(loc_key, 0.0) + postw
        else:
            prior_cont_models.append((pspec, pw))

    raw_draws = np.asarray(draws, dtype=np.float64)
    raw_draws = raw_draws[~np.isnan(raw_draws)]

    if parameter == "rho" and transform_rho:
        plot_draws = np.asarray(rho_to_logsdr(raw_draws[np.isfinite(raw_draws)]), dtype=np.float64)
    else:
        plot_draws = raw_draws[np.isfinite(raw_draws)]

    # Separate finite continuous draws from exact point-mass spike draws
    finite_spike_locs = [k for k in set(prior_spikes.keys()) | set(post_spikes.keys()) if math.isfinite(k)]
    is_spike_draw = np.zeros(plot_draws.size, dtype=bool)
    for sloc in finite_spike_locs:
        if parameter == "nu" and has_nu_normal_spike and abs(sloc) <= 1e-12:
            continue
        is_spike_draw |= np.abs(plot_draws - sloc) <= 1e-9
    cont_draws = plot_draws[~is_spike_draw]

    p_post_cont = max(0.0, 1.0 - sum(post_spikes.values()))
    p_prior_cont = max(0.0, 1.0 - sum(prior_spikes.values()))

    # Determine x-axis domain cleanly
    lo_candidates: list[float] = []
    hi_candidates: list[float] = []
    if cont_draws.size >= 2:
        q_lo, q_hi = np.percentile(cont_draws, [0.5, 99.5])
        span = max(float(q_hi - q_lo), 0.1)
        lo_candidates.append(float(q_lo) - 0.15 * span)
        hi_candidates.append(float(q_hi) + 0.15 * span)
    for sloc in finite_spike_locs:
        if parameter == "nu" and has_nu_normal_spike and abs(sloc) <= 1e-12:
            continue
        lo_candidates.append(sloc - 0.25)
        hi_candidates.append(sloc + 0.25)
    if not lo_candidates:
        for pspec, _ in prior_cont_models:
            plo, phi = _prior_default_range(pspec, parameter=parameter, transform_rho=transform_rho)
            lo_candidates.append(plo)
            hi_candidates.append(phi)

    if parameter == "rho" and not transform_rho:
        x_lo, x_hi = 0.0, 1.0
        lb_kde, ub_kde = 0.0, 1.0
    elif parameter == "rho" and transform_rho:
        lo_all = lo_candidates + ([-3.0] if (show_prior or prior_cont_models) else [])
        hi_all = hi_candidates + ([3.0] if (show_prior or prior_cont_models) else [])
        x_lo = max(-5.0, min(lo_all) if lo_all else -3.0)
        x_hi = min(5.0, max(hi_all) if hi_all else 3.0)
        if x_hi - x_lo < 0.5:
            mid = 0.5 * (x_lo + x_hi)
            x_lo, x_hi = mid - 0.5, mid + 0.5
        lb_kde, ub_kde = None, None
    elif parameter == "nu":
        x_lo = 0.0 if has_nu_normal_spike else 2.0
        x_hi = max(hi_candidates) if hi_candidates else 8.0
        x_hi = max(x_hi, 8.0)
        if has_nu_normal_spike and x_hi > 8.05:
            nice_brks = [float(v) for v in jg.pretty_breaks(0.0, float(x_hi), n=5) if v >= 0.0]
            if nice_brks and nice_brks[-1] >= x_hi:
                x_hi = float(nice_brks[-1])
        lb_kde, ub_kde = 2.0, None
    else:
        if show_prior and prior_cont_models:
            for pspec, _ in prior_cont_models:
                bounds = pspec.get("bounds", [-math.inf, math.inf])
                b_lo, b_hi = float(bounds[0]), float(bounds[1])
                if b_lo < 0.0:
                    lo_candidates.append(max(b_lo, -2.5) if math.isfinite(b_lo) else -2.5)
                if b_hi > 0.0:
                    hi_candidates.append(min(b_hi, 2.5) if math.isfinite(b_hi) else 2.5)
        x_lo = min(lo_candidates) if lo_candidates else -2.5
        x_hi = max(hi_candidates) if hi_candidates else 2.5
        if x_hi - x_lo < 0.2:
            mid = 0.5 * (x_lo + x_hi)
            x_lo, x_hi = mid - 0.5, mid + 0.5
        lb_kde, ub_kde = None, None

    if parameter == "nu":
        cont_lo = 2.0
        eps = 1e-4 * max(x_hi - cont_lo, 1.0)
        grid_inner = np.linspace(cont_lo + eps, x_hi - eps, 280)
        post_inner = np.zeros_like(grid_inner)
        if cont_draws.size >= 2 and p_post_cont > 1e-9:
            post_inner = _smooth_kde(cont_draws, grid_inner, lower_bound=lb_kde, upper_bound=ub_kde) * p_post_cont
        prior_inner = np.zeros_like(grid_inner)
        if show_prior and prior_cont_models and p_prior_cont > 1e-9:
            for pspec, pw in prior_cont_models:
                prior_inner += eval_prior_density_on_grid(
                    pspec, grid_inner, parameter=parameter, transform_rho=transform_rho
                ) * pw
        # Anchor Student-t slab cleanly at (2.0, 0.0) so curves rise from 0 at nu = 2 and leave [0, 2) open
        grid = np.concatenate((np.array([cont_lo], dtype=np.float64), grid_inner))
        post_dens = np.concatenate((np.array([0.0], dtype=np.float64), post_inner))
        prior_dens = np.concatenate((np.array([0.0], dtype=np.float64), prior_inner))
    else:
        eps = 1e-4 * (x_hi - x_lo)
        grid = np.linspace(x_lo + eps, x_hi - eps, 280)

        post_dens = np.zeros_like(grid)
        if cont_draws.size >= 2 and p_post_cont > 1e-9:
            post_dens = _smooth_kde(cont_draws, grid, lower_bound=lb_kde, upper_bound=ub_kde) * p_post_cont

        prior_dens = np.zeros_like(grid)
        if show_prior and prior_cont_models and p_prior_cont > 1e-9:
            for pspec, pw in prior_cont_models:
                prior_dens += eval_prior_density_on_grid(
                    pspec, grid, parameter=parameter, transform_rho=transform_rho
                ) * pw

    has_cont_curve = bool(float(np.max(post_dens)) > 1e-9 or (show_prior and float(np.max(prior_dens)) > 1e-9))
    max_curve_y = max(float(np.max(post_dens)), float(np.max(prior_dens)) if show_prior else 0.0)
    y_ref_scale = max_curve_y if has_cont_curve else 1.0

    # Summary quantiles for CrI bar (only when finite)
    alpha = 0.5 * (1.0 - min(max(ci_width, 0.0), 1.0))
    ci_lo = ci_hi = med = None
    if plot_draws.size > 0 and (parameter != "nu" or post_nu_normal_prob < 1.0 - alpha):
        # Compute CrI on all draws (including +inf for nu if present)
        if parameter == "nu" and np.any(np.isposinf(raw_draws)):
            s_all = np.sort(raw_draws)
            m_q = sorted_quantile_allow_inf(s_all, 0.5)
            l_q = sorted_quantile_allow_inf(s_all, alpha)
            u_q = sorted_quantile_allow_inf(s_all, 1.0 - alpha)
            if math.isfinite(m_q):
                med = m_q
            if math.isfinite(l_q) and math.isfinite(u_q):
                ci_lo, ci_hi = l_q, u_q
        else:
            med = float(np.quantile(plot_draws, 0.5))
            ci_lo = float(np.quantile(plot_draws, alpha))
            ci_hi = float(np.quantile(plot_draws, 1.0 - alpha))

    has_cri = ci_lo is not None and ci_hi is not None and math.isfinite(ci_lo) and math.isfinite(ci_hi)
    ci_pct = int(round(ci_width * 100))

    # Finite point-mass spikes (true probabilities on [0, 1], drawn taller-first so both arrows show)
    spike_rows: list[dict[str, Any]] = []
    for sloc in sorted(finite_spike_locs):
        p_post_s = post_spikes.get(sloc, 0.0)
        p_prior_s = prior_spikes.get(sloc, 0.0)
        is_nu_zero_spike = parameter == "nu" and has_nu_normal_spike and abs(sloc) <= 1e-12
        loc_rows: list[dict[str, Any]] = []
        if p_post_s > 1e-6 or (is_nu_zero_spike and p_prior_s > 1e-6):
            loc_rows.append(
                {
                    "x": float(sloc),
                    "y0": 0.0,
                    "prob": float(max(0.0, p_post_s)),
                    "curve": "Posterior",
                }
            )
        if show_prior and p_prior_s > 1e-6:
            loc_rows.append(
                {
                    "x": float(sloc),
                    "y0": 0.0,
                    "prob": float(p_prior_s),
                    "curve": "Prior",
                }
            )
        # Draw taller spike behind shorter spike so both stems and arrowheads remain clearly legible
        loc_rows.sort(key=lambda r: float(r["prob"]), reverse=True)
        spike_rows.extend(loc_rows)

    has_spikes = len(spike_rows) > 0
    is_dual_axis = has_cont_curve and has_spikes

    if parameter == "nu" and has_nu_normal_spike:
        nu_ticks = [0.0, 2.0, 4.0, 6.0, 8.0] if x_hi <= 8.05 else [float(v) for v in jg.pretty_breaks(0.0, float(x_hi), n=5) if 0.0 <= v <= x_hi + 1e-6]
        if 0.0 not in nu_ticks:
            nu_ticks = [0.0] + nu_ticks
        x_scale = alt.Scale(domain=[0.0, float(x_hi)], zero=False, nice=False)
        x_enc = alt.X("x:Q", axis=alt.Axis(title=x_title, values=nu_ticks), scale=x_scale)
    else:
        x_scale = alt.Scale(domain=[float(x_lo), float(x_hi)], zero=False)
        x_enc = alt.X("x:Q", axis=alt.Axis(title=x_title, tickCount=6), scale=x_scale)

    curve_domain = ["Posterior", "Prior"] if show_prior else ["Posterior"]
    dash_range = [[1, 0], [6, 4]] if show_prior else [[1, 0]]
    legend_cfg = alt.Legend(
        title="Distribution",
        symbolType="stroke",
        symbolStrokeWidth=2.5,
        symbolSize=625,
        symbolOpacity=1.0,
    )
    color_enc = alt.Color(
        "curve:N",
        title="Distribution",
        sort=curve_domain,
        legend=legend_cfg,
    )
    dash_enc = alt.StrokeDash(
        "curve:N",
        title="Distribution",
        sort=curve_domain,
        scale=alt.Scale(domain=curve_domain, range=dash_range),
        legend=legend_cfg,
    )

    y_top = y_ref_scale * (1.26 if has_cri else 1.12)
    y_dens_scale = alt.Scale(domain=[0.0, float(y_top)], zero=True)
    y_dens_axis = alt.Axis(title="Density", orient="left")
    y_dens_enc = alt.Y("y:Q", axis=y_dens_axis, scale=y_dens_scale)

    density_layers: list[alt.Chart] = []
    if has_cont_curve:
        curve_rows_x: list[float] = []
        curve_rows_y: list[float] = []
        curve_rows_lbl: list[str] = []
        if float(np.max(post_dens)) > 1e-9:
            curve_rows_x.extend(grid.tolist())
            curve_rows_y.extend(post_dens.tolist())
            curve_rows_lbl.extend(["Posterior"] * len(grid))
            post_area_df = pl.DataFrame({"x": grid.tolist(), "y": post_dens.tolist()})
            density_layers.append(
                alt.Chart(post_area_df)
                .mark_area(opacity=0.16, clip=True)
                .encode(x=x_enc, y=y_dens_enc)
            )
        if show_prior and float(np.max(prior_dens)) > 1e-9:
            curve_rows_x.extend(grid.tolist())
            curve_rows_y.extend(prior_dens.tolist())
            curve_rows_lbl.extend(["Prior"] * len(grid))

        if curve_rows_x:
            cdf = pl.DataFrame({"x": curve_rows_x, "y": curve_rows_y, "curve": curve_rows_lbl})
            density_layers.append(
                alt.Chart(cdf)
                .mark_line(strokeWidth=2.0, clip=True)
                .encode(
                    x=x_enc,
                    y=y_dens_enc,
                    color=color_enc,
                    strokeDash=dash_enc,
                    tooltip=[
                        alt.Tooltip("curve:N", title="Distribution"),
                        alt.Tooltip("x:Q", format=".4f", title=x_title),
                        alt.Tooltip("y:Q", format=".4f", title="Density"),
                    ],
                )
            )

    def _build_cri_layers(bar_y_val: float, y_axis_cfg: alt.Axis, y_scale_cfg: alt.Scale) -> list[alt.Chart]:
        if not has_cri:
            return []
        assert ci_lo is not None and ci_hi is not None
        y_ci_enc = alt.Y("y:Q", axis=y_axis_cfg, scale=y_scale_cfg)
        ci_df = pl.DataFrame({"x": [ci_lo], "x2": [ci_hi], "y": [bar_y_val]})
        caps_df = pl.DataFrame({"x": [ci_lo, ci_hi], "y": [bar_y_val, bar_y_val]})
        out_ci: list[alt.Chart] = [
            alt.Chart(ci_df)
            .mark_rule(strokeWidth=2.0, clip=True)
            .encode(
                x=x_enc,
                x2="x2:Q",
                y=y_ci_enc,
                tooltip=[
                    alt.Tooltip("x:Q", format=".4f", title=f"{ci_pct}% CI Lower"),
                    alt.Tooltip("x2:Q", format=".4f", title=f"{ci_pct}% CI Upper"),
                ],
            ),
            alt.Chart(caps_df)
            .mark_tick(orient="vertical", thickness=2.0, size=10, clip=True)
            .encode(x=x_enc, y=y_ci_enc),
        ]
        if med is not None and math.isfinite(med):
            med_df = pl.DataFrame({"x": [med], "y": [bar_y_val]})
            out_ci.append(
                alt.Chart(med_df)
                .mark_point(filled=True, size=70, opacity=1.0, clip=True)
                .encode(
                    x=x_enc,
                    y=y_ci_enc,
                    tooltip=[alt.Tooltip("x:Q", format=".4f", title="Posterior Median")],
                )
            )
        return out_ci

    prob_layers: list[alt.Chart] = []
    if has_spikes:
        max_spike_prob = max(float(r["prob"]) for r in spike_rows)
        prob_top = max(max_spike_prob * 1.16, 0.05)
        y_prob_scale = alt.Scale(domain=[0.0, float(prob_top)], zero=True, nice=False)
        y_prob_axis = (
            alt.Axis(title="Probability", orient="right", grid=False, tickCount=6)
            if is_dual_axis
            else alt.Axis(title="Probability", orient="left", tickCount=6)
        )
        sdf = pl.DataFrame(spike_rows)
        prob_layers.append(
            alt.Chart(sdf)
            .mark_rule(strokeWidth=2.2, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("y0:Q", axis=y_prob_axis, scale=y_prob_scale),
                y2="prob:Q",
                color=color_enc,
                strokeDash=dash_enc,
            )
        )
        prob_layers.append(
            alt.Chart(sdf)
            .mark_point(shape="triangle-up", filled=True, size=110, opacity=1.0, clip=True)
            .encode(
                x=x_enc,
                y=alt.Y("prob:Q", axis=y_prob_axis, scale=y_prob_scale),
                color=color_enc,
                tooltip=[
                    alt.Tooltip("curve:N", title="Point Mass"),
                    alt.Tooltip("x:Q", format=".4f", title=x_title),
                    alt.Tooltip("prob:Q", format=".4f", title="Probability Mass"),
                ],
            )
        )
        if not has_cont_curve and has_cri:
            prob_layers.extend(_build_cri_layers(max_spike_prob * 1.08, y_prob_axis, y_prob_scale))

    if has_cont_curve and has_cri:
        density_layers.extend(_build_cri_layers(y_ref_scale * 1.15, y_dens_axis, y_dens_scale))

    if is_dual_axis:
        dens_group = (
            alt.layer(*density_layers).resolve_scale(y="shared")
            if len(density_layers) > 1
            else density_layers[0]
        )
        prob_group = (
            alt.layer(*prob_layers).resolve_scale(y="shared")
            if len(prob_layers) > 1
            else prob_layers[0]
        )
        chart = (
            alt.layer(dens_group, prob_group)
            .resolve_scale(y="independent", color="shared", strokeDash="shared")
            .resolve_legend(color="shared", strokeDash="shared")
        )
    elif density_layers:
        chart = alt.layer(*density_layers)
        if len(density_layers) > 1:
            chart = chart.resolve_scale(color="shared", strokeDash="shared").resolve_legend(
                color="shared", strokeDash="shared"
            )
    elif prob_layers:
        chart = alt.layer(*prob_layers)
        if len(prob_layers) > 1:
            chart = chart.resolve_scale(color="shared", strokeDash="shared").resolve_legend(
                color="shared", strokeDash="shared"
            )
    else:
        empty_df = pl.DataFrame({"x": [x_lo, x_hi], "y": [0.0, 0.0]})
        chart = alt.layer(alt.Chart(empty_df).mark_line(clip=True).encode(x=x_enc, y=y_dens_enc))

    props: dict[str, Any] = {"width": width, "height": height}
    if has_cri and med is not None and math.isfinite(med):
        props["title"] = alt.TitleParams(
            text=f"median = {med:.3f}, {ci_pct}% CI: [{ci_lo:.3f}, {ci_hi:.3f}]",
            fontWeight="normal",
            fontSize=11,
            anchor="middle",
        )
    return chart.properties(**props)


# ── 3. Individual Models Forest / Point-Interval Plot ────────────────────────


def individual_models_forest_plot(
    rows: Sequence[Mapping[str, Any]],
    *,
    parameter_label: str,
    reference_value: float = 0.0,
    ci_width: float = 0.95,
    width: int = 480,
) -> alt.LayerChart:
    """Build a theme-free horizontal forest plot comparing per-model and model-averaged estimates."""
    ci_pct = int(round(ci_width * 100))
    x_title = f"{jg.decode_label(parameter_label)} ({ci_pct}% CI)"
    labels = [str(r["label"]) for r in rows]
    df = pl.DataFrame(
        {
            "label": labels,
            "estimate": [float(r["estimate"]) for r in rows],
            "ci_lo": [float(r["ci_lo"]) for r in rows],
            "ci_hi": [float(r["ci_hi"]) for r in rows],
            "post_prob": [float(r["post_prob"]) for r in rows],
            "kind": [str(r.get("kind", "Model")) for r in rows],
        }
    )

    y_enc = alt.Y("label:N", title="Model", sort=labels)
    x_scale = alt.Scale(zero=False)
    color_enc = alt.Color("kind:N", title="Estimate", legend=alt.Legend(title="Estimate"))

    tt = [
        alt.Tooltip("label:N", title="Model"),
        alt.Tooltip("estimate:Q", format=".4f", title="Median"),
        alt.Tooltip("ci_lo:Q", format=".4f", title=f"{ci_pct}% CI Lower"),
        alt.Tooltip("ci_hi:Q", format=".4f", title=f"{ci_pct}% CI Upper"),
        alt.Tooltip("post_prob:Q", format=".4f", title="P(M | data)"),
    ]

    ref_rule = (
        alt.Chart(pl.DataFrame({"x": [float(reference_value)]}))
        .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2, clip=True)
        .encode(x=alt.X("x:Q", title=x_title, scale=x_scale))
    )
    intervals = (
        alt.Chart(df)
        .mark_rule(strokeWidth=1.8, clip=True)
        .encode(
            y=y_enc,
            x=alt.X("ci_lo:Q", title=x_title, scale=x_scale),
            x2="ci_hi:Q",
            color=color_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=85, clip=True)
        .encode(
            y=y_enc,
            x=alt.X("estimate:Q", title=x_title, scale=x_scale),
            color=color_enc,
            tooltip=tt,
        )
    )
    height = max(180, min(560, 38 * len(rows) + 64))
    return (
        alt.layer(ref_rule, intervals, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=width, height=height)
    )


# ── 4. MCMC Diagnostics Plots (Trace, Autocorrelation, Chain Densities) ──────


def _downsample_chain_minmax(
    iters: np.ndarray,
    vals: np.ndarray,
    max_points: int,
) -> tuple[list[int], list[float]]:
    """Keep all finite draws if `<= max_points`, else preserve per-bucket min/max spikes in chronological order."""
    mask = np.isfinite(vals)
    fin_iters = iters[mask]
    fin_vals = vals[mask]
    n_fin = int(fin_vals.size)
    if n_fin == 0:
        return [], []
    if n_fin <= max_points:
        return fin_iters.tolist(), [float(v) for v in fin_vals.tolist()]

    n_buckets = max(1, int(max_points) // 2)
    edges = np.linspace(0, n_fin, n_buckets + 1, dtype=int)
    out_iters: list[int] = []
    out_vals: list[float] = []
    for b in range(n_buckets):
        s = int(edges[b])
        e = int(edges[b + 1])
        if e <= s:
            continue
        seg = fin_vals[s:e]
        i_min = s + int(np.argmin(seg))
        i_max = s + int(np.argmax(seg))
        if i_min == i_max:
            out_iters.append(int(fin_iters[i_min]))
            out_vals.append(float(fin_vals[i_min]))
        elif i_min < i_max:
            out_iters.append(int(fin_iters[i_min]))
            out_vals.append(float(fin_vals[i_min]))
            out_iters.append(int(fin_iters[i_max]))
            out_vals.append(float(fin_vals[i_max]))
        else:
            out_iters.append(int(fin_iters[i_max]))
            out_vals.append(float(fin_vals[i_max]))
            out_iters.append(int(fin_iters[i_min]))
            out_vals.append(float(fin_vals[i_min]))
    return out_iters, out_vals


def mcmc_trace_plot(
    chains_2d: np.ndarray,
    *,
    parameter_label: str,
    warmup: int = 0,
    thin: int = 1,
    max_total_points: int = 2400,
    width: int = 440,
    height: int = 280,
) -> alt.Chart:
    """Build a multi-chain MCMC trace plot kept strictly inline (`<= max_total_points` rows across all chains)."""
    n_chains, n_draws = chains_2d.shape
    eff_warmup = max(0, int(warmup))
    eff_thin = max(1, int(thin))
    iters = eff_warmup + 1 + np.arange(n_draws, dtype=int) * eff_thin
    max_per_chain = max(2, int(max_total_points) // max(1, n_chains))

    rows_iter: list[int] = []
    rows_val: list[float] = []
    rows_chain: list[str] = []
    chain_order = [f"Chain {c + 1}" for c in range(n_chains)]
    for c in range(n_chains):
        c_iters, c_vals = _downsample_chain_minmax(iters, chains_2d[c], max_per_chain)
        if not c_iters:
            continue
        cname = chain_order[c]
        rows_iter.extend(c_iters)
        rows_val.extend(c_vals)
        rows_chain.extend([cname] * len(c_iters))
    df = pl.DataFrame({"iter": rows_iter, "value": rows_val, "chain": rows_chain})
    lbl = jg.decode_label(parameter_label)
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=1.0, opacity=0.78, clip=True)
        .encode(
            x=alt.X("iter:Q", title="Iteration", scale=alt.Scale(zero=False)),
            y=alt.Y("value:Q", title=lbl, scale=alt.Scale(zero=False)),
            color=alt.Color("chain:N", title="Chain", sort=chain_order),
            tooltip=[
                alt.Tooltip("chain:N", title="Chain"),
                alt.Tooltip("iter:Q", title="Iteration"),
                alt.Tooltip("value:Q", format=".4f", title=lbl),
            ],
        )
        .properties(width=width, height=height)
    )


def _chain_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Exact normalized autocorrelation for lags `0..max_lag` via `jasp_stats.compute_sample_acf`."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    out = np.zeros(max_lag + 1, dtype=np.float64)
    if arr.size < 2:
        return out
    _, acf = jasp_stats.compute_sample_acf(arr, max_lag=max_lag)
    if not bool(np.all(np.isfinite(acf))):
        out[0] = 1.0
        return out
    k = min(len(acf), max_lag + 1)
    out[:k] = np.clip(acf[:k], -1.0, 1.0)
    return out


def mcmc_acf_plot(
    chains_2d: np.ndarray,
    *,
    parameter_label: str,
    max_lag: int = 30,
    width: int = 440,
    height: int = 280,
) -> alt.LayerChart:
    """Build a theme-free multi-chain average autocorrelation plot for lags `0..max_lag`."""
    n_chains, n_draws = chains_2d.shape
    eff_lag = min(max_lag, max(1, n_draws - 1))
    acfs = np.vstack([_chain_acf(chains_2d[c], eff_lag) for c in range(n_chains)])
    mean_acf = np.mean(acfs, axis=0)
    lags = np.arange(0, eff_lag + 1, dtype=int)

    lbl = jg.decode_label(parameter_label)
    y_title = f"Autocorrelation ({lbl})"
    x_enc = alt.X("lag:Q", title="Lag", scale=alt.Scale(domain=[0, eff_lag]))
    y_scale = alt.Scale(domain=[-1.0, 1.0])
    y_enc = alt.Y("acf:Q", title=y_title, scale=y_scale)

    avg_df = pl.DataFrame({"lag": lags.tolist(), "acf": mean_acf.tolist(), "y0": [0.0] * len(lags)})
    zero_rule = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(strokeDash=[4, 4], opacity=0.6, strokeWidth=1.1, clip=True)
        .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
    )
    stems = (
        alt.Chart(avg_df)
        .mark_rule(strokeWidth=2.4, clip=True)
        .encode(
            x=x_enc,
            y=alt.Y("y0:Q", title=y_title, scale=y_scale),
            y2="acf:Q",
        )
    )
    pts = (
        alt.Chart(avg_df)
        .mark_point(filled=True, size=55, clip=True)
        .encode(
            x=x_enc,
            y=y_enc,
            tooltip=[
                alt.Tooltip("lag:Q", title="Lag"),
                alt.Tooltip("acf:Q", format=".4f", title="Average ACF"),
            ],
        )
    )
    return alt.layer(zero_rule, stems, pts).properties(width=width, height=height)


def mcmc_chain_density_plot(
    chains_2d: np.ndarray,
    *,
    parameter_label: str,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    width: int = 440,
    height: int = 280,
) -> alt.Chart:
    """Build a theme-free per-chain posterior sample density overlay plot."""
    all_fin = chains_2d[np.isfinite(chains_2d)]
    if all_fin.size < 2:
        raise ValueError("Insufficient finite draws for chain density plot.")
    q_lo, q_hi = np.percentile(all_fin, [0.5, 99.5])
    span = max(float(q_hi - q_lo), 1e-3)
    x_lo = float(q_lo) - 0.1 * span
    x_hi = float(q_hi) + 0.1 * span
    if lower_bound is not None and math.isfinite(lower_bound):
        x_lo = max(x_lo, lower_bound)
    if upper_bound is not None and math.isfinite(upper_bound):
        x_hi = min(x_hi, upper_bound)
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0

    grid = np.linspace(x_lo, x_hi, 200)
    rows_x: list[float] = []
    rows_d: list[float] = []
    rows_c: list[str] = []
    for c in range(chains_2d.shape[0]):
        dens = _smooth_kde(chains_2d[c], grid, lower_bound=lower_bound, upper_bound=upper_bound)
        cname = f"Chain {c + 1}"
        rows_x.extend(grid.tolist())
        rows_d.extend(dens.tolist())
        rows_c.extend([cname] * len(grid))

    lbl = jg.decode_label(parameter_label)
    df = pl.DataFrame({"x": rows_x, "density": rows_d, "chain": rows_c})
    return (
        alt.Chart(df)
        .mark_line(strokeWidth=1.8, opacity=0.85, clip=True)
        .encode(
            x=alt.X("x:Q", title=lbl, scale=alt.Scale(domain=[x_lo, x_hi], zero=False)),
            y=alt.Y("density:Q", title="Density", scale=alt.Scale(zero=True)),
            color=alt.Color("chain:N", title="Chain"),
            tooltip=[
                alt.Tooltip("chain:N", title="Chain"),
                alt.Tooltip("x:Q", format=".4f", title=lbl),
                alt.Tooltip("density:Q", format=".4f", title="Density"),
            ],
        )
        .properties(width=width, height=height)
    )
