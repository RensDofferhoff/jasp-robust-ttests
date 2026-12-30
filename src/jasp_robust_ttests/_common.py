"""Shared QML unwrapping, safe formula evaluation, prior/model grid builders, and statistical helpers for `jaspRobustTTestsNeo`."""

from __future__ import annotations

import ast
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import polars as pl
from scipy.special import expit

import jasp

AnalysisKind = Literal["averaged", "robust", "truncated"]
PriorRole = Literal["delta", "rho", "nu", "mu", "sigma2"]


# ── QML Wire Unwrapping & Coercion ───────────────────────────────────────────


def unwrap_jasp_float(val: Any) -> Any:
    """Recursively unwrap JASP wire float sentinels `{"$jaspFloat": "Inf" | "-Inf" | "NaN"}`."""
    if isinstance(val, dict):
        if "$jaspFloat" in val and len(val) == 1:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return math.inf
            if tag in ("-inf", "-infinity"):
                return -math.inf
            if tag in ("nan", "na"):
                return math.nan
            try:
                return float(val["$jaspFloat"])
            except (TypeError, ValueError):
                return math.nan
        return {k: unwrap_jasp_float(v) for k, v in val.items()}
    if isinstance(val, list):
        return [unwrap_jasp_float(x) for x in val]
    return val


def unwrap_qml(val: Any) -> Any:
    """Unwrap `{value, types}` / `{value, optionKey}` / `{"$jaspFloat": ...}` envelopes."""
    v = unwrap_jasp_float(val)
    if isinstance(v, dict) and "value" in v and ("types" in v or "optionKey" in v):
        return unwrap_jasp_float(v["value"])
    return v


def unwrap_component_scalar(val: Any) -> Any:
    """Unwrap QML `ComponentsList` 1-element list envelopes (e.g. `["0.5"]` -> `"0.5"`)."""
    v = unwrap_qml(val)
    while isinstance(v, list) and len(v) == 1:
        v = unwrap_qml(v[0])
    if isinstance(v, list) and len(v) == 0:
        return None
    return v


def coerce_single_str(val: Any, default: str = "") -> str:
    v = unwrap_component_scalar(val)
    if v is None:
        return default
    if isinstance(v, list):
        first = unwrap_component_scalar(v[0]) if v else None
        return str(first) if first is not None else default
    return str(v)


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_component_scalar(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif u is not None and not isinstance(u, (dict, list)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no", ""):
            return False
    return default


def coerce_int(val: Any, default: int = 0) -> int:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    try:
        f = float(v)
        if not math.isfinite(f):
            return default
        return int(round(f))
    except (TypeError, ValueError):
        return default


def coerce_float(val: Any, default: float = 0.0) -> float:
    v = unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    f = coerce_float(val, default)
    if not math.isfinite(f) or f <= 0.0:
        return default
    if 1.0 < f < 100.0:
        f = f / 100.0
    if f >= 1.0:
        return default
    return f


# ── Safe AST Math Formula Evaluator (for QML FormulaField values) ────────────


_SAFE_CONSTANTS: dict[str, float] = {
    "inf": math.inf,
    "infinity": math.inf,
    "nan": math.nan,
    "pi": math.pi,
    "e": math.e,
}

_SAFE_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pow": math.pow,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError(f"Unsupported constant in formula: {node.value!r}")
    if isinstance(node, ast.Name):
        key = node.id.strip().lower()
        if key in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[key]
        raise ValueError(f"Unknown symbol '{node.id}' in formula.")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Unsupported unary operator in formula.")
    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0.0:
                raise ValueError("Division by zero in formula.")
            return left / right
        if isinstance(node.op, ast.Pow):
            return math.pow(left, right)
        raise ValueError("Unsupported binary operator in formula.")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Unsupported function call in formula.")
        fn_name = node.func.id.strip().lower()
        if fn_name not in _SAFE_FUNCS:
            raise ValueError(f"Unknown function '{node.func.id}' in formula.")
        args = [_eval_ast_node(a) for a in node.args]
        return float(_SAFE_FUNCS[fn_name](*args))
    raise ValueError("Unsupported expression in formula.")


def safe_eval_formula(val: Any, *, field_name: str = "value", default: float | None = None) -> float:
    """Safely evaluate a numeric or R-style QML `FormulaField` expression (e.g. `1/sqrt(2)`, `-Inf`, `2^3`)."""
    v = unwrap_component_scalar(val)
    if v is None or (isinstance(v, str) and not v.strip()):
        if default is not None:
            return float(default)
        raise ValueError(f"Missing numeric value for '{field_name}'.")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace("∞", "Inf").replace("−", "-")
        # Support R-style `^` exponentiation inside formulas
        expr = s.replace("^", "**")
        try:
            tree = ast.parse(expr, mode="eval")
            result = _eval_ast_node(tree)
        except Exception as exc:
            raise ValueError(f"Invalid formula for '{field_name}': {v!r} ({exc})") from exc
        if math.isnan(result):
            raise ValueError(f"Formula for '{field_name}' evaluated to NaN ({v!r}).")
        return float(result)
    raise ValueError(f"Cannot interpret '{field_name}' value {v!r} as a number.")


# ── Prior Parsing, Normalization, Engine Mapping & Display Formatting ────────


_NATURAL_SUPPORT: dict[str, tuple[float, float]] = {
    "normal": (-math.inf, math.inf),
    "t": (-math.inf, math.inf),
    "cauchy": (-math.inf, math.inf),
    "lognormal": (0.0, math.inf),
    "gamma": (0.0, math.inf),
    "invgamma": (0.0, math.inf),
    "exponential": (0.0, math.inf),
    "beta": (0.0, 1.0),
}


def _fmt_num(x: float) -> str:
    if math.isinf(x):
        return "∞" if x > 0 else "-∞"
    if abs(x) < 1e-12:
        return "0"
    if abs(x - round(x)) < 1e-9 and abs(x) < 1e9:
        return str(int(round(x)))
    return f"{x:.3g}"


def parse_prior_item(raw: Mapping[str, Any], role: PriorRole) -> dict[str, Any]:
    """Parse one QML `ModelAveragedTTestPriors` row into a normalized prior specification dict.

    Returned dict is plain JSON/pickle-safe for CAS step boundaries and carries:
    - `distribution`: canonical name (`"normal"`, `"t"`, `"cauchy"`, `"gamma"`, `"invgamma"`,
      `"lognormal"`, `"beta"`, `"uniform"`, `"exponential"`, `"spike"`, `"none"`)
    - `params`: list of floats in `jaspbayes_rs` canonical order
    - `display_params`: list of floats in JASP display order (matches QML DropDown labels)
    - `bounds`: `[lower, upper]` (with `±math.inf` for unbounded)
    - `bounds_type`: `[0|1, 0|1]` for `jaspbayes_rs`
    - `stan_bounds`: `[float, float]` (`999.0` sentinel for unbounded)
    - `prior_weight`: strictly positive float
    - `engine_spec`: dict/None ready for `jaspbayes_rs.robtt_fit_ensemble`
    - `warnings`: list of clamping warning strings (if any)
    """
    d = unwrap_qml(raw)
    if not isinstance(d, Mapping):
        raise ValueError(f"Invalid prior item for '{role}': expected a mapping.")

    raw_type = coerce_single_str(d.get("type") or d.get("distribution"), default="none").strip().lower()
    weight = safe_eval_formula(d.get("priorWeight", d.get("prior_weight", 1.0)), field_name="priorWeight", default=1.0)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"Prior weight for '{role}' must be strictly positive (got {weight}).")

    warnings: list[str] = []

    def _make_spike(loc: float, *, nu_fixed_shift: bool = False) -> dict[str, Any]:
        if role == "rho" and not (0.0 < loc < 1.0):
            raise ValueError(
                f"Point prior location for unequal variances (ρ) must be strictly between 0 and 1 (got {loc})."
            )
        if role == "nu":
            if math.isinf(loc) and loc > 0:
                return _make_none()
            if not math.isfinite(loc) or loc <= 0.0:
                raise ValueError(
                    f"Point prior location for outliers (ν − 2) must be positive or Inf (got {loc})."
                )
            engine_loc = loc + 2.0 if nu_fixed_shift else loc
        else:
            if not math.isfinite(loc):
                raise ValueError(f"Point prior location for '{role}' must be finite (got {loc}).")
            engine_loc = loc
        return {
            "distribution": "spike",
            "params": [float(engine_loc)],
            "display_params": [float(loc)],
            "bounds": [-math.inf, math.inf],
            "bounds_type": [0, 0],
            "stan_bounds": [999.0, 999.0],
            "prior_weight": float(weight),
            "engine_spec": {"distribution": "spike", "params": [float(engine_loc)]},
            "warnings": warnings,
        }

    def _make_none() -> dict[str, Any]:
        if role == "delta":
            return _make_spike(0.0)
        if role == "rho":
            return _make_spike(0.5)
        if role in ("mu", "sigma2"):
            raise ValueError(f"Common prior '{role}' cannot be 'None'.")
        return {
            "distribution": "none",
            "params": [],
            "display_params": [],
            "bounds": [-math.inf, math.inf],
            "bounds_type": [0, 0],
            "stan_bounds": [999.0, 999.0],
            "prior_weight": float(weight),
            "engine_spec": None,
            "warnings": warnings,
        }

    if raw_type in ("none", ""):
        return _make_none()

    if raw_type in ("spike", "point"):
        default_loc = 0.5 if role == "rho" else (math.inf if role == "nu" else 0.0)
        loc_raw = d.get("x0")
        if loc_raw is None:
            loc_raw = d.get("location")
        loc = safe_eval_formula(loc_raw, field_name="x0", default=default_loc)
        return _make_spike(loc, nu_fixed_shift=(role == "nu"))

    # Parse truncation bounds (defaults depend on distribution & role)
    t_lo_raw = d.get("truncationLower", d.get("lower"))
    t_hi_raw = d.get("truncationUpper", d.get("upper"))

    if raw_type in ("normal", "norm"):
        dist = "normal"
        mu = safe_eval_formula(d.get("mu", d.get("mean", 0.0)), field_name="mu", default=0.0)
        sigma = safe_eval_formula(d.get("sigma", d.get("sd", 1.0)), field_name="sigma", default=1.0)
        if not math.isfinite(mu) or not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("Normal prior requires finite μ and σ > 0.")
        params = [mu, sigma]
        display_params = [mu, sigma]
    elif raw_type in ("t", "student_t", "student-t", "studentt"):
        dist = "t"
        mu = safe_eval_formula(d.get("mu", d.get("location", 0.0)), field_name="mu", default=0.0)
        sigma = safe_eval_formula(d.get("sigma", d.get("scale", 1.0)), field_name="sigma", default=1.0)
        df = safe_eval_formula(d.get("nu", d.get("df", 2.0)), field_name="nu", default=2.0)
        if not math.isfinite(mu) or not math.isfinite(sigma) or sigma <= 0.0 or not math.isfinite(df) or df <= 0.0:
            raise ValueError("Student-t prior requires finite μ, σ > 0, and ν > 0.")
        # jaspbayes_rs canonical order for StudentT is [df, location, scale]
        params = [df, mu, sigma]
        # QML DropDown label is Student-t(μ, σ, ν)
        display_params = [mu, sigma, df]
    elif raw_type == "cauchy":
        dist = "cauchy"
        x0_raw = d.get("x0")
        if x0_raw is None or (isinstance(x0_raw, str) and not x0_raw.strip()):
            x0_raw = d.get("location", d.get("mu", 0.0))
        theta_raw = d.get("theta")
        if theta_raw is None or (isinstance(theta_raw, str) and not theta_raw.strip()):
            theta_raw = d.get("scale", d.get("sigma", 1.0))
        x0 = safe_eval_formula(x0_raw, field_name="x0", default=0.0)
        theta = safe_eval_formula(theta_raw, field_name="theta", default=1.0)
        if not math.isfinite(x0) or not math.isfinite(theta) or theta <= 0.0:
            raise ValueError("Cauchy prior requires finite x₀ and θ > 0.")
        params = [x0, theta]
        display_params = [x0, theta]
    elif raw_type in ("gammaab", "gamma"):
        dist = "gamma"
        alpha = safe_eval_formula(d.get("alpha", d.get("shape", 1.0)), field_name="alpha", default=1.0)
        beta = safe_eval_formula(d.get("beta", d.get("rate", 0.15)), field_name="beta", default=0.15)
        if not math.isfinite(alpha) or alpha <= 0.0 or not math.isfinite(beta) or beta <= 0.0:
            raise ValueError("Gamma(α, β) prior requires α > 0 and β > 0.")
        params = [alpha, beta]
        display_params = [alpha, beta]
    elif raw_type == "gammak0":
        dist = "gamma"
        k = safe_eval_formula(d.get("k", d.get("shape", 1.0)), field_name="k", default=1.0)
        theta = safe_eval_formula(d.get("theta", d.get("scale", 1.0)), field_name="theta", default=1.0)
        if not math.isfinite(k) or k <= 0.0 or not math.isfinite(theta) or theta <= 0.0:
            raise ValueError("Gamma(k, θ) prior requires k > 0 and θ > 0.")
        rate = 1.0 / theta
        params = [k, rate]
        display_params = [k, rate]
    elif raw_type in ("invgamma", "inv_gamma", "inv-gamma", "inverse_gamma", "inverse-gamma"):
        dist = "invgamma"
        alpha = safe_eval_formula(d.get("alpha", d.get("shape", 1.0)), field_name="alpha", default=1.0)
        beta = safe_eval_formula(d.get("beta", d.get("scale", 0.15)), field_name="beta", default=0.15)
        if not math.isfinite(alpha) or alpha <= 0.0 or not math.isfinite(beta) or beta <= 0.0:
            raise ValueError("Inverse-Gamma prior requires α > 0 and β > 0.")
        params = [alpha, beta]
        display_params = [alpha, beta]
    elif raw_type in ("lognormal", "lnorm", "log_normal"):
        dist = "lognormal"
        mu = safe_eval_formula(d.get("mu", d.get("meanlog", 0.0)), field_name="mu", default=0.0)
        sigma = safe_eval_formula(d.get("sigma", d.get("sdlog", 1.0)), field_name="sigma", default=1.0)
        if not math.isfinite(mu) or not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("Log-Normal prior requires finite μ and σ > 0.")
        params = [mu, sigma]
        display_params = [mu, sigma]
    elif raw_type == "beta":
        dist = "beta"
        alpha = safe_eval_formula(d.get("alpha", 1.0), field_name="alpha", default=1.0)
        default_beta = 1.0 if role == "rho" else 0.15
        beta = safe_eval_formula(d.get("beta", default_beta), field_name="beta", default=default_beta)
        if not math.isfinite(alpha) or alpha <= 0.0 or not math.isfinite(beta) or beta <= 0.0:
            raise ValueError("Beta prior requires α > 0 and β > 0.")
        params = [alpha, beta]
        display_params = [alpha, beta]
    elif raw_type in ("uniform", "unif"):
        dist = "uniform"
        a = safe_eval_formula(d.get("a", 0.0), field_name="a", default=0.0)
        b = safe_eval_formula(d.get("b", 1.0), field_name="b", default=1.0)
        if not math.isfinite(a) or not math.isfinite(b) or a >= b:
            raise ValueError("Uniform prior requires finite bounds a < b.")
        if role == "rho" and (a < 0.0 or b > 1.0):
            raise ValueError("Uniform prior for unequal variances (ρ) must lie within [0, 1].")
        if role in ("nu", "sigma2") and a < 0.0:
            raise ValueError(f"Uniform prior for '{role}' cannot be defined on negative values.")
        return {
            "distribution": "uniform",
            "params": [a, b],
            "display_params": [a, b],
            "bounds": [a, b],
            "bounds_type": [1, 1],
            "stan_bounds": [a, b],
            "prior_weight": float(weight),
            "engine_spec": {
                "distribution": "uniform",
                "params": [a, b],
                "bounds_type": [1, 1],
                "bounds": [a, b],
            },
            "warnings": warnings,
        }
    elif raw_type in ("exponential", "exp"):
        dist = "exponential"
        lam = safe_eval_formula(d.get("lambda", d.get("rate", 1.0)), field_name="lambda", default=1.0)
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError("Exponential prior requires λ > 0.")
        params = [lam]
        display_params = [lam]
    else:
        raise ValueError(f"Unsupported prior distribution '{raw_type}' for '{role}'.")

    nat_lo, nat_hi = _NATURAL_SUPPORT[dist]
    lo = safe_eval_formula(t_lo_raw, field_name="truncationLower", default=nat_lo)
    hi = safe_eval_formula(t_hi_raw, field_name="truncationUpper", default=nat_hi)

    # Intersect with natural support and parameter-role support (matching RoBTT::.set_parameter_priors)
    role_lo, role_hi = (-math.inf, math.inf)
    if role == "rho":
        role_lo, role_hi = (0.0, 1.0)
    elif role in ("nu", "sigma2"):
        role_lo, role_hi = (0.0, math.inf)

    eff_lo = max(lo, nat_lo, role_lo)
    eff_hi = min(hi, nat_hi, role_hi)
    if eff_lo >= eff_hi:
        raise ValueError(
            f"Prior truncation interval [{_fmt_num(lo)}, {_fmt_num(hi)}] is empty for '{role}' ({dist})."
        )

    if role == "rho" and math.isfinite(lo) and lo < 0.0:
        warnings.append("Lower truncation for ρ was clamped to 0.")
    if role == "rho" and math.isfinite(hi) and hi > 1.0:
        warnings.append("Upper truncation for ρ was clamped to 1.")
    if role in ("nu", "sigma2") and math.isfinite(lo) and lo < 0.0:
        warnings.append(f"Lower truncation for {role} was clamped to 0.")

    bt = [1 if math.isfinite(eff_lo) else 0, 1 if math.isfinite(eff_hi) else 0]
    sb = [float(eff_lo) if bt[0] else 999.0, float(eff_hi) if bt[1] else 999.0]

    return {
        "distribution": dist,
        "params": [float(p) for p in params],
        "display_params": [float(p) for p in display_params],
        "bounds": [float(eff_lo), float(eff_hi)],
        "bounds_type": bt,
        "stan_bounds": sb,
        "prior_weight": float(weight),
        "engine_spec": {
            "distribution": dist,
            "params": [float(p) for p in params],
            "bounds_type": bt,
            "bounds": sb,
        },
        "warnings": warnings,
    }


def format_prior_label(spec: Mapping[str, Any] | None, *, short: bool = False) -> str:
    """Format a normalized prior specification into JASP / BayesTools notation."""
    if spec is None:
        return ""
    dist = str(spec.get("distribution", "none")).lower()
    if dist == "none":
        return ""
    if dist == "jeffreys_mu":
        return "Jeffreys(μ)" if not short else "J(μ)"
    if dist == "jeffreys_sigma2":
        return "Jeffreys(σ²)" if not short else "J(σ²)"

    dp = spec.get("display_params", spec.get("params", []))
    p_str = ", ".join(_fmt_num(float(v)) for v in dp)

    long_names = {
        "spike": "Spike",
        "normal": "Normal",
        "t": "Student-t",
        "cauchy": "Cauchy",
        "gamma": "Gamma",
        "invgamma": "InvGamma",
        "lognormal": "LogNormal",
        "beta": "Beta",
        "uniform": "Uniform",
        "exponential": "Exp",
    }
    short_names = {
        "spike": "S",
        "normal": "N",
        "t": "t",
        "cauchy": "C",
        "gamma": "G",
        "invgamma": "IG",
        "lognormal": "LN",
        "beta": "B",
        "uniform": "U",
        "exponential": "Exp",
    }
    name = (short_names if short else long_names).get(dist, dist)
    base = f"{name}({p_str})"

    if dist in ("spike", "uniform"):
        return base

    bounds = spec.get("bounds")
    if bounds and len(bounds) == 2:
        lo, hi = float(bounds[0]), float(bounds[1])
        nat_lo, nat_hi = _NATURAL_SUPPORT.get(dist, (-math.inf, math.inf))
        if (lo > nat_lo + 1e-12) or (hi < nat_hi - 1e-12):
            return f"{base}[{_fmt_num(lo)}, {_fmt_num(hi)}]"
    return base


def build_ensemble_model_grid(
    *,
    analysis: AnalysisKind,
    effect_alt: Sequence[Mapping[str, Any]],
    effect_null: Sequence[Mapping[str, Any]],
    hetero_alt: Sequence[Mapping[str, Any]],
    hetero_null: Sequence[Mapping[str, Any]],
    outliers_alt: Sequence[Mapping[str, Any]],
    outliers_null: Sequence[Mapping[str, Any]],
    common_mean: Sequence[Mapping[str, Any]],
    common_variance: Sequence[Mapping[str, Any]],
    likelihood_override: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Build the Cartesian model grid matching `RoBTT::.get_models`.

    Outer -> inner loop order: `delta` (null, alt) x `rho` (null, alt) x `nu` (null, alt).
    Returns `(engine_models, meta_models, warnings)`.
    """
    warnings: list[str] = []

    delta_list: list[tuple[dict[str, Any], bool]] = []
    for item in effect_null:
        p = parse_prior_item(item, "delta")
        warnings.extend(p["warnings"])
        delta_list.append((p, True))
    for item in effect_alt:
        p = parse_prior_item(item, "delta")
        warnings.extend(p["warnings"])
        delta_list.append((p, False))

    rho_list: list[tuple[dict[str, Any], bool]] = []
    for item in hetero_null:
        p = parse_prior_item(item, "rho")
        warnings.extend(p["warnings"])
        rho_list.append((p, True))
    for item in hetero_alt:
        p = parse_prior_item(item, "rho")
        warnings.extend(p["warnings"])
        rho_list.append((p, False))

    nu_list: list[tuple[dict[str, Any], bool]] = []
    if analysis == "robust":
        for item in outliers_null:
            p = parse_prior_item(item, "nu")
            warnings.extend(p["warnings"])
            nu_list.append((p, True))
        for item in outliers_alt:
            p = parse_prior_item(item, "nu")
            warnings.extend(p["warnings"])
            nu_list.append((p, False))
    else:
        nu_list.append((parse_prior_item({"type": "none"}, "nu"), True))

    if not delta_list or not rho_list or not nu_list:
        raise ValueError(
            "Please specify a prior distribution for each parameter in the Models specification section (either null or alternative)."
        )

    # Common priors (mu, sigma2)
    if analysis == "truncated":
        if not common_mean or not common_variance:
            raise ValueError("Truncated BMA T-Test requires common mean and common variance priors.")
        prior_mu = parse_prior_item(common_mean[0], "mu")
        prior_sigma2 = parse_prior_item(common_variance[0], "sigma2")
        warnings.extend(prior_mu["warnings"])
        warnings.extend(prior_sigma2["warnings"])
        mu_engine: Any = prior_mu["engine_spec"]
        sigma2_engine: Any = prior_sigma2["engine_spec"]
    else:
        prior_mu = {"distribution": "jeffreys_mu", "params": [], "display_params": [], "prior_weight": 1.0}
        prior_sigma2 = {"distribution": "jeffreys_sigma2", "params": [], "display_params": [], "prior_weight": 1.0}
        mu_engine = "jeffreys_mu"
        sigma2_engine = "jeffreys_sigma2"

    engine_models: list[dict[str, Any]] = []
    meta_models: list[dict[str, Any]] = []

    idx = 0
    for p_delta, is_d_null in delta_list:
        for p_rho, is_r_null in rho_list:
            for p_nu, is_n_null in nu_list:
                idx += 1
                if likelihood_override:
                    lik = likelihood_override.strip().lower()
                else:
                    lik = "normal" if p_nu["distribution"] == "none" else "t"
                w = float(p_delta["prior_weight"] * p_rho["prior_weight"] * p_nu["prior_weight"])
                m_spec: dict[str, Any] = {
                    "name": f"Model {idx}",
                    "likelihood": lik,
                    "prior_mu": mu_engine,
                    "prior_sigma2": sigma2_engine,
                    "prior_delta": p_delta["engine_spec"],
                    "prior_rho": p_rho["engine_spec"],
                    "prior_nu": p_nu["engine_spec"] if lik == "t" else None,
                    "prior_weight": w,
                    "is_delta_null": bool(is_d_null),
                    "is_rho_null": bool(is_r_null),
                    "is_nu_null": bool(is_n_null),
                }
                engine_models.append(m_spec)
                meta_models.append(
                    {
                        "number": idx,
                        "likelihood": lik,
                        "prior_delta": p_delta,
                        "prior_rho": p_rho,
                        "prior_nu": p_nu,
                        "prior_mu": prior_mu,
                        "prior_sigma2": prior_sigma2,
                        "prior_weight": w,
                        "is_delta_null": bool(is_d_null),
                        "is_rho_null": bool(is_r_null),
                        "is_nu_null": bool(is_n_null),
                    }
                )

    # Deduplicate warnings while preserving order
    dedup_warnings = list(dict.fromkeys(warnings))
    return engine_models, meta_models, dedup_warnings


# ── Factor Level Ordering & Truncation Computation ───────────────────────────


def ordered_group_levels(series: pl.Series) -> list[str]:
    """Extract non-null factor levels preserving `pl.Enum` / `pl.Categorical` order (never alphabetical sort)."""
    if isinstance(series.dtype, (pl.Enum, pl.Categorical)):
        return jasp.factor_levels(series, observed_only=True)
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return []
    if non_null.dtype.is_numeric():
        vals = sorted({v for v in non_null.to_list() if v is not None})
        return [str(v) for v in vals]
    vals_s = sorted({str(v) for v in non_null.to_list() if v is not None})
    return vals_s


def compute_truncation_bounds(
    vals_grp1: np.ndarray,
    vals_grp2: np.ndarray,
    *,
    truncation_mode: str,
    sd_grouping: str,
    sd_sample1: Any,
    sd_sample2: Any,
    sd_both: Any,
    bounds_grouping: str,
    b_s1_lo: Any,
    b_s1_hi: Any,
    b_s2_lo: Any,
    b_s2_hi: Any,
    b_both_lo: Any,
    b_both_hi: Any,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute `(trunc1, trunc2)` aligned to `jaspbayes_rs` `(x1=grp2, x2=grp1)`.

    Matches `robttcommon.R::.robttGetTruncation` and `RoBTT::.check_data`, supporting both
    QML's `"acrossSamples"` and R's `"bothSamples"` radio button names.
    """
    mode = truncation_mode.strip()
    if mode == "truncationStandardDeviation":
        grp_mode = sd_grouping.strip()
        if grp_mode in ("acrossSamples", "bothSamples"):
            k = safe_eval_formula(sd_both, field_name="truncationStandardDeviationBothSamples", default=3.0)
            if not math.isfinite(k) or k <= 0.0:
                raise ValueError("Truncation standard deviation multiplier must be finite and > 0.")
            both = np.concatenate([vals_grp1, vals_grp2])
            if len(both) < 2:
                raise ValueError("At least 2 observations are required for SD-based truncation.")
            m = float(np.mean(both))
            s = float(np.std(both, ddof=1))
            if not math.isfinite(s) or s <= 0.0:
                raise ValueError("Cannot apply SD-based truncation when sample standard deviation is 0.")
            tb = (m - k * s, m + k * s)
            return tb, tb

        # perSample: Sample 1 -> grp1 -> x2 (trunc2); Sample 2 -> grp2 -> x1 (trunc1)
        k1 = safe_eval_formula(sd_sample1, field_name="truncationStandardDeviationSample1", default=3.0)
        k2 = safe_eval_formula(sd_sample2, field_name="truncationStandardDeviationSample2", default=3.0)
        if not math.isfinite(k1) or k1 <= 0.0 or not math.isfinite(k2) or k2 <= 0.0:
            raise ValueError("Per-sample truncation standard deviation multipliers must be finite and > 0.")
        if len(vals_grp1) < 2 or len(vals_grp2) < 2:
            raise ValueError("Each group requires at least 2 observations for per-sample SD truncation.")
        s1 = float(np.std(vals_grp1, ddof=1))
        s2 = float(np.std(vals_grp2, ddof=1))
        if not math.isfinite(s1) or s1 <= 0.0 or not math.isfinite(s2) or s2 <= 0.0:
            raise ValueError("Cannot apply per-sample SD truncation when a group has zero variance.")
        m1 = float(np.mean(vals_grp1))
        m2 = float(np.mean(vals_grp2))
        trunc_grp1 = (m1 - k1 * s1, m1 + k1 * s1)
        trunc_grp2 = (m2 - k2 * s2, m2 + k2 * s2)
        return trunc_grp2, trunc_grp1

    # truncationBounds
    grp_mode = bounds_grouping.strip()
    if grp_mode in ("acrossSamples", "bothSamples"):
        lo = safe_eval_formula(b_both_lo, field_name="truncationBoundsBothSamplesLower", default=-3.0)
        hi = safe_eval_formula(b_both_hi, field_name="truncationBoundsBothSamplesUpper", default=3.0)
        if not (lo < hi):
            raise ValueError(f"Truncation bounds must satisfy lower < upper (got [{lo}, {hi}]).")
        return (lo, hi), (lo, hi)

    lo1 = safe_eval_formula(b_s1_lo, field_name="truncationBoundsSample1Lower", default=-3.0)
    hi1 = safe_eval_formula(b_s1_hi, field_name="truncationBoundsSample1Upper", default=3.0)
    lo2 = safe_eval_formula(b_s2_lo, field_name="truncationBoundsSample2Lower", default=-3.0)
    hi2 = safe_eval_formula(b_s2_hi, field_name="truncationBoundsSample2Upper", default=3.0)
    if not (lo1 < hi1):
        raise ValueError(f"Sample 1 truncation bounds must satisfy lower < upper (got [{lo1}, {hi1}]).")
    if not (lo2 < hi2):
        raise ValueError(f"Sample 2 truncation bounds must satisfy lower < upper (got [{lo2}, {hi2}]).")
    # Sample 1 -> x2 (trunc2); Sample 2 -> x1 (trunc1)
    return (lo2, hi2), (lo1, hi1)


# ── Parameter Transforms & Posterior Draw Summaries ──────────────────────────


def rho_to_sdr(rho: float | np.ndarray) -> float | np.ndarray:
    """Transform precision allocation `rho in (0, 1)` to standard deviation ratio `sqrt(rho / (1 - rho))`."""
    if isinstance(rho, np.ndarray):
        r = np.clip(rho, 1e-15, 1.0 - 1e-15)
        return np.sqrt(r / (1.0 - r))
    r_f = min(max(float(rho), 1e-15), 1.0 - 1e-15)
    return math.sqrt(r_f / (1.0 - r_f))


def rho_to_logsdr(rho: float | np.ndarray) -> float | np.ndarray:
    """Transform `rho in (0, 1)` to `log(SD ratio) = 0.5 * log(rho / (1 - rho))`."""
    if isinstance(rho, np.ndarray):
        r = np.clip(rho, 1e-15, 1.0 - 1e-15)
        return 0.5 * np.log(r / (1.0 - r))
    r_f = min(max(float(rho), 1e-15), 1.0 - 1e-15)
    return 0.5 * math.log(r_f / (1.0 - r_f))


def logsdr_to_rho(z: float | np.ndarray) -> float | np.ndarray:
    """Inverse of `rho_to_logsdr`: `rho = sigmoid(2 * z)`."""
    if isinstance(z, np.ndarray):
        return np.asarray(expit(2.0 * z), dtype=np.float64)
    return float(expit(2.0 * float(z)))


def sorted_quantile_allow_inf(sorted_arr: np.ndarray, p: float) -> float:
    """R Type-7 linear quantile interpolation supporting `+inf` values (used for model-averaged `nu`)."""
    n = len(sorted_arr)
    if n == 0:
        return math.nan
    p_c = min(max(float(p), 0.0), 1.0)
    idx = p_c * (n - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    v_lo = float(sorted_arr[lo])
    v_hi = float(sorted_arr[hi])
    if math.isinf(v_lo) or math.isinf(v_hi):
        return v_lo if frac == 0.0 else v_hi
    return v_lo + frac * (v_hi - v_lo)


def summarize_draws(
    draws: Sequence[float] | np.ndarray,
    ci_width: float = 0.95,
    *,
    allow_inf: bool = False,
    transform_sdr: bool = False,
) -> dict[str, float]:
    """Compute Mean, Median, and equal-tailed Type-7 CrI from posterior draws (arbitrary `ci_width`)."""
    arr = np.asarray(draws, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": math.nan, "median": math.nan, "ci_lower": math.nan, "ci_upper": math.nan}

    if transform_sdr:
        arr = np.asarray(rho_to_sdr(arr), dtype=np.float64)

    alpha = 0.5 * (1.0 - min(max(float(ci_width), 0.0), 1.0))
    if not allow_inf:
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {"mean": math.nan, "median": math.nan, "ci_lower": math.nan, "ci_upper": math.nan}
        arr.sort()
        return {
            "mean": float(np.mean(arr)),
            "median": sorted_quantile_allow_inf(arr, 0.5),
            "ci_lower": sorted_quantile_allow_inf(arr, alpha),
            "ci_upper": sorted_quantile_allow_inf(arr, 1.0 - alpha),
        }

    arr_sorted = np.sort(arr)
    has_pos_inf = bool(np.any(np.isposinf(arr_sorted)))
    mean_val = math.inf if has_pos_inf else float(np.mean(arr_sorted))
    return {
        "mean": mean_val,
        "median": sorted_quantile_allow_inf(arr_sorted, 0.5),
        "ci_lower": sorted_quantile_allow_inf(arr_sorted, alpha),
        "ci_upper": sorted_quantile_allow_inf(arr_sorted, 1.0 - alpha),
    }
