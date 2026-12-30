"""Standalone NEO JASP Python Robust T-Tests module (`jaspRobustTTestsNeo`)."""

from importlib.resources import files
from pathlib import Path

import jasp

from .robtt_core import (
    BayesianModelAveragedTTestOptions,
    RobustBayesianModelAveragedTTestOptions,
    TruncatedBayesianModelAveragedTTestOptions,
    bayesian_model_averaged_ttest,
    robust_bayesian_model_averaged_ttest,
    truncated_bayesian_model_averaged_ttest,
)

_UI_DIR = Path(str(files("jasp_robust_ttests") / "jaspRobustTTestsNeo"))

MODULE = jasp.JaspModule(
    name="jaspRobustTTestsNeo",
    version="0.1.0",
    analyses={
        "BayesianModelAveragedTTest": bayesian_model_averaged_ttest,
        "RobustBayesianModelAveragedTTest": robust_bayesian_model_averaged_ttest,
        "TruncatedBayesianModelAveragedTTest": truncated_bayesian_model_averaged_ttest,
    },
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "MODULE",
    "BayesianModelAveragedTTestOptions",
    "RobustBayesianModelAveragedTTestOptions",
    "TruncatedBayesianModelAveragedTTestOptions",
    "bayesian_model_averaged_ttest",
    "robust_bayesian_model_averaged_ttest",
    "truncated_bayesian_model_averaged_ttest",
]
