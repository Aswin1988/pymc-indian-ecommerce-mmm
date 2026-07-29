"""Run one-at-a-time MMM sampler stability experiments.

The goal of this script is diagnostic, not cosmetic. It records sampler
pathologies and posterior stability for each candidate model so the published
case study can justify the final specification.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg-cache")
os.environ.setdefault("ARVIZ_DATA", "/tmp/arviz-data")
os.environ.setdefault("PYTENSOR_FLAGS", "base_compiledir=/tmp/pytensor")

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymc_marketing.prior import Prior

from run_bayesian_mmm import (
    BASE_MODEL_CONFIG,
    CHART_DIR,
    CONTROL_COLS,
    DATA_PATH,
    DATE_COL,
    MEDIA_COLS,
    TARGET_COL,
    contribution_summary,
    count_divergences,
    fit_model,
)


STABILITY_DIR = CHART_DIR.parent / "model_stability"
CORE_VARS = [
    "intercept",
    "adstock_alpha",
    "saturation_lam",
    "saturation_beta",
    "gamma_control",
    "gamma_fourier",
    "y_sigma",
]
ATTRIBUTION_CHANNELS = {
    "SMS": "SMS_Spends_Index",
    "Meta": "Meta_Ad_Spends_Index",
    "Programmatic": "Programmatic_Ads_Spends_Index",
}


@dataclass(frozen=True)
class Experiment:
    name: str
    version: str
    changes: str
    target_accept: float = 0.95
    yearly_seasonality: int = 6
    model_config: dict | None = None
    sample_kwargs: dict = field(default_factory=dict)
    controls: list[str] | None = None
    adstock_kind: str = "geometric"
    adstock_l_max: int = 14
    adstock_first: bool = True
    saturation_kind: str = "logistic"


EXPERIMENTS = {
    "baseline_095_fourier6": Experiment(
        name="baseline_095_fourier6",
        version="V0",
        changes="Reproduce divergent model: target_accept=0.95, six yearly Fourier modes.",
    ),
    "target098": Experiment(
        name="target098",
        version="V1",
        changes="Only increase target_accept from 0.95 to 0.98.",
        target_accept=0.98,
    ),
    "target099": Experiment(
        name="target099",
        version="V2",
        changes="Only increase target_accept from 0.95 to 0.99.",
        target_accept=0.99,
    ),
    "max_treedepth15": Experiment(
        name="max_treedepth15",
        version="V3",
        changes="Only increase NUTS max_treedepth to 15; keep target_accept=0.95.",
        sample_kwargs={"nuts": {"max_treedepth": 15}},
    ),
    "more_informative_priors": Experiment(
        name="more_informative_priors",
        version="V4",
        changes="Only tighten weakly identified media priors.",
        model_config={
            "saturation_beta": Prior("HalfNormal", sigma=0.5, dims="channel"),
            "adstock_alpha": Prior("Beta", alpha=2, beta=7, dims="channel"),
        },
    ),
    "lambda_prior": Experiment(
        name="lambda_prior",
        version="V4b",
        changes="Only tighten logistic saturation lambda prior.",
        model_config={
            "saturation_lam": Prior("Gamma", alpha=2, beta=2, dims="channel"),
        },
    ),
    "media_priors_with_lambda": Experiment(
        name="media_priors_with_lambda",
        version="V4c",
        changes="Tighten saturation beta, adstock alpha, and saturation lambda priors.",
        model_config={
            "saturation_beta": Prior("HalfNormal", sigma=0.5, dims="channel"),
            "adstock_alpha": Prior("Beta", alpha=2, beta=7, dims="channel"),
            "saturation_lam": Prior("Gamma", alpha=2, beta=2, dims="channel"),
        },
    ),
    "fourier4": Experiment(
        name="fourier4",
        version="V5",
        changes="Only reduce yearly Fourier modes from six to four.",
        yearly_seasonality=4,
    ),
    "simplified_controls": Experiment(
        name="simplified_controls",
        version="V6",
        changes="Only remove aggregate Festival_Season and Major_Sale_Period controls; keep named flags and Weekend.",
        controls=[
            "Diwali",
            "Dussehra",
            "Raksha_Bandhan",
            "Independence_Day_Sale",
            "Republic_Day_Sale",
            "Childrens_Day",
            "New_Year",
            "Weekend",
        ],
    ),
    "adstock_lag7": Experiment(
        name="adstock_lag7",
        version="V6b",
        changes="Only reduce geometric adstock maximum lag from 14 days to 7 days.",
        adstock_l_max=7,
    ),
    "saturation_first": Experiment(
        name="saturation_first",
        version="V6c",
        changes="Only apply saturation before adstock instead of adstock before saturation.",
        adstock_first=False,
    ),
    "fourier2": Experiment(
        name="fourier2",
        version="V6d",
        changes="Only reduce yearly Fourier modes from six to two.",
        yearly_seasonality=2,
    ),
    "no_saturation": Experiment(
        name="no_saturation",
        version="V6e",
        changes="Only remove logistic saturation; retain geometric adstock and all controls.",
        saturation_kind="none",
    ),
    "no_adstock": Experiment(
        name="no_adstock",
        version="V6f",
        changes="Only remove geometric adstock; retain logistic saturation and all controls.",
        adstock_kind="none",
    ),
    "linear_media": Experiment(
        name="linear_media",
        version="V6g",
        changes="Remove both geometric adstock and logistic saturation; retain all controls.",
        adstock_kind="none",
        saturation_kind="none",
    ),
    "final_target098_fourier4": Experiment(
        name="final_target098_fourier4",
        version="V7",
        changes="Combined candidate: target_accept=0.98 and four yearly Fourier modes.",
        target_accept=0.98,
        yearly_seasonality=4,
    ),
    "final_target098_fourier4_td12": Experiment(
        name="final_target098_fourier4_td12",
        version="V7b",
        changes="Combined candidate: target_accept=0.98, four Fourier modes, and max_treedepth=12.",
        target_accept=0.98,
        yearly_seasonality=4,
        sample_kwargs={"nuts": {"max_treedepth": 12}},
    ),
    "final_target098_fourier4_td13": Experiment(
        name="final_target098_fourier4_td13",
        version="V7c",
        changes="Combined candidate: target_accept=0.98, four Fourier modes, and max_treedepth=13.",
        target_accept=0.98,
        yearly_seasonality=4,
        sample_kwargs={"nuts": {"max_treedepth": 13}},
    ),
    "final_target099_fourier4": Experiment(
        name="final_target099_fourier4",
        version="V8",
        changes="Combined candidate: target_accept=0.99 and four yearly Fourier modes.",
        target_accept=0.99,
        yearly_seasonality=4,
    ),
}


def write_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def diagnostic_summary(model, experiment: Experiment) -> dict:
    idata = model.idata
    var_names = [name for name in CORE_VARS if name in idata.posterior]
    summary = az.summary(idata, var_names=var_names, round_to=6)
    divergences = count_divergences(model)
    bfmi_values = np.asarray(az.bfmi(idata)).reshape(-1)
    max_tree_depth = None
    if "tree_depth" in idata.sample_stats:
        max_tree_depth = int(idata.sample_stats["tree_depth"].max().item())

    return {
        "version": experiment.version,
        "experiment": experiment.name,
        "changes": experiment.changes,
        "divergences": divergences,
        "max_rhat": float(summary["r_hat"].max()),
        "min_bulk_ess": float(summary["ess_bulk"].min()),
        "min_tail_ess": float(summary["ess_tail"].min()),
        "min_bfmi": float(np.min(bfmi_values)),
        "bfmi_by_chain": [float(v) for v in bfmi_values],
        "max_tree_depth_observed": max_tree_depth,
        "target_accept": experiment.target_accept,
        "yearly_seasonality": experiment.yearly_seasonality,
        "adstock_kind": experiment.adstock_kind,
        "adstock_l_max": experiment.adstock_l_max,
        "adstock_first": experiment.adstock_first,
        "saturation_kind": experiment.saturation_kind,
    }


def ppc_metrics(model) -> dict:
    observed = model.idata.fit_data["y"].values
    ppc = model.sample_posterior_predictive(
        model.X,
        extend_idata=False,
        combined=False,
        original_scale=True,
        progressbar=False,
    )
    if hasattr(ppc, "data_vars"):
        ppc = ppc["y"] if "y" in ppc.data_vars else ppc[list(ppc.data_vars)[0]]
    predicted = ppc.mean(("chain", "draw")).values
    residual = observed - predicted
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    r2 = float(1 - np.sum(residual**2) / np.sum((observed - observed.mean()) ** 2))
    lower = ppc.quantile(0.05, dim=("chain", "draw")).values
    upper = ppc.quantile(0.95, dim=("chain", "draw")).values
    coverage = float(((observed >= lower) & (observed <= upper)).mean())
    return {
        "ppc_rmse": rmse,
        "ppc_mae": mae,
        "ppc_r2": r2,
        "ppc_90pct_coverage": coverage,
    }


def attribution_focus(model, df: pd.DataFrame) -> pd.DataFrame:
    contribution, _ = contribution_summary(model, df)
    focus = contribution[contribution["channel_column"].isin(ATTRIBUTION_CHANNELS.values())].copy()
    return focus[
        [
            "channel",
            "channel_column",
            "contribution_share_mean",
            "contribution_share_hdi_5",
            "contribution_share_hdi_95",
            "mroas_index_mean",
            "mroas_index_hdi_5",
            "mroas_index_hdi_95",
        ]
    ].sort_values("channel")


def plot_diagnostics(model, experiment_dir: Path) -> None:
    idata = model.idata

    az.plot_energy(idata)
    write_plot(experiment_dir / "energy_plot.png")

    trace_vars = [
        name
        for name in ["adstock_alpha", "saturation_lam", "saturation_beta", "y_sigma"]
        if name in idata.posterior
    ]
    az.plot_trace(idata, var_names=trace_vars, compact=True)
    write_plot(experiment_dir / "trace_core_parameters.png")

    fig = model.plot_posterior_predictive(original_scale=True)
    fig.savefig(experiment_dir / "posterior_predictive_check.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fit_experiment(
    experiment: Experiment,
    df: pd.DataFrame,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    progressbar: bool,
) -> tuple[dict, pd.DataFrame]:
    original_controls = CONTROL_COLS[:]
    if experiment.controls is not None:
        CONTROL_COLS[:] = experiment.controls
    try:
        model = fit_model(
            df,
            draws=draws,
            tune=tune,
            chains=chains,
            seed=seed,
            model_config=experiment.model_config,
            sample_ppc=True,
            yearly_seasonality=experiment.yearly_seasonality,
            target_accept=experiment.target_accept,
            adstock_kind=experiment.adstock_kind,
            adstock_l_max=experiment.adstock_l_max,
            adstock_first=experiment.adstock_first,
            saturation_kind=experiment.saturation_kind,
            progressbar=progressbar,
            **experiment.sample_kwargs,
        )
    finally:
        CONTROL_COLS[:] = original_controls

    experiment_dir = STABILITY_DIR / experiment.name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    var_names = [name for name in CORE_VARS if name in model.idata.posterior]
    summary = az.summary(model.idata, var_names=var_names, round_to=6)
    summary.to_csv(experiment_dir / "diagnostic_summary.csv")

    metrics = diagnostic_summary(model, experiment)
    metrics.update(ppc_metrics(model))
    (experiment_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    focus = attribution_focus(model, df)
    focus.to_csv(experiment_dir / "attribution_sms_meta_programmatic.csv", index=False)

    plot_diagnostics(model, experiment_dir)
    return metrics, focus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(EXPERIMENTS),
        choices=sorted(EXPERIMENTS),
    )
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progressbar", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    STABILITY_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)

    rows = []
    for idx, name in enumerate(args.experiments):
        experiment = EXPERIMENTS[name]
        print(f"\n=== {experiment.version}: {experiment.name} ===")
        metrics, _ = fit_experiment(
            experiment,
            df,
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            seed=args.seed + idx,
            progressbar=args.progressbar,
        )
        rows.append(metrics)
        print(json.dumps(metrics, indent=2))

    pd.DataFrame(rows).to_csv(STABILITY_DIR / "stability_experiment_summary.csv", index=False)


if __name__ == "__main__":
    main()
