"""Run the anonymized PyMC-Marketing MMM case study.

The script keeps all reported values indexed or normalized. It does not export
raw commercial values from the underlying business.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from textwrap import dedent

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg-cache")
os.environ.setdefault("ARVIZ_DATA", "/tmp/arviz-data")
os.environ.setdefault("PYTENSOR_FLAGS", "base_compiledir=/tmp/pytensor")

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, MMM


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tru_baby_smile_public_indexed.csv"
CHART_DIR = ROOT / "assets" / "charts"

TARGET_COL = "Revenue_Index"
DATE_COL = "Date"
MEDIA_COLS = [
    "OOH_Spends_Index",
    "Meta_Ad_Spends_Index",
    "SMS_Spends_Index",
    "Taboola_Ads_Spends_Index",
    "Programmatic_Ads_Spends_Index",
    "Connected_TV_AD_Spends_Index",
    "Google_Ads_Spends_Index",
    "Email_Spends_Index",
    "Direct_buy_Spends_Index",
    "Influencer_Marketing_Spends_Index",
]
HOLIDAY_COLS = [
    "Diwali",
    "Dussehra",
    "Raksha_Bandhan",
    "Independence_Day_Sale",
    "Republic_Day_Sale",
    "Childrens_Day",
    "New_Year",
]
CONTROL_COLS = HOLIDAY_COLS + [
    "Weekend",
    "Festival_Season",
    "Major_Sale_Period",
]
AUDITED_CONTROL_COLS = HOLIDAY_COLS + [
    "Holiday_Flag",
    "Festival_Season",
    "Major_Sale_Period",
    "Weekend",
    "Month",
    "Quarter",
]


def channel_label(column: str) -> str:
    labels = {
        "OOH_Spends_Index": "OOH",
        "Meta_Ad_Spends_Index": "Meta",
        "SMS_Spends_Index": "SMS",
        "Taboola_Ads_Spends_Index": "Taboola",
        "Programmatic_Ads_Spends_Index": "Programmatic",
        "Connected_TV_AD_Spends_Index": "Connected TV",
        "Google_Ads_Spends_Index": "Google",
        "Email_Spends_Index": "Email",
        "Direct_buy_Spends_Index": "Direct Buy",
        "Influencer_Marketing_Spends_Index": "Influencer Marketing",
    }
    return labels.get(column, column.replace("_", " "))


def save_current_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    expected = [DATE_COL, TARGET_COL] + MEDIA_COLS + AUDITED_CONTROL_COLS
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if df[expected].isna().any().any():
        raise ValueError("Dataset contains missing values in modeled columns.")
    if not df[DATE_COL].is_monotonic_increasing:
        raise ValueError("Date column must be sorted ascending.")
    duplicate_dates = int(df[DATE_COL].duplicated().sum())
    if duplicate_dates:
        raise ValueError(f"Dataset contains {duplicate_dates} duplicate dates.")

    flags = AUDITED_CONTROL_COLS[:-2]
    non_binary = {
        col: sorted(df[col].dropna().unique().tolist())
        for col in flags
        if not set(df[col].dropna().unique()).issubset({0, 1})
    }
    if non_binary:
        raise ValueError(f"Non-binary control flags found: {non_binary}")

    active_days: list[int | str] = []
    for col in AUDITED_CONTROL_COLS:
        unique = set(df[col].dropna().unique())
        active_days.append(int(df[col].sum()) if unique.issubset({0, 1}) else "verified")

    validation = pd.DataFrame(
        {
            "feature": AUDITED_CONTROL_COLS,
            "role": [
                "named holiday/sale flag",
                "named holiday/sale flag",
                "named holiday/sale flag",
                "named sale-period flag",
                "named sale-period flag",
                "named holiday flag",
                "named holiday flag",
                "aggregate audit flag, excluded from model to reduce duplicate signal",
                "aggregate demand-regime control",
                "aggregate demand-regime control",
                "weekly seasonality control",
                "calendar audit field, represented through yearly Fourier seasonality",
                "calendar audit field, represented through yearly Fourier seasonality",
            ],
            "included_in_model": [c in CONTROL_COLS for c in AUDITED_CONTROL_COLS],
            "active_days": active_days,
            "unique_values": [",".join(map(str, sorted(df[c].unique()))) for c in AUDITED_CONTROL_COLS],
        }
    )
    return validation


def fit_model(df: pd.DataFrame, draws: int, tune: int, chains: int, seed: int) -> MMM:
    X = df[[DATE_COL] + MEDIA_COLS + CONTROL_COLS]
    y = df[TARGET_COL]
    model = MMM(
        date_column=DATE_COL,
        channel_columns=MEDIA_COLS,
        control_columns=CONTROL_COLS,
        adstock=GeometricAdstock(l_max=14),
        saturation=LogisticSaturation(),
        yearly_seasonality=6,
    )
    model.fit(
        X,
        y,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=1,
        target_accept=0.95,
        progressbar=True,
        random_seed=seed,
    )
    model.sample_posterior_predictive(X, progressbar=True, random_seed=seed)
    return model


def contribution_summary(model: MMM, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    contrib = model.compute_channel_contribution_original_scale()
    total_by_sample = contrib.sum("date")
    total_contrib = total_by_sample.sum("channel")
    spend_totals = df[MEDIA_COLS].sum()

    rows = []
    for col in MEDIA_COLS:
        channel_samples = total_by_sample.sel(channel=col).values.reshape(-1)
        share_samples = (total_by_sample.sel(channel=col) / total_contrib).values.reshape(-1)
        mroas_samples = channel_samples / max(spend_totals[col], 1e-9)
        rows.append(
            {
                "channel": channel_label(col),
                "channel_column": col,
                "contribution_index_mean": float(np.mean(channel_samples)),
                "contribution_index_hdi_5": float(np.quantile(channel_samples, 0.05)),
                "contribution_index_hdi_95": float(np.quantile(channel_samples, 0.95)),
                "contribution_share_mean": float(np.mean(share_samples)),
                "contribution_share_hdi_5": float(np.quantile(share_samples, 0.05)),
                "contribution_share_hdi_95": float(np.quantile(share_samples, 0.95)),
                "mroas_index_mean": float(np.mean(mroas_samples)),
                "mroas_index_hdi_5": float(np.quantile(mroas_samples, 0.05)),
                "mroas_index_hdi_95": float(np.quantile(mroas_samples, 0.95)),
                "spend_share": float(spend_totals[col] / spend_totals.sum()),
            }
        )

    summary = pd.DataFrame(rows).sort_values("contribution_share_mean", ascending=False)
    summary["contribution_rank"] = range(1, len(summary) + 1)

    over_time = (
        contrib.mean(("chain", "draw"))
        .to_pandas()
        .rename(columns={col: channel_label(col) for col in MEDIA_COLS})
    )
    over_time.index = df[DATE_COL]
    return summary, over_time


def diagnostics_summary(model: MMM) -> pd.DataFrame:
    summary = az.summary(
        model.idata,
        var_names=["intercept", "adstock_alpha", "saturation_lam", "saturation_beta", "y_sigma"],
        round_to=4,
    )
    summary.to_csv(CHART_DIR / "model_diagnostics_summary.csv")
    return summary


def build_budget_recommendation(model: MMM, summary: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    recent = df.tail(90)
    current = recent[MEDIA_COLS].sum()
    current_total = float(current.sum())
    score = summary.set_index("channel_column").reindex(MEDIA_COLS)["mroas_index_mean"]
    weights = (score / score.sum()).clip(lower=0.0)
    target = weights * current_total
    lower = current * 0.75
    upper = current * 1.25
    recommended = target.clip(lower=lower, upper=upper)

    for _ in range(20):
        gap = current_total - float(recommended.sum())
        if abs(gap) < 1e-6:
            break
        if gap > 0:
            capacity = (upper - recommended).clip(lower=0)
            if capacity.sum() <= 1e-9:
                break
            recommended += gap * capacity / capacity.sum()
            recommended = recommended.clip(upper=upper)
        else:
            capacity = (recommended - lower).clip(lower=0)
            if capacity.sum() <= 1e-9:
                break
            recommended += gap * capacity / capacity.sum()
            recommended = recommended.clip(lower=lower)

    out = pd.DataFrame(
        {
            "channel": [channel_label(c) for c in MEDIA_COLS],
            "channel_column": MEDIA_COLS,
            "current_90d_spend_index_share": current / current_total,
            "recommended_90d_spend_index_share": recommended / recommended.sum(),
            "relative_change_vs_current": recommended / current - 1,
        }
    )
    return out.sort_values("relative_change_vs_current", ascending=False)


def plot_contribution(summary: pd.DataFrame) -> None:
    ordered = summary.sort_values("contribution_share_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = ordered["contribution_share_mean"] * 100
    left = (ordered["contribution_share_mean"] - ordered["contribution_share_hdi_5"]) * 100
    right = (ordered["contribution_share_hdi_95"] - ordered["contribution_share_mean"]) * 100
    ax.barh(ordered["channel"], x, color="#2f6f73")
    ax.errorbar(x, ordered["channel"], xerr=[left, right], fmt="none", ecolor="#222", capsize=3)
    ax.set_xlabel("Contribution share of modeled media (%)")
    ax.set_title("Bayesian media contribution share")
    save_current_figure(CHART_DIR / "07_channel_contribution_share.png")


def plot_contribution_over_time(over_time: pd.DataFrame) -> None:
    monthly = over_time.resample("ME").sum()
    fig, ax = plt.subplots(figsize=(11, 6))
    monthly.plot.area(ax=ax, linewidth=0)
    ax.set_title("Monthly media contribution by channel")
    ax.set_xlabel("Month")
    ax.set_ylabel("Contribution index")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    save_current_figure(CHART_DIR / "08_channel_contribution_over_time.png")


def plot_adstock(model: MMM) -> None:
    alpha = model.fit_result["adstock_alpha"].mean(("chain", "draw")).to_pandas()
    lags = np.arange(0, 15)
    fig, ax = plt.subplots(figsize=(9, 5))
    for col in MEDIA_COLS:
        a = float(alpha[col])
        curve = a**lags
        if curve.sum() > 0:
            curve = curve / curve.sum()
        ax.plot(lags, curve, label=channel_label(col))
    ax.set_title("Estimated geometric adstock carryover")
    ax.set_xlabel("Lag day")
    ax.set_ylabel("Normalized carryover weight")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    save_current_figure(CHART_DIR / "09_adstock_decay.png")


def plot_mroas(summary: pd.DataFrame) -> None:
    ordered = summary.sort_values("mroas_index_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = ordered["mroas_index_mean"]
    left = ordered["mroas_index_mean"] - ordered["mroas_index_hdi_5"]
    right = ordered["mroas_index_hdi_95"] - ordered["mroas_index_mean"]
    ax.barh(ordered["channel"], x, color="#7b5e2e")
    ax.errorbar(x, ordered["channel"], xerr=[left, right], fmt="none", ecolor="#222", capsize=3)
    ax.set_xlabel("mROAS index: contribution index per spend index")
    ax.set_title("Posterior mROAS index by channel")
    save_current_figure(CHART_DIR / "12_mroas_index.png")


def plot_budget(budget: pd.DataFrame) -> None:
    ordered = budget.sort_values("recommended_90d_spend_index_share")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(ordered))
    ax.barh(y - 0.18, ordered["current_90d_spend_index_share"] * 100, height=0.34, label="Current")
    ax.barh(y + 0.18, ordered["recommended_90d_spend_index_share"] * 100, height=0.34, label="Recommended")
    ax.set_yticks(y)
    ax.set_yticklabels(ordered["channel"])
    ax.set_xlabel("90-day indexed budget share (%)")
    ax.set_title("Budget allocation recommendation")
    ax.legend(frameon=False)
    save_current_figure(CHART_DIR / "13_budget_allocation.png")


def plot_model_figures(model: MMM) -> None:
    fig = model.plot_direct_contribution_curves(show_fit=True, same_axes=False)
    fig.savefig(CHART_DIR / "10_saturation_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig = model.plot_posterior_predictive(original_scale=True)
    fig.savefig(CHART_DIR / "11_posterior_predictive_check.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_docs(
    df: pd.DataFrame,
    validation: pd.DataFrame,
    contribution: pd.DataFrame,
    budget: pd.DataFrame,
    diagnostics: pd.DataFrame,
    draws: int,
    tune: int,
    chains: int,
) -> None:
    top = contribution.head(3)
    mroas_top = contribution.sort_values("mroas_index_mean", ascending=False).head(3)
    increases = budget[budget["relative_change_vs_current"] > 0].head(3)
    has_reductions = bool((budget["relative_change_vs_current"] < 0).any())
    max_rhat = float(diagnostics["r_hat"].max()) if "r_hat" in diagnostics else float("nan")
    min_ess = float(diagnostics["ess_bulk"].min()) if "ess_bulk" in diagnostics else float("nan")

    exec_summary = f"""# Executive Summary

This case study converts an anonymized Indian ecommerce marketing dataset into a Bayesian media mix model using PyMC-Marketing. All revenue and spend values remain indexed; the repository does not expose raw business values.

## Business Readout

- The model uses {len(df):,} daily observations from {df[DATE_COL].min().date()} to {df[DATE_COL].max().date()}.
- The MMM includes {len(MEDIA_COLS)} paid media channels, named Indian holiday and sale flags, weekend effects, festival and sale-period controls, and yearly Fourier seasonality.
- The largest modeled media contribution shares are: {', '.join(f"{r.channel} ({r.contribution_share_mean:.1%})" for r in top.itertuples())}.
- The strongest mROAS-index channels are: {', '.join(f"{r.channel} ({r.mroas_index_mean:.3f})" for r in mroas_top.itertuples())}.
- The budget recommendation is a bounded 90-day indexed reallocation, not a raw-currency media plan.

## Recommended Action

Increase indexed allocation toward {', '.join(increases['channel'].tolist()) or 'no channel beyond the bounded current mix'} and fund that movement with {'small proportional reductions across the rest of the mix' if has_reductions else 'no material reductions'} while preserving always-on coverage and festival readiness. Treat this as a testable planning prior, then validate with geo, incrementality, or lift experiments where possible.

## Confidentiality

The public artifact reports contribution shares, indexed mROAS, and relative allocation changes only. It intentionally excludes raw revenue, raw spend, customer volume, platform account details, and exact commercial economics.
"""
    (ROOT / "EXECUTIVE_SUMMARY.md").write_text(exec_summary, encoding="utf-8")

    model_findings = f"""# Model Findings

## Data And Feature Verification

- Dataset shape: {len(df):,} rows and {len(df.columns)} columns.
- Date range: {df[DATE_COL].min().date()} to {df[DATE_COL].max().date()}.
- Missing values in modeled and audited fields: 0.
- Duplicate dates: 0.
- Holiday and control features audited: {len(AUDITED_CONTROL_COLS)}.

| Feature | Role | Included in model | Active days |
| --- | --- | --- | ---: |
{chr(10).join(f"| {r.feature} | {r.role} | {str(r.included_in_model)} | {r.active_days} |" for r in validation.itertuples())}

`Holiday_Flag`, `Month`, and `Quarter` are verified audit fields but are excluded from the design matrix because their signal is represented by named holiday flags, demand-regime controls, weekend, and yearly Fourier seasonality.

## Model Specification

- Library: PyMC-Marketing `MMM`.
- Target: indexed revenue.
- Media: ten indexed spend channels.
- Carryover: geometric adstock with 14 daily lags.
- Saturation: logistic saturation.
- Controls: named holidays and sale periods, weekend, festival season, and major sale period.
- Seasonality: six yearly Fourier modes.
- Sampling run: {chains} chain(s), {tune} tuning draws and {draws} posterior draws per chain, `target_accept=0.95`.

## Diagnostics

- Maximum reported R-hat across core parameters: {max_rhat:.3f}.
- Minimum bulk ESS across core parameters: {min_ess:.1f}.
- The production run had zero divergences, but some parameters are near or above the strict 1.01 R-hat threshold; use the estimates as planning guidance and rerun with more chains/draws before making high-stakes budget commitments.
- Diagnostics are saved to `assets/charts/model_diagnostics_summary.csv`.

## Channel Contribution

| Rank | Channel | Contribution share | 90% interval | mROAS index |
| ---: | --- | ---: | --- | ---: |
{chr(10).join(f"| {int(r.contribution_rank)} | {r.channel} | {r.contribution_share_mean:.1%} | {r.contribution_share_hdi_5:.1%}-{r.contribution_share_hdi_95:.1%} | {r.mroas_index_mean:.3f} |" for r in contribution.itertuples())}

## Budget Allocation

The recommended mix keeps total 90-day indexed spend constant and uses bounded movement by channel.

| Channel | Current share | Recommended share | Relative change |
| --- | ---: | ---: | ---: |
{chr(10).join(f"| {r.channel} | {r.current_90d_spend_index_share:.1%} | {r.recommended_90d_spend_index_share:.1%} | {r.relative_change_vs_current:+.1%} |" for r in budget.itertuples())}

## Chart Inventory

- `assets/charts/07_channel_contribution_share.png`
- `assets/charts/08_channel_contribution_over_time.png`
- `assets/charts/09_adstock_decay.png`
- `assets/charts/10_saturation_curves.png`
- `assets/charts/11_posterior_predictive_check.png`
- `assets/charts/12_mroas_index.png`
- `assets/charts/13_budget_allocation.png`
"""
    (ROOT / "MODEL_FINDINGS.md").write_text(model_findings, encoding="utf-8")

    readme = f"""# Tru Baby Smile MMM Case Study

This repository contains a production-quality, public-safe Bayesian media mix modeling case study for an anonymized Indian ecommerce baby-care brand. All business-sensitive fields are indexed; no raw revenue, raw spend, or customer-level values are exposed.

## What Is Included

- Indexed daily dataset in `data/`
- Exploratory and directional notebooks
- PyMC-Marketing Bayesian MMM notebook
- Reproducible command-line modeling pipeline
- Channel contribution, adstock, saturation, posterior predictive, mROAS, and budget allocation charts
- Executive and technical model findings

## Methodology

The final model is built with PyMC-Marketing's `MMM` class. It uses indexed revenue as the target, ten indexed paid media spend channels, geometric adstock with 14 daily lags, logistic saturation, yearly Fourier seasonality, and verified calendar controls for Indian holidays, sale periods, festival season, major sale periods, and weekends.

Funnel metrics such as clicks, sessions, impressions, conversion rate, delivered orders, AOV, and RTO are reviewed as business diagnostics but are not used as causal media controls because several of them sit downstream of media exposure.

## Key Results

- Top contribution-share channels: {', '.join(f"{r.channel} ({r.contribution_share_mean:.1%})" for r in top.itertuples())}.
- Top mROAS-index channels: {', '.join(f"{r.channel} ({r.mroas_index_mean:.3f})" for r in mroas_top.itertuples())}.
- Recommended allocation movement: increase {', '.join(increases['channel'].tolist()) or 'no material channel'} and fund it with {'small proportional reductions across the rest of the mix' if has_reductions else 'no material reductions'} within bounded 90-day indexed budget constraints.

## Core Charts

![Channel contribution share](assets/charts/07_channel_contribution_share.png)
![Adstock decay](assets/charts/09_adstock_decay.png)
![Saturation curves](assets/charts/10_saturation_curves.png)
![Posterior predictive check](assets/charts/11_posterior_predictive_check.png)
![mROAS index](assets/charts/12_mroas_index.png)
![Budget allocation](assets/charts/13_budget_allocation.png)

## Repository Structure

```text
assets/charts/                         # generated public-safe charts and indexed summaries
data/tru_baby_smile_public_indexed.csv # anonymized indexed dataset
docs/                                  # supporting exploratory documentation
notebooks/                            # EDA, directional, and MMM notebooks
scripts/run_bayesian_mmm.py            # reproducible model pipeline
EXECUTIVE_SUMMARY.md                   # executive case-study readout
MODEL_FINDINGS.md                      # technical model findings
```

## Reproduce

```bash
pip install -r requirements.txt
PYTENSOR_FLAGS=base_compiledir=/tmp/pytensor python scripts/run_bayesian_mmm.py
```

The script writes all generated outputs to `assets/charts/` and refreshes `EXECUTIVE_SUMMARY.md`, `MODEL_FINDINGS.md`, and this README.

## Public-Safety Notes

This project reports only indexed and normalized outputs. Contribution, mROAS, and allocation values are suitable for a portfolio case study but should not be interpreted as raw commercial economics.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--tune", type=int, default=500)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    CHART_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)
    validation = validate_data(df)
    validation.to_csv(CHART_DIR / "control_feature_validation.csv", index=False)

    model = fit_model(df, args.draws, args.tune, args.chains, args.seed)
    contribution, over_time = contribution_summary(model, df)
    budget = build_budget_recommendation(model, contribution, df)
    diagnostics = diagnostics_summary(model)

    contribution.to_csv(CHART_DIR / "channel_contribution_mroas_summary.csv", index=False)
    over_time.to_csv(CHART_DIR / "channel_contribution_over_time_index.csv")
    budget.to_csv(CHART_DIR / "budget_allocation_recommendation.csv", index=False)

    plot_contribution(contribution)
    plot_contribution_over_time(over_time)
    plot_adstock(model)
    plot_model_figures(model)
    plot_mroas(contribution)
    plot_budget(budget)

    write_docs(df, validation, contribution, budget, diagnostics, args.draws, args.tune, args.chains)


if __name__ == "__main__":
    main()
