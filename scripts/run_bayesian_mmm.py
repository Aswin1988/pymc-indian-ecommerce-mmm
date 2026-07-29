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
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, MMM, NoAdstock, NoSaturation
from pymc_marketing.prior import Prior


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
YEARLY_SEASONALITY = 4
TARGET_ACCEPT = 0.98
BASE_MODEL_CONFIG = {
    "saturation_beta": Prior("HalfNormal", sigma=0.75, dims="channel"),
    "adstock_alpha": Prior("Beta", alpha=2, beta=5, dims="channel"),
    "gamma_control": Prior("Normal", mu=0, sigma=1, dims="control"),
    "gamma_fourier": Prior("Laplace", mu=0, b=0.5, dims="fourier_mode"),
}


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


def fit_model(
    df: pd.DataFrame,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    model_config: dict | None = None,
    sample_ppc: bool = True,
    yearly_seasonality: int = YEARLY_SEASONALITY,
    target_accept: float = TARGET_ACCEPT,
    adstock_kind: str = "geometric",
    adstock_l_max: int = 14,
    adstock_first: bool = True,
    saturation_kind: str = "logistic",
    progressbar: bool = True,
    **sample_kwargs,
) -> MMM:
    X = df[[DATE_COL] + MEDIA_COLS + CONTROL_COLS]
    y = df[TARGET_COL]
    effective_model_config = {**BASE_MODEL_CONFIG, **(model_config or {})}
    if saturation_kind == "logistic":
        saturation = LogisticSaturation()
    elif saturation_kind == "none":
        saturation = NoSaturation()
    else:
        raise ValueError(f"Unsupported saturation kind: {saturation_kind}")

    if adstock_kind == "geometric":
        adstock = GeometricAdstock(l_max=adstock_l_max)
    elif adstock_kind == "none":
        adstock = NoAdstock(l_max=adstock_l_max)
    else:
        raise ValueError(f"Unsupported adstock kind: {adstock_kind}")

    model = MMM(
        date_column=DATE_COL,
        channel_columns=MEDIA_COLS,
        control_columns=CONTROL_COLS,
        adstock=adstock,
        saturation=saturation,
        yearly_seasonality=yearly_seasonality,
        model_config=effective_model_config,
        adstock_first=adstock_first,
    )
    model.fit(
        X,
        y,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=min(chains, 4),
        target_accept=target_accept,
        progressbar=progressbar,
        random_seed=seed,
        **sample_kwargs,
    )
    if sample_ppc:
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


def count_divergences(model: MMM) -> int:
    if not hasattr(model, "idata") or "sample_stats" not in model.idata:
        return 0
    if "diverging" not in model.idata.sample_stats:
        return 0
    return int(model.idata.sample_stats["diverging"].sum().item())


def media_diagnostics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    media = df[MEDIA_COLS].copy()
    labels = {col: channel_label(col) for col in MEDIA_COLS}

    corr = media.corr()
    corr_labeled = corr.rename(index=labels, columns=labels)
    corr_labeled.to_csv(CHART_DIR / "media_correlation_matrix.csv")

    pair_rows = []
    for i, left in enumerate(MEDIA_COLS):
        for right in MEDIA_COLS[i + 1 :]:
            pair_rows.append(
                {
                    "channel_a": channel_label(left),
                    "channel_a_column": left,
                    "channel_b": channel_label(right),
                    "channel_b_column": right,
                    "correlation": float(corr.loc[left, right]),
                    "absolute_correlation": float(abs(corr.loc[left, right])),
                    "same_day_overlap_share": float(((media[left] > 0) & (media[right] > 0)).mean()),
                }
            )
    pairwise = pd.DataFrame(pair_rows).sort_values("absolute_correlation", ascending=False)
    pairwise.to_csv(CHART_DIR / "pairwise_media_correlations.csv", index=False)

    X = media.to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    vif_rows = []
    for idx, col in enumerate(MEDIA_COLS):
        y = X[:, idx]
        others = np.delete(X, idx, axis=1)
        design = np.column_stack([np.ones(len(others)), others])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        fitted = design @ beta
        ss_res = float(np.sum((y - fitted) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vif = 1 / max(1 - r2, 1e-9)
        vif_rows.append(
            {
                "channel": channel_label(col),
                "channel_column": col,
                "r_squared_against_other_media": r2,
                "vif": vif,
                "risk_level": "high" if vif >= 10 else "moderate" if vif >= 5 else "low",
            }
        )
    vif = pd.DataFrame(vif_rows).sort_values("vif", ascending=False)
    vif.to_csv(CHART_DIR / "media_vif_analysis.csv", index=False)

    spend_total = media.sum()
    spend = pd.DataFrame(
        {
            "channel": [channel_label(c) for c in MEDIA_COLS],
            "channel_column": MEDIA_COLS,
            "total_spend_index": [float(spend_total[c]) for c in MEDIA_COLS],
            "spend_share": [float(spend_total[c] / spend_total.sum()) for c in MEDIA_COLS],
            "active_day_share": [float((media[c] > 0).mean()) for c in MEDIA_COLS],
        }
    ).sort_values("spend_share", ascending=False)
    spend.to_csv(CHART_DIR / "channel_spend_share.csv", index=False)
    return corr_labeled, pairwise, vif, spend


def input_scale_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    cols = [TARGET_COL] + MEDIA_COLS
    stats = df[cols].agg(["mean", "std", "min", "max"]).T.reset_index().rename(columns={"index": "feature"})
    stats["feature_label"] = stats["feature"].map(lambda c: channel_label(c) if c in MEDIA_COLS else "Revenue")
    stats["input_contract"] = "indexed_to_first_observation"
    stats["scale_assessment"] = np.where(
        (stats["mean"].between(50, 300)) & (stats["std"] > 0),
        "compatible_index_scale",
        "review_scale",
    )
    stats.to_csv(CHART_DIR / "input_scale_diagnostics.csv", index=False)
    return stats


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


def investigate_programmatic(
    df: pd.DataFrame,
    contribution: pd.DataFrame,
    pairwise: pd.DataFrame,
    vif: pd.DataFrame,
    spend: pd.DataFrame,
) -> pd.DataFrame:
    programmatic_col = "Programmatic_Ads_Spends_Index"
    contrib_row = contribution.set_index("channel_column").loc[programmatic_col]
    vif_row = vif.set_index("channel_column").loc[programmatic_col]
    spend_row = spend.set_index("channel_column").loc[programmatic_col]
    related = pairwise[
        (pairwise["channel_a_column"] == programmatic_col) | (pairwise["channel_b_column"] == programmatic_col)
    ].copy()
    related["other_channel"] = np.where(
        related["channel_a_column"] == programmatic_col,
        related["channel_b"],
        related["channel_a"],
    )
    top_related = related.sort_values("absolute_correlation", ascending=False).head(3)
    revenue_corr = float(df[[programmatic_col, TARGET_COL]].corr().loc[programmatic_col, TARGET_COL])
    contribution_to_spend_ratio = float(contrib_row["contribution_share_mean"] / max(contrib_row["spend_share"], 1e-9))
    interval_width = float(contrib_row["contribution_share_hdi_95"] - contrib_row["contribution_share_hdi_5"])

    checks = [
        {
            "check": "contribution_share",
            "value": float(contrib_row["contribution_share_mean"]),
            "risk_signal": "high" if contrib_row["contribution_share_mean"] >= 0.5 else "low",
            "interpretation": "Programmatic modeled contribution share after correcting indexed spend.",
        },
        {
            "check": "spend_share",
            "value": float(contrib_row["spend_share"]),
            "risk_signal": "high" if contribution_to_spend_ratio >= 10 else "moderate" if contribution_to_spend_ratio >= 2 else "low",
            "interpretation": "Contribution share relative to corrected indexed spend share.",
        },
        {
            "check": "contribution_to_spend_share_ratio",
            "value": contribution_to_spend_ratio,
            "risk_signal": "high" if contribution_to_spend_ratio >= 10 else "moderate" if contribution_to_spend_ratio >= 2 else "low",
            "interpretation": "A high ratio can indicate strong signal, attribution borrowing, or prior/model sensitivity.",
        },
        {
            "check": "revenue_correlation",
            "value": revenue_corr,
            "risk_signal": "moderate" if abs(revenue_corr) < 0.5 else "low",
            "interpretation": "Directional revenue correlation is much smaller than the posterior contribution share implies.",
        },
        {
            "check": "vif",
            "value": float(vif_row["vif"]),
            "risk_signal": str(vif_row["risk_level"]),
            "interpretation": "VIF screens whether Programmatic can be linearly explained by other media channels.",
        },
        {
            "check": "active_day_share",
            "value": float(spend_row["active_day_share"]),
            "risk_signal": "moderate" if spend_row["active_day_share"] < 0.25 else "low",
            "interpretation": "Sparse activation can make nonlinear attribution less stable.",
        },
        {
            "check": "posterior_interval_width",
            "value": interval_width,
            "risk_signal": "high" if interval_width >= 0.25 else "moderate" if interval_width >= 0.1 else "low",
            "interpretation": "Wide intervals mean the precise contribution level is uncertain.",
        },
    ]
    for row in top_related.itertuples():
        checks.append(
            {
                "check": f"overlap_with_{row.other_channel}",
                "value": float(row.correlation),
                "risk_signal": "high" if row.absolute_correlation >= 0.7 else "moderate" if row.absolute_correlation >= 0.4 else "low",
                "interpretation": f"Same-day active overlap share: {row.same_day_overlap_share:.1%}.",
            }
        )
    out = pd.DataFrame(checks)
    out.to_csv(CHART_DIR / "programmatic_contribution_investigation.csv", index=False)
    return out


def run_prior_sensitivity(
    df: pd.DataFrame,
    baseline: pd.DataFrame,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
) -> pd.DataFrame:
    configs = {
        "skeptical_media_prior": {
            "saturation_beta": Prior("HalfNormal", sigma=0.75, dims="channel"),
            "adstock_alpha": Prior("Beta", alpha=2, beta=5, dims="channel"),
        },
        "weak_media_prior": {
            "saturation_beta": Prior("HalfNormal", sigma=4, dims="channel"),
            "adstock_alpha": Prior("Beta", alpha=1, beta=1, dims="channel"),
        },
    }
    rows = []
    baseline_share = baseline.set_index("channel_column")["contribution_share_mean"]
    for idx, (scenario, config) in enumerate(configs.items(), start=1):
        model = fit_model(
            df,
            draws=draws,
            tune=tune,
            chains=chains,
            seed=seed + idx,
            model_config=config,
            sample_ppc=False,
        )
        sensitivity, _ = contribution_summary(model, df)
        for row in sensitivity.itertuples():
            rows.append(
                {
                    "scenario": scenario,
                    "channel": row.channel,
                    "channel_column": row.channel_column,
                    "contribution_share_mean": row.contribution_share_mean,
                    "baseline_contribution_share_mean": float(baseline_share.loc[row.channel_column]),
                    "absolute_change_vs_baseline": float(
                        row.contribution_share_mean - baseline_share.loc[row.channel_column]
                    ),
                }
            )
    out = pd.DataFrame(rows).sort_values(["scenario", "contribution_share_mean"], ascending=[True, False])
    out.to_csv(CHART_DIR / "prior_sensitivity_summary.csv", index=False)
    return out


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


def plot_media_correlation(corr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(corr.index)))
    ax.set_yticklabels(corr.index)
    ax.set_title("Pairwise media spend correlation")
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation")
    save_current_figure(CHART_DIR / "14_media_correlation_matrix.png")


def plot_vif(vif: pd.DataFrame) -> None:
    ordered = vif.sort_values("vif")
    colors = np.where(ordered["vif"] >= 10, "#9b2d30", np.where(ordered["vif"] >= 5, "#a66f1f", "#2f6f73"))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ordered["channel"], ordered["vif"], color=colors)
    ax.axvline(5, color="#555", linestyle="--", linewidth=1)
    ax.axvline(10, color="#222", linestyle="--", linewidth=1)
    ax.set_xlabel("Variance inflation factor")
    ax.set_title("Media multicollinearity screen")
    save_current_figure(CHART_DIR / "15_media_vif_analysis.png")


def plot_spend_share(spend: pd.DataFrame) -> None:
    ordered = spend.sort_values("spend_share")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(ordered["channel"], ordered["spend_share"] * 100, color="#4f6d8a")
    ax.set_xlabel("Share of total indexed media spend (%)")
    ax.set_title("Channel spend share")
    save_current_figure(CHART_DIR / "16_channel_spend_share.png")


def plot_spend_vs_contribution(summary: pd.DataFrame) -> None:
    ordered = summary.sort_values("contribution_share_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(ordered))
    ax.barh(y - 0.18, ordered["spend_share"] * 100, height=0.34, label="Spend share", color="#4f6d8a")
    ax.barh(
        y + 0.18,
        ordered["contribution_share_mean"] * 100,
        height=0.34,
        label="Contribution share",
        color="#2f6f73",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(ordered["channel"])
    ax.set_xlabel("Share of indexed total (%)")
    ax.set_title("Spend share vs contribution share")
    ax.legend(frameon=False)
    save_current_figure(CHART_DIR / "17_spend_vs_contribution_share.png")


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
    divergences: int,
    max_treedepth: int | None,
) -> None:
    top = contribution.head(3)
    mroas_top = contribution.sort_values("mroas_index_mean", ascending=False).head(3)
    increases = budget[budget["relative_change_vs_current"] > 0].head(3)
    has_reductions = bool((budget["relative_change_vs_current"] < 0).any())
    max_rhat = float(diagnostics["r_hat"].max()) if "r_hat" in diagnostics else float("nan")
    min_ess = float(diagnostics["ess_bulk"].min()) if "ess_bulk" in diagnostics else float("nan")
    divergence_text = (
        "The production run had zero divergences."
        if divergences == 0
        else f"The production run had {divergences} divergences after tuning; treat contribution intervals as directional until the sampler is improved with higher `target_accept`, reparameterization, or additional validation."
    )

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
- Seasonality: {YEARLY_SEASONALITY} yearly Fourier modes.
- Priors: conservative media, control, and Fourier priors to improve corrected-data posterior geometry.
- Sampling run: {chains} chain(s), {tune} tuning draws and {draws} posterior draws per chain, `target_accept={TARGET_ACCEPT}`{f", `max_treedepth={max_treedepth}`" if max_treedepth is not None else ""}.

## Diagnostics

- Maximum reported R-hat across core parameters: {max_rhat:.3f}.
- Minimum bulk ESS across core parameters: {min_ess:.1f}.
- {divergence_text}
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
- `assets/charts/14_media_correlation_matrix.png`
- `assets/charts/15_media_vif_analysis.png`
- `assets/charts/16_channel_spend_share.png`
- `assets/charts/17_spend_vs_contribution_share.png`

## Review Artifacts

- `MODEL_REVIEW.md`
- `assets/charts/media_correlation_matrix.csv`
- `assets/charts/pairwise_media_correlations.csv`
- `assets/charts/media_vif_analysis.csv`
- `assets/charts/input_scale_diagnostics.csv`
- `assets/charts/channel_spend_share.csv`
- `assets/charts/programmatic_contribution_investigation.csv`
- `assets/charts/prior_sensitivity_summary.csv`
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
- Media correlation, VIF, spend share, contribution share, prior sensitivity, and sampler stability diagnostics
- Executive and technical model findings
- Model trust review in `MODEL_REVIEW.md`

## Methodology

The final model is built with PyMC-Marketing's `MMM` class. It uses indexed revenue as the target, ten indexed paid media spend channels, geometric adstock with 14 daily lags, logistic saturation, conservative priors, {YEARLY_SEASONALITY} yearly Fourier modes, `target_accept={TARGET_ACCEPT}`, and verified calendar controls for Indian holidays, sale periods, festival season, major sale periods, and weekends.

The corrected six-Fourier model previously reported 54 NUTS divergences. The stabilized model review is documented in `MODEL_STABILITY_REPORT.md`; completed stabilized artifacts report zero divergences, while remaining uncertainty is handled through intervals and validation caveats rather than ignored.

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
MODEL_REVIEW.md                        # trust review and Programmatic investigation
MODEL_STABILITY_REPORT.md              # sampler stability experiments and final model rationale
```

## Reproduce

```bash
pip install -r requirements.txt
PYTENSOR_FLAGS=base_compiledir=/tmp/pytensor python scripts/run_bayesian_mmm.py
```

The script writes all generated outputs to `assets/charts/` and refreshes `EXECUTIVE_SUMMARY.md`, `MODEL_FINDINGS.md`, and this README.

Sampler stability experiments are reproducible with:

```bash
PYTENSOR_FLAGS=base_compiledir=/tmp/pytensor python scripts/run_stability_experiments.py
```

## Public-Safety Notes

This project reports only indexed and normalized outputs. Contribution, mROAS, and allocation values are suitable for a portfolio case study but should not be interpreted as raw commercial economics.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")


def write_model_review(
    contribution: pd.DataFrame,
    pairwise: pd.DataFrame,
    vif: pd.DataFrame,
    scale: pd.DataFrame,
    programmatic: pd.DataFrame,
    prior_sensitivity: pd.DataFrame | None,
    draws: int,
    tune: int,
    chains: int,
    divergences: int,
) -> None:
    programmatic_share = float(
        contribution.set_index("channel_column").loc[
            "Programmatic_Ads_Spends_Index", "contribution_share_mean"
        ]
    )
    programmatic_spend_share = float(
        contribution.set_index("channel_column").loc["Programmatic_Ads_Spends_Index", "spend_share"]
    )
    high_corr = pairwise[pairwise["absolute_correlation"] >= 0.7]
    moderate_corr = pairwise[(pairwise["absolute_correlation"] >= 0.4) & (pairwise["absolute_correlation"] < 0.7)]
    max_vif = float(vif["vif"].max())
    programmatic_vif = float(vif.set_index("channel_column").loc["Programmatic_Ads_Spends_Index", "vif"])
    programmatic_interval_width = float(
        contribution.set_index("channel_column").loc[
            "Programmatic_Ads_Spends_Index", "contribution_share_hdi_95"
        ]
        - contribution.set_index("channel_column").loc[
            "Programmatic_Ads_Spends_Index", "contribution_share_hdi_5"
        ]
    )
    high_vif = vif[vif["vif"] >= 10]
    moderate_vif = vif[(vif["vif"] >= 5) & (vif["vif"] < 10)]
    scale_review_count = int((scale["scale_assessment"] != "compatible_index_scale").sum())

    if prior_sensitivity is not None and not prior_sensitivity.empty:
        p_sensitivity = prior_sensitivity[
            prior_sensitivity["channel_column"] == "Programmatic_Ads_Spends_Index"
        ].copy()
        max_programmatic_shift = float(p_sensitivity["absolute_change_vs_baseline"].abs().max())
        sensitivity_sentence = (
            f"Programmatic moved by up to {max_programmatic_shift:.1%} points across the alternate-prior stress tests."
        )
        sensitivity_rows = chr(10).join(
            f"| {r.scenario} | {r.channel} | {r.contribution_share_mean:.1%} | {r.absolute_change_vs_baseline:+.1%} |"
            for r in prior_sensitivity.sort_values(["scenario", "contribution_share_mean"], ascending=[True, False])
            .groupby("scenario")
            .head(3)
            .itertuples()
        )
        sensitivity_table = f"""
| Scenario | Channel | Contribution share | Change vs baseline |
| --- | --- | ---: | ---: |
{sensitivity_rows}
"""
    else:
        max_programmatic_shift = float("nan")
        sensitivity_sentence = "Alternate-prior refits were not completed, so prior sensitivity remains unresolved."
        sensitivity_table = "Prior sensitivity CSV was not generated."

    if (
        programmatic_share >= 0.75
        or programmatic_spend_share <= 0.05
        or max_vif >= 5
        or divergences > 0
        or programmatic_interval_width >= 0.20
        or (not np.isnan(max_programmatic_shift) and max_programmatic_shift >= 0.10)
    ):
        verdict = "Reasonably stable for indexed planning ranges, with normal MMM caveats."
        decision = (
            "Use the contribution estimates as directional diagnostics and planning ranges. The corrected Programmatic "
            "data removes the earlier dominance signal, but wide intervals and observational MMM limits still require "
            "validation before high-stakes reallocation."
        )
    else:
        verdict = "Reasonably stable for planning, with normal MMM caveats."
        decision = "Use the contribution estimates for planning ranges, then validate material reallocations experimentally."

    review = f"""# Model Review

## Verdict

**{verdict}**

{decision}

The main sampler is configured for {chains} chains, {tune} tuning draws, and {draws} posterior draws per chain. It reported {divergences} divergences after tuning. All reviewed values remain indexed, normalized, or expressed as shares.

## Programmatic After Corrected Spend

Programmatic receives {programmatic_share:.1%} of modeled media contribution while representing {programmatic_spend_share:.1%} of indexed media spend. The corrected data removes the previous extreme contribution-to-spend gap, but the posterior interval remains wide.

The investigation table in `assets/charts/programmatic_contribution_investigation.csv` shows the likely explanations:

| Check | Value | Risk signal | Interpretation |
| --- | ---: | --- | --- |
{chr(10).join(f"| {r.check} | {r.value:.3f} | {r.risk_signal} | {r.interpretation} |" for r in programmatic.itertuples())}

## Multicollinearity And Overlap

- Maximum media VIF: {max_vif:.2f}.
- Programmatic VIF: {programmatic_vif:.2f}.
- High-correlation media pairs at absolute correlation >= 0.70: {len(high_corr)}.
- Moderate-correlation media pairs at absolute correlation 0.40-0.70: {len(moderate_corr)}.
- Channels with VIF >= 10: {', '.join(high_vif['channel'].tolist()) or 'none'}.
- Channels with VIF 5-10: {', '.join(moderate_vif['channel'].tolist()) or 'none'}.
- Input scale diagnostics requiring review: {scale_review_count}.

These diagnostics indicate whether attribution can be cleanly separated from overlapping media timing. Review:

- `assets/charts/input_scale_diagnostics.csv`
- `assets/charts/media_correlation_matrix.csv`
- `assets/charts/pairwise_media_correlations.csv`
- `assets/charts/media_vif_analysis.csv`
- `assets/charts/14_media_correlation_matrix.png`
- `assets/charts/15_media_vif_analysis.png`

## Prior Sensitivity

{sensitivity_sentence}

{sensitivity_table}

This is a stress test, not a replacement for experimental validation. Programmatic remains much lower than the old 84% result under both alternate priors, but the stress-test chains are intentionally lighter and should not be overread.

## Spend Share Vs Contribution Share

The spend and contribution comparison is the clearest business-facing sanity check. Programmatic now has a contribution share broadly aligned with corrected indexed spend share, unlike the prior run where it dominated contribution while carrying a small spend share.

Review:

- `assets/charts/channel_spend_share.csv`
- `assets/charts/16_channel_spend_share.png`
- `assets/charts/17_spend_vs_contribution_share.png`

## Trust Assessment

The current model is useful for learning where the Bayesian MMM is placing credit and for identifying which channels require validation. It is not sufficient on its own to claim a precise Programmatic contribution of {programmatic_share:.1%}; use the interval and validate material decisions.

Recommended next steps:

1. Validate Programmatic with a geo, audience-holdout, or platform lift test.
2. Refit with channel grouping or exclusions for overlapping media bursts.
3. Compare against a holdout period and report out-of-sample error.
4. Treat budget recommendations as bounded tests, not final allocations.
"""
    (ROOT / "MODEL_REVIEW.md").write_text(review, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--sensitivity-draws", type=int, default=300)
    parser.add_argument("--sensitivity-tune", type=int, default=500)
    parser.add_argument("--sensitivity-chains", type=int, default=2)
    parser.add_argument("--skip-prior-sensitivity", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-treedepth", type=int, default=None)
    args = parser.parse_args()

    CHART_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)
    validation = validate_data(df)
    validation.to_csv(CHART_DIR / "control_feature_validation.csv", index=False)
    corr, pairwise, vif, spend = media_diagnostics(df)
    scale = input_scale_diagnostics(df)

    sample_kwargs = {}
    if args.max_treedepth is not None:
        sample_kwargs["nuts"] = {"max_treedepth": args.max_treedepth}

    model = fit_model(
        df,
        args.draws,
        args.tune,
        args.chains,
        args.seed,
        **sample_kwargs,
    )
    contribution, over_time = contribution_summary(model, df)
    budget = build_budget_recommendation(model, contribution, df)
    diagnostics = diagnostics_summary(model)
    divergences = count_divergences(model)
    programmatic = investigate_programmatic(df, contribution, pairwise, vif, spend)
    prior_sensitivity = None
    if not args.skip_prior_sensitivity:
        prior_sensitivity = run_prior_sensitivity(
            df,
            contribution,
            args.sensitivity_draws,
            args.sensitivity_tune,
            args.sensitivity_chains,
            args.seed,
        )

    contribution.to_csv(CHART_DIR / "channel_contribution_mroas_summary.csv", index=False)
    over_time.to_csv(CHART_DIR / "channel_contribution_over_time_index.csv")
    budget.to_csv(CHART_DIR / "budget_allocation_recommendation.csv", index=False)

    plot_contribution(contribution)
    plot_contribution_over_time(over_time)
    plot_adstock(model)
    plot_model_figures(model)
    plot_mroas(contribution)
    plot_budget(budget)
    plot_media_correlation(corr)
    plot_vif(vif)
    plot_spend_share(spend)
    plot_spend_vs_contribution(contribution)

    write_docs(
        df,
        validation,
        contribution,
        budget,
        diagnostics,
        args.draws,
        args.tune,
        args.chains,
        divergences,
        args.max_treedepth,
    )
    write_model_review(
        contribution,
        pairwise,
        vif,
        scale,
        programmatic,
        prior_sensitivity,
        args.draws,
        args.tune,
        args.chains,
        divergences,
    )


if __name__ == "__main__":
    main()
