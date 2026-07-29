# Tru Baby Smile MMM Case Study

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

The final model is built with PyMC-Marketing's `MMM` class. It uses indexed revenue as the target, ten indexed paid media spend channels, geometric adstock with 14 daily lags, logistic saturation, four yearly Fourier modes, conservative priors, `target_accept=0.98`, and verified calendar controls for Indian holidays, sale periods, festival season, major sale periods, and weekends.

The corrected six-Fourier model previously reported 54 NUTS divergences. The stabilized model review is documented in `MODEL_STABILITY_REPORT.md`; completed stabilized artifacts report zero divergences, while remaining uncertainty is handled through intervals and validation caveats rather than ignored.

Funnel metrics such as clicks, sessions, impressions, conversion rate, delivered orders, AOV, and RTO are reviewed as business diagnostics but are not used as causal media controls because several of them sit downstream of media exposure.

## Key Results

- Top contribution-share channels: SMS (56.6%), Meta (29.3%), Programmatic (7.6%).
- Top mROAS-index channels: SMS (1.068), Meta (0.618), Programmatic (0.106).
- Recommended allocation movement: increase Meta, SMS, Programmatic and fund it with small proportional reductions across the rest of the mix within bounded 90-day indexed budget constraints.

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
