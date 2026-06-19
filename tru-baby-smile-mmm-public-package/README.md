# Tru Baby Smile MMM (Exploratory + PyMC Starter)

This repository contains an anonymized, indexed marketing measurement dataset for an Indian ecommerce baby-care brand.

It is currently packaged as a **public-safe exploratory analytics repository** with:
- an indexed dataset
- exploratory analysis notebooks
- directional findings
- chart assets for the README or LinkedIn
- a starter PyMC-Marketing notebook for future Bayesian MMM work

## Current status

### Completed
- Public-safe indexed dataset prepared
- Indian holiday and sale-period controls added
- Exploratory charts generated
- Directional findings documented
- Repository structured for public sharing

### Not yet completed
- Bayesian MMM model has **not** been run yet
- No causal channel contribution claims are made yet
- No adstock, saturation, mROAS, or budget optimization results are being claimed at this stage

## Important note

This repository currently presents **exploratory and directional analysis only**.

That means:
- correlation charts are descriptive, not causal
- recommendations are first-pass business observations
- final channel contribution should come only after the PyMC-Marketing notebook is executed

## Repository structure

```text
tru-baby-smile-mmm-public-package/
├── assets/charts/
├── data/tru_baby_smile_public_indexed.csv
├── docs/data_dictionary.md
├── docs/directional_findings.md
├── docs/chart_summary.txt
├── notebooks/01_eda.ipynb
├── notebooks/02_directional_recommendations.ipynb
├── notebooks/03_pymc_marketing_mmm.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset notes

- All sensitive commercial values are indexed to protect confidentiality.
- The dataset covers an Indian ecommerce baby-care brand.
- Revenue and media variables are anonymized through indexing.
- Control variables include:
  - Diwali
  - Dussehra
  - Raksha Bandhan
  - Independence Day Sale
  - Republic Day Sale
  - Children's Day
  - New Year
  - Holiday Flag
  - Festival Season
  - Major Sale Period
  - Weekend
  - Month
  - Quarter

## Key exploratory observations

- Major sale periods show stronger indexed revenue than the base period.
- Festival season also shows uplift versus non-festival periods.
- Programmatic and Meta appear directionally stronger than most channels in descriptive analysis.
- RTO rate remains important and should stay in the business narrative.

## Included charts

Charts are available in `assets/charts/`:

1. Monthly average revenue index
2. Festival vs non-festival revenue
3. Channel spend vs revenue correlation
4. Monthly funnel trend
5. Monthly conversion rate and RTO rate
6. Revenue by period type

## Recommended public positioning

Use this repository as:
- a portfolio-quality exploratory marketing analytics project
- a transparent setup for future Bayesian MMM work
- a demonstration of how to anonymize real-world ecommerce measurement data

Do **not** present it yet as:
- a completed MMM project
- a final causal channel contribution study
- a finalized budget optimization engine

## Next step

Run `notebooks/03_pymc_marketing_mmm.ipynb` locally or on a VPS with a working PyMC-Marketing environment.

Once that notebook is executed successfully, update the repo with:
- posterior contribution charts
- adstock and saturation outputs
- model diagnostics
- budget reallocation recommendations

## Install

```bash
pip install -r requirements.txt
```

## Suggested launch sequence

1. Upload this repository privately to GitHub
2. Confirm notebooks render correctly
3. Keep the README honest about exploratory vs causal work
4. Run the PyMC-Marketing notebook
5. Add final model outputs
6. Then make it public