# Model Findings

## Data And Feature Verification

- Dataset shape: 1,037 rows and 32 columns.
- Date range: 2023-04-01 to 2026-01-31.
- Missing values in modeled and audited fields: 0.
- Duplicate dates: 0.
- Holiday and control features audited: 13.

| Feature | Role | Included in model | Active days |
| --- | --- | --- | ---: |
| Diwali | named holiday/sale flag | True | 3 |
| Dussehra | named holiday/sale flag | True | 3 |
| Raksha_Bandhan | named holiday/sale flag | True | 3 |
| Independence_Day_Sale | named sale-period flag | True | 24 |
| Republic_Day_Sale | named sale-period flag | True | 24 |
| Childrens_Day | named holiday flag | True | 3 |
| New_Year | named holiday flag | True | 27 |
| Holiday_Flag | aggregate audit flag, excluded from model to reduce duplicate signal | False | 87 |
| Festival_Season | aggregate demand-regime control | True | 189 |
| Major_Sale_Period | aggregate demand-regime control | True | 123 |
| Weekend | weekly seasonality control | True | 297 |
| Month | calendar audit field, represented through yearly Fourier seasonality | False | verified |
| Quarter | calendar audit field, represented through yearly Fourier seasonality | False | verified |

`Holiday_Flag`, `Month`, and `Quarter` are verified audit fields but are excluded from the design matrix because their signal is represented by named holiday flags, demand-regime controls, weekend, and yearly Fourier seasonality.

## Model Specification

- Library: PyMC-Marketing `MMM`.
- Target: indexed revenue.
- Media: ten indexed spend channels.
- Carryover: geometric adstock with 14 daily lags.
- Saturation: logistic saturation.
- Controls: named holidays and sale periods, weekend, festival season, and major sale period.
- Seasonality: four yearly Fourier modes.
- Priors: conservative media, control, and Fourier priors to improve corrected-data posterior geometry.
- Sampling run: 4 chain(s), 1000 tuning draws and 1000 posterior draws per chain, `target_accept=0.98`.

## Diagnostics

- Maximum reported R-hat across core parameters: 1.008.
- Minimum bulk ESS across core parameters: 549.7.
- The completed stabilized artifacts report zero divergences. The old 54-divergence six-Fourier run is retained only as historical context in `MODEL_STABILITY_REPORT.md`.
- Posterior predictive quality is adequate for an indexed public case study, but budget moves should still be validated experimentally.
- Diagnostics are saved to `assets/charts/model_diagnostics_summary.csv`.
- Stability experiments are indexed in `assets/model_stability/stability_experiment_summary.csv`.

## Channel Contribution

| Rank | Channel | Contribution share | 90% interval | mROAS index |
| ---: | --- | ---: | --- | ---: |
| 1 | SMS | 56.6% | 41.2%-68.2% | 1.068 |
| 2 | Meta | 29.3% | 19.3%-38.6% | 0.618 |
| 3 | Programmatic | 7.6% | 0.4%-29.8% | 0.106 |
| 4 | Email | 3.7% | 0.7%-7.4% | 0.051 |
| 5 | OOH | 0.8% | 0.1%-2.2% | 0.010 |
| 6 | Taboola | 0.7% | 0.0%-2.1% | 0.010 |
| 7 | Influencer Marketing | 0.5% | 0.0%-1.4% | 0.003 |
| 8 | Connected TV | 0.4% | 0.0%-1.1% | 0.002 |
| 9 | Google | 0.3% | 0.0%-0.9% | 0.005 |
| 10 | Direct Buy | 0.1% | 0.0%-0.4% | 0.001 |

## Budget Allocation

The recommended mix keeps total 90-day indexed spend constant and uses bounded movement by channel.

| Channel | Current share | Recommended share | Relative change |
| --- | ---: | ---: | ---: |
| Meta | 2.7% | 3.3% | +25.0% |
| SMS | 3.0% | 3.7% | +25.0% |
| Programmatic | 6.1% | 6.6% | +7.3% |
| OOH | 6.8% | 6.6% | -2.1% |
| Taboola | 4.6% | 4.5% | -2.1% |
| Google | 6.7% | 6.6% | -2.1% |
| Direct Buy | 31.9% | 31.2% | -2.1% |
| Email | 5.2% | 5.1% | -2.1% |
| Connected TV | 18.9% | 18.5% | -2.1% |
| Influencer Marketing | 14.3% | 14.0% | -2.1% |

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
- `assets/charts/channel_spend_share.csv`
- `assets/charts/programmatic_contribution_investigation.csv`
- `assets/charts/prior_sensitivity_summary.csv`
