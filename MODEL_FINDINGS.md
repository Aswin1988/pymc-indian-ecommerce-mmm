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
- Seasonality: six yearly Fourier modes.
- Sampling run: 2 chain(s), 500 tuning draws and 300 posterior draws per chain, `target_accept=0.95`.

## Diagnostics

- Maximum reported R-hat across core parameters: 1.011.
- Minimum bulk ESS across core parameters: 360.4.
- The production run had zero divergences, but some parameters are near or above the strict 1.01 R-hat threshold; use the estimates as planning guidance and rerun with more chains/draws before making high-stakes budget commitments.
- Diagnostics are saved to `assets/charts/model_diagnostics_summary.csv`.

## Channel Contribution

| Rank | Channel | Contribution share | 90% interval | mROAS index |
| ---: | --- | ---: | --- | ---: |
| 1 | Programmatic | 84.7% | 75.8%-91.6% | 1.899 |
| 2 | Meta | 4.4% | 0.6%-10.5% | 0.087 |
| 3 | Email | 2.8% | 0.3%-6.3% | 0.035 |
| 4 | SMS | 2.8% | 0.3%-7.4% | 0.048 |
| 5 | OOH | 1.3% | 0.1%-3.5% | 0.015 |
| 6 | Connected TV | 1.3% | 0.1%-3.0% | 0.007 |
| 7 | Taboola | 0.8% | 0.1%-2.4% | 0.011 |
| 8 | Google | 0.8% | 0.0%-2.4% | 0.011 |
| 9 | Influencer Marketing | 0.7% | 0.1%-1.7% | 0.004 |
| 10 | Direct Buy | 0.4% | 0.0%-1.3% | 0.002 |

## Budget Allocation

The recommended mix keeps total 90-day indexed spend constant and uses bounded movement by channel.

| Channel | Current share | Recommended share | Relative change |
| --- | ---: | ---: | ---: |
| Meta | 2.8% | 3.5% | +25.0% |
| Programmatic | 1.5% | 1.9% | +25.0% |
| OOH | 7.1% | 7.0% | -1.1% |
| SMS | 3.1% | 3.1% | -1.1% |
| Taboola | 4.8% | 4.7% | -1.1% |
| Connected TV | 19.8% | 19.6% | -1.1% |
| Influencer Marketing | 15.0% | 14.8% | -1.1% |
| Direct Buy | 33.4% | 33.0% | -1.1% |
| Email | 5.5% | 5.4% | -1.1% |
| Google | 7.0% | 6.9% | -1.1% |

## Chart Inventory

- `assets/charts/07_channel_contribution_share.png`
- `assets/charts/08_channel_contribution_over_time.png`
- `assets/charts/09_adstock_decay.png`
- `assets/charts/10_saturation_curves.png`
- `assets/charts/11_posterior_predictive_check.png`
- `assets/charts/12_mroas_index.png`
- `assets/charts/13_budget_allocation.png`
