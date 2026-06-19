# Model Changelog

## Correction

The Programmatic spend values in the source workbook were corrected, then `data/tru_baby_smile_public_indexed.csv` was rebuilt from `data/corrected_source.xlsx`. The raw workbook remains private and is ignored by Git; this changelog reports only indexed values, shares, and model outputs.

## Data Impact

| Metric | Previous indexed data | Corrected indexed data | Change |
| --- | ---: | ---: | ---: |
| Programmatic total spend index | 60,330.1 | 118,936.0 | +97.1% |
| Programmatic spend share | 4.3% | 8.1% | +3.8 pp |
| Programmatic revenue correlation | 0.350 | 0.049 | -0.301 |

## Model Impact

The correction materially changes the attribution story. The prior run assigned most modeled contribution to Programmatic. The corrected run shifts contribution toward SMS and Meta, while Programmatic becomes a smaller and uncertain contributor.

- Previous top contributors: Programmatic (84.4%), Meta (4.7%), Email (2.8%).
- Corrected top contributors: SMS (56.6%), Meta (29.3%), Programmatic (7.6%).
- Corrected Programmatic contribution interval: 0.4%-29.8%.
- Corrected main sampler reported 54 divergences after tuning, so contribution intervals should be treated as directional until sampler geometry is improved and external validation is available.

| Channel | Previous contribution | Corrected contribution | Change | Previous mROAS index | Corrected mROAS index |
| --- | ---: | ---: | ---: | ---: | ---: |
| Programmatic | 84.4% | 7.6% | -76.8 pp | 1.883 | 0.106 |
| SMS | 2.8% | 56.6% | +53.8 pp | 0.049 | 1.068 |
| Meta | 4.7% | 29.3% | +24.6 pp | 0.093 | 0.618 |
| Email | 2.8% | 3.7% | +0.9 pp | 0.036 | 0.051 |
| Direct Buy | 0.5% | 0.1% | -0.3 pp | 0.002 | 0.001 |
| Connected TV | 1.2% | 0.4% | -0.8 pp | 0.006 | 0.002 |

## Budget Recommendation Impact

The bounded 90-day allocation recommendation no longer pushes Programmatic as the primary opportunity. Meta and SMS now receive the strongest positive bounded moves, while Programmatic receives a smaller increase.

| Channel | Previous recommended share | Corrected recommended share | Change | Previous relative move | Corrected relative move |
| --- | ---: | ---: | ---: | ---: | ---: |
| Programmatic | 1.9% | 6.6% | +4.6 pp | +25.0% | +7.3% |
| SMS | 3.1% | 3.7% | +0.6 pp | -1.1% | +25.0% |
| Meta | 3.5% | 3.3% | -0.2 pp | +25.0% | +25.0% |
| Direct Buy | 33.0% | 31.2% | -1.8 pp | -1.1% | -2.1% |
| Connected TV | 19.6% | 18.5% | -1.1 pp | -1.1% | -2.1% |
| Influencer Marketing | 14.8% | 14.0% | -0.8 pp | -1.1% | -2.1% |

## Interpretation

The old Programmatic estimate was not trustworthy because it was driven by incorrect spend input. After correction, Programmatic spend share rises from 4.3% to 8.1%, while its modeled contribution share falls from 84.4% to 7.6%. This removes the implausible contribution-to-spend gap and changes the recommended testing priorities toward SMS and Meta.

The corrected model is better aligned with the corrected data, but it is not final decision-grade because the main sampler reported divergences and Programmatic's posterior interval remains wide. Treat the corrected results as planning ranges and validate material budget moves with lift, geo, or holdout tests.
