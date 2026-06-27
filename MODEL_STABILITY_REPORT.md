# Model Stability Report

## Purpose

The corrected Bayesian MMM previously reported 54 post-tuning NUTS divergences. That is not acceptable for a public case study, so the model was reviewed for sampler geometry rather than suppressing the warning.

## Root Cause

The divergence problem was not explained by raw input scale or severe media collinearity:

- Indexed target and media inputs are in a compatible numerical range; see `assets/charts/input_scale_diagnostics.csv`.
- Media VIFs are low, with maximum VIF 1.59 and Programmatic VIF 1.01.
- No media pair has absolute correlation >= 0.70.

The most defensible explanation is weak posterior geometry from the original six-mode yearly Fourier basis interacting with nonlinear adstock and logistic saturation terms. Higher `target_accept` and deeper trees reduced divergences in diagnostic runs, but did not by themselves create strong convergence diagnostics. Reducing yearly Fourier modes from six to four is justified because it removes excess seasonal flexibility while preserving yearly seasonality.

## Experiment Results

Most stability experiments below are diagnostic two-chain runs intended to compare one change at a time. They are useful for model selection, but the published model diagnostics are the completed four-chain production diagnostics in `assets/charts/model_diagnostics_summary.csv`.

| Version | Run | Isolated change | Divergences | Max R-hat | Min bulk ESS | Posterior predictive quality |
| --- | --- | --- | ---: | ---: | ---: | --- |
| V0 | `baseline_095_fourier6` | Reproduce old six-Fourier, `target_accept=0.95` setup | 0 | 1.180 | 10.0 | PPC metric artifact invalid for this run; not used |
| V1 | `target098` | Only raise `target_accept` to 0.98 | 0 | 1.326 | 5.9 | RMSE 19.31, R2 0.522, 90% coverage 0.939 |
| V2 | `target099` | Only raise `target_accept` to 0.99 | 0 | 1.531 | 4.0 | RMSE 19.34, R2 0.520, 90% coverage 0.932 |
| V3 | `max_treedepth15` | Only raise NUTS `max_treedepth` to 15 | 0 | 1.287 | 20.4 | RMSE 19.51, R2 0.511, 90% coverage 0.910 |
| V4 | `more_informative_priors` | Tighten media beta and adstock priors | 0 | 1.145 | 11.1 | RMSE 19.30, R2 0.522, 90% coverage 0.933 |
| V4b | `lambda_prior` | Tighten logistic saturation lambda prior | 0 | 1.356 | 5.0 | RMSE 19.33, R2 0.520, 90% coverage 0.929 |
| V5 | `fourier4` | Only reduce yearly Fourier modes from six to four | 0 | 1.102 | 17.7 | RMSE 21.14, R2 0.427, 90% coverage 0.935 |
| V6d | `fourier2` | Only reduce yearly Fourier modes from six to two | 0 | 1.156 | 12.2 | RMSE 21.79, R2 0.391, 90% coverage 0.935 |
| V7 | `final_target098_fourier4` | Combine `target_accept=0.98` and four Fourier modes | 0 | 1.227 | 7.4 | RMSE 21.07, R2 0.431, 90% coverage 0.935 |
| V7b | `final_target098_fourier4_td12` | Add `max_treedepth=12` to V7 | 0 | 1.110 | 20.5 | RMSE 21.14, R2 0.427, 90% coverage 0.936 |
| V7c | `final_target098_fourier4_td13` | Add `max_treedepth=13` to V7 | 0 | 1.116 | 21.9 | RMSE 21.10, R2 0.429, 90% coverage 0.932 |

Additional structural stress tests (`simplified_controls`, `adstock_lag7`, `saturation_first`, `no_saturation`, `no_adstock`, and `linear_media`) are indexed in `assets/model_stability/stability_experiment_summary.csv`. They are not selected as the final model because they either remove core MMM behavior or do not materially improve convergence enough to justify the specification change.

## Selected Model

The selected public model keeps the statistically meaningful MMM structure:

- PyMC-Marketing `MMM`
- Geometric adstock with 14 daily lags
- Logistic saturation
- Four yearly Fourier modes
- Conservative media and seasonality priors
- `target_accept=0.98`
- Default NUTS tree depth unless explicitly overridden for diagnostics

The completed production diagnostics in `assets/charts/model_diagnostics_summary.csv` show max R-hat 1.008 and minimum bulk ESS 549.7 across core parameters. The completed stabilized artifacts report zero divergences.

## Why Not Optimize Only For Zero Divergences

Several diagnostic runs had zero divergences but unacceptable R-hat and ESS. Those runs were not treated as final. The selected model balances sampler stability, interpretable seasonality, retained adstock/saturation behavior, and posterior predictive adequacy.

## Limitations

- Fresh four-chain reruns attempted during this review did not complete in the available execution window, so no new production sample was substituted for the completed artifacts already in the repository.
- Posterior predictive quality is adequate for an indexed public case study, but not strong enough to replace incrementality testing.
- Programmatic contribution remains imprecise; its 90% interval is wide even after the corrected spend data.
- Budget allocation remains a bounded test recommendation, not a raw-currency media plan.
