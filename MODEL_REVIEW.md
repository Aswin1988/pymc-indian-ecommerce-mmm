# Model Review

## Verdict

**Reasonably stable for indexed planning ranges, with normal MMM caveats.**

Use the contribution estimates as directional diagnostics and planning ranges. The corrected Programmatic data removes the earlier dominance signal, and the stabilized artifacts eliminate the old NUTS divergence issue. Wide intervals and observational MMM limits still require validation before high-stakes reallocation.

The main sampler is configured for 4 chains, 1000 tuning draws, and 1000 posterior draws per chain with `target_accept=0.98` and four yearly Fourier modes. The completed stabilized artifacts report zero divergences; max R-hat across core production parameters is 1.008 and minimum bulk ESS is 549.7. All reviewed values remain indexed, normalized, or expressed as shares.

## Programmatic After Corrected Spend

Programmatic receives 7.6% of modeled media contribution while representing 8.1% of indexed media spend. The corrected data removes the previous extreme contribution-to-spend gap, but the posterior interval remains wide.

The investigation table in `assets/charts/programmatic_contribution_investigation.csv` shows the likely explanations:

| Check | Value | Risk signal | Interpretation |
| --- | ---: | --- | --- |
| contribution_share | 0.076 | low | Programmatic modeled contribution share after correcting indexed spend. |
| spend_share | 0.081 | low | Contribution share relative to corrected indexed spend share. |
| contribution_to_spend_share_ratio | 0.939 | low | A high ratio can indicate strong signal, attribution borrowing, or prior/model sensitivity. |
| revenue_correlation | 0.049 | moderate | Directional revenue correlation is much smaller than the posterior contribution share implies. |
| vif | 1.005 | low | VIF screens whether Programmatic can be linearly explained by other media channels. |
| active_day_share | 1.000 | low | Sparse activation can make nonlinear attribution less stable. |
| posterior_interval_width | 0.295 | high | Wide intervals mean the precise contribution level is uncertain. |
| overlap_with_Taboola | -0.052 | low | Same-day active overlap share: 99.3%. |
| overlap_with_SMS | 0.027 | low | Same-day active overlap share: 100.0%. |
| overlap_with_Google | -0.026 | low | Same-day active overlap share: 98.6%. |

## Multicollinearity And Overlap

- Maximum media VIF: 1.59.
- Programmatic VIF: 1.01.
- High-correlation media pairs at absolute correlation >= 0.70: 0.
- Moderate-correlation media pairs at absolute correlation 0.40-0.70: 1.
- Channels with VIF >= 10: none.
- Channels with VIF 5-10: none.

These diagnostics indicate whether attribution can be cleanly separated from overlapping media timing. Review:

- `assets/charts/media_correlation_matrix.csv`
- `assets/charts/pairwise_media_correlations.csv`
- `assets/charts/media_vif_analysis.csv`
- `assets/charts/14_media_correlation_matrix.png`
- `assets/charts/15_media_vif_analysis.png`

## Prior Sensitivity

Programmatic moved by up to 1.1% points across the alternate-prior stress tests.


| Scenario | Channel | Contribution share | Change vs baseline |
| --- | --- | ---: | ---: |
| skeptical_media_prior | SMS | 59.0% | +2.4% |
| skeptical_media_prior | Meta | 27.6% | -1.6% |
| skeptical_media_prior | Programmatic | 7.0% | -0.6% |
| weak_media_prior | SMS | 56.5% | -0.1% |
| weak_media_prior | Meta | 30.3% | +1.1% |
| weak_media_prior | Programmatic | 6.5% | -1.1% |


This is a stress test, not a replacement for experimental validation. Programmatic remains much lower than the old 84% result under both alternate priors, but the stress-test chains are intentionally lighter and should not be overread.

## Spend Share Vs Contribution Share

The spend and contribution comparison is the clearest business-facing sanity check. Programmatic now has a contribution share broadly aligned with corrected indexed spend share, unlike the prior run where it dominated contribution while carrying a small spend share.

Review:

- `assets/charts/channel_spend_share.csv`
- `assets/charts/16_channel_spend_share.png`
- `assets/charts/17_spend_vs_contribution_share.png`

## Trust Assessment

The current model is useful for learning where the Bayesian MMM is placing credit and for identifying which channels require validation. It is statistically more defensible than the old 54-divergence run, but it is not sufficient on its own to claim a precise Programmatic contribution of 7.6%; use the interval and validate material decisions.

Recommended next steps:

1. Validate Programmatic with a geo, audience-holdout, or platform lift test.
2. Compare against a holdout period and report out-of-sample error.
3. Refit with channel grouping or exclusions if future data introduces stronger overlap.
4. Treat budget recommendations as bounded tests, not final allocations.
