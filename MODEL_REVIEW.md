# Model Review

## Verdict

**Not yet trustworthy as a final budget-allocation estimate.**

Use the contribution estimates as directional diagnostics only. Do not treat the 84.4% Programmatic share as decision-grade until it is stable under stronger validation, especially geo/lift tests or a holdout design.

The main sampler is configured for 4 chains, 1000 tuning draws, and 1000 posterior draws per chain. All reviewed values remain indexed, normalized, or expressed as shares.

## Why Programmatic Receives High Contribution

Programmatic receives 84.4% of modeled media contribution while representing 4.3% of indexed media spend. That gap is the central risk signal: the model is assigning a very high response per indexed spend unit to one channel.

The investigation table in `assets/charts/programmatic_contribution_investigation.csv` shows the likely explanations:

| Check | Value | Risk signal | Interpretation |
| --- | ---: | --- | --- |
| contribution_share | 0.844 | high | Programmatic receives most modeled media contribution. |
| spend_share | 0.043 | high | Contribution share is large relative to its indexed spend share. |
| contribution_to_spend_share_ratio | 19.790 | high | A high ratio can indicate strong signal, attribution borrowing, or prior/model sensitivity. |
| revenue_correlation | 0.350 | moderate | Directional revenue correlation is much smaller than the posterior contribution share implies. |
| vif | 1.553 | low | VIF screens whether Programmatic can be linearly explained by other media channels. |
| active_day_share | 1.000 | low | Sparse activation can make nonlinear attribution less stable. |
| posterior_interval_width | 0.154 | moderate | Wide intervals mean the precise contribution level is uncertain. |
| overlap_with_Direct Buy | -0.544 | moderate | Same-day active overlap share: 100.0%. |
| overlap_with_Google | -0.454 | moderate | Same-day active overlap share: 98.6%. |
| overlap_with_SMS | 0.269 | low | Same-day active overlap share: 100.0%. |

## Multicollinearity And Overlap

- Maximum media VIF: 1.80.
- Programmatic VIF: 1.55.
- High-correlation media pairs at absolute correlation >= 0.70: 0.
- Moderate-correlation media pairs at absolute correlation 0.40-0.70: 3.
- Channels with VIF >= 10: none.
- Channels with VIF 5-10: none.

These diagnostics do not prove Programmatic is wrong, but they indicate whether attribution can be cleanly separated from overlapping media timing. Review:

- `assets/charts/media_correlation_matrix.csv`
- `assets/charts/pairwise_media_correlations.csv`
- `assets/charts/media_vif_analysis.csv`
- `assets/charts/14_media_correlation_matrix.png`
- `assets/charts/15_media_vif_analysis.png`

## Prior Sensitivity

Programmatic moved by up to 2.7% points across the alternate-prior stress tests.


| Scenario | Channel | Contribution share | Change vs baseline |
| --- | --- | ---: | ---: |
| skeptical_media_prior | Programmatic | 84.7% | +0.3% |
| skeptical_media_prior | Meta | 4.4% | -0.3% |
| skeptical_media_prior | SMS | 2.8% | +0.0% |
| weak_media_prior | Programmatic | 81.7% | -2.7% |
| weak_media_prior | Meta | 6.2% | +1.5% |
| weak_media_prior | SMS | 3.2% | +0.4% |


This is a stress test, not a replacement for experimental validation. If Programmatic remains dominant under skeptical media priors, that supports but does not prove the estimate. If it shifts materially, the result is prior-sensitive and should not be used as a precise contribution claim.

## Spend Share Vs Contribution Share

The spend and contribution comparison is the clearest business-facing sanity check. Programmatic has a small indexed spend share and a dominant modeled contribution share, so the estimate needs external validation before budget decisions.

Review:

- `assets/charts/channel_spend_share.csv`
- `assets/charts/16_channel_spend_share.png`
- `assets/charts/17_spend_vs_contribution_share.png`

## Trust Assessment

The current model is useful for learning where the Bayesian MMM is placing credit and for identifying which channels require validation. It is not sufficient on its own to claim that Programmatic truly caused roughly 84.4% of media-driven revenue.

Recommended next steps:

1. Validate Programmatic with a geo, audience-holdout, or platform lift test.
2. Refit with channel grouping or exclusions for overlapping media bursts.
3. Compare against a holdout period and report out-of-sample error.
4. Treat budget recommendations as bounded tests, not final allocations.
