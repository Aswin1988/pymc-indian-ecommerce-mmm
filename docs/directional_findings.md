# Tru Baby Smile — directional findings

These findings are descriptive, not causal. They are useful for README-level insights and for framing the Bayesian MMM work.

## Period effects
- Average revenue index during festival season: 126.2
- Average revenue index during major sale periods: 130.7
- Average revenue index outside both: 121.5

## Top directional channel relationships with revenue
- Meta Ad: correlation 0.199
- SMS: correlation 0.183
- Email: correlation 0.083
- Programmatic Ads: correlation 0.049
- Taboola Ads: correlation 0.026

## Top directional channel relationships with delivered orders
- Meta Ad: correlation 0.176
- SMS: correlation 0.154
- Email: correlation 0.072
- Programmatic Ads: correlation 0.038
- Influencer Marketing: correlation 0.017

## First-pass recommendations
- Treat major sale periods and festival windows as distinct demand regimes, not ordinary days.
- Meta and SMS appear directionally stronger than most other channels in the corrected descriptive data.
- Programmatic no longer has the strongest descriptive relationship after correcting spend; evaluate it through MMM intervals and experiments rather than the prior erroneous signal.
- Do not make budget cuts or increases solely from these correlations; use Bayesian MMM to separate media effect from timing, baseline demand, and overlap.
- Keep RTO and conversion rate in the story. Growth without fulfillment quality is just expensive optimism.

## Why this is not final MMM
- Correlation is not incrementality.
- Media channels may be active at the same time and borrow credit from one another.
- Seasonality, promotions, and baseline demand still need a proper probabilistic model.
