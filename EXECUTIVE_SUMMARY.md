# Executive Summary

This case study converts an anonymized Indian ecommerce marketing dataset into a Bayesian media mix model using PyMC-Marketing. All revenue and spend values remain indexed; the repository does not expose raw business values.

## Business Readout

- The model uses 1,037 daily observations from 2023-04-01 to 2026-01-31.
- The MMM includes 10 paid media channels, named Indian holiday and sale flags, weekend effects, festival and sale-period controls, and yearly Fourier seasonality.
- The largest modeled media contribution shares are: SMS (56.6%), Meta (29.3%), Programmatic (7.6%).
- The strongest mROAS-index channels are: SMS (1.068), Meta (0.618), Programmatic (0.106).
- The budget recommendation is a bounded 90-day indexed reallocation, not a raw-currency media plan.

## Recommended Action

Increase indexed allocation toward Meta, SMS, Programmatic and fund that movement with small proportional reductions across the rest of the mix while preserving always-on coverage and festival readiness. Treat this as a testable planning prior, then validate with geo, incrementality, or lift experiments where possible.

## Confidentiality

The public artifact reports contribution shares, indexed mROAS, and relative allocation changes only. It intentionally excludes raw revenue, raw spend, customer volume, platform account details, and exact commercial economics.
