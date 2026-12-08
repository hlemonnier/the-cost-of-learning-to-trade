<p align="center">
  <img src="docs/assets/research-banner.svg" alt="The Cost of Learning to Trade — Bayesian inference, execution feedback and sequential control" width="100%">
</p>

<h1 align="center">The Cost of Learning to Trade</h1>

<p align="center">
  <strong>When is execution feedback worth paying for?</strong><br>
  A reproducible study of market making, hidden execution regimes, and the economic value of information.
</p>

<p align="center">
  <a href="https://github.com/hlemonnier/the-cost-of-learning-to-trade/actions/workflows/reproduce.yml"><img src="https://github.com/hlemonnier/the-cost-of-learning-to-trade/actions/workflows/reproduce.yml/badge.svg" alt="End-to-end reproduction"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2f8c87" alt="MIT license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-355c7d" alt="Python 3.12 or later"></a>
</p>

<p align="center">
  <a href="report/MAIN_REPORT.md">Research report</a> ·
  <a href="docs/model_spec.md">Model specification</a> ·
  <a href="REPRODUCING.md">Reproduce the study</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

## Overview

A passive quote changes inventory and reveals information about adverse selection in the order flow. Quoting can therefore carry continuation value even when its immediate expected spread net of adverse selection is negative, whereas abstaining protects the ledger at the cost of censoring execution feedback.

This repository studies that trade-off through:

- **Finite-sample information lower bounds (`src/trade_learning/theory.py`).** Non-asymptotic KL and expected-regret bounds quantifying the economic cost of identifying a hidden execution regime from selected fill feedback.
- **Exact Bayesian filtering and Bellman control (`src/trade_learning/filtering.py`, `control.py`, `policies.py`).** Action-dependent selected-feedback HMM filtering, finite-horizon dynamic programming, matched no-information-value ablations, and mechanism interventions separating forecasting, current inference, inventory continuation, and future-feedback valuation.
- **Reproducible evaluation and verification (`verification/`, `tests/`).** Strict public/private observation isolation, exact pathwise PnL reconciliation, paired exogenous streams, pilot-level uncertainty quantification, and automated CI checks.

```mermaid
flowchart LR
    B["Belief about regime"] --> A["Choose admissible action"]
    A --> L["Cash and inventory ledger"]
    A --> O["Selected execution feedback"]
    O --> U["Bayesian HMM update"]
    U --> B
    L --> A
```

## Headline Synthetic Benchmark Results

Paired differences in inventory-penalised objective per 300-period episode across 9,000 nominal paired episodes (90 independent 100-episode pilots across the $3 \times 3$ nominal grid):

| Comparison | Paired mean | 95% CI | One-sided 95% lower bound |
|---|---:|---:|---:|
| Active planning − matched `noinfo` (nominal uniform mixture) | +1.39256 | [1.29534, 1.48978] | +1.31163 |

<p align="center">
  <img src="outputs/figures/nominal.png" alt="Nominal policy performance with uncertainty intervals" width="90%">
</p>

See [report/MAIN_REPORT.md](report/MAIN_REPORT.md) for the full analysis, matched mechanism interventions, and misspecification stress diagnostics.

## Quickstart

```bash
git clone https://github.com/hlemonnier/the-cost-of-learning-to-trade.git
cd the-cost-of-learning-to-trade
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
ruff check src tests verification report
python -m pytest -q tests/
python verification/verify_pipeline.py --out outputs/reproduction/pipeline
```

`verify_pipeline.py` runs two independent cold-cache smoke subprocesses, checks exact equality across all 672 episode records, validates accounting, admissibility, policy coverage, and posterior resets, and writes `outputs/reproduction/pipeline/verification.json`.

See [REPRODUCING.md](REPRODUCING.md) for pinned dependencies, standalone verification scripts, full campaigns, and LaTeX builds.

## Repository Layout

| Path | Contents |
|---|---|
| [docs/model_spec.md](docs/model_spec.md) | Mathematical specification of market dynamics, observation boundary, and evaluation design |
| [src/trade_learning/](src/trade_learning/) | Core package: model, simulator, Bayesian filter, Bellman solver, policies, theory, statistics |
| [configs/](configs/) | Experiment protocol and mechanism-study JSON configurations |
| [tests/](tests/) | Automated invariant and repository-hygiene test suite |
| [verification/](verification/) | Standalone end-to-end verification, mechanism study, and resource profiling scripts |
| [report/](report/) | Report Markdown, LaTeX sources, mathematical appendix, and table/figure builders |
| [outputs/](outputs/) | Compact summary tables, figures, and theory constants |

## License and Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
