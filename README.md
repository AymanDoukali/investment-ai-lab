# investment-ai-lab

A small, careful research lab for **cross-sectional stock ranking**: every day, rank the stocks of the S&P 500 by how they will perform *relative to each other* over the next few days. No price is ever predicted.

The goal is not to show a winning strategy. It is to build a test bench where a positive result can be trusted, and to report what that bench says.

**What it says so far: no tested model or strategy shows a net-of-cost gain distinguishable from zero, and no learned model significantly beats two naive baselines.** Details below.

This is a research and learning project, not investment advice.

## Contents

- [The problem](#the-problem)
- [Method](#method)
- [Results](#results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Reproducing the real runs](#reproducing-the-real-runs)
- [Data sources](#data-sources)

## The problem

| Item | Choice |
|---|---|
| Universe | S&P 500, point-in-time membership, 2010-01-04 to 2026-10-23 |
| Signal time | Close of day *t* |
| Entry | Close of day *t+1* (same convention as Qlib's default label) |
| Target | Daily rank of the return from *t+1* to *t+1+h*, with *h* = 5 sessions (1 and 20 also tested) |
| Metrics | Daily IC and RankIC (Pearson / Spearman correlation between score and future return), ICIR, Newey-West *t* |
| Baselines | Zero signal, 12-month momentum, 1-week reversal |
| Portfolio | Long-only, top 10 % of scores, staggered sub-portfolios, net of transaction costs |

## Method

The main effort went into avoiding the usual ways a backtest lies.

**Point-in-time universe.** Each date uses the index members of that date, not today's list. Tickers are not identifiers (renames, reuse), so a hand-checked alias table ([config/ticker_aliases.csv](config/ticker_aliases.csv)) maps them to the symbol under which prices are available, and one duplicate listing in the membership source is merged.

**Survivorship bias is measured, not hidden.** Free price data misses many delisted stocks: **16.3 % of member-days have no price** (31.9 % in 2010, 4.2 % in 2024). They stay visible in the reports.

**No look-ahead.** All features use data up to day *t* only, and are turned into daily ranks. Each feature is audited by recomputing it on truncated data and comparing.

**Walk-forward validation.** Yearly folds with an expanding training window, 12 test years (2014 to 2025). A training row is kept only if its target was fully known before the first test day (purge).

**Locked period.** Everything from 2025-10-24 onward is reserved for a single final evaluation. It has never been read.

**Criteria fixed before the runs.** A model "stands out" only if the Newey-West *t* of its daily RankIC difference against each naive baseline is at least 2.8 (a rough correction for about ten comparisons). Hyperparameters are set in advance in [config/default.toml](config/default.toml), and every stochastic model is trained with 5 seeds (the average is reported, never the best seed).

**Costs in every backtest.** 2 basis points per trade as the base case, with 10 and 20 shown next to it.

### What was built, step by step

1. Price download, schema validation and quality checks.
2. Point-in-time S&P 500 universe, ticker aliases, survivorship measurement.
3. Target and feature panel.
4. Walk-forward splits, purge, locked period, IC metrics.
5. Naive baselines.
6. LightGBM baseline on three feature sets: `base3` (3 variables), `prix12` (12 price and volume variables), `alpha158` (157 variables, Qlib's Alpha158 without VWAP).
7. Other model families: ridge, ExtraTrees, CatBoost, LightGBM LambdaRank, MLP, and their ensemble. All trained models are tracked with MLflow.
8. Cost-aware backtest, then ways to cut turnover (score smoothing, holding buffer, longer holding periods).
9. Selective trading: trade only when models agree, or only the most extreme scores.
10. Other target horizons (1 and 20 days).
11. New information: size/liquidity, beta and idiosyncratic risk, then the VIX (the market's expected volatility).

## Results

Mean daily RankIC over the 12 test years, development period only, 5-day target unless stated.

| Experiment | Outcome |
|---|---|
| Naive baselines | Momentum 0.010, reversal 0.012. Momentum changes sign from year to year. |
| LightGBM, 3 to 157 variables | 0.006 to 0.011. More variables add nothing measurable. |
| Five other model families and an ensemble | 0.006 to 0.010. None stands out; they all rise and fall in the same years. |
| Backtest, top 10 %, 2 bp | Excess over the equal-weighted universe of +0.05 to +2.8 % a year, *t* between 0.02 and 1.05. Negative for every series at 10 bp. |
| Turnover control (smoothing, buffer) | The buffer cuts turnover without destroying the signal; smoothing destroys signal. Nothing significant. |
| Holding 10 or 20 days | Break-even cost rises to about 11 bp (median, 20 days with buffer); net excess stays indistinguishable from zero. |
| Trade only when models agree | Right direction, not significant (*t* 1.16). |
| Trade only extreme scores | Right direction, not significant (*t* 1.68). |
| 20-day target | LightGBM 0.003, worse than the 5-day model scored on the same returns (0.008). |
| 1-day target | LightGBM 0.010, ridge 0.012, but plain momentum reaches 0.014. |
| Adding size, beta, idiosyncratic risk | LightGBM 0.0096 against 0.0082 without them (difference *t* 0.64). No real gain. |
| Adding the VIX | LightGBM 0.0105 against 0.0082 without it (difference *t* 0.60). No real gain. |

**Reading.** RankIC stays between about 0.006 and 0.014 in almost every setup, whatever the model. A change of model, feature count or horizon did not help, which points to the information in daily price data as the likely limit. That is a hypothesis: new kinds of information (fundamentals, news) have not been tested yet.

## Limitations

- **Survivorship bias remains.** Stocks without prices are never in the universe, so absolute returns of both the portfolios and the benchmark are inflated.
- **No out-of-sample evidence.** All numbers come from the development period; the locked period is untouched.
- **Many comparisons on the same 12 years.** Isolated good numbers are compatible with luck.
- **Folds are not independent** (training windows overlap).
- **Costs are simplified:** no market impact, no borrow fees, long-only.
- **Narrow scope:** US large caps and price-based information (plus the VIX). No fundamentals, news, Transformer or graph models yet.

## Repository layout

```
config/          all parameters (default.toml) and the ticker alias table
src/ialab/
  data/          price download, schema, quality checks
  universe/      index membership, aliases, coverage, cap weights
  features/      target panel, feature sets, VIX
  validation/    walk-forward splits, IC and Newey-West metrics
  baselines/     naive reference scores
  models/        LightGBM and model variants
  backtest/      scores, portfolios, costs
  tracking.py    MLflow persistence
notebooks/       one notebook per step, no business logic inside
tests/           leakage, date alignment, target, splits, IC, backtest
```

| Notebook | Topic |
|---|---|
| `01_prix` | Prices and quality checks |
| `02_univers` | Point-in-time index membership |
| `03_couverture_prix` | Price coverage and survivorship bias |
| `04_cible_et_variables` | Target and features |
| `05_validation` | Walk-forward, purge, locked period |
| `06_references` | Naive baselines |
| `07_socle_lightgbm` | LightGBM baseline |
| `08_variantes_socle` | Other model families |
| `09_backtest` | Backtest net of costs |
| `10_controle_rotation` | Turnover control |
| `11_detention_longue` | Longer holding periods |
| `12_accord_entre_modeles` | Agreement between models |
| `13_extremite_du_score` | Extreme scores |
| `14_cible_20_jours` | 20-day target |
| `15_cible_1_jour` | 1-day target |
| `16_prix12_contexte` | Size, beta, idiosyncratic risk |
| `17_vix` | VIX |

**Language.** Notebooks, code comments and error messages are in **French**; identifiers and commit messages are in English. Comments mentioning `D9`, `D22`, etc. or a `docs/` folder refer to private working notes that are not part of this repository.

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 (uv installs it if needed). Versions are locked in `uv.lock`.

```bash
git clone https://github.com/AymanDoukali/investment-ai-lab.git
cd investment-ai-lab
uv sync
uv run pytest
```

Notebooks start with a parameter cell where `MODE = "fixture"`. In that mode they run offline on a small sample stored in `tests/fixtures/`, to check that the code works. **Fixture numbers are not research results.** Open them in VS Code or Jupyter with the project's `.venv` kernel.

Notebooks are committed without outputs. To keep it that way when contributing, register the filter once:

```bash
uv run nbstripout --install
```

## Reproducing the real runs

These steps use the network and take a while (training alone is tens of minutes on 8 threads). Downloaded data goes to `data/` and is not versioned.

```bash
uv run python -m ialab.universe.sources        # index membership files
uv run python -m ialab.data.universe_prices    # daily prices, one ticker at a time
uv run python -m ialab.features.panel          # target panel
uv run python -m ialab.features.sets           # feature sets
uv run python -m ialab.models.lgbm --threads 4
uv run python -m ialab.models.zoo --threads 4

# VIX experiment
uv run python -m ialab.features.vix download
uv run python -m ialab.features.vix build
uv run python -m ialab.models.lgbm --threads 4 --sets prix12vix --tunings fixed
```

Then set `MODE = "reel"` in a notebook.

Expect small differences from the numbers above: upstream membership files and Yahoo prices change over time (each download records its date or source commit). The market-cap-weighted part of notebook 03 needs a yearly index-weight dataset that is not distributed here.

## Data sources

| Data | Source |
|---|---|
| S&P 500 membership | [fja05680/sp500](https://github.com/fja05680/sp500), cross-checked with [unliftedq/index-constitution](https://github.com/unliftedq/index-constitution) |
| Daily prices and volumes | Yahoo Finance through [yfinance](https://github.com/ranaroussi/yfinance) |
| VIX | [FRED series VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) (source: CBOE) |

The small samples in `tests/fixtures/` are extracts of real data, included only so the tests can run. They remain subject to their providers' terms.
