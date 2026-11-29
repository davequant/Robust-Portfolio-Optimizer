[![FoliOpt: a forecast-aware robust optimizer for 168 US stocks](docs/images/foliopt-banner.png)](https://foliopt.streamlit.app/)

# Robust Portfolio Optimizer (FoliOpt)

A forecast-aware robust optimizer for the 168 US stocks of the Portfolio
Engine. Allocation rules, from 1/N to distributionally robust CVaR, race each
other on the same stocks, dates and costs, together with the Portfolio Engine's
own **Rulebook v2** and its four drivers. Each optimizer rule runs twice: once
on historical estimates and once on forward-looking inputs built by the sibling
projects. Those are VolFore's VIX model for market risk, CurveCast's Treasury
forecasts, and PairTrade's pairs sleeve. A forecast is trusted only as far as
its own out-of-sample record allows. Every strategy is then traded day by day
under the Portfolio Engine's **four account profiles** (Conservative, Retail
Baseline, Aggressive, Hedge-Fund Level): share of capital invested, leverage,
order caps, slippage, fees, whole shares, margin interest and forced sales.

**Live app: [foliopt.streamlit.app](https://foliopt.streamlit.app/)**
([tour below](#app-tour))

> **Backtested results are not a guarantee of future performance.** Everything
> below is a research study on historical daily closes, not a record of real
> trades. The 168 stocks were chosen in 2026, so every strategy that holds
> them looks better than it could have in real time. Read the
> [limitations](#limitations) before relying on any number.

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Results](#results)
- [App tour](#app-tour)
- [Deploy the app on Streamlit Community Cloud](#deploy-the-app-on-streamlit-community-cloud)
- [Method](#method)
- [Rulebook v2](#rulebook-v2)
- [The account profiles](#the-account-profiles)
- [Data](#data)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)

## What it does

Most portfolio optimizer repositories solve one textbook problem, such as
mean-variance, Black-Litterman or HRP, on in-sample data. They report the
result without costs, without a benchmark test and without a holdout. This
project asks narrower questions and holds the answers to account:

1. **Does feeding an optimizer forecasts beat feeding it history?** Each rule
   runs on historical estimates (Ledoit-Wolf covariance, trailing means) and on
   forecast inputs. Those are a VIX-HAR market variance forecast, pooled-HAR
   stock risk in a single-index covariance, and return views scaled by their
   earned credibility.
2. **Does any of it beat 1/N, and does the rulebook?** Every result is tested
   against equal weighting (in the stock book) or naive risk targeting (for the
   full portfolio). The tests use a stationary block bootstrap, the deflated
   Sharpe ratio and the probability of backtest overfitting. Rulebook v2 enters
   the same race as a five-slot book, alone and with its picks sized by the
   optimizer.
3. **What does it mean for a real account?** Each strategy is traded through a
   daily account engine under the four profiles, on each day's real prices and
   dollar volumes, with leverage from none to 3x.

The edge on offer is **earned credibility**: each forecast's weight comes from
the slope of realised outcomes on its own past forecasts, recomputed every
month with data available at the time. When a forecaster stops working, the
optimizer falls back to the equilibrium prior instead of trusting it blindly.

## Quick start

You need Python 3.11 or newer and git.

```bash
git clone https://github.com/davequant/Robust-Portfolio-Optimizer.git
cd Robust-Portfolio-Optimizer
make all        # creates .venv, installs, downloads data, runs the study (about 10 minutes)
make app        # opens the Streamlit app at http://localhost:8501
```

Other targets: `make report` (rebuild `reports/RESULTS.md`), `make web` (static
results page at http://localhost:8000), `make notebook` (re-run the
walkthrough), `make test`, `make lint`. On Windows without `make`, run the same
steps by hand:

```bash
python -m venv .venv
.venv\Scripts\pip install -e ".[dev,app]"
.venv\Scripts\rpo download
.venv\Scripts\rpo study
.venv\Scripts\rpo app
```

The walkthrough notebook is
[notebooks/research_walkthrough.ipynb](notebooks/research_walkthrough.ipynb).

## Results

Monthly walk-forward, 286 rebalances from January 2003 to October 2026, traded
at the next close. Settings were fixed in `configs/default.toml` before the
first run. 2019 onward is a holdout that was never used to choose anything.
All figures are after costs. The full tables are in
[reports/RESULTS.md](reports/RESULTS.md).

**The FoliOpt portfolio** (stock book, Treasuries, pairs sleeve and cash at a
10% volatility target)

| Portfolio | Return / yr | Volatility | Sharpe | Worst drawdown | Holdout Sharpe |
|---|---|---|---|---|---|
| Forecast-aware (flagship) | 13.0% | 10.8% | 1.02 | -23.6% | 1.02 |
| Same optimizer, historical inputs | 10.3% | 9.6% | 0.88 | -19.1% | 1.12 |
| Naive risk targeting (1/N + inverse-vol) | 9.1% | 7.0% | 1.03 | -20.3% | 0.64 |
| 60/40 (1/N stocks + IEF) | 16.7% | 13.8% | 1.06 | -31.1% | 1.07 |
| S&P 500 (SPY) | 11.4% | 18.5% | 0.58 | -55.2% | 0.73 |

**Accounts** (no leverage, from February 2003, after every account cost)

| Strategy | Conservative ($100k) | Retail Baseline ($100k) | Aggressive ($100k) | Hedge-Fund Level ($100M) |
|---|---|---|---|---|
| FoliOpt portfolio | $256k (4.0% / yr) | $453k (6.6%) | $1.24M (11.2%) | $1.80B (12.9%) |
| Robust stock book | $458k (6.6%) | $1.47M (12.0%) | $9.44M (21.1%) | $14.3B (23.2%) |
| Rulebook v2 | $405k (6.1%) | $1.08M (10.5%) | $4.45M (17.3%) | $6.50B (19.2%) |
| Rulebook + optimizer | $315k (4.9%) | $696k (8.5%) | $1.88M (13.1%) | $3.46B (16.1%) |
| S&P 500 (SPY) | $272k (4.3%) | $477k (6.8%) | $1.29M (11.3%) | $1.30B (11.4%) |

What the numbers say:

- **Forecasts beat history, but not convincingly.** Over the full period the
  forecast-aware portfolio earns +0.14 more Sharpe than the same optimizer on
  historical inputs (p = 0.30). In the 2019+ holdout it is 0.09 behind.
- **Nothing beats simple risk targeting over the full period** (difference
  0.00). In the holdout both optimized versions are ahead of it (+0.39 and
  +0.48), which credits the optimized sleeve mix more than the forecasts.
- **Similar Sharpe to 60/40, with shallower drawdowns** (-23.6% against
  -31.1% on the same stocks).
- **Rulebook v2 holds up on prices.** Without a capital limit its rules took
  1,958 trades since 2003 with a profit factor of 2.88 (3.52 before 2019,
  which the rulebook was not written on, and 2.44 since). S1 panic reclaims
  and S4 new highs carry it; biotech trades are the weakest (1.66). As a
  five-slot book it earns a net Sharpe of 0.90 against 0.98 for 1/N (p =
  0.49), with a shallower worst drawdown (-41% against -54%).
- **Sizing the rulebook's picks with the optimizer** keeps the Sharpe (1.00)
  at 13.8% volatility instead of 20.0% and cuts the worst drawdown to -34%.
- **Inside the stock book no rule beats 1/N significantly.** Minimum variance
  on forecast inputs comes closest (Sharpe 1.08 against 0.98, p = 0.39).
- **Leverage matters as it should.** Retail Baseline with the rulebook grows
  $100k to $1.08M unlevered, $7.40M at 2x and $14.7M at 3x, while the worst
  drawdown deepens from -23% to -40% and -52%. Aggressive at 3x hits forced
  sales on the fully invested books (12 on 1/N and on the robust book).
- **Overfitting checks:** the probability of backtest overfitting is 27%
  across the 20 stock-book variants, and 81% across the 12 versions of the
  FoliOpt portfolio (its three variants and the attribution steps): picking
  the best-looking version in-sample does not pay out of sample.

## App tour

The app's home page is the results page. A second page, **Dashboard**, holds
today's allocation, an Allocation Lab and the account simulator.

**Results: verdict and the four account profiles**
![Results page](docs/images/app-1-results.png)

**Account growth over time in dollars, per profile, leverage and start year**
![Account growth](docs/images/app-2-growth.png)

**Forecast inputs against historical inputs, and against naive risk targeting**
![Forecast vs history](docs/images/app-3-forecast-vs-history.png)

**The stock-book race against 1/N, with Rulebook v2**
![Stock-book race](docs/images/app-4-stock-race.png)

**Rulebook v2: driver states and the trade record**
![Rulebook v2](docs/images/app-5-rulebook.png)

**Account simulator in the browser: your capital, share invested and leverage**
![Simulator on the results page](docs/images/app-6-simulator.png)

**Dashboard: today's allocation and the rulebook's open positions**
![Today's allocation](docs/images/app-7-todays-allocation.png)

**Dashboard: Allocation Lab (any tickers, any rule, live prices)**
![Allocation Lab](docs/images/app-8-allocation-lab.png)

**Dashboard: account simulator on the daily engine**
![Account simulator](docs/images/app-9-account-simulator.png)

## Deploy the app on Streamlit Community Cloud

The repository already has everything the app needs: `streamlit_app.py`,
`requirements.txt`, the dark theme in `.streamlit/config.toml`, and the saved
study in `reports/`. The free plan allows one private app, so make the
repository public first (**Settings → General → Danger Zone → Change
visibility**).

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `davequant/Robust-Portfolio-Optimizer`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
   - **App URL:** `foliopt`
4. Open **Advanced settings** and choose a Python version: 3.11 to 3.14 all
   work (CI tests 3.11 and 3.14). No secrets are needed.
5. Click **Deploy**. The first build takes about five minutes.

If you pick a different app URL, update the two links at the top of this
README.

## Method

**Universe.** The 168 stocks of the Portfolio Engine, in six groups: AI server
spending, Bitcoin, AI power demand, Flash-memory prices, Biotech and Other
([configs/universe_stocks.csv](configs/universe_stocks.csv)). A stock joins the
investable set once it has two years of prices: 75 names at the first
rebalance in 2003 and 166 at the latest (SNDK joins in 2027). APLS has no Yahoo
data and is left out.

**Risk.** Next month's market variance is a HAR forecast of log VIX. That is
the model that won in VolFore. It is scaled by the trailing ratio of realised
to implied variance, because implied volatility carries a risk premium. Each
stock's idiosyncratic variance comes from a pooled HAR on log realised
variance, refitted only on targets that had fully realised. The covariance is a
single-index model (betas shrunk toward one) with residual correlations shrunk
halfway to zero.

**Returns.** The prior is the equilibrium return implied by equal weights.
Views are 12-1 momentum for stocks, CurveCast's 7-year forecast combination for
Treasuries (IEF), and a trailing mean for PairTrade's ETF Kalman sleeve. Each
view enters as `prior + b × (forecast − prior)`. Here `b` is the
Mincer-Zarnowitz or Fama-MacBeth slope of outcomes on past forecasts, clipped
to [0, 1]. The robust version uses the lower end of its confidence band.

**Stock book.** Nine rules: 1/N, inverse volatility, minimum variance, risk
parity (ERC), hierarchical risk parity, mean-variance, Black-Litterman, robust
mean-variance with an ellipsoidal uncertainty set, and Wasserstein
distributionally robust CVaR. All are long-only with a 3% cap per stock and
5 bp per side. The convex rules also charge that cost in their objective. The
flagship book (robust mean-variance on forecast inputs) was declared before
any run.

**Portfolio.** The flagship book plus IEF, the pairs sleeve at 4x its committed
capital, and cash. The mix is solved as a second-order cone program at a 10%
volatility target, with sleeve caps, no leverage, turnover cost and a drawdown
brake that halves risk while the portfolio is more than 15% below its peak.

**Accounts.** `src/rpo/account.py` trades a strategy's target weights day by
day under an account profile. It applies each day's return, pays the T-bill
rate on cash and 8% a year on borrowing, checks the 25% maintenance margin at
every close, and on rebalance days places orders capped by the profile's
dollar ticket and its share of that day's dollar volume (the lower of the day
and its 20-day average), in whole shares, with slippage and a $1 fee. What does
not fit stays in cash until the next rebalance.

**Testing.** Sharpe differences use a stationary block bootstrap with 21-day
blocks. The deflated Sharpe ratio deflates active returns across every
variant. The probability of backtest overfitting uses CSCV with 16 blocks.
Unit tests check that no forecast uses data from after its date.

## Rulebook v2

The rulebook comes from the Portfolio Engine project and is tested with its
own thresholds, unchanged ([configs/default.toml](configs/default.toml),
section `[rulebook]`; driver lists in
[configs/drivers_map.csv](configs/drivers_map.csv)).

- **Universe gate:** 50-day average dollar volume of at least $5M (U1) and 120
  days of history (U3).
- **Setups:** S1 panic reclaim (S&P 500 at least 12% below its 52-week high
  within 60 sessions, the stock 30% below its own high within 40 sessions,
  then its first close back above the 50-day average on at least average
  volume); S2 the same reclaim without a panic but with the stock's driver on;
  S3 power day (+10% on twice the average volume, above the 50- and 200-day
  averages); S4 first 52-week closing high in 40 sessions on 1.5 times the
  volume, not in biotech. S5 (binary catalyst) needs event dates and is not
  tested.
- **Filters:** F1 a driver that is off blocks the signal; F2 a reclaim needs a
  panic or a live driver; F3 half size when two or more peers fired in the last
  20 sessions.
- **Exits:** X1 -15% stop; X2 a close below the 50-day average and 25% off the
  peak; X3 climax (100% above the 200-day average), then the first close below
  the 10-day average; X5 the driver turns off during a climax.
- **Size:** full size with a named driver, half without; half again for S1 in
  biotech and under F3.
- **Drivers:** Bitcoin is BTC-USD against its 50-day average. AI server
  spending, AI power demand and Flash-memory prices are equal-weighted indexes
  of their stock lists against their own 50-day averages. All four were off on
  17 November 2026, which matches the Portfolio Engine's own log.

Signals are read at the close and traded at the next close. The five-slot
book gives each trade one slot (20% of the book) at full size or half a slot
at half size, takes S1 first when slots are short, and lets positions drift.

## The account profiles

The profiles are the Portfolio Engine's, one list. Retail Baseline invests 50%
of capital in FoliOpt (the Engine itself uses 100%), a choice made for this
project.

| Profile | Capital invested | Order cap | Share of daily volume per order | Slippage per side | Fee per order | Shares | Default capital |
|---|---|---|---|---|---|---|---|
| Conservative | 25% | $250k | 0.05% | 0.50% | $1 | whole | $100k |
| Retail Baseline | 50% | $1M | 0.10% | 0.25% | $1 | whole | $100k |
| Aggressive | 100% | $5M | 0.50% | 0.75% | $1 | whole | $100k |
| Hedge-Fund Level | 100% | no cap | no cap | 0 | $0 | fractional | $100M |

Leverage (None, 1.5x, 2x, 3x) multiplies the share invested: Retail Baseline at
2x has 100% of its capital exposed, half of it borrowed. Borrowing costs 8% a
year. When equity falls below 25% of the positions, every position is sold at
that close and the account waits for the next rebalance. These account costs
come on top of the 5 bp already charged inside the study.

The results page replays accounts month by month from runs of the daily engine
at sizes from $10k to $10B, so it can take any capital, share and leverage in
the browser. Without leverage it tracks the daily engine closely; after forced
sales at 2x to 3x it can drift from it. The app's simulator runs the daily
engine itself when the data has been downloaded (`make data`), and the monthly
replay otherwise.

## Data

All free, downloaded by `make data`:

- **Yahoo Finance**: daily adjusted closes, highs, lows and volumes for the
  stocks, SPY, IEF and SHY, from 1999, plus closes for every stock on the
  driver lists and BTC-USD.
- **FRED**: 3-month T-bill (DTB3).
- **CBOE**: VIX, VIX3M and VIX9D histories.
- **CurveCast** and **PairTrade**: their published walk-forward outputs, read
  from GitHub at pinned commits (`dee35c9` and `c745959`).

Nothing downloaded is committed. `reports/` holds the saved study the app
reads.

## Repository layout

```
configs/            default.toml (every setting), the 168-stock universe and the driver map
src/rpo/            the package
  data/sources.py   downloads and loaders
  risk.py           Ledoit-Wolf, VIX-HAR, pooled HAR, single-index covariance
  views.py          credibility (Mincer-Zarnowitz, Fama-MacBeth), momentum
  allocators.py     the nine stock-book rules
  book.py           walk-forward stock book
  portfolio.py      top-level mix (the FoliOpt portfolio)
  rulebook.py       Rulebook v2: drivers, setups, filters, exits, the slot book
  account.py        daily account engine with the four profiles, monthly replay
  stats.py          Sharpe tests, deflated Sharpe, PBO
  study.py          runs everything, writes reports/
  report.py         RESULTS.md
  webpage.py        results page data
web/results_page.html   the results page template (app home page and `make web`)
views/dashboard.py      Streamlit dashboard
notebooks/              research walkthrough
tests/                  offline unit tests
```

## Limitations

- **Hindsight in the universe.** The 168 stocks were chosen in 2026, and
  several themes (AI servers, bitcoin miners, AI power, flash memory) are this
  cycle's winners. Absolute returns are flattered for every strategy,
  including 1/N, and the rulebook's driver lists carry the same bias.
  Comparisons between rules on the same names share it.
- **Small, insignificant edges.** No result beats its simple benchmark at the
  5% level over the full period. Treat the FoliOpt portfolio as a disciplined
  way to hold these stocks, not as proven alpha.
- **Rulebook timing.** Trades happen at the close after the signal, one day
  later than the rulebook's own log. S5 is not tested.
- **Simplifications.** The sleeve mix is held constant within each month.
  Costs inside the study are a flat 5 bp per side for stocks and 1 bp for
  ETFs. The pairs sleeve has no volume data, so the account engine never caps
  it, and it was chosen after PairTrade's own study had been run.
- **Not investment advice.** Research code, no warranty.
