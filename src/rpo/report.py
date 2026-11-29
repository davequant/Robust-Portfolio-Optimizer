"""reports/RESULTS.md from the saved study outputs. Every number in the README comes from here."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import Config

RULE_LABEL = {
    "equal": "1/N (equal weight)", "inverse_vol": "Inverse volatility", "min_variance": "Minimum variance",
    "risk_parity": "Risk parity (ERC)", "hrp": "Hierarchical risk parity", "mean_variance": "Mean-variance",
    "black_litterman": "Black-Litterman", "robust_mv": "Robust mean-variance", "dro_cvar": "Distributionally robust CVaR",
    "rulebook": "Rulebook v2 (5 slots)", "rulebook_opt": "Rulebook + optimizer", "robust_mv_f1": "Robust MV + driver filter",
}
# groups of the top-level mix (one portfolio; the account profiles live in account.PROFILES)
PROFILE_LABEL = {"portfolio": "PortOpt portfolio"}
ACCOUNT_LABEL = {"conservative": "Conservative", "baseline": "Retail Baseline", "aggressive": "Aggressive",
                 "hedge_fund": "Hedge-Fund Level"}
STRATEGY_LABEL = {"portfolio": "PortOpt portfolio", "book": "Robust stock book", "rulebook": "Rulebook v2",
                  "rulebook_opt": "Rulebook + optimizer", "equal": "1/N stocks", "spy": "S&P 500 (SPY)"}
NAME_LABEL = {"flagship": "Forecast-aware (flagship)", "historical": "Same optimizer, historical inputs",
              "naive": "Naive risk targeting (1/N + inverse-vol)"}


def pct(x, d=1):
    return "" if pd.isna(x) else f"{x * 100:+.{d}f}%" if x < 0 else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def ci(row, a, lo, hi):
    if pd.isna(row[a]):
        return ""
    return f"{row[a]:+.2f} [{row[lo]:+.2f}, {row[hi]:+.2f}]"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def load_outputs(cfg: Config) -> dict:
    rep = cfg.reports_dir
    return {
        "meta": json.loads((rep / "meta.json").read_text()),
        "race": pd.read_csv(rep / "book_race.csv"),
        "costs": pd.read_csv(rep / "book_costs.csv"),
        "mix": pd.read_csv(rep / "mix_summary.csv"),
        "latest": pd.read_csv(rep / "latest_book.csv"),
        "accounts": pd.read_csv(rep / "account_summary.csv"),
        "trades": pd.read_csv(rep / "rulebook_trades.csv", parse_dates=["signal", "entry", "exit_signal", "exit"],
                              keep_default_na=False, na_values=[""]),
        "weights": {p: pd.read_csv(rep / f"mix_weights_{p}.csv", index_col=0, parse_dates=True)
                    for p in PROFILE_LABEL},
    }


def break_even(costs: pd.DataFrame, key: str, ref: pd.DataFrame) -> str:
    """Cost (bp per side) at which a rule's net Sharpe falls to 1/N's, by linear interpolation."""
    c = costs[costs.key == key].set_index("bps")["sharpe"]
    e = ref.set_index("bps")["sharpe"]
    d = (c - e).dropna()
    if (d <= 0).all():
        return "never ahead"
    if (d > 0).all():
        return f"> {int(d.index.max())}"
    for (b0, d0), (b1, d1) in zip(d.items(), list(d.items())[1:], strict=False):
        if d0 > 0 >= d1:
            return f"{b0 + (b1 - b0) * d0 / (d0 - d1):.0f}"
    return "never ahead"


def race_table(o: dict, period: str) -> pd.DataFrame:
    r = o["race"]
    r = r[(r.period == period) & (r.cost_in_objective) & (r["mode"] != "forecast risk only")].copy()
    r = r.sort_values("sharpe", ascending=False)
    ref = o["costs"][o["costs"].key == "equal|hist"]
    rows = []
    for _, x in r.iterrows():
        rows.append({"Rule": RULE_LABEL.get(x.rule, x.rule), "Inputs": x["mode"] if x.rule != "equal" else "none",
                     "Net Sharpe": num(x.sharpe), "CAGR": pct(x.cagr), "Vol": pct(x.vol), "Max DD": pct(x.max_dd),
                     "Turnover / yr": f"{x.turnover_yr:.1f}x", "Eff. names": f"{x.n_eff:.0f}",
                     "Sharpe vs 1/N [95% CI]": ci(x, "sr_diff_vs_1n", "sr_diff_lo", "sr_diff_hi") if x.rule != "equal" else "",
                     "p": num(x.p_vs_1n) if x.rule != "equal" else "",
                     **({"DSR": num(x.dsr), "Break-even (bp)": break_even(o["costs"], x.key, ref) if x.rule != "equal" else ""}
                        if period == "full" else {})})
    return pd.DataFrame(rows)


def modes_table(o: dict) -> pd.DataFrame:
    r = o["race"]
    r = r[r.cost_in_objective & (r.rule != "equal")]
    rows = []
    for rule in RULE_LABEL:
        if rule == "equal":
            continue
        row = {"Rule": RULE_LABEL[rule]}
        for mode in ("historical", "forecast"):
            for p in ("dev", "holdout"):
                v = r[(r.rule == rule) & (r["mode"] == mode) & (r.period == p)]
                row[f"{mode[:4]}. {p}"] = num(v.sharpe.iloc[0]) if len(v) else ""
        rows.append(row)
    df = pd.DataFrame(rows)
    df.columns = ["Rule", "Historical, dev", "Historical, holdout", "Forecast, dev", "Forecast, holdout"]
    return df


def profile_table(o: dict, period: str) -> pd.DataFrame:
    m = o["mix"]
    rows = []
    for p, lab in PROFILE_LABEL.items():
        for n in ("flagship", "historical", "naive"):
            x = m[(m.group == p) & (m.name == n) & (m.period == period)]
            if not len(x):
                continue
            x = x.iloc[0]
            rows.append({"Group": lab, "Portfolio": NAME_LABEL[n], "CAGR": pct(x.cagr), "Vol": pct(x.vol),
                         "Sharpe": num(x.sharpe), "Max DD": pct(x.max_dd), "Worst month": pct(x.worst_month),
                         "Sharpe vs naive [95% CI]": ci(x, "sr_diff_vs_naive", "lo_naive", "hi_naive") if n != "naive" else "",
                         "p": num(x.p_naive) if n != "naive" else ""})
    for n in ("S&P 500 (SPY)", "1/N stocks", "60/40 (1/N stocks + IEF)"):
        x = m[(m.group == "base") & (m.name == n) & (m.period == period)]
        if len(x):
            x = x.iloc[0]
            rows.append({"Group": "Benchmark", "Portfolio": n, "CAGR": pct(x.cagr), "Vol": pct(x.vol),
                         "Sharpe": num(x.sharpe), "Max DD": pct(x.max_dd), "Worst month": pct(x.worst_month),
                         "Sharpe vs naive [95% CI]": "", "p": ""})
    return pd.DataFrame(rows)


def attribution_table(o: dict) -> pd.DataFrame:
    m = o["mix"]
    a = m[m.group == "attr"]
    rows = []
    prev = None
    for name in sorted(a.name.unique()):
        f = a[(a.name == name) & (a.period == "full")].iloc[0]
        h = a[(a.name == name) & (a.period == "holdout")].iloc[0]
        rows.append({"Step": name, "Sharpe (full)": num(f.sharpe), "Step change": num(f.sharpe - prev) if prev is not None and not name.startswith("I") else "",
                     "Sharpe (holdout)": num(h.sharpe), "CAGR": pct(f.cagr), "Vol": pct(f.vol), "Max DD": pct(f.max_dd)})
        if not name.startswith("I"):
            prev = f.sharpe
    return pd.DataFrame(rows)


def latest_allocation(o: dict) -> pd.DataFrame:
    rows = []
    for p, lab in PROFILE_LABEL.items():
        w = o["weights"][p].iloc[-1]
        rows.append({"Portfolio": lab, "As of": str(o["weights"][p].index[-1].date()),
                     "Stocks": pct(w.w_equity, 0), "Treasuries (IEF)": pct(w.w_bonds, 0),
                     "Pairs sleeve": pct(w.w_pairs, 0), "SPY hedge": pct(-w.hedge, 0) if w.hedge else "0%",
                     "Cash": pct(w.cash, 0)})
    return pd.DataFrame(rows)


def rulebook_table(o: dict) -> pd.DataFrame:
    t = o["trades"]
    hs = pd.Timestamp(o["meta"]["holdout_start"])
    groups = {"All trades": t, "Before 2019": t[t.entry < hs], "2019 on": t[t.entry >= hs],
              "Taken by the 5-slot book": t[t.in_book]}
    groups.update({f"Setup {k}": g for k, g in t.groupby("setup")})
    groups.update({f"Driver: {k}": g for k, g in t.groupby("driver")})
    rows = []
    for k, g in groups.items():
        r = g["ret"]
        loss = -r[r < 0].sum()
        rows.append({"Trades": k, "Count": len(r), "Win rate": pct((r > 0).mean(), 0), "Mean": pct(r.mean()),
                     "Median": pct(r.median()), "Profit factor": num(r[r > 0].sum() / loss) if loss > 0 else ""})
    return pd.DataFrame(rows)


def account_table(o: dict, lev: float = 1.0) -> pd.DataFrame:
    a = o["accounts"]
    a = a[a.leverage == lev]
    rows = []
    for _, x in a.iterrows():
        rows.append({"Strategy": STRATEGY_LABEL[x.strategy], "Profile": ACCOUNT_LABEL[x.profile],
                     "Start": f"${x.capital:,.0f}", "Exposure": pct(x.exposure, 0), "End value": f"${x.final:,.0f}",
                     "CAGR": pct(x.cagr), "Max DD": pct(x.max_dd), "Avg invested": pct(x.avg_invested, 0),
                     "Unfilled": pct(x.unfilled_share, 0), "Forced sales": int(x.forced_sales)})
    return pd.DataFrame(rows)


def leverage_table(o: dict, profile: str = "baseline") -> pd.DataFrame:
    a = o["accounts"]
    a = a[a.profile == profile]
    rows = []
    for _, x in a.iterrows():
        rows.append({"Strategy": STRATEGY_LABEL[x.strategy], "Leverage": f"{x.leverage:g}x",
                     "Exposure": pct(x.exposure, 0), "End value": f"${x.final:,.0f}", "CAGR": pct(x.cagr),
                     "Max DD": pct(x.max_dd), "Forced sales": int(x.forced_sales)})
    return pd.DataFrame(rows)


def write_report(cfg: Config) -> None:
    o = load_outputs(cfg)
    meta = o["meta"]
    pb, pp = meta["pbo_book"], meta["pbo_profiles"]
    lat = o["latest"].head(15)
    lines = [
        "# Results",
        "",
        f"_Generated by `rpo study` on {meta['generated']}. Do not edit by hand._",
        "",
        "## Setup",
        "",
        f"- Universe: {meta['n_stocks']} US stocks from the Portfolio Engine universe (`configs/universe_{meta['universe']}.csv`), daily adjusted closes from Yahoo Finance.",
        f"- Walk-forward: {meta['n_rebalances']} month-end rebalances from {meta['first_rebalance']} to {meta['last_rebalance']}, traded at the next close. Holdout from {meta['holdout_start']} (frozen; settings were fixed before any run).",
        "- Stock book: long-only, fully invested, 3% cap per stock, 5 bp per side on turnover. Convex rules charge the same cost in their objective.",
        "- Inputs: *historical* = Ledoit-Wolf covariance of the last year and historical means; *forecast* = VIX-HAR market risk (VolFore's model) and pooled-HAR stock risk in a single-index covariance, plus 12-1 momentum views whose weight is earned from their own Fama-MacBeth record (zero when momentum has not been working).",
        "- Rulebook v2 (Portfolio Engine project): setups S1-S4, filters F1-F3, exits X1-X3 and X5 on the four drivers, checked at the close and traded at the next close; the book holds five slots (full size = one slot, half size = half a slot).",
        f"- PortOpt portfolio: stock book + IEF (CurveCast 7-year forecasts, commit `{meta['curvecast_sha'][:7]}`) + PairTrade's ETF Kalman sleeve at 4x (commit `{meta['pairtrade_sha'][:7]}`) + cash, at 10% target volatility.",
        "- Accounts: each strategy is traded day by day under the Portfolio Engine profiles (share of capital invested, order caps, share of daily volume, slippage, $1 fee, whole shares, 8% margin, forced sale below 25% maintenance).",
        "- Tests: stationary block bootstrap (21-day blocks) for Sharpe differences, deflated Sharpe across every variant, probability of backtest overfitting (CSCV, 16 blocks).",
        "",
        "## Stock-book race, full period (net of costs)",
        "",
        md_table(race_table(o, "full")),
        "",
        "## Stock-book race, holdout only",
        "",
        md_table(race_table(o, "holdout")),
        "",
        "## Do forecast inputs help each rule? Net Sharpe by period",
        "",
        md_table(modes_table(o)),
        "",
        "## Rulebook v2 trade record",
        "",
        md_table(rulebook_table(o)),
        "",
        "## The PortOpt portfolio, full period",
        "",
        md_table(profile_table(o, "full")),
        "",
        "## The PortOpt portfolio, holdout only",
        "",
        md_table(profile_table(o, "holdout")),
        "",
        "## Accounts under the four profiles (no leverage, default capital, from 2003)",
        "",
        md_table(account_table(o, 1.0)),
        "",
        "## What leverage does (Retail Baseline, $100,000)",
        "",
        md_table(leverage_table(o, "baseline")),
        "",
        "## What each layer adds (one change at a time)",
        "",
        md_table(attribution_table(o)),
        "",
        "## Overfitting checks",
        "",
        f"- Stock-book race ({len(o['race'][(o['race'].period == 'full') & o['race'].cost_in_objective & (o['race']['mode'] != 'forecast risk only')])} variants): probability of backtest overfitting {pb['pbo']:.0%}; the in-sample winner's average Sharpe falls from {pb['is_sharpe_best']:.2f} in-sample to {pb['oos_sharpe_best']:.2f} out-of-sample.",
        f"- PortOpt portfolio, every version ({len(o['mix'][(o['mix'].group.isin([*PROFILE_LABEL, 'attr'])) & (o['mix'].period == 'full')])} variants): probability of backtest overfitting {pp['pbo']:.0%} (in-sample best {pp['is_sharpe_best']:.2f}, out-of-sample {pp['oos_sharpe_best']:.2f}).",
        "",
        "## Allocation at the latest rebalance",
        "",
        md_table(latest_allocation(o)),
        "",
        "Largest stock-book weights (flagship book):",
        "",
        md_table(pd.DataFrame({"Ticker": lat.ticker, "Sector": lat.sector, "Weight": [pct(w) for w in lat.weight]})),
        "",
    ]
    (cfg.reports_dir / "RESULTS.md").write_text("\n".join(lines))


def headline(o: dict) -> dict:
    """A few numbers for the README and app."""
    m = o["mix"]
    f = m[(m.group == "portfolio") & (m.name == "flagship") & (m.period == "full")].iloc[0]
    return {"baseline_sharpe": float(f.sharpe), "baseline_cagr": float(f.cagr), "baseline_maxdd": float(f.max_dd),
            "n": int(np.sum(m.period == "full"))}
