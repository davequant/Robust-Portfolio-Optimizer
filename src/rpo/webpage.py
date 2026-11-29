"""Build the results page: one self-contained HTML file with every number inlined.

The same page is the Streamlit app's home view and the static page from `make web`, so both
always show the same results. The account simulator on the page replays each strategy month by
month from accounts run through the daily account engine at a grid of account sizes; the app
runs the daily engine itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .account import PROFILES as ACCOUNT_PROFILES
from .config import Config
from .report import NAME_LABEL, PROFILE_LABEL, RULE_LABEL, STRATEGY_LABEL, break_even, load_outputs
from .rulebook import driver_of

PLACEHOLDER = "__RPO_DATA__"
PROFILES = list(PROFILE_LABEL)


def _r(x, d=5):
    a = np.round(np.asarray(x, dtype=float), d)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel()]


def _records(df: pd.DataFrame, d: int = 5) -> list[dict]:
    return json.loads(df.round(d).to_json(orient="records"))


def load_bill(cfg: Config) -> pd.Series | None:
    """T-bill rate in percent: the downloaded series, or the monthly copy saved with the reports."""
    if (cfg.data_dir / "macro.csv.gz").exists():
        return pd.read_csv(cfg.data_dir / "macro.csv.gz", index_col=0, parse_dates=True)["bill"]
    if (cfg.reports_dir / "bill.csv").exists():
        return pd.read_csv(cfg.reports_dir / "bill.csv", index_col=0, parse_dates=True)["bill"]
    return None


def build_data(cfg: Config) -> dict:
    rep = cfg.reports_dir
    o = load_outputs(cfg)
    meta = o["meta"]
    mret = pd.read_csv(rep / "mix_returns.csv.gz", index_col=0, parse_dates=True)
    monthly = (1 + mret).resample("ME").prod() - 1
    monthly = monthly.loc[monthly.index <= mret.index[-1] + pd.offsets.MonthEnd(0)]
    keep = [c for c in monthly if c.split("|")[0] in PROFILES or c.startswith("base|")]
    bill = load_bill(cfg)
    rf_m = None
    if bill is not None:
        rf_m = (bill.resample("ME").last().reindex(monthly.index).ffill() / 1200).fillna(0)
    series = {c: _r(monthly[c], 6) for c in keep}

    mix = o["mix"]
    race = o["race"]
    ref = o["costs"][o["costs"].key == "equal|hist"]
    race_rows = []
    for _, x in race[race.cost_in_objective].iterrows():
        race_rows.append({"key": x.key, "rule": x.rule, "label": RULE_LABEL.get(x.rule, x.rule), "mode": x["mode"],
                          "period": x.period, "sharpe": x.sharpe, "cagr": x.cagr, "vol": x.vol, "max_dd": x.max_dd,
                          "turnover": x.turnover_yr, "n_eff": x.n_eff, "diff": x.sr_diff_vs_1n, "lo": x.sr_diff_lo,
                          "hi": x.sr_diff_hi, "p": x.p_vs_1n,
                          "breakeven": break_even(o["costs"], x.key, ref) if x.rule != "equal" else ""})
    mix_rows = _records(mix[["group", "name", "period", "cagr", "vol", "sharpe", "max_dd", "worst_month", "calmar",
                             "sr_diff_vs_6040", "lo_6040", "hi_6040", "p_6040", "sr_diff_vs_naive", "lo_naive",
                             "hi_naive", "p_naive", "sr_diff_vs_hist", "lo_hist", "hi_hist", "p_hist"]])
    weights = {}
    for p in PROFILES:
        w = o["weights"][p]
        weights[p] = {"dates": [d.strftime("%Y-%m") for d in w.index],
                      **{c: _r(w[c], 4) for c in ("w_equity", "w_bonds", "w_pairs", "hedge", "cash", "target")}}
    wb = o["weights"]["portfolio"]
    info = pd.read_csv(rep / "book_info.csv", index_col=0, parse_dates=True)
    cred = {"dates": [d.strftime("%Y-%m") for d in wb.index],
            "bonds": _r(wb.get("b_bonds", pd.Series(np.nan, index=wb.index)), 3),
            "pairs": _r(wb.get("b_pairs", pd.Series(np.nan, index=wb.index)), 3),
            "momentum": _r(info["cred_b"].reindex(wb.index), 3),
            "vol_mkt": _r(np.sqrt(info["mkt_var"].reindex(wb.index)), 4)}
    latest = o["latest"]
    dm = pd.read_csv(cfg.root / "configs" / cfg["rulebook"]["drivers_file"])
    latest["driver"] = driver_of(latest.ticker, dm).to_numpy()
    latest["driver"] = latest["driver"].replace({"None": "No named driver"})
    sectors = latest.groupby("driver")["weight"].sum().sort_values(ascending=False)
    # accounts
    acc = o["accounts"]
    aeq = pd.read_csv(rep / "account_equity.csv.gz", index_col=0, parse_dates=True)
    grid = json.loads((rep / "sim_grid.json").read_text())
    # rulebook record
    tr = o["trades"]
    hs = pd.Timestamp(meta["holdout_start"])
    groups = [("All trades", tr), ("Before 2019", tr[tr.entry < hs]), ("2019 on", tr[tr.entry >= hs]),
              ("Taken by the 5-slot book", tr[tr.in_book])]
    groups += [(f"{k}", g) for k, g in tr.groupby("setup")]
    groups += [(f"{k}", g) for k, g in tr.groupby("driver")]
    rb_rows = []
    for k, g in groups:
        r = g["ret"]
        loss = -r[r < 0].sum()
        rb_rows.append({"name": k, "n": int(len(r)), "win": float((r > 0).mean()), "mean": float(r.mean()),
                        "median": float(r.median()), "pf": float(r[r > 0].sum() / loss) if loss > 0 else None})
    last = tr["exit"].max()
    open_tr = tr[tr.in_book & (tr["reason"] == "open")] if "reason" in tr else tr.iloc[:0]
    drv = pd.read_csv(rep / "rulebook_drivers.csv", header=[0, 1], index_col=0, parse_dates=True)
    book_ret = pd.read_csv(rep / "book_returns.csv.gz", index_col=0, parse_dates=True)
    flag = meta["flagship_book"]
    bm = (1 + book_ret[[f"{flag}|forecast", f"{flag}|hist", "equal|hist"]]).resample("ME").prod() - 1
    return {
        "meta": meta,
        "months": [d.strftime("%Y-%m") for d in monthly.index],
        "series": series,
        "rf": _r(rf_m, 6) if rf_m is not None else None,
        "mix": mix_rows,
        "race": race_rows,
        "weights": weights,
        "cred": cred,
        "latest": _records(latest.head(25)),
        "n_names_latest": int(len(latest)),
        "sectors": {"names": list(sectors.index), "w": _r(sectors.values, 4)},
        "labels": {"profiles": PROFILE_LABEL, "names": NAME_LABEL, "rules": RULE_LABEL, "strategies": STRATEGY_LABEL},
        "book_months": [d.strftime("%Y-%m") for d in bm.index],
        "book": {k: _r(bm[k], 6) for k in bm},
        "pbo": {"book": meta["pbo_book"], "profiles": meta["pbo_profiles"]},
        "accounts": {
            "profiles": {k: {"label": p.label, "alloc": p.alloc, "ticket": p.ticket if np.isfinite(p.ticket) else None,
                             "adv_share": p.adv_share if np.isfinite(p.adv_share) else None,
                             "slippage": p.slippage, "fee": p.fee, "fractional": p.fractional,
                             "capital": p.default_capital} for k, p in ACCOUNT_PROFILES.items()},
            "summary": _records(acc, 5),
            "months": [d.strftime("%Y-%m") for d in aeq.index],
            "equity": {c: _r(aeq[c], 0) for c in aeq},
            "margin_rate": cfg["accounts"]["margin_rate"], "maintenance": cfg["accounts"]["maintenance"],
        },
        "grid": grid,
        "rulebook": {"stats": rb_rows, "now": meta["rulebook"]["drivers_now"],
                     "breadth": {k: (None if pd.isna(v) else float(v)) for k, v in drv["breadth"].iloc[-1].items()},
                     "states_monthly": {"dates": [d.strftime("%Y-%m") for d in drv["state"].resample("ME").last().index],
                                        **{k: _r(drv["state"][k].resample("ME").mean(), 2) for k in drv["state"]}},
                     "open": _records(open_tr[["ticker", "driver", "setup", "entry", "entry_px", "k"]].assign(
                         entry=open_tr.entry.dt.strftime("%Y-%m-%d")), 2),
                     "last_date": str(pd.Timestamp(last).date())},
        "costs": {"stock_bps": cfg["backtest"]["stock_cost_bps"], "spread_bps": cfg["financing"]["borrow_spread_bps"]},
    }


def render_page(cfg: Config, template: Path) -> str:
    data = json.dumps(build_data(cfg), separators=(",", ":"), allow_nan=False, default=lambda x: None)
    return template.read_text(encoding="utf-8").replace(PLACEHOLDER, data)
