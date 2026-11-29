"""The full study: stock-book race (with Rulebook v2), the FoliOpt portfolio, attribution,
overfitting checks, and account backtests under the Portfolio Engine profiles.

Outputs (all under reports/):

- book_returns.csv.gz     daily net returns of every stock-book rule x input mode
- book_turnover.csv       turnover at each rebalance, per rule
- book_race.csv           summary per rule, full / development / holdout
- book_costs.csv          net Sharpe of every rule across the cost sweep
- mix_returns.csv.gz      daily returns of every portfolio (FoliOpt variants, attribution steps, baselines)
- mix_summary.csv         summary per portfolio and period, with Sharpe-difference tests
- mix_weights_portfolio.csv  sleeve weights at each rebalance of the FoliOpt portfolio
- rulebook_trades.csv     every Rulebook v2 trade (signal, entry, exit, reason, return) and whether the book took it
- rulebook_drivers.csv    daily driver states and breadth
- account_summary.csv     account backtests: strategy x profile x leverage at the default capital
- account_equity.csv.gz   month-end account values of those backtests
- account_targets.csv.gz  each strategy's target weights on its trade days (the app's daily account engine)
- sim_grid.json           monthly account returns by dollars deployed, for the results-page simulator
- latest_book.csv         today's stock weights for the flagship book
- overfitting.json        PBO and deflated Sharpe
- meta.json               dates, settings and data provenance
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import account as ac
from . import book as bk
from . import rulebook as rbk
from . import stats
from .allocators import METHODS
from .config import Config
from .data import sources as S
from .portfolio import MixEngine, MixSpec, load_market

log = logging.getLogger(__name__)

PERIODS = ("full", "dev", "holdout")
PROFILES = ["portfolio"]
MODE_LABEL = {"hist": "historical", "forecast": "forecast", "fcrisk": "forecast risk only"}
# strategies run through the account engine: label, as shown on the page and in the app
STRATEGIES = {"portfolio": "FoliOpt portfolio", "book": "Robust stock book", "rulebook": "Rulebook v2",
              "rulebook_opt": "Rulebook + optimizer", "equal": "1/N stocks", "spy": "S&P 500 (SPY)"}


def _period(r: pd.Series, name: str, hs: pd.Timestamp) -> pd.Series:
    if name == "dev":
        return r.loc[: hs - pd.Timedelta(days=1)]
    if name == "holdout":
        return r.loc[hs:]
    return r


def load_all(cfg: Config):
    px = S.load_prices(cfg)
    mac = S.load_macro(cfg)
    uni = S.load_universe(cfg)
    stocks = [s for s in uni.index if s in px.columns]
    return px, mac, uni, stocks


def run_book_race(cfg: Config, inputs, px: pd.DataFrame, workers: int = 4) -> dict:
    flag = cfg["portfolio"]["flagship_book"]
    jobs = [(m, mode, True) for m in METHODS for mode in ("hist", "forecast")
            if not (m == "equal" and mode == "forecast")]
    jobs += [(flag, "fcrisk", True), (flag, "forecast", False)]
    log.info("stock-book race: %d runs", len(jobs))
    res = bk.run_all(cfg, inputs, px, jobs, workers)
    out = {}
    for r, (m, mode, cio) in zip(res, jobs, strict=True):
        key = f"{m}|{mode}" + ("" if cio else "|nocost")
        out[key] = r
    out["equal|forecast"] = out["equal|hist"]
    return out


def add_rulebook(cfg: Config, runs: dict, inputs, px: pd.DataFrame, stocks: list[str]) -> dict:
    """Rulebook v2 and its two hybrids join the race as event-driven books."""
    flag = cfg["portfolio"]["flagship_book"]
    vol = S.load_volume(cfg)
    rbo = rbk.build(cfg, px[stocks], vol.reindex(columns=stocks), px["SPY"], S.load_drivers(cfg),
                    S.load_driver_prices(cfg), cfg["backtest"]["start"])
    ret = px[stocks].pct_change(fill_method=None)
    runs["rulebook|hist"] = bk.daily_book(rbo["weights"], ret)
    rbo["opt_targets"] = rbk.optimized_targets(rbo["weights"], inputs, px[stocks])
    runs["rulebook_opt|forecast"] = bk.daily_book(bk.drift_targets(rbo["opt_targets"], ret), ret)
    f1 = rbk.driver_filter(runs[f"{flag}|forecast"]["weights"].reindex(columns=stocks), rbo["states"], rbo["drivers"])
    f1.index = _trade_days(px.index, f1.index, cfg["backtest"]["delay"])
    runs[f"{flag}_f1|forecast"] = bk.daily_book(bk.drift_targets(f1, ret), ret)
    return rbo


def _trade_days(idx: pd.DatetimeIndex, signal: pd.DatetimeIndex, delay: int) -> pd.DatetimeIndex:
    pos = idx.get_indexer(signal) + delay
    return idx[np.minimum(pos, len(idx) - 1)]


def book_tables(cfg: Config, runs: dict, rf: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    hs = pd.Timestamp(cfg["backtest"]["holdout_start"])
    cost = cfg["backtest"]["stock_cost_bps"]
    keys = [k for k in runs if k != "equal|forecast"]
    net = pd.DataFrame({k: bk.net_returns(runs[k], cost) for k in keys}).dropna(how="all")
    race_keys = [k for k in keys if "nocost" not in k and "fcrisk" not in k]
    # deflated Sharpe of the ACTIVE return vs 1/N, deflated by every rule tried
    trial = [stats.sharpe(net[k] - net["equal|hist"]) for k in race_keys if k != "equal|hist"]
    rows = []
    for k in keys:
        m, mode = k.split("|")[:2]
        w = runs[k]["weights"].fillna(0)
        w = w[w.sum(axis=1) > 1e-9]                  # event-driven books can be all cash
        neff = (w.sum(axis=1) ** 2 / (w ** 2).sum(axis=1)).mean()
        to = runs[k]["turnover"].iloc[1:]
        yrs = max((to.index[-1] - to.index[0]).days / 365.25, 1e-9) if len(to) > 1 else 1.0
        for p in PERIODS:
            r = _period(net[k], p, hs)
            ex = r - rf.reindex(r.index)
            d = stats.summary(r, rf)
            t = stats.sharpe_diff_test(ex, _period(net["equal|hist"], p, hs) - rf.reindex(r.index)) \
                if k != "equal|hist" else {"diff": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0}
            rows.append({"rule": m, "mode": MODE_LABEL.get(mode, mode), "key": k, "period": p, **d,
                         "turnover_yr": float(to.sum() / yrs), "n_eff": float(neff),
                         "sr_diff_vs_1n": t["diff"], "sr_diff_lo": t["lo"], "sr_diff_hi": t["hi"],
                         "p_vs_1n": t["p"],
                         "dsr": stats.deflated_sharpe((net[k] - net["equal|hist"]).dropna(), trial)
                         if (p == "full" and k != "equal|hist") else np.nan,
                         "cost_in_objective": "nocost" not in k})
    table = pd.DataFrame(rows)
    # cost sweep and break-even
    crow = []
    for k in race_keys:
        for c in cfg["backtest"]["cost_sweep_bps"]:
            r = bk.net_returns(runs[k], c)
            crow.append({"key": k, "bps": c, "sharpe": stats.sharpe(r - rf.reindex(r.index))})
    costs = pd.DataFrame(crow)
    pbo = stats.pbo_cscv(net[race_keys].apply(stats.monthly))
    return net, table, costs, pbo


def run_mixes(cfg: Config, runs: dict, net: pd.DataFrame, inputs, px: pd.DataFrame, mac: pd.DataFrame):
    md = load_market(cfg, px, mac)
    rebal = pd.DatetimeIndex([mi.date for mi in inputs])
    flag = cfg["portfolio"]["flagship_book"]
    engines = {}

    def engine(key):
        if key not in engines:
            info = bk.book_info(inputs, runs[key]["weights"])
            engines[key] = MixEngine(cfg, md, net[key], info, rebal)
        return engines[key]

    specs = {}
    for p in PROFILES:
        specs[f"{p}|flagship"] = (f"{flag}|forecast", MixSpec(p))
        specs[f"{p}|historical"] = (f"{flag}|hist", MixSpec(p, risk="hist", returns="hist", robust=True))
        specs[f"{p}|naive"] = ("equal|hist", MixSpec(p, risk="hist", returns="prior", robust=False, pairs=False,
                                                     optimize=False))
    # attribution chain, one change at a time
    b = "portfolio"
    chain = [
        ("A 60/40, 1/N stocks", "equal|hist", MixSpec(b, fixed={"equity": 0.6, "bonds": 0.4})),
        ("B risk targeting (inverse-vol)", "equal|hist", MixSpec(b, risk="hist", returns="prior", robust=False,
                                                                 pairs=False, optimize=False)),
        ("C optimized mix, priors only", "equal|hist", MixSpec(b, risk="hist", returns="prior", robust=False,
                                                               pairs=False)),
        ("D + pairs sleeve", "equal|hist", MixSpec(b, risk="hist", returns="prior", robust=False)),
        ("E + robust stock book", f"{flag}|hist", MixSpec(b, risk="hist", returns="prior", robust=False)),
        ("F + forecast risk", f"{flag}|fcrisk", MixSpec(b, risk="forecast", returns="prior", robust=False)),
        ("G + return forecasts", f"{flag}|forecast", MixSpec(b, risk="forecast", returns="forecast", robust=False)),
        ("H + credibility bounds (flagship)", f"{flag}|forecast", MixSpec(b)),
        ("I flagship without cost control", f"{flag}|forecast|nocost", MixSpec(b, cost_control=False)),
    ]
    for name, key, spec in chain:
        specs[f"attr|{name}"] = (key, spec)
    out = {}
    for name, (key, spec) in specs.items():
        log.info("mix %s", name)
        out[name] = engine(key).run(spec)
    return out, md


def mix_tables(cfg: Config, mixes: dict, net: pd.DataFrame, md, px: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hs = pd.Timestamp(cfg["backtest"]["holdout_start"])
    rets = {k: v["returns"] for k, v in mixes.items()}
    start = max(r.index[0] for r in rets.values())
    rf = md.rf
    spy = px["SPY"].pct_change(fill_method=None)
    rets["base|S&P 500 (SPY)"] = spy
    rets["base|1/N stocks"] = net["equal|hist"]
    rets["base|60/40 (1/N stocks + IEF)"] = mixes["attr|A 60/40, 1/N stocks"]["returns"]
    df = pd.DataFrame(rets).loc[start:].dropna(how="all")
    df = df.loc[: df.dropna().index[-1]]
    variant_keys = [k for k in df if k.split("|")[0] in PROFILES]
    # deflated Sharpe of each profile portfolio's active return vs its naive version
    act = {k: (df[k] - df[f"{k.split('|')[0]}|naive"]).dropna() for k in variant_keys if not k.endswith("naive")}
    trial = [stats.sharpe(v) for v in act.values()]
    rows = []
    bench = df["base|60/40 (1/N stocks + IEF)"]
    for k in df:
        grp, name = k.split("|", 1)
        naive = df.get(f"{grp}|naive") if grp in PROFILES else None
        for p in PERIODS:
            r = _period(df[k], p, hs).dropna()
            d = stats.summary(r, rf)
            ex = r - rf.reindex(r.index)
            t = stats.sharpe_diff_test(ex, _period(bench, p, hs) - rf.reindex(r.index))
            tn = stats.sharpe_diff_test(ex, _period(naive, p, hs) - rf.reindex(r.index)) \
                if naive is not None and name != "naive" else {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
            th = stats.sharpe_diff_test(ex, _period(df[f"{grp}|historical"], p, hs) - rf.reindex(r.index)) \
                if name == "flagship" else {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
            rows.append({"group": grp, "name": name, "key": k, "period": p, **d,
                         "sr_diff_vs_hist": th["diff"], "lo_hist": th["lo"], "hi_hist": th["hi"], "p_hist": th["p"],
                         "sr_diff_vs_6040": t["diff"], "lo_6040": t["lo"], "hi_6040": t["hi"], "p_6040": t["p"],
                         "sr_diff_vs_naive": tn["diff"], "lo_naive": tn["lo"], "hi_naive": tn["hi"],
                         "p_naive": tn["p"],
                         "dsr": stats.deflated_sharpe(act[k], trial) if (p == "full" and k in act) else np.nan})
    return df, pd.DataFrame(rows)


# ----------------------------------------------------------------------------- accounts

def strategy_targets(cfg: Config, runs: dict, mixes: dict, rbo: dict, px: pd.DataFrame, stocks: list[str]) -> dict:
    """Target weights (fractions of the invested budget) on each strategy's trade days."""
    flag = cfg["portfolio"]["flagship_book"]
    delay = cfg["backtest"]["delay"]
    idx = px.index
    book = runs[f"{flag}|forecast"]["weights"].reindex(columns=stocks).fillna(0.0)
    sw = mixes["portfolio|flagship"]["weights"]
    port = book.reindex(sw.index).fillna(0.0).mul(sw["w_equity"], axis=0)
    port["IEF"] = sw["w_bonds"]
    port["PAIRS"] = sw["w_pairs"]
    eq = runs["equal|hist"]["weights"].reindex(columns=stocks).fillna(0.0)
    W = rbo["weights"]
    out = {"portfolio": port, "book": book, "rulebook": W.loc[ac.rebalance_days(W)],
           "rulebook_opt": rbo["opt_targets"], "equal": eq}
    for k in ("portfolio", "book", "equal"):
        out[k] = out[k].copy()
        out[k].index = _trade_days(idx, out[k].index, delay)
    out["spy"] = pd.DataFrame({"SPY": 1.0}, index=out["book"].index)      # monthly, so it re-enters after a forced sale
    return out


def account_market(cfg: Config, px: pd.DataFrame, md) -> ac.Market:
    vol = S.load_volume(cfg).reindex(index=px.index, columns=px.columns)
    ret = px.pct_change(fill_method=None)
    ret["PAIRS"] = md.pairs.reindex(px.index) + md.rf      # the sleeve's collateral earns the bill rate
    price = px.copy()
    price["PAIRS"] = np.nan
    return ac.Market(ret=ret, price=price, dollar_volume=px * vol, rf=md.rf)


def _monthly(eq: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Month-end returns and each month's worst point relative to the previous month-end."""
    me = eq.resample("ME").last()
    prev_m = pd.Series(me.to_numpy(), index=me.index.to_period("M")).shift(1)
    prev = pd.Series(prev_m.reindex(eq.index.to_period("M")).to_numpy(), index=eq.index).fillna(eq.iloc[0])
    low = (eq / prev - 1).resample("ME").min()
    return me.pct_change().fillna(me.iloc[0] / eq.iloc[0] - 1), low


def run_accounts(cfg: Config, targets: dict, mkt: ac.Market) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    a = cfg["accounts"]
    kw = dict(margin_rate=a["margin_rate"], maintenance=a["maintenance"], start=a["start"])
    rows, curves = [], {}
    for s, w in targets.items():
        for p in ac.PROFILES.values():
            for lev in a["leverage"]:
                o = ac.run(w, w.index, mkt, p, p.default_capital, leverage=lev, **kw)
                tried = o["traded"] + o["unfilled"]
                rows.append({"strategy": s, "profile": p.key, "leverage": lev, "capital": p.default_capital,
                             "exposure": o["exposure"], "final": o["final"], "cagr": o["cagr"], "vol": o["vol"],
                             "max_dd": o["max_dd"], "avg_invested": o["avg_invested"],
                             "forced_sales": o["forced_sales"], "orders": o["orders"], "costs": o["costs"],
                             "unfilled_share": o["unfilled"] / tried if tried > 0 else 0.0})
                curves[f"{s}|{p.key}|{lev:g}"] = o["equity"].resample("ME").last()
        log.info("accounts: %s done", s)
    grid = {"deployed": a["grid"], "strategies": {}}
    for s, w in targets.items():
        grid["strategies"][s] = {}
        for p in ac.PROFILES.values():
            pts = [a["grid"][0]] if p.key == "hedge_fund" else a["grid"]      # frictionless: size-free
            rs, lows, invs, eqs = [], [], [], []
            for D in pts:
                o = ac.run(w, w.index, mkt, p, D, alloc=1.0, leverage=1.0, **kw)
                r, lo = _monthly(o["equity"])
                rs.append(r.round(5).tolist())
                lows.append(lo.round(5).tolist())
                invs.append(o["invested"].resample("ME").mean().reindex(r.index).fillna(0).round(4).tolist())
                me = o["equity"].resample("ME").last()
                eqs.append(me.shift(1).fillna(D).clip(lower=1.0).round(0).tolist())      # size at each month's start
                grid.setdefault("months", [d.strftime("%Y-%m") for d in r.index])
            grid["strategies"][s][p.key] = {"deployed": pts, "r": rs, "low": lows, "inv": invs, "size": eqs}
    rfm = (1 + mkt.rf).resample("ME").prod() - 1
    grid["rf"] = rfm.reindex(pd.DatetimeIndex([pd.Timestamp(m) + pd.offsets.MonthEnd(0) for m in grid["months"]])) \
        .fillna(0).round(6).tolist()
    return pd.DataFrame(rows), pd.DataFrame(curves), grid


def write_latest(cfg: Config, weights: pd.DataFrame, uni: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """Latest flagship stock book with the liquidity inputs the account simulator needs."""
    w = weights.iloc[-1].dropna()
    w = w[w > 1e-5].sort_values(ascending=False)
    dv_path = cfg.data_dir / "dollar_volume.csv.gz"
    dv = S.load_dollar_volume(cfg).ffill().iloc[-1] if dv_path.exists() else pd.Series(np.nan, index=w.index)
    out = pd.DataFrame({"weight": w.round(5), "sector": uni["sector"].reindex(w.index),
                        "name": uni["name"].reindex(w.index) if "name" in uni else w.index.to_series(),
                        "price": px[w.index].ffill().iloc[-1].round(2),
                        "dollar_volume": dv.reindex(w.index).round(0)})
    out.to_csv(cfg.reports_dir / "latest_book.csv", index_label="ticker")
    return out


def run_study(cfg: Config, workers: int = 4, reuse: bool = False) -> None:
    """Run everything. ``reuse`` loads the stock-book race from data/cache.pkl (development only)."""
    import pickle

    rep = cfg.reports_dir
    px, mac, uni, stocks = load_all(cfg)
    cache = cfg.data_dir / "cache.pkl"
    if reuse and cache.exists():
        inputs, runs = pickle.loads(cache.read_bytes())
    else:
        log.info("building inputs for %d stocks", len(stocks))
        inputs = bk.build_inputs(cfg, px, stocks, mac)
        runs = run_book_race(cfg, inputs, px, workers)
        cache.write_bytes(pickle.dumps((inputs, runs)))
    rbo = add_rulebook(cfg, runs, inputs, px, stocks)
    md_rf = (mac["bill"].reindex(px.index).ffill() / 100).shift(1).fillna(0) / 252
    net, table, costs, pbo = book_tables(cfg, runs, md_rf)
    net.round(8).to_csv(rep / "book_returns.csv.gz", compression="gzip")
    table.round(5).to_csv(rep / "book_race.csv", index=False)
    costs.round(5).to_csv(rep / "book_costs.csv", index=False)
    pd.DataFrame({k: v["turnover"] for k, v in runs.items() if k != "equal|forecast"}).round(5).to_csv(
        rep / "book_turnover.csv")
    tr = rbo["trades"].copy()
    acc = set(zip(rbo["accepted"].ticker, rbo["accepted"].entry, strict=True)) if len(rbo["accepted"]) else set()
    tr["in_book"] = [(t, e) in acc for t, e in zip(tr.ticker, tr.entry, strict=True)]
    tr.to_csv(rep / "rulebook_trades.csv", index=False, float_format="%.5g")
    pd.concat({"state": rbo["states"], "breadth": rbo["breadth"]}, axis=1).loc[cfg["backtest"]["start"]:] \
        .round(3).to_csv(rep / "rulebook_drivers.csv")
    info = bk.book_info(inputs, runs[f"{cfg['portfolio']['flagship_book']}|forecast"]["weights"])
    info.round(6).to_csv(rep / "book_info.csv")

    mixes, md = run_mixes(cfg, runs, net, inputs, px, mac)
    mret, mtab = mix_tables(cfg, mixes, net, md, px)
    mret.round(8).to_csv(rep / "mix_returns.csv.gz", compression="gzip")
    mtab.round(5).to_csv(rep / "mix_summary.csv", index=False)
    for p in PROFILES:
        mixes[f"{p}|flagship"]["weights"].round(5).to_csv(rep / f"mix_weights_{p}.csv")

    log.info("account backtests")
    targets = strategy_targets(cfg, runs, mixes, rbo, px, stocks)
    acc_tab, acc_eq, grid = run_accounts(cfg, targets, account_market(cfg, px, md))
    acc_tab.round(5).to_csv(rep / "account_summary.csv", index=False)
    acc_eq.round(2).to_csv(rep / "account_equity.csv.gz", compression="gzip")
    (rep / "sim_grid.json").write_text(json.dumps(grid, separators=(",", ":")))
    long = pd.concat({k: v.rename_axis("date").stack().rename("weight") for k, v in targets.items()}, names=["strategy"])
    long[long.abs() > 1e-6].round(6).to_csv(rep / "account_targets.csv.gz", compression="gzip")

    mac["bill"].resample("ME").last().round(4).to_frame("bill").to_csv(rep / "bill.csv")
    flag = cfg["portfolio"]["flagship_book"]
    write_latest(cfg, runs[f"{flag}|forecast"]["weights"], uni, px)

    # overfitting across every version of the portfolio (three variants plus the attribution steps)
    vk = [k for k in mret if k.split("|")[0] in PROFILES or k.startswith("attr|")]
    pbo_mix = stats.pbo_cscv(mret[vk].dropna().apply(stats.monthly))
    hs = cfg["backtest"]["holdout_start"]
    meta = {
        "generated": str(pd.Timestamp.today().date()),
        "prices_last": str(px.index[-1].date()),
        "first_rebalance": str(inputs[0].date.date()),
        "last_rebalance": str(inputs[-1].date.date()),
        "holdout_start": hs,
        "n_stocks": len(stocks),
        "n_rebalances": len(inputs),
        "universe": cfg["data"]["universe"],
        "flagship_book": flag,
        "curvecast_sha": cfg["siblings"]["curvecast_sha"],
        "pairtrade_sha": cfg["siblings"]["pairtrade_sha"],
        "pbo_book": pbo, "pbo_profiles": pbo_mix,
        "rulebook": {"all": rbk.trade_stats(rbo["trades"]),
                     "pre_2019": rbk.trade_stats(rbo["trades"][rbo["trades"].entry < hs]),
                     "since_2019": rbk.trade_stats(rbo["trades"][rbo["trades"].entry >= hs]),
                     "in_book": rbk.trade_stats(rbo["accepted"]),
                     "drivers_now": {k: (None if pd.isna(v) else int(v)) for k, v in rbo["states"].iloc[-1].items()}},
    }
    (rep / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("study done: %s", rep)


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1, default=float))
