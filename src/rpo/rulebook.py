"""Rulebook v2 from the Portfolio Engine project, as a walk-forward trading rule.

Implements the price-testable part of the rulebook (Rulebook_v2_and_Drivers.md) unchanged:

- Universe gate: U1 (50-day average dollar volume of at least $5M), U3 (120 days of history).
- Setups: S1 panic reclaim, S2 driver-confirmed reclaim, S3 power day, S4 new high
  (S5, the dated binary catalyst, needs a trial calendar and is not testable on prices).
- Filters: F1 (driver below its 50-day average blocks the signal), F2 (a reclaim needs a
  panic or a confirmed driver), F3 (half size when two or more peers fired in 20 sessions).
- Exits: X1 initial stop, X2 trend stop, X3 climax mode with a 10-day exit, X5 driver exit.
- Sizing: full size with a named driver, half without; half for S1 in biotech and for F3.

Drivers. Bitcoin's state is the bitcoin price against its 50-day average, as in the rulebook.
The other three drivers have no single daily series, so each is an equal-weighted index of its
list (the stocks in Rulebook_v2_and_Drivers.md) compared with its own 50-day average; breadth
(the share of the list above its 50-day average) is reported alongside. A driver whose series
does not exist yet on a date (bitcoin before September 2014) counts as no named driver.

Every signal uses closes up to day t only and is traded at a later close (``delay``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DRIVERS = ["AI server spending", "Bitcoin", "AI power demand", "Flash-memory prices"]
BIOTECH = ["BNTX", "NVAX", "MDGL", "SMMT", "PRAX", "ALT", "AXSM", "SRPT", "INSM", "VRTX", "REGN", "ALNY", "BIIB",
           "INCY", "EXEL", "NBIX", "IONS", "BMRN", "ARWR", "CRSP", "NTLA", "BEAM", "RARE", "ACAD", "APLS", "BCRX",
           "HALO", "KRYS", "LEGN", "RCKT", "TGTX", "IOVA", "IMVT", "GERN", "PTCT", "NKTR", "MRNA", "VKTX", "SLS",
           "XERS", "CDNA", "CAPR"]
SETUP_PRIORITY = {"S1": 0, "S2": 1, "S3": 2, "S4": 3}


def driver_of(tickers, drivers_map: pd.DataFrame) -> pd.Series:
    """Each stock's driver: the first list it appears in (the scan code's convention); 'Biotech' or 'None'."""
    first = drivers_map.drop_duplicates("ticker", keep="first").set_index("ticker")["driver"]
    out = {}
    for t in tickers:
        out[t] = first.get(t, "Biotech" if t in BIOTECH else "None")
    return pd.Series(out, name="driver")


def driver_states(driver_prices: pd.DataFrame, drivers_map: pd.DataFrame, index: pd.DatetimeIndex,
                  bitcoin: str, sma: int = 50, min_members: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily driver state (1 on, 0 off, NaN unknown) and breadth, on the stock calendar."""
    states, breadth = {}, {}
    for d in DRIVERS:
        if d == "Bitcoin":
            b = driver_prices[bitcoin].dropna()
            on = (b > b.rolling(sma).mean()).astype(float).where(b.rolling(sma).mean().notna())
            states[d] = on.reindex(index.union(on.index)).ffill().reindex(index)
        else:
            members = [t for t in drivers_map.loc[drivers_map.driver == d, "ticker"] if t in driver_prices]
            px = driver_prices[members].reindex(index).ffill(limit=5)
            r = px.pct_change(fill_method=None)
            n = r.notna().sum(axis=1)
            idx = (1 + r.mean(axis=1).fillna(0)).cumprod().where(n >= min_members)
            m = idx.rolling(sma, min_periods=sma).mean()
            states[d] = (idx > m).astype(float).where(m.notna())
        members = [t for t in drivers_map.loc[drivers_map.driver == d, "ticker"] if t in driver_prices]
        px = driver_prices[members].reindex(index).ffill(limit=5)
        above = (px > px.rolling(sma).mean()).where(px.rolling(sma).mean().notna())
        breadth[d] = above.mean(axis=1)
    return pd.DataFrame(states), pd.DataFrame(breadth)


@dataclass
class Signals:
    setup: pd.DataFrame          # setup code per (day, stock) where a candidate fired before filters, else ""
    passed: pd.DataFrame         # bool: survived F1/F2
    size: pd.DataFrame           # size multiplier k (1 or 0.5 or 0.25)


def compute_signals(close: pd.DataFrame, volume: pd.DataFrame, spy: pd.Series, drivers: pd.Series,
                    states: pd.DataFrame, rb: dict) -> Signals:
    c, v = close, volume.reindex_like(close)
    sma50 = c.rolling(50, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=rb["min_history"]).mean()
    avgv = v.rolling(50, min_periods=20).mean()
    dv50 = (c * v).rolling(50, min_periods=20).mean()
    hist = c.notna().cumsum()
    ok = (hist >= rb["min_history"]) & (dv50 >= rb["min_dollar_volume"])                  # U1, U3
    ret = c.pct_change(fill_method=None)

    spy = spy.reindex(c.index).ffill()
    spy_dd = spy / spy.rolling(252, min_periods=126).max() - 1
    panic = spy_dd.rolling(rb["panic_window"], min_periods=1).min() <= rb["panic_drawdown"]
    stock_dd = c / c.rolling(252, min_periods=rb["min_history"]).max() - 1
    deep = stock_dd.rolling(rb["stock_window"], min_periods=1).min() <= rb["stock_drawdown"]
    reclaim = (c > sma50) & (c.shift(1) <= sma50.shift(1)) & (v >= avgv)

    # driver state per stock and day: 1 on, 0 off, NaN no named driver (yet)
    dstate = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
    for t in c.columns:
        d = drivers.get(t, "None")
        if d in states:
            dstate[t] = states[d]
    has_driver = dstate.notna()
    on = dstate == 1

    s1 = reclaim & deep & panic.to_numpy()[:, None]
    s2 = reclaim & deep & ~panic.to_numpy()[:, None] & has_driver & on
    s3 = (ret >= rb["power_day_return"]) & (v >= rb["power_day_volume"] * avgv) & (c > sma50) & (c > sma200)
    hi52 = c >= c.rolling(252, min_periods=rb["min_history"]).max()
    prior_hi = hi52.shift(1).astype(float).rolling(rb["new_high_gap"], min_periods=1).max().fillna(0) > 0
    biotech = pd.Series([drivers.get(t) == "Biotech" for t in c.columns], index=c.columns)
    s4 = hi52 & ~prior_hi & (v >= rb["new_high_volume"] * avgv) & ~biotech.to_numpy()[None, :]

    setup = pd.DataFrame("", index=c.index, columns=c.columns)
    for code, m in (("S4", s4), ("S3", s3), ("S2", s2), ("S1", s1)):   # later assignment wins: S1 has priority
        setup = setup.mask(m.fillna(False) & ok.fillna(False), code)
    fired = setup != ""
    # F1: a driver-linked stock is blocked while its driver is off (also covers reclaims under F2)
    passed = fired & ~(has_driver & ~on)
    size = pd.DataFrame(np.where(has_driver & on, 1.0, 0.5), index=c.index, columns=c.columns)
    size = size.where(~((setup == "S1") & biotech.to_numpy()[None, :]), size * 0.5)
    # F3: halve when two or more peers in the same theme fired in the last 20 sessions
    theme = drivers.reindex(c.columns)
    for d in set(theme) - {"None"}:
        cols = list(theme.index[theme == d])
        if len(cols) < 2:
            continue
        f = passed[cols].astype(int)
        recent = f.shift(1).rolling(rb["crowd_window"], min_periods=1).max().fillna(0)
        peers = recent.sum(axis=1).to_numpy()[:, None] - recent.to_numpy()
        crowd = pd.DataFrame(peers >= rb["crowd_peers"], index=c.index, columns=cols)
        size[cols] = size[cols].where(~crowd, size[cols] * 0.5)
    return Signals(setup=setup, passed=passed, size=size)


def trade_list(close: pd.DataFrame, sig: Signals, states: pd.DataFrame, drivers: pd.Series, rb: dict,
               delay: int = 1, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Every rule trade (no capital limit): signal day, entry and exit at a later close, size, exit reason."""
    c = close.to_numpy()
    idx = close.index
    sma10 = close.rolling(10, min_periods=10).mean().to_numpy()
    sma50 = close.rolling(50, min_periods=50).mean().to_numpy()
    sma200 = close.rolling(200, min_periods=rb["min_history"]).mean().to_numpy()
    passed = sig.passed.to_numpy()
    setup = sig.setup.to_numpy()
    size = sig.size.to_numpy()
    n = len(idx)
    i_start = 0 if start is None else int(idx.searchsorted(start))
    rows = []
    for j, t in enumerate(close.columns):
        d = drivers.get(t, "None")
        dstate = states[d].to_numpy() if d in states else np.full(n, np.nan)
        i = i_start
        while i < n - delay:
            if not passed[i, j]:
                i += 1
                continue
            e = i + delay
            px0 = c[e, j]
            if not np.isfinite(px0):
                i += 1
                continue
            peak, climax, reason, x = px0, False, "open", n - 1
            for k in range(e + 1, n):
                p = c[k, j]
                if not np.isfinite(p):
                    continue
                peak = max(peak, p)
                if np.isfinite(sma200[k, j]) and p >= (1 + rb["climax"]) * sma200[k, j]:
                    climax = True
                if p <= px0 * (1 + rb["stop_loss"]):
                    reason, x = "X1 stop", k
                elif not climax and np.isfinite(sma50[k, j]) and p < sma50[k, j] and p <= peak * (1 + rb["trend_giveback"]):
                    reason, x = "X2 trend", k
                elif climax and np.isfinite(sma10[k, j]) and p < sma10[k, j]:
                    reason, x = "X3 climax", k
                elif climax and dstate[k] == 0:
                    reason, x = "X5 driver", k
                if reason != "open":
                    break
            xe = min(x + delay, n - 1) if reason != "open" else n - 1
            rows.append({"ticker": t, "driver": d, "setup": setup[i, j], "signal": idx[i], "entry": idx[e],
                         "exit_signal": idx[x], "exit": idx[xe], "reason": reason, "k": size[i, j],
                         "entry_px": px0, "exit_px": c[xe, j], "ret": c[xe, j] / px0 - 1})
            i = xe + 1          # only a fresh trigger after the exit opens a new trade (X6 not adopted)
    return pd.DataFrame(rows)


def slot_weights(trades: pd.DataFrame, close: pd.DataFrame, slots: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily weights of the rulebook book: each trade takes k slots of 1/slots of equity at entry and drifts.

    New trades are taken in signal order (S1 first, then larger size) while free slots remain.
    Returns (weights at each close after trading, accepted trades).
    """
    idx = close.index
    ret = close.pct_change(fill_method=None).fillna(0.0)
    if trades.empty:
        return pd.DataFrame(0.0, index=idx, columns=close.columns), trades
    tr = trades.assign(pri=trades.setup.map(SETUP_PRIORITY)).sort_values(["entry", "pri", "k"],
                                                                         ascending=[True, True, False])
    by_entry = {d: g for d, g in tr.groupby("entry")}
    cols = {t: i for i, t in enumerate(close.columns)}
    R = ret.to_numpy()
    W = np.zeros((len(idx), len(cols)))
    pos = {}                                   # ticker -> (weight in equity terms, slots used, exit date)
    accepted = []
    cash_w = 1.0
    for i, d in enumerate(idx):
        if pos:                                # drift
            vals = {t: w * (1 + R[i, cols[t]]) for t, (w, s, x) in pos.items()}
            tot = sum(vals.values()) + cash_w
            pos = {t: (vals[t] / tot, s, x) for t, (w, s, x) in pos.items()}
            cash_w = cash_w / tot
        for t in [t for t, (w, s, x) in pos.items() if x == d]:
            cash_w += pos.pop(t)[0]
        if d in by_entry:
            used = sum(s for w, s, x in pos.values())
            for _, r in by_entry[d].iterrows():
                if r.ticker in pos or used + r.k > slots + 1e-9:
                    continue
                w = min(r.k / slots, cash_w)
                if w <= 0:
                    continue
                pos[r.ticker] = (w, r.k, r.exit)
                cash_w -= w
                used += r.k
                accepted.append(r.drop("pri"))
        for t, (w, _s, _x) in pos.items():
            W[i, cols[t]] = w
    return pd.DataFrame(W, index=idx, columns=close.columns), pd.DataFrame(accepted)


def profit_factor(r: pd.Series) -> float:
    g, lo = r[r > 0].sum(), -r[r < 0].sum()
    return float(g / lo) if lo > 0 else float("inf")


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0, "win_rate": np.nan, "mean": np.nan, "profit_factor": np.nan}
    r = trades["ret"]
    return {"trades": int(len(r)), "win_rate": float((r > 0).mean()), "mean": float(r.mean()),
            "median": float(r.median()), "profit_factor": profit_factor(r)}


# ----------------------------------------------------------------------------- books for the race

def build(cfg, close: pd.DataFrame, volume: pd.DataFrame, spy: pd.Series, drivers_map: pd.DataFrame,
          driver_prices: pd.DataFrame, start) -> dict:
    """Everything the study needs from the rulebook: driver states, trades and the slot book."""
    rb = cfg["rulebook"]
    drivers = driver_of(close.columns, drivers_map)
    states, breadth = driver_states(driver_prices, drivers_map, close.index, rb["bitcoin_symbol"], rb["driver_sma"])
    sig = compute_signals(close, volume.reindex_like(close), spy, drivers, states, rb)
    trades = trade_list(close, sig, states, drivers, rb, delay=cfg["backtest"]["delay"], start=pd.Timestamp(start))
    W, accepted = slot_weights(trades, close, rb["slots"])
    return {"drivers": drivers, "states": states, "breadth": breadth, "trades": trades, "accepted": accepted,
            "weights": W}


def _min_var(sigma: np.ndarray, cap: float) -> np.ndarray:
    import cvxpy as cp

    n = len(sigma)
    if n == 1:
        return np.ones(1)
    cap = max(cap, 1.0 / n)
    w = cp.Variable(n)
    s = (sigma + sigma.T) / 2 + 1e-10 * np.eye(n)
    cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(s))), [cp.sum(w) == 1, w >= 0, w <= cap]).solve()
    x = np.clip(np.asarray(w.value).ravel(), 0, None) if w.value is not None else np.full(n, 1 / n)
    return x / x.sum()


def optimized_targets(W: pd.DataFrame, inputs, close: pd.DataFrame, cap: float = 0.4) -> pd.DataFrame:
    """Rulebook picks, sized by minimum variance on the forecast covariance.

    On each day the rulebook's holdings change, the names it holds are re-weighted by minimum
    variance under the latest month-end forecast covariance (VIX-HAR market risk plus pooled HAR
    stock risk), keeping the rulebook's invested share. Names too new for the covariance get a
    diagonal entry from their trailing 66-day variance.
    """
    held = W.abs() > 1e-9
    chg = held.ne(held.shift(1)).any(axis=1)
    days = W.index[chg.to_numpy()]
    dates = pd.DatetimeIndex([mi.date for mi in inputs])
    ret = close.pct_change(fill_method=None)
    var66 = ret.rolling(66, min_periods=20).var() * 252
    rows = {}
    for d in days:
        names = list(W.columns[held.loc[d].to_numpy()])
        if not names:
            rows[d] = pd.Series(0.0, index=W.columns)
            continue
        k = dates.searchsorted(d, side="right") - 1
        sig = np.diag(var66.loc[d, names].fillna(0.25).clip(lower=1e-4).to_numpy())
        if k >= 0:
            mi = inputs[k]
            pos = {t: j for j, t in enumerate(mi.names)}
            inn = [i for i, t in enumerate(names) if t in pos]
            if inn:
                ix = np.array([pos[names[i]] for i in inn])
                sig[np.ix_(inn, inn)] = mi.fc["sigma"][np.ix_(ix, ix)]
        x = _min_var(sig, cap) * float(W.loc[d].sum())
        rows[d] = pd.Series(x, index=names).reindex(W.columns).fillna(0.0)
    return pd.DataFrame(rows).T


def driver_filter(weights: pd.DataFrame, states: pd.DataFrame, drivers: pd.Series) -> pd.DataFrame:
    """F1 applied to a monthly book: drop names whose named driver is off, spread their weight pro rata."""
    out = {}
    for d, w in weights.iterrows():
        w = w.fillna(0.0)
        st = states.reindex([d]).iloc[0] if d in states.index else states.loc[:d].iloc[-1]
        drv = drivers.reindex(w.index)
        off = np.array([(x in st.index) and st[x] == 0 for x in drv])
        w2 = w.where(~off, 0.0)
        out[d] = w2 / w2.sum() * w.sum() if w2.sum() > 0 else w
    return pd.DataFrame(out).T
