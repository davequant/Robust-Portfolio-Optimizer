"""Day-by-day account engine with the Portfolio Engine's four profiles.

A strategy supplies target weights (fractions of the account's invested budget) and the days it
rebalances. The account then trades them the way the Portfolio Engine does:

- **Cash per position.** The profile invests ``alloc`` of equity (Conservative 25%, Retail
  Baseline 50%, Aggressive 100%); leverage multiplies it, so Baseline at 2x has 100% of equity
  exposed. What is not invested stays in cash and earns the T-bill rate.
- **Order caps.** Each order is at most the profile's dollar ticket and its share of the stock's
  dollar volume (the lower of that day's and the 20-day average, as in rulebook section 5). What
  does not fit stays in cash; an order is never spread over several days.
- **Costs.** Slippage on every dollar traded (per side) and a fixed fee per order. Whole shares
  only, except at Hedge-Fund Level.
- **Margin.** Borrowing (cash below zero) costs ``margin_rate`` a year. At each close, if equity
  falls below ``maintenance`` of the positions' value, every position is sold at that close
  (the engine's forced sale) and the account waits for the next rebalance.

Everything runs on real history: each day's actual prices and volumes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DAYS = 252


@dataclass(frozen=True)
class Profile:
    key: str
    label: str
    alloc: float          # share of equity invested before leverage
    ticket: float         # dollar cap per order
    adv_share: float      # cap per order as a share of the day's dollar volume
    slippage: float       # per side, on every dollar traded
    fee: float            # dollars per order
    fractional: bool
    default_capital: float


PROFILES = {
    "conservative": Profile("conservative", "Conservative", 0.25, 250_000, 0.0005, 0.005, 1.0, False, 100_000),
    "baseline": Profile("baseline", "Retail Baseline", 0.50, 1_000_000, 0.001, 0.0025, 1.0, False, 100_000),
    "aggressive": Profile("aggressive", "Aggressive", 1.00, 5_000_000, 0.005, 0.0075, 1.0, False, 100_000),
    "hedge_fund": Profile("hedge_fund", "Hedge-Fund Level", 1.00, np.inf, np.inf, 0.0, 0.0, True, 100_000_000),
}
LEVERAGE = (1.0, 1.5, 2.0, 3.0)


@dataclass
class Market:
    """Daily asset data on one calendar. Assets without volume (the pairs sleeve) are never capped."""
    ret: pd.DataFrame            # daily total returns
    price: pd.DataFrame          # share prices (whole-share rounding)
    dollar_volume: pd.DataFrame  # daily dollar volume
    rf: pd.Series                # daily bill return

    def cap_volume(self) -> pd.DataFrame:
        dv = self.dollar_volume.reindex_like(self.ret)
        return np.minimum(dv, dv.rolling(20, min_periods=1).mean())


def run(weights: pd.DataFrame, rebalance: pd.DatetimeIndex, mkt: Market, profile: Profile, capital: float,
        alloc: float | None = None, leverage: float = 1.0, margin_rate: float = 0.08, maintenance: float = 0.25,
        min_trade: float = 0.002, start=None, end=None) -> dict:
    """Simulate one account. ``weights`` rows are targets on rebalance days (summing to at most 1)."""
    idx = mkt.ret.index
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    cols = list(weights.columns)
    R = mkt.ret.reindex(index=idx, columns=cols).fillna(0.0).to_numpy()
    P = mkt.price.reindex(index=idx, columns=cols).ffill().to_numpy()
    V = mkt.cap_volume().reindex(index=idx, columns=cols).to_numpy()
    V = np.where(np.isfinite(V), V, 0.0)
    no_vol = np.array([c not in mkt.dollar_volume.columns for c in cols])
    rf = mkt.rf.reindex(idx).fillna(0.0).to_numpy()
    W = weights.reindex(columns=cols).fillna(0.0)
    reb = set(pd.DatetimeIndex(rebalance))
    expo = (profile.alloc if alloc is None else alloc) * leverage

    h = np.zeros(len(cols))
    cash = float(capital)
    eq = np.empty(len(idx))
    invested = np.empty(len(idx))
    forced, n_orders, traded, fees = 0, 0, 0.0, 0.0
    capped_short = 0.0
    wrow = None
    for i, d in enumerate(idx):
        h = h * (1 + R[i])
        cash *= 1 + (rf[i] if cash > 0 else margin_rate / DAYS)
        gross = np.abs(h).sum()
        e = h.sum() + cash
        if cash < 0 and gross > 0 and e < maintenance * gross:     # forced sale at the close
            proceeds = h.sum() - profile.slippage * gross - profile.fee * np.count_nonzero(h)
            cash += proceeds
            h[:] = 0.0
            forced += 1
            e = cash
        if e <= 0:
            h[:] = 0.0
            cash = min(cash, 0.0)
            eq[i:] = 0.0
            invested[i:] = 0.0
            break
        if d in reb and d in W.index:
            wrow = W.loc[d].to_numpy()
            target = wrow * e * expo
            delta = target - h
            delta[np.abs(delta) < min_trade * e] = 0.0
            cap = np.full(len(cols), profile.ticket) if not np.isfinite(profile.adv_share) \
                else np.minimum(profile.ticket, profile.adv_share * V[i])
            cap = np.where(no_vol, np.inf, cap)
            want = np.abs(delta)
            fill = np.minimum(want, cap)
            capped_short += float(np.sum(want - fill))
            delta = np.sign(delta) * fill
            if not profile.fractional:
                good = np.isfinite(P[i]) & (P[i] > 0)
                px = np.where(good, P[i], 1.0)
                whole = np.where(good, np.trunc(delta / px) * px, 0.0)
                delta = np.where(no_vol, delta, whole)
            k = np.count_nonzero(delta)
            cost = profile.slippage * np.abs(delta).sum() + profile.fee * k
            h = h + delta
            cash -= delta.sum() + cost
            n_orders += k
            traded += float(np.abs(delta).sum())
            fees += float(cost)
        eq[i] = h.sum() + cash
        invested[i] = np.abs(h).sum() / eq[i] if eq[i] > 0 else 0.0
    equity = pd.Series(eq, index=idx)
    r = equity.pct_change().fillna(equity.iloc[0] / capital - 1)
    years = len(idx) / DAYS
    final = float(equity.iloc[-1])
    peak = equity.cummax()
    return {"equity": equity, "returns": r, "final": final,
            "cagr": (final / capital) ** (1 / years) - 1 if final > 0 else -1.0,
            "vol": float(r.std() * np.sqrt(DAYS)), "max_dd": float((equity / peak - 1).min()),
            "invested": pd.Series(invested, index=idx), "avg_invested": float(np.mean(invested)),
            "forced_sales": forced, "orders": n_orders, "costs": fees, "traded": traded,
            "unfilled": capped_short, "exposure": expo}


def rebalance_days(weights: pd.DataFrame) -> pd.DatetimeIndex:
    """Days on which the set of holdings changes (entries and exits of an event-driven strategy)."""
    held = weights.abs() > 1e-9
    chg = held.ne(held.shift(1)).any(axis=1)
    chg.iloc[0] = bool(held.iloc[0].any())
    return weights.index[chg.to_numpy()]


def replay(grid: dict, strategy: str, profile: str, capital: float, share: float, leverage: float = 1.0,
           margin_rate: float = 0.08, maintenance: float = 0.25, t0: int = 0, n: int | None = None) -> dict:
    """Monthly replay of an account from ``sim_grid.json`` (the results page's simulator, in Python).

    The grid holds, for a ladder of starting sizes, each strategy's month-end return ``r``, worst
    intra-month point ``low``, average invested share ``inv`` and the account's size at the start
    of the month ``size``, from :func:`run` at full investment. Each month the values at the
    dollars actually deployed are interpolated on log size across the ladder. With exposure ``x = share * leverage`` the positions are ``x * inv`` of equity and earn
    ``x * (r - (1 - inv) * rf)``; the rest is cash at the bill rate, or borrowing at
    ``margin_rate`` when negative. A month whose worst point takes equity below ``maintenance``
    of the positions ends in a forced sale at the level where the call is triggered.
    """
    g = grid["strategies"][strategy][profile]
    R, L, INV, SZ = (np.asarray(g[k], dtype=float) for k in ("r", "low", "inv", "size"))
    LS = np.log10(np.maximum(SZ, 1.0))
    rf = np.asarray(grid["rf"], dtype=float)
    n = len(rf) - t0 if n is None else n
    x = share * leverage
    slip = PROFILES[profile].slippage
    eq, forced = float(capital), 0
    out = np.zeros(n)
    for k in range(n):
        t = t0 + k
        if eq > 0:
            if len(R) == 1:
                r, lo, inv = R[0, t], L[0, t], INV[0, t]
            else:
                o = np.argsort(LS[:, t])
                z = np.log10(max(eq * x, 1.0))
                r, lo, inv = (np.interp(z, LS[o, t], A[o, t]) for A in (R, L, INV))
            pos = x * inv * eq
            cash = eq - pos
            rate = rf[t] if cash >= 0 else margin_rate / 12
            plo = pos * (1 + lo / inv) if inv > 1e-6 else 0.0
            debt = -cash * (1 + rate)
            if cash < 0 and plo - debt < maintenance * plo:
                # sold at the close where equity first touches the maintenance level, then cash for the month
                p_call = debt / (1 - maintenance)
                eq, forced = p_call * (1 - slip) - debt, forced + 1
            else:
                eq = eq + x * eq * (r - (1 - inv) * rf[t]) + cash * rate
            eq = eq if eq >= 1 else 0.0
        out[k] = eq
    months = pd.PeriodIndex(grid["months"][t0:t0 + n], freq="M").to_timestamp("M")
    return {"equity": pd.Series(out, index=months), "forced_sales": forced}
