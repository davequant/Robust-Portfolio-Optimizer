"""Stock-book walk-forward: monthly inputs, every allocation rule, daily book returns after costs.

Timeline at each month-end t: inputs use prices up to t; weights are traded at the close
``delay`` days later and then drift with prices until the next trade. The trade pays a
proportional cost on turnover measured against the drifted weights.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import allocators as al
from .config import Config
from .risk import DAYS, PooledHAR, ledoit_wolf, market_variance_forecast, single_index_cov
from .views import credibility_from_slopes, fama_macbeth_slopes, momentum_scores

log = logging.getLogger(__name__)


@dataclass
class MonthInputs:
    date: pd.Timestamp
    names: list
    hist: dict = field(default_factory=dict)      # sigma, mu, omega, scenarios
    fc: dict = field(default_factory=dict)
    prior: np.ndarray | None = None
    beta: np.ndarray | None = None
    mkt_var_fc: float = float("nan")
    cred_b: float = 0.0
    cred_low: float = 0.0


def month_ends(index: pd.DatetimeIndex, start: str) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    me = s.groupby(index.to_period("M")).last()
    return pd.DatetimeIndex(me[me >= pd.Timestamp(start)].to_numpy())


def all_month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).last().to_numpy())


def build_inputs(cfg: Config, prices: pd.DataFrame, stocks: list[str], macro: pd.DataFrame) -> list[MonthInputs]:
    """Historical and forecast inputs for every rebalance date (shared by all rules)."""
    bt, rk, vw, alc = cfg["backtest"], cfg["risk"], cfg["views"], cfg["allocators"]
    px = prices[stocks]
    ret = px.pct_change(fill_method=None)
    mkt = prices["SPY"].pct_change(fill_method=None)
    allme = all_month_ends(prices.index)
    rebal = month_ends(prices.index, bt["start"])
    rebal = rebal[rebal < prices.index[-1 - bt["delay"]]]

    log.info("market variance forecast (VIX-HAR)")
    mvf = market_variance_forecast(macro["VIX"], mkt, rk["vol_horizon"], rk["har_refit_every"], rk["vrp_window"])

    log.info("pooled HAR on idiosyncratic variance")
    # residuals vs SPY with a trailing 1-year beta, lagged so day t uses betas known at t-1
    cov_rm = ret.rolling(bt["lookback"], min_periods=126).cov(mkt)
    var_m = mkt.rolling(bt["lookback"], min_periods=126).var()
    beta_roll = cov_rm.div(var_m, axis=0).shift(1)
    resid = ret - beta_roll.mul(mkt, axis=0)
    har = PooledHAR(resid, allme, rk["vol_horizon"])
    har_tot = PooledHAR(ret, allme, rk["vol_horizon"])

    log.info("momentum and its Fama-MacBeth record")
    mom = momentum_scores(px, allme, vw["momentum_lookback"], vw["momentum_skip"])
    pos = prices.index.get_indexer(allme)
    mret = pd.DataFrame(px.to_numpy()[pos], index=allme, columns=stocks).pct_change(fill_method=None).shift(-1)
    out: list[MonthInputs] = []
    rv = np.sqrt(np.exp(har_tot.X[:, :, 1]))  # 66-day realised vol, annualised, (M, N)
    sig_m = pd.DataFrame(rv, index=allme, columns=stocks) / np.sqrt(12)
    signal = mom * sig_m.reindex(mom.index)          # z-score times monthly vol: return units
    slopes = fama_macbeth_slopes(signal, mret)
    slope_known = pd.Series(slopes.values, index=[allme[allme.get_loc(t) + 1] for t in slopes.index])

    lb, minh = bt["lookback"], bt["min_history"]
    counts = px.notna().cumsum()
    ewm_vol = ret.ewm(alpha=0.06, min_periods=60).std()

    for t in rebal:
        i = prices.index.get_loc(t)
        ok = (counts.iloc[i] >= minh) & px.iloc[i].notna() & ret.iloc[i - lb + 1:i + 1].notna().all()
        names = list(ok[ok].index)
        r = ret.iloc[i - lb + 1:i + 1][names].to_numpy()
        m = mkt.iloc[i - lb + 1:i + 1].to_numpy()
        n = len(names)
        sig_h = ledoit_wolf(r) * DAYS
        mu_h = r.mean(0) * DAYS
        w_eq = np.full(n, 1 / n)
        prior = alc["risk_aversion"] * sig_h @ w_eq

        mi = MonthInputs(t, names, prior=prior)
        mi.hist = {"sigma": sig_h, "mu": mu_h, "omega": np.diag(sig_h) * DAYS / lb, "scenarios": r,
                   "prior": prior}

        # forecast risk
        har.fit(t)
        idio = har.predict(t)[names].to_numpy()
        e_fallback = np.var(r - np.outer(m, np.ones(n)), axis=0) * DAYS
        idio = np.where(np.isfinite(idio), idio, e_fallback)
        mv = float(mvf.iloc[i]) if np.isfinite(mvf.iloc[i]) else float(np.var(m) * DAYS)
        sig_f, beta = single_index_cov(r, m, mv, idio, rk["shrink_residual"])
        mi.beta, mi.mkt_var_fc = beta, mv

        # forecast views: momentum with earned confidence
        cred = credibility_from_slopes(slope_known[slope_known.index <= t].iloc[-vw["ic_window"]:].to_numpy(),
                                       vw["conformal_level"])
        s_t = signal.loc[t, names].fillna(0).to_numpy() if t in signal.index else np.zeros(n)
        prior_f = alc["risk_aversion"] * sig_f @ w_eq       # equilibrium under the forecast covariance
        mu_f = prior_f + 12 * cred.b * s_t
        se = cred.se if np.isfinite(cred.se) else 0.0
        om_f = (12 * se * s_t) ** 2 + 1e-8
        # filtered historical scenarios: standardised by trailing EWMA vol, rescaled to the forecast vol
        ev = ewm_vol.iloc[i - lb + 1:i + 1][names].to_numpy()
        ev = np.where(np.isfinite(ev) & (ev > 0), ev, np.nanmean(ev))
        f_daily = np.sqrt(np.diag(sig_f) / DAYS)
        scen_f = r / ev * f_daily
        mi.fc = {"sigma": sig_f, "mu": mu_f, "omega": om_f, "scenarios": scen_f, "prior": prior_f}
        mi.cred_b, mi.cred_low = cred.b, cred.b_low
        out.append(mi)
    log.info("inputs ready: %d rebalances, %d to %d stocks", len(out), min(len(x.names) for x in out),
             max(len(x.names) for x in out))
    return out


# ----------------------------------------------------------------------------- running a rule

def run_rule(method: str, mode: str, inputs: list[MonthInputs], prices: pd.DataFrame, cfg: Config,
             cost_in_objective: bool = True) -> dict:
    """Weights at each rebalance and the daily gross book return and turnover, for one rule."""
    bt, alc = cfg["backtest"], cfg["allocators"]
    cost = bt["stock_cost_bps"] / 1e4
    px = prices
    ret = px.pct_change(fill_method=None)
    weights, prev_w, prev_names = {}, None, None
    trade_dates, turnovers = [], []
    gross = pd.Series(0.0, index=prices.index)
    idx = prices.index
    for k, mi in enumerate(inputs):
        names = mi.names
        if mode == "forecast":
            d = mi.fc
        elif mode == "fcrisk":                     # forecast covariance, no return views
            d = dict(mi.fc, mu=mi.fc["prior"], omega=np.full(len(names), 1e-8))
        else:
            d = mi.hist
        if prev_w is None:
            w_prev = np.zeros(len(names))
        else:
            w_prev = prev_w.reindex(names).fillna(0.0).to_numpy()
            if w_prev.sum() > 0:
                w_prev = w_prev / w_prev.sum()
        inp = al.BookInputs(sigma=d["sigma"], mu=d["mu"], prior=d["prior"], omega=d["omega"],
                            scenarios=d["scenarios"], w_prev=w_prev, cap=bt["max_weight"],
                            cost=cost if (cost_in_objective and prev_w is not None) else 0.0,
                            risk_aversion=alc["risk_aversion"], kappa=alc["robust_kappa"],
                            dro_radius=alc["dro_radius"], cvar_alpha=alc["cvar_alpha"])
        try:
            w = al.allocate(method, inp)
        except Exception as e:  # keep the previous book if a solve fails
            log.warning("%s/%s %s failed (%s): holding", method, mode, mi.date.date(), e)
            w = w_prev if w_prev.sum() > 0 else np.full(len(names), 1 / len(names))
        weights[mi.date] = pd.Series(w, index=names)
        i0 = idx.get_loc(mi.date) + bt["delay"]                          # trade at this close
        i1 = (idx.get_loc(inputs[k + 1].date) + bt["delay"]) if k + 1 < len(inputs) else len(idx) - 1
        turnovers.append(float(np.abs(w - w_prev).sum()))
        trade_dates.append(idx[i0])
        # hold from i0 to i1 with drift
        r = ret.iloc[i0 + 1:i1 + 1][names].fillna(0.0).to_numpy()
        growth = np.cumprod(1 + r, axis=0)
        val = growth @ w
        prev_val = np.concatenate([[1.0], val[:-1]])
        gross.iloc[i0 + 1:i1 + 1] = val / prev_val - 1
        end_w = w * growth[-1] / val[-1] if len(val) else w
        prev_w = pd.Series(end_w, index=names)
        prev_names = names
    del prev_names
    first = idx[idx.get_loc(inputs[0].date) + bt["delay"] + 1]
    gross = gross.loc[first:]
    to = pd.Series(turnovers, index=pd.DatetimeIndex(trade_dates))
    return {"method": method, "mode": mode, "gross": gross, "turnover": to,
            "weights": pd.DataFrame(weights).T}


def book_info(inputs: list[MonthInputs], weights: pd.DataFrame) -> pd.DataFrame:
    """Forecast beta and variance of the book at each rebalance (used by the top-level mix)."""
    rows = {}
    for mi in inputs:
        if mi.date not in weights.index:
            continue
        w = weights.loc[mi.date, mi.names].fillna(0).to_numpy()
        rows[mi.date] = {"beta": float(w @ mi.beta), "var_fc": float(w @ mi.fc["sigma"] @ w),
                         "var_hist": float(w @ mi.hist["sigma"] @ w), "mkt_var": mi.mkt_var_fc,
                         "cred_b": mi.cred_b, "cred_low": mi.cred_low,
                         "n_eff": float(1 / (w ** 2).sum()), "max_w": float(w.max())}
    return pd.DataFrame(rows).T


def net_returns(res: dict, cost_bps: float) -> pd.Series:
    r = res["gross"].copy()
    to = res["turnover"]
    to = to[to.index.isin(r.index)]
    # the trade happens at the close of the trade date; charge it on that day
    r.loc[to.index] -= to * cost_bps / 1e4
    return r


_SHARED: dict = {}


def _worker(args):
    method, mode, cost_in_objective = args
    return run_rule(method, mode, _SHARED["inputs"], _SHARED["prices"], _SHARED["cfg"], cost_in_objective)


def run_all(cfg: Config, inputs: list[MonthInputs], prices: pd.DataFrame, jobs: list[tuple],
            workers: int = 4) -> list[dict]:
    """Run (method, mode, cost_in_objective) jobs in parallel worker processes (fork)."""
    import multiprocessing as mp

    _SHARED.update(inputs=inputs, prices=prices, cfg=cfg)
    if workers <= 1:
        return [_worker(j) for j in jobs]
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        return list(ex.map(_worker, jobs))


# ----------------------------------------------------------------------------- event-driven books

def drift_targets(targets: pd.DataFrame, ret: pd.DataFrame) -> pd.DataFrame:
    """Daily weights from target weights set at the close of each row's date, drifting in between.

    Target rows may sum to less than one: the rest is cash (earning nothing inside the book; the
    account engine pays the bill rate on it).
    """
    idx = ret.index
    cols = list(targets.columns)
    R = ret.reindex(columns=cols).fillna(0.0).to_numpy()
    T = targets.reindex(columns=cols).fillna(0.0)
    tpos = {d: i for i, d in enumerate(T.index)}
    W = np.zeros((len(idx), len(cols)))
    w = np.zeros(len(cols))
    cash = 1.0
    for i, d in enumerate(idx):
        if w.any():
            v = w * (1 + R[i])
            tot = v.sum() + cash
            w, cash = v / tot, cash / tot
        if d in tpos:
            w = T.iloc[tpos[d]].to_numpy().copy()
            cash = 1.0 - w.sum()
        W[i] = w
    return pd.DataFrame(W, index=idx, columns=cols)


def daily_book(W: pd.DataFrame, ret: pd.DataFrame) -> dict:
    """Gross daily return and turnover of a book whose weights after each close are ``W``.

    Same output shape as :func:`run_rule`, so event-driven books enter the race like the rest.
    """
    R = ret.reindex(index=W.index, columns=W.columns).fillna(0.0)
    prev = W.shift(1).fillna(0.0)
    gross = (prev * R).sum(axis=1)
    drifted = prev * (1 + R)
    drifted = drifted.div((1 + gross), axis=0)
    turn = (W - drifted).abs().sum(axis=1)
    active = W.abs().sum(axis=1) > 0
    first = active.idxmax() if active.any() else W.index[0]
    gross = gross.loc[first:].iloc[1:]
    turn = turn.loc[first:]
    turn = turn[turn > 1e-9]
    held = W.loc[turn.index]
    return {"gross": gross, "turnover": turn, "weights": held}
