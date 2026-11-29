"""Top-level mix: stock book + Treasuries (IEF) + PairTrade sleeve + cash, per risk profile.

At each month-end the mix solves

    max  mu'x / 12 - kappa * ||se * x|| / 12 - spread * leverage / 12 - cost * |x - x_prev|
    s.t. x' Sigma x <= target_vol^2,  0 <= x <= sleeve caps,  gross <= max_gross

where x are sleeve weights (cash is the remainder; negative cash is borrowed at the bill rate
plus a spread). ``mu`` and ``Sigma`` come either from history or from the forecasters:

- risk "hist": 3-year sample covariance of daily excess returns.
- risk "forecast": stock-book variance from the forecast covariance, HAR forecasts for the IEF
  and pairs sleeves, 3-year correlations.
- returns "prior": equity premium x book beta, CurveCast's historical-mean bond forecast, zero
  for pairs.
- returns "hist": expanding historical means.
- returns "forecast": prior + b * (forecast - prior) with b earned from each forecaster's record
  (CurveCast for IEF, a trailing-mean forecast for pairs); robust uses the lower credibility bound.

A drawdown brake halves the target volatility while the portfolio is below the profile's limit.
Within a month the sleeve mix is held constant (daily rebalanced), a standard simplification.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from .config import Config
from .risk import DAYS, univariate_har
from .views import mincer_zarnowitz

SLEEVES = ["equity", "bonds", "pairs"]


@dataclass
class MixSpec:
    profile: str
    risk: str = "forecast"        # hist | forecast
    returns: str = "forecast"     # prior | hist | forecast
    robust: bool = True
    pairs: bool = True
    cost_control: bool = True
    optimize: bool = True         # False: inverse-vol sleeves scaled to the target (naive risk targeting)
    fixed: dict | None = None     # fixed weights (e.g. 60/40), no targeting


@dataclass
class MarketData:
    rf: pd.Series                 # daily bill return
    ief: pd.Series                # daily IEF total return
    spy: pd.Series
    pairs: pd.Series              # daily pairs-sleeve return (already scaled to its leverage)
    bond_fc: pd.DataFrame         # CurveCast forecast / actual / known (monthly, origin-dated)
    bond_prior: pd.Series         # CurveCast historical-mean forecast (monthly)


def load_market(cfg: Config, prices: pd.DataFrame, macro: pd.DataFrame) -> MarketData:
    from .data.sources import load_bond_forecasts, load_pairs_sleeve

    idx = prices.index
    bill = macro["bill"].reindex(idx).ffill() / 100
    rf = (bill.shift(1) / DAYS).fillna(0.0)
    pairs = load_pairs_sleeve(cfg).reindex(idx) * cfg["portfolio"]["pairs_leverage"]
    f = pd.read_csv(cfg.data_dir / "curvecast_forecasts.csv.gz", parse_dates=["date"])
    s = cfg["siblings"]
    prior = f[(f.model == "hist_mean") & (f.maturity == s["curvecast_maturity"])].set_index("date")["forecast"]
    return MarketData(rf=rf, ief=prices["IEF"].pct_change(fill_method=None), spy=prices["SPY"].pct_change(fill_method=None),
                      pairs=pairs, bond_fc=load_bond_forecasts(cfg), bond_prior=prior.sort_index())


class MixEngine:
    """Shared per-month quantities for every mix run built on one stock book."""

    def __init__(self, cfg: Config, md: MarketData, book_ret: pd.Series, book_info: pd.DataFrame,
                 rebal: pd.DatetimeIndex):
        self.cfg, self.md = cfg, md
        idx = md.ief.index                                   # full daily calendar, not just the book's life
        self.idx = idx
        self.rebal = rebal
        rf = md.rf.reindex(idx).fillna(0.0)
        self.rf = rf
        self.spy_ex = md.spy.reindex(idx) - rf
        book = book_ret.reindex(idx)
        # before the book's first trade, its history is proxied by the S&P 500 (used only for
        # covariance and mean estimates at the first rebalances, never for returns)
        self.ex_est = pd.DataFrame({"equity": (book - rf).fillna(self.spy_ex), "bonds": md.ief.reindex(idx) - rf,
                                    "pairs": md.pairs.reindex(idx)})
        self.ex = pd.DataFrame({"equity": book - rf, "bonds": md.ief.reindex(idx) - rf,
                                "pairs": md.pairs.reindex(idx)})
        self.book_info = book_info.reindex(rebal).ffill()   # beta, var_fc (annual), from the book run
        sc = cfg["siblings"]
        self.dur_scale = sc["ief_duration"] / sc["curvecast_maturity"]
        ref = pd.DatetimeIndex(rebal)
        self.har_bonds = univariate_har(self.ex["bonds"].fillna(0.0), ref).reindex(ref)
        p = self.ex["pairs"].dropna()
        self.har_pairs = univariate_har(self.ex["pairs"].fillna(0.0),
                                        ref[ref >= p.index[0] + pd.Timedelta(days=400)]).reindex(ref)
        # pairs forecast: trailing 36-month mean, and the next-12-month realised mean (for its record)
        pm = (1 + self.ex["pairs"].fillna(0)).resample("ME").prod() - 1
        pm = pm[pm.index >= p.index[0]]
        self.pairs_fc = (pm.rolling(36).mean() * 12)
        self.pairs_act = (pm[::-1].rolling(12).sum()[::-1].shift(-1))
        self.pairs_known = pd.Series(self.pairs_fc.index + pd.offsets.MonthEnd(12), index=self.pairs_fc.index)

    # ------------------------------------------------------------------ inputs at t
    def _cov(self, t, cols, hedge):
        w = self.cfg["risk"]["corr_window"]
        i = self.idx.get_loc(t)
        x = self.ex_est.iloc[max(0, i - w + 1):i + 1][cols].copy()
        if "equity" in cols and hedge:
            x["equity"] = x["equity"] - hedge * self.spy_ex.iloc[max(0, i - w + 1):i + 1]
        x = x.dropna()
        return x.cov().to_numpy() * DAYS, x

    def inputs(self, t: pd.Timestamp, spec: MixSpec, prof: dict):
        cfg = self.cfg
        cols = SLEEVES if (spec.pairs and np.isfinite(self.har_pairs.get(t, np.nan))) else ["equity", "bonds"]
        info = self.book_info.loc[t]
        beta_b = float(info["beta"])
        h = prof["beta_hedge"] * beta_b                     # SPY short per unit of book
        sig_h, x = self._cov(t, cols, h)
        vol_h = np.sqrt(np.diag(sig_h))
        if spec.risk == "forecast":
            mvar = float(info["mkt_var"])
            veq = float(info["var_fc"]) - (2 * h * beta_b - h ** 2) * mvar
            vols = {"equity": np.sqrt(max(veq, 1e-6)), "bonds": np.sqrt(self.har_bonds.loc[t]),
                    "pairs": np.sqrt(self.har_pairs.get(t, np.nan))}
            v = np.array([vols[c] for c in cols])
            corr = sig_h / np.outer(vol_h, vol_h)
            sigma = corr * np.outer(v, v)
        else:
            sigma = sig_h
        vol = np.sqrt(np.diag(sigma))
        # returns
        ep = cfg["views"]["equity_premium"] * (beta_b - h)
        bf = self.md.bond_fc
        bp = float(self.md.bond_prior.asof(t)) * self.dur_scale
        prior = {"equity": ep, "bonds": bp, "pairs": 0.0}
        se = {c: 0.0 for c in cols}
        creds = {}
        if spec.returns == "prior":
            mu = prior.copy()
        elif spec.returns == "hist":
            e = self.ex_est
            mu = {c: float(e[c].loc[:t].dropna().mean() * DAYS) for c in cols}
            if "equity" in cols and h:
                mu["equity"] = float((e["equity"] - h * self.spy_ex).loc[:t].dropna().mean() * DAYS)
            yrs = {c: max(len(e[c].loc[:t].dropna()) / DAYS, 1.0) for c in cols}
            se = {c: vol_h[k] / np.sqrt(yrs[c]) for k, c in enumerate(cols)}
        else:
            mu = prior.copy()
            lvl, win = cfg["views"]["conformal_level"], cfg["views"]["error_window"]
            f_b = float(bf["forecast"].asof(t)) * self.dur_scale
            cb = mincer_zarnowitz(bf["forecast"], bf["actual"], bf["known"], t, win, lvl, overlap=12)
            creds["bonds"] = cb
            mu["bonds"] = bp + (cb.b_low if spec.robust else cb.b) * (f_b - bp)
            se["bonds"] = (cb.se if np.isfinite(cb.se) else 0.0) * abs(f_b - bp)
            if "pairs" in cols:
                f_p = float(self.pairs_fc.asof(t)) if np.isfinite(self.pairs_fc.asof(t)) else 0.0
                cp_ = mincer_zarnowitz(self.pairs_fc, self.pairs_act, self.pairs_known, t, win, lvl, overlap=12)
                creds["pairs"] = cp_
                mu["pairs"] = (cp_.b_low if spec.robust else cp_.b) * f_p
                se["pairs"] = (cp_.se if np.isfinite(cp_.se) else 0.0) * abs(f_p)
        return cols, sigma, vol, np.array([mu[c] for c in cols]), np.array([se[c] for c in cols]), h, creds

    # ------------------------------------------------------------------ solve
    def solve(self, cols, sigma, mu, se, h, prof, spec, x_prev, target):
        cfg = self.cfg
        n = len(cols)
        caps = np.array([{"equity": prof["max_equity"], "bonds": prof["max_gross"],
                          "pairs": prof["max_pairs"]}[c] for c in cols])
        gross_w = np.array([1 + h if c == "equity" else 1.0 for c in cols])
        tc = np.array([{"equity": cfg["backtest"]["stock_cost_bps"], "bonds": cfg["backtest"]["etf_cost_bps"],
                        "pairs": 0.0}[c] for c in cols]) / 1e4
        spread = cfg["financing"]["borrow_spread_bps"] / 1e4
        x = cp.Variable(n)
        lev = cp.Variable(nonneg=True)
        g = np.linalg.cholesky(sigma + 1e-10 * np.eye(n))
        kappa = cfg["allocators"]["robust_kappa"] if spec.robust else 0.0
        obj = mu @ x / 12 - kappa * cp.norm(cp.multiply(se, x), 2) / 12 - spread * lev / 12
        if spec.cost_control:
            obj -= tc @ cp.abs(x - x_prev)
        cons = [cp.norm(g.T @ x, 2) <= target, x >= 0, x <= caps, gross_w @ x <= prof["max_gross"],
                lev >= cp.sum(x) - 1]
        prob = cp.Problem(cp.Maximize(obj), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except cp.SolverError:
            prob.solve(solver=cp.SCS)
        if x.value is None:
            return x_prev
        return np.clip(np.asarray(x.value).ravel(), 0, None)

    def naive(self, cols, sigma, prof, h, target):
        vol = np.sqrt(np.diag(sigma))
        w = (1 / vol) / (1 / vol).sum()
        port = np.sqrt(w @ sigma @ w)
        w = w * target / port
        caps = np.array([{"equity": prof["max_equity"], "bonds": prof["max_gross"],
                          "pairs": prof["max_pairs"]}[c] for c in cols])
        w = np.minimum(w, caps)
        gross = (np.array([1 + h if c == "equity" else 1.0 for c in cols]) * w).sum()
        if gross > prof["max_gross"]:
            w *= prof["max_gross"] / gross
        return w

    # ------------------------------------------------------------------ run
    def run(self, spec: MixSpec) -> dict:
        cfg = self.cfg
        prof = cfg["profiles"][spec.profile]
        delay = cfg["backtest"]["delay"]
        spread = cfg["financing"]["borrow_spread_bps"] / 1e4
        short_sp = cfg["financing"]["short_spread_bps"] / 1e4
        tc_map = {"equity": cfg["backtest"]["stock_cost_bps"], "bonds": cfg["backtest"]["etf_cost_bps"], "pairs": 0.0}
        idx = self.idx
        ret = pd.Series(0.0, index=idx)
        rows = []
        x_prev = pd.Series(0.0, index=SLEEVES)
        equity, peak, h_prev, last_i0 = 1.0, 1.0, 0.0, 0
        valid = [t for t in self.rebal if t in idx]
        for k, t in enumerate(valid):
            i0 = idx.get_loc(t) + delay
            i1 = (idx.get_loc(valid[k + 1]) + delay) if k + 1 < len(valid) else len(idx) - 1
            if i0 >= len(idx) - 1:
                break
            # portfolio path up to the signal date
            if k > 0:
                seg = ret.iloc[last_i0 + 1:idx.get_loc(t) + 1]
                for r in seg:
                    equity *= 1 + r
                    peak = max(peak, equity)
            dd = equity / peak - 1
            target = prof["target_vol"] * (0.5 if dd < prof["drawdown_brake"] else 1.0)
            if spec.fixed is not None:
                cols = [c for c in SLEEVES if c in spec.fixed]
                xw = np.array([spec.fixed[c] for c in cols])
                h, creds = 0.0, {}
            else:
                cols, sigma, vol, mu, se, h, creds = self.inputs(t, spec, prof)
                xp = x_prev.reindex(cols).fillna(0).to_numpy()
                if spec.optimize:
                    xw = self.solve(cols, sigma, mu, se, h, prof, spec, xp, target)
                else:
                    xw = self.naive(cols, sigma, prof, h, target)
            x = pd.Series(0.0, index=SLEEVES)
            x[cols] = xw
            # trading cost at the trade close
            turn = (x - x_prev).abs()
            hedge_turn = abs(h * x["equity"] - h_prev * x_prev["equity"])
            cost = (sum(turn[c] * tc_map[c] for c in SLEEVES) + hedge_turn * cfg["backtest"]["etf_cost_bps"]) / 1e4
            ex = self.ex.iloc[i0 + 1:i1 + 1].fillna(0.0)
            spy = self.spy_ex.iloc[i0 + 1:i1 + 1].fillna(0.0)
            rf = self.rf.iloc[i0 + 1:i1 + 1]
            eq_leg = ex["equity"] - h * spy
            r = rf + x["equity"] * eq_leg + x["bonds"] * ex["bonds"] + x["pairs"] * ex["pairs"]
            lev = max(0.0, x.sum() - 1)
            r = r - lev * spread / DAYS - h * x["equity"] * short_sp / DAYS
            ret.iloc[i0 + 1:i1 + 1] = r.to_numpy()
            if i0 < len(idx):
                ret.iloc[i0] -= cost
            rows.append({"date": t, **{f"w_{c}": x[c] for c in SLEEVES}, "hedge": h * x["equity"],
                         "cash": 1 - x.sum(), "target": target, "drawdown": dd,
                         **{f"b_{c}": v.b for c, v in creds.items()},
                         **{f"blow_{c}": v.b_low for c, v in creds.items()}})
            x_prev, h_prev, last_i0 = x, h, idx.get_loc(t)
        first = idx[idx.get_loc(valid[0]) + delay + 1]
        return {"spec": spec, "returns": ret.loc[first:], "weights": pd.DataFrame(rows).set_index("date")}
