"""Risk inputs: historical (Ledoit-Wolf) and forecast (VIX-HAR market risk + HAR stock risk).

Forecast covariance for the stock book is a single-index model

    Sigma_fc = s2_mkt * beta beta' + D^1/2 C D^1/2

where ``s2_mkt`` is next month's market variance forecast from a HAR model on log VIX
(the model that won in VolFore) scaled by the trailing realised-to-implied variance ratio,
``beta`` is each stock's 1-year beta shrunk toward one, ``D`` holds HAR forecasts of each
stock's idiosyncratic variance, and ``C`` is the 1-year residual correlation shrunk toward
zero. Everything at date t uses data up to t only; HAR coefficients are refitted on
targets that had fully realised by t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 252


# ----------------------------------------------------------------------------- historical

def ledoit_wolf(x: np.ndarray) -> np.ndarray:
    """Ledoit & Wolf (2004) shrinkage of the sample covariance toward a scaled identity. x is (T, N)."""
    t, n = x.shape
    xc = x - x.mean(0)
    s = xc.T @ xc / t
    mu = np.trace(s) / n
    d2 = ((s - mu * np.eye(n)) ** 2).sum() / n
    b2 = (((xc ** 2).T @ (xc ** 2)) / t - s ** 2).sum() / (n * t)
    b2 = min(b2, d2)
    a = b2 / d2 if d2 > 0 else 1.0
    return a * mu * np.eye(n) + (1 - a) * s


# ----------------------------------------------------------------------------- HAR

def har_features(logv: pd.Series | pd.DataFrame) -> list:
    """HAR regressors: today, 5-day mean, 22-day mean."""
    return [logv, logv.rolling(5).mean(), logv.rolling(22).mean()]


def vix_har_forecast(vix: pd.Series, horizon: int = 22, refit_every: int = 21, min_obs: int = 750) -> pd.Series:
    """Forecast of log VIX ``horizon`` days ahead, refitted every ``refit_every`` days on an expanding window.

    Mirrors VolFore's HAR specification. At refit date t only targets dated <= t (i.e. regressors
    dated <= t - horizon) enter the fit. Returns the forecast of VIX (in points) for every day.
    """
    lv = np.log(vix.dropna())
    f0, f5, f22 = har_features(lv)
    X = pd.concat([f0, f5, f22], axis=1).to_numpy()
    y = lv.shift(-horizon).to_numpy()
    n = len(lv)
    out = np.full(n, np.nan)
    coef = None
    for i in range(n):
        if i >= min_obs and (coef is None or i % refit_every == 0):
            end = i - horizon + 1                     # rows whose target is dated <= i
            rows = np.arange(22, end)
            ok = np.isfinite(X[rows]).all(1) & np.isfinite(y[rows])
            A = np.column_stack([np.ones(ok.sum()), X[rows][ok]])
            coef, *_ = np.linalg.lstsq(A, y[rows][ok], rcond=None)
        if coef is not None and np.isfinite(X[i]).all():
            out[i] = coef[0] + X[i] @ coef[1:]
    return pd.Series(np.exp(out), index=lv.index, name="vix_fc")


def market_variance_forecast(vix: pd.Series, mkt_ret: pd.Series, horizon: int, refit_every: int,
                             vrp_window: int) -> pd.Series:
    """Annualised market variance forecast for the next ``horizon`` days.

    (VIX-HAR forecast / 100)^2 times the trailing ratio of realised variance to the implied
    variance quoted ``horizon`` days earlier (implied vol carries a risk premium, so the ratio is
    usually below one). The ratio uses only realised windows that ended by t.
    """
    vfc = vix_har_forecast(vix, horizon, refit_every)
    idx = mkt_ret.index
    vfc = vfc.reindex(idx).ffill()
    implied = (vix.reindex(idx).ffill() / 100) ** 2
    rv = (mkt_ret ** 2).rolling(horizon).sum() * DAYS / horizon      # realised over (t-h, t]
    ratio = rv.rolling(vrp_window, min_periods=vrp_window // 2).mean() / \
        implied.shift(horizon).rolling(vrp_window, min_periods=vrp_window // 2).mean()
    return ((vfc / 100) ** 2 * ratio.clip(0.3, 1.5)).rename("mkt_var_fc")


def realised_logvar(r: pd.DataFrame, window: int) -> pd.DataFrame:
    """Log of annualised realised variance over the trailing window (floored)."""
    v = (r ** 2).rolling(window, min_periods=int(window * 0.8)).mean() * DAYS
    return np.log(v.clip(lower=1e-6))


class PooledHAR:
    """Pooled HAR on monthly log realised variance across many series.

    Regressors at month-end t: log RV over the last 22, 66 and 252 days. Target: log RV over
    the next 22 days. ``fit(t)`` uses only (series, month) rows whose target window ended by t.
    Predictions add half the residual variance (lognormal mean correction).
    """

    def __init__(self, r: pd.DataFrame, month_ends: pd.DatetimeIndex, horizon: int = 22):
        self.dates = month_ends
        pos = r.index.get_indexer(month_ends)
        if (pos < 0).any():
            raise ValueError("every month-end must be a date in the return index")
        lv22, lv66, lv252 = (realised_logvar(r, w).iloc[pos] for w in (22, 66, 252))
        fwd = realised_logvar(r, horizon).shift(-horizon).iloc[pos]
        self.X = np.stack([lv22.to_numpy(), lv66.to_numpy(), lv252.to_numpy()], axis=-1)   # (M, N, 3)
        self.y = fwd.to_numpy()
        self.columns = r.columns
        # the target of month m is known once its window ends: the next month-end
        self.known_at = pd.DatetimeIndex(list(month_ends[1:]) + [pd.Timestamp.max])
        self.coef = None
        self.s2 = 0.0

    def fit(self, t: pd.Timestamp, min_rows: int = 500):
        m = np.asarray(self.known_at <= t)
        X, y = self.X[m].reshape(-1, 3), self.y[m].reshape(-1)
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        if ok.sum() < min_rows:
            self.coef = None
            return self
        A = np.column_stack([np.ones(ok.sum()), X[ok]])
        self.coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        self.s2 = float(np.var(y[ok] - A @ self.coef))
        return self

    def predict(self, t: pd.Timestamp) -> pd.Series:
        """Annualised variance forecast for each series at month-end t (NaN where regressors are missing)."""
        i = self.dates.get_loc(t)
        x = self.X[i]
        if self.coef is None:                           # warm-up: fall back to the 66-day realised variance
            return pd.Series(np.exp(x[:, 1]), index=self.columns)
        return pd.Series(np.exp(self.coef[0] + x @ self.coef[1:] + self.s2 / 2), index=self.columns)


# ----------------------------------------------------------------------------- forecast covariance

def single_index_cov(r: np.ndarray, m: np.ndarray, mkt_var: float, idio_var: np.ndarray,
                     shrink: float) -> tuple[np.ndarray, np.ndarray]:
    """Forecast covariance (annualised) from a single-index model with shrunk residual correlations.

    r: (T, N) daily stock returns, m: (T,) market returns, mkt_var: forecast market variance,
    idio_var: (N,) forecast residual variances. Returns (Sigma, beta).
    """
    mc = m - m.mean()
    rc = r - r.mean(0)
    beta = rc.T @ mc / (mc @ mc)
    beta = 2 / 3 * beta + 1 / 3                       # Vasicek-style shrink toward 1 (Blume)
    e = rc - np.outer(mc, beta)
    sd = e.std(0)
    sd[sd == 0] = 1e-8
    c = np.corrcoef(e.T)
    c = np.nan_to_num(c)
    c = (1 - shrink) * c + shrink * np.eye(len(beta))
    np.fill_diagonal(c, 1.0)
    d = np.sqrt(idio_var)
    sigma = mkt_var * np.outer(beta, beta) + c * np.outer(d, d)
    return sigma, beta


def univariate_har(r: pd.Series, month_ends: pd.DatetimeIndex) -> pd.Series:
    """Monthly HAR variance forecast for one return series (annualised), expanding refits."""
    h = PooledHAR(r.to_frame(), month_ends)
    out = {}
    for t in month_ends:
        h.fit(t, min_rows=36)
        out[t] = float(h.predict(t).iloc[0])
    return pd.Series(out)
