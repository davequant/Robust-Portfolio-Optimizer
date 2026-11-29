"""Return views with confidence earned from each forecaster's own out-of-sample record.

Every forecast enters the optimizer as

    mu = prior + b * (forecast - prior)

where ``b`` is the slope of realised returns on past forecasts (a Mincer-Zarnowitz or
Fama-MacBeth regression), using only forecasts whose outcome was already known at the
rebalance date, clipped to [0, 1]. A forecaster that has not worked lately gets b near 0 and
the optimizer falls back to the prior. The robust allocators use the worst case inside the
credibility interval, ``b_low = max(0, b - z * se)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as st


@dataclass
class Credibility:
    b: float          # point estimate, clipped to [0, 1]
    b_low: float      # lower end of the credibility interval, clipped to [0, 1]
    se: float
    n: int


def credibility_from_slopes(slopes: np.ndarray, level: float) -> Credibility:
    s = slopes[np.isfinite(slopes)]
    if len(s) < 12:
        return Credibility(0.0, 0.0, float("nan"), len(s))
    m, se = float(s.mean()), float(s.std(ddof=1) / np.sqrt(len(s)))
    z = st.norm.ppf(level)
    return Credibility(float(np.clip(m, 0, 1)), float(np.clip(m - z * se, 0, 1)), se, len(s))


def mincer_zarnowitz(forecast: pd.Series, actual: pd.Series, known: pd.Series, t: pd.Timestamp,
                     window: int, level: float, overlap: int = 1) -> Credibility:
    """Slope of actual on forecast over the last ``window`` outcomes known by t.

    ``overlap`` > 1 for overlapping targets (e.g. 12-month returns sampled monthly): the standard
    error is inflated by sqrt(overlap) as a simple Newey-West style correction.
    """
    m = (known <= t) & forecast.notna() & actual.notna()
    f, a = forecast[m].iloc[-window:], actual[m].iloc[-window:]
    if len(f) < 24 or f.std() == 0:
        return Credibility(0.0, 0.0, float("nan"), len(f))
    fc = f - f.mean()
    b = float((fc * (a - a.mean())).sum() / (fc ** 2).sum())
    resid = (a - a.mean()) - b * fc
    se = float(np.sqrt((resid ** 2).sum() / (len(f) - 2) / (fc ** 2).sum()) * np.sqrt(overlap))
    z = st.norm.ppf(level)
    return Credibility(float(np.clip(b, 0, 1)), float(np.clip(b - z * se, 0, 1)), se, len(f))


# ----------------------------------------------------------------------------- stock momentum

def momentum_scores(prices: pd.DataFrame, month_ends: pd.DatetimeIndex, lookback: int, skip: int) -> pd.DataFrame:
    """Cross-sectional z-score of the 12-1 month return at each month-end (winsorised at +-3)."""
    pos = prices.index.get_indexer(month_ends)
    p = prices.to_numpy()
    rows = {}
    for t, i in zip(month_ends, pos, strict=True):
        if i - lookback < 0:
            continue
        mom = p[i - skip] / p[i - lookback] - 1
        s = pd.Series(mom, index=prices.columns)
        z = (s - s.mean()) / s.std()
        rows[t] = z.clip(-3, 3)
    return pd.DataFrame(rows).T


def fama_macbeth_slopes(signal: pd.DataFrame, fwd_ret: pd.DataFrame) -> pd.Series:
    """Per-month cross-sectional slope of next-month (demeaned) returns on the signal."""
    out = {}
    for t in signal.index:
        if t not in fwd_ret.index:
            continue
        x, y = signal.loc[t], fwd_ret.loc[t]
        ok = x.notna() & y.notna()
        if ok.sum() < 20:
            continue
        xc, yc = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
        den = (xc ** 2).sum()
        out[t] = float((xc * yc).sum() / den) if den > 0 else np.nan
    return pd.Series(out)
