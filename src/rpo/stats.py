"""Performance statistics and overfitting checks.

- Sharpe, drawdown, turnover summaries.
- Stationary block bootstrap of the Sharpe-ratio difference vs a benchmark (Politis & Romano 1994;
  Ledoit & Wolf 2008 use the same idea for Sharpe tests).
- Probabilistic and deflated Sharpe ratios (Bailey & Lopez de Prado 2012, 2014).
- Probability of backtest overfitting by combinatorially symmetric cross-validation
  (Bailey, Borwein, Lopez de Prado & Zhu 2017).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as st

DAYS = 252


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def cagr(r: pd.Series) -> float:
    r = r.dropna()
    yrs = len(r) / DAYS
    return float((1 + r).prod() ** (1 / yrs) - 1) if yrs > 0 else float("nan")


def summary(r: pd.Series, rf: pd.Series | None = None) -> dict:
    """Headline numbers. Sharpe uses returns in excess of the bill rate when ``rf`` is given."""
    r = r.dropna()
    ex = r - rf.reindex(r.index).fillna(0) if rf is not None else r
    m = (1 + r).resample("ME").prod() - 1
    return {"cagr": cagr(r), "vol": float(r.std(ddof=1) * np.sqrt(DAYS)), "sharpe": sharpe(ex),
            "max_dd": max_drawdown(r), "worst_month": float(m.min()), "calmar": cagr(r) / abs(max_drawdown(r))
            if max_drawdown(r) < 0 else float("nan")}


def stationary_bootstrap_idx(n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    p = 1 / block
    jumps = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = starts[t] if jumps[t] else (idx[t - 1] + 1) % n
    return idx


def sharpe_diff_test(a: pd.Series, b: pd.Series, n_boot: int = 2000, block: float = 21.0,
                     seed: int = 7) -> dict:
    """Sharpe(a) - Sharpe(b) with a stationary-bootstrap 95% interval and a two-sided p-value."""
    df = pd.concat([a, b], axis=1).dropna()
    x = df.to_numpy()
    n = len(x)

    def sr(v):
        sd = v.std(0, ddof=1)
        return v.mean(0) / sd * np.sqrt(DAYS)

    d0 = float(np.subtract(*sr(x)))
    rng = np.random.default_rng(seed)
    ds = np.empty(n_boot)
    for k in range(n_boot):
        s = sr(x[stationary_bootstrap_idx(n, block, rng)])
        ds[k] = s[0] - s[1]
    centred = ds - ds.mean()
    p = float((np.abs(centred) >= abs(d0)).mean())
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return {"diff": d0, "lo": float(lo), "hi": float(hi), "p": p}


def probabilistic_sharpe(r: pd.Series, benchmark_sr: float = 0.0) -> float:
    r = r.dropna()
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3, g4 = st.skew(r), st.kurtosis(r, fisher=False)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(st.norm.cdf((sr - benchmark_sr) * np.sqrt(n - 1) / den))


def deflated_sharpe(r: pd.Series, trial_srs: list[float]) -> float:
    """PSR against the expected maximum Sharpe of the trials (annualised Sharpe inputs)."""
    trial = np.asarray([s for s in trial_srs if np.isfinite(s)]) / np.sqrt(DAYS)
    n = len(trial)
    if n < 2:
        return probabilistic_sharpe(r)
    g = 0.5772156649
    v = trial.var(ddof=1)
    sr0 = np.sqrt(v) * ((1 - g) * st.norm.ppf(1 - 1 / n) + g * st.norm.ppf(1 - 1 / (n * np.e)))
    return probabilistic_sharpe(r, sr0)


def pbo_cscv(returns: pd.DataFrame, n_blocks: int = 16) -> dict:
    """Probability of backtest overfitting across the columns (variants) of a monthly return matrix."""
    m = returns.dropna().to_numpy()
    t, k = m.shape
    size = t // n_blocks
    blocks = [np.arange(i * size, (i + 1) * size) for i in range(n_blocks)]
    logits, degr = [], []
    for combo in combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        os_idx = np.concatenate([blocks[i] for i in range(n_blocks) if i not in combo])
        a, b = m[is_idx], m[os_idx]
        sr_is = a.mean(0) / a.std(0, ddof=1)
        sr_os = b.mean(0) / b.std(0, ddof=1)
        best = int(np.nanargmax(sr_is))
        rank = (st.rankdata(sr_os)[best]) / (k + 1)
        logits.append(np.log(rank / (1 - rank)))
        degr.append((sr_is[best], sr_os[best]))
    logits = np.array(logits)
    d = np.array(degr) * np.sqrt(12)
    return {"pbo": float((logits <= 0).mean()), "n_splits": len(logits),
            "is_sharpe_best": float(d[:, 0].mean()), "oos_sharpe_best": float(d[:, 1].mean())}


def monthly(r: pd.Series) -> pd.Series:
    return (1 + r).resample("ME").prod() - 1
