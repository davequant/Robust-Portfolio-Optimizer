"""Stock-book allocation rules behind one interface.

Every rule is long-only, fully invested, with a per-stock cap. The convex rules charge the
same proportional trading cost in their objective that the backtest charges (``cost`` per
unit of turnover), so they only trade when the expected improvement pays for it.

Rules
-----
equal          1/N
inverse_vol    weights proportional to 1 / volatility
min_variance   minimum variance
risk_parity    equal risk contributions (Spinu 2013 convex form, then capped)
hrp            hierarchical risk parity (Lopez de Prado 2016)
mean_variance  max mu'w - lambda/2 w'Sw
black_litterman  mean-variance on the Black-Litterman posterior (equal-weight equilibrium prior)
robust_mv      worst-case mean-variance over an ellipsoid around mu (Goldfarb & Iyengar 2003)
dro_cvar       worst-case CVaR over a Wasserstein ball around the scenarios (Esfahani & Kuhn 2018)
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

METHODS = ["equal", "inverse_vol", "min_variance", "risk_parity", "hrp",
           "mean_variance", "black_litterman", "robust_mv", "dro_cvar"]
USES_RETURNS = {"mean_variance", "black_litterman", "robust_mv"}


@dataclass
class BookInputs:
    sigma: np.ndarray                 # (N, N) annualised covariance
    mu: np.ndarray                    # (N,) annualised expected excess return (view or historical)
    prior: np.ndarray                 # (N,) annualised equilibrium return
    omega: np.ndarray                 # (N,) variance of the error in mu (diagonal), annual units
    scenarios: np.ndarray             # (T, N) daily return scenarios for CVaR
    w_prev: np.ndarray                # (N,) drifted weights before trading
    cap: float
    cost: float                       # proportional cost per unit traded (0 disables the penalty)
    risk_aversion: float
    kappa: float                      # robust radius multiplier
    dro_radius: float
    cvar_alpha: float


def _factor(sigma: np.ndarray) -> np.ndarray:
    s = (sigma + sigma.T) / 2
    vals, vecs = np.linalg.eigh(s)
    vals = np.clip(vals, 1e-10, None)
    return vecs * np.sqrt(vals)


def _capped(w: np.ndarray, cap: float) -> np.ndarray:
    """Project weights onto {sum = 1, 0 <= w <= cap} by iterative clipping and redistribution."""
    w = np.clip(w, 0, None)
    w = w / w.sum()
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w < cap)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w


def _solve(n: int, objective, inp: BookInputs, extra=None) -> np.ndarray:
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0, w <= inp.cap]
    obj = objective(w)
    if inp.cost > 0:
        obj = obj + inp.cost * cp.norm1(w - inp.w_prev)
    if extra is not None:
        obj, more = extra(w, obj)
        cons += more
    prob = cp.Problem(cp.Minimize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        prob.solve(solver=cp.SCS)
    if w.value is None:
        raise RuntimeError(f"solver failed: {prob.status}")
    return _capped(np.asarray(w.value).ravel(), inp.cap)


def risk_parity(sigma: np.ndarray, iters: int = 500, tol: float = 1e-10) -> np.ndarray:
    """Equal risk contributions by cyclical coordinate descent (Griveau-Billion et al. 2013)."""
    n = len(sigma)
    x = 1 / np.sqrt(np.diag(sigma))
    b = np.full(n, 1 / n)
    for _ in range(iters):
        x_old = x.copy()
        for i in range(n):
            s_ix = sigma[i] @ x - sigma[i, i] * x[i]
            x[i] = (-s_ix + np.sqrt(s_ix ** 2 + 4 * sigma[i, i] * b[i])) / (2 * sigma[i, i])
        if np.abs(x - x_old).max() < tol:
            break
    return x / x.sum()


def hrp(sigma: np.ndarray) -> np.ndarray:
    """Hierarchical risk parity: single-linkage tree on correlation distance, recursive bisection."""
    sd = np.sqrt(np.diag(sigma))
    corr = np.clip(sigma / np.outer(sd, sd), -1, 1)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), "single"))
    w = np.ones(len(sigma))
    clusters = [order]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) < 2:
                continue
            half = len(c) // 2
            a, b = c[:half], c[half:]

            def cvar(idx):
                s = sigma[np.ix_(idx, idx)]
                iv = 1 / np.diag(s)
                iv /= iv.sum()
                return iv @ s @ iv

            va, vb = cvar(a), cvar(b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
            nxt += [a, b]
        clusters = nxt
    return w / w.sum()


def black_litterman_posterior(sigma: np.ndarray, prior: np.ndarray, views: np.ndarray, omega: np.ndarray,
                              tau: float = 0.05) -> np.ndarray:
    """Posterior mean with P = I (one absolute view per stock) and diagonal view uncertainty."""
    ts = tau * sigma
    om = np.diag(np.maximum(omega, 1e-12))
    k = ts @ np.linalg.inv(ts + om)
    return prior + k @ (views - prior)


def allocate(method: str, inp: BookInputs) -> np.ndarray:
    n = len(inp.mu)
    vol = np.sqrt(np.diag(inp.sigma))
    if method == "equal":
        return np.full(n, 1 / n)
    if method == "inverse_vol":
        return _capped(1 / vol, inp.cap)
    if method == "risk_parity":
        return _capped(risk_parity(inp.sigma), inp.cap)
    if method == "hrp":
        return _capped(hrp(inp.sigma), inp.cap)
    # Objectives are in monthly units (one holding period) so they trade off fairly against
    # the one-off trading cost.
    g = _factor(inp.sigma / 12)
    mu = inp.mu / 12
    lam = inp.risk_aversion
    if method == "min_variance":
        return _solve(n, lambda w: lam / 2 * cp.sum_squares(g.T @ w), inp)
    if method == "mean_variance":
        return _solve(n, lambda w: lam / 2 * cp.sum_squares(g.T @ w) - mu @ w, inp)
    if method == "black_litterman":
        post = black_litterman_posterior(inp.sigma, inp.prior, inp.mu, inp.omega) / 12
        return _solve(n, lambda w: lam / 2 * cp.sum_squares(g.T @ w) - post @ w, inp)
    if method == "robust_mv":
        l_om = np.sqrt(np.maximum(inp.omega, 0)) / 12
        return _solve(n, lambda w: lam / 2 * cp.sum_squares(g.T @ w) - mu @ w
                      + inp.kappa * cp.norm(cp.multiply(l_om, w), 2), inp)
    if method == "dro_cvar":
        xi = inp.scenarios
        t_obs = len(xi)
        a = inp.cvar_alpha

        def extra(w, obj):
            tau, lam_d, s = cp.Variable(), cp.Variable(), cp.Variable(t_obs)
            cons = [s >= tau, s >= tau - (xi @ w + tau) / (1 - a),
                    cp.norm(w, 2) / (1 - a) <= lam_d]
            return obj + lam_d * inp.dro_radius + cp.sum(s) / t_obs, cons

        return _solve(n, lambda w: 0, inp, extra)
    raise ValueError(f"unknown method {method}")
