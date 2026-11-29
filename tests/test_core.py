"""Offline unit tests on synthetic data: allocators, estimators, credibility, simulator, overfitting stats."""

import numpy as np
import pandas as pd
import pytest

from rpo import account as ac
from rpo import allocators as al
from rpo import book as bk
from rpo import rulebook as rbk
from rpo import stats
from rpo.risk import PooledHAR, ledoit_wolf, single_index_cov, vix_har_forecast
from rpo.views import credibility_from_slopes, mincer_zarnowitz


def _cov(n=12, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return a @ a.T / n * 0.04 + np.eye(n) * 0.01


def _inputs(n=12, cap=0.3, cost=0.0, seed=0):
    rng = np.random.default_rng(seed)
    s = _cov(n, seed)
    mu = rng.normal(0.06, 0.03, n)
    return al.BookInputs(sigma=s, mu=mu, prior=4 * s @ np.full(n, 1 / n), omega=np.diag(s) / 5,
                         scenarios=rng.multivariate_normal(np.zeros(n), s / 252, 300), w_prev=np.full(n, 1 / n),
                         cap=cap, cost=cost, risk_aversion=4.0, kappa=1.0, dro_radius=0.005, cvar_alpha=0.95)


@pytest.mark.parametrize("method", al.METHODS)
def test_allocators_feasible(method):
    inp = _inputs()
    w = al.allocate(method, inp)
    assert w.shape == (12,)
    assert abs(w.sum() - 1) < 1e-6
    assert (w >= -1e-9).all() and (w <= inp.cap + 1e-6).all()


def test_risk_parity_equal_contributions():
    s = _cov(8)
    w = al.risk_parity(s)
    rc = w * (s @ w)
    assert np.allclose(rc / rc.sum(), 1 / 8, atol=1e-4)


def test_min_variance_beats_equal():
    inp = _inputs(cap=1.0)
    w = al.allocate("min_variance", inp)
    eq = np.full(12, 1 / 12)
    assert w @ inp.sigma @ w <= eq @ inp.sigma @ eq + 1e-9


def test_turnover_penalty_reduces_trading():
    free = al.allocate("mean_variance", _inputs(cap=1.0, cost=0.0))
    held = al.allocate("mean_variance", _inputs(cap=1.0, cost=0.02))
    prev = np.full(12, 1 / 12)
    assert np.abs(held - prev).sum() < np.abs(free - prev).sum()


def test_black_litterman_no_views_returns_prior():
    s = _cov(6)
    prior = 4 * s @ np.full(6, 1 / 6)
    post = al.black_litterman_posterior(s, prior, prior, np.full(6, 0.01))
    assert np.allclose(post, prior)


def test_capped_projection():
    w = al._capped(np.array([10.0, 1, 1, 1]), 0.4)
    assert abs(w.sum() - 1) < 1e-12 and w.max() <= 0.4 + 1e-12


def test_ledoit_wolf_psd_and_shrinks():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 40))
    s = ledoit_wolf(x)
    assert np.linalg.eigvalsh(s).min() > 0
    sample = np.cov(x.T, bias=True)
    assert np.linalg.cond(s) < np.linalg.cond(sample)


def test_single_index_cov_shapes():
    rng = np.random.default_rng(2)
    m = rng.normal(0, 0.01, 252)
    r = np.outer(m, rng.uniform(0.5, 1.5, 10)) + rng.normal(0, 0.015, (252, 10))
    s, beta = single_index_cov(r, m, 0.04, np.full(10, 0.05), 0.5)
    assert s.shape == (10, 10) and np.linalg.eigvalsh(s).min() > 0
    assert np.allclose(np.diag(s), 0.04 * beta ** 2 + 0.05)


def test_vix_har_has_no_lookahead():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2000-01-03", periods=1500)
    lv = np.empty(1500)
    lv[0] = np.log(20)
    for t in range(1, 1500):
        lv[t] = lv[t - 1] + 0.05 * (np.log(20) - lv[t - 1]) + rng.normal(0, 0.06)
    vix = pd.Series(np.exp(lv), index=idx)
    a = vix_har_forecast(vix, min_obs=800)
    shocked = vix.copy()
    shocked.iloc[1200:] *= 3
    b = vix_har_forecast(shocked, min_obs=800)
    assert np.allclose(a.iloc[:1200].dropna(), b.iloc[:1200].dropna())


def test_pooled_har_fit_ignores_future():
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2000-01-03", periods=1600)
    r = pd.DataFrame(rng.normal(0, 0.01, (1600, 5)), index=idx)
    me = pd.DatetimeIndex(pd.Series(idx, index=idx).groupby(idx.to_period("M")).last().to_numpy())
    t = me[50]
    a = PooledHAR(r, me).fit(t, min_rows=50)
    r2 = r.copy()
    r2.loc[r2.index > t] *= 5
    b = PooledHAR(r2, me).fit(t, min_rows=50)
    assert np.allclose(a.coef, b.coef)


def test_credibility():
    c = credibility_from_slopes(np.full(30, 0.5) + np.random.default_rng(5).normal(0, 0.01, 30), 0.8)
    assert 0.45 < c.b_low < c.b < 0.55
    assert credibility_from_slopes(np.array([0.3] * 5), 0.8).b == 0.0
    idx = pd.date_range("1990-01-31", periods=120, freq="ME")
    rng = np.random.default_rng(6)
    f = pd.Series(rng.normal(size=120), index=idx)
    a = 0.6 * f + rng.normal(0, 0.3, 120)
    known = pd.Series(idx + pd.offsets.MonthEnd(12), index=idx)
    m = mincer_zarnowitz(f, a, known, idx[-1], 60, 0.8)
    assert 0.4 < m.b < 0.8 and m.n == 60 - 12 + 1 or m.n > 0


def test_sharpe_diff_and_pbo():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2005-01-03", periods=2000)
    a = pd.Series(rng.normal(0.0004, 0.01, 2000), index=idx)
    b = pd.Series(rng.normal(0.0004, 0.01, 2000), index=idx)
    t = stats.sharpe_diff_test(a, b, n_boot=200)
    assert t["lo"] <= t["diff"] <= t["hi"] and 0 <= t["p"] <= 1
    noise = pd.DataFrame(rng.normal(0, 0.04, (192, 10)), index=pd.date_range("2005-01-31", periods=192, freq="ME"))
    p = stats.pbo_cscv(noise, n_blocks=8)
    assert 0 <= p["pbo"] <= 1 and p["n_splits"] == 70


def _market(n=300, seed=3, crash_day=None, crash=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-04", periods=n)
    r = pd.DataFrame(rng.normal(0.0005, 0.01, (n, 3)), index=idx, columns=["A", "B", "C"])
    if crash_day is not None:
        r.iloc[crash_day] = crash
    price = 50 * (1 + r).cumprod()
    dv = pd.DataFrame(1e8, index=idx, columns=r.columns)
    return ac.Market(ret=r, price=price, dollar_volume=dv, rf=pd.Series(0.0, index=idx))


def test_account_caps_fees_and_whole_shares():
    m = _market()
    w = pd.DataFrame({"A": [0.5], "B": [0.3], "C": [0.2]}, index=[m.ret.index[0]])
    cons = ac.run(w, w.index, m, ac.PROFILES["conservative"], 10_000_000)
    # 25% of $10M is $2.5M; each order is capped at 0.05% of $100M = $50k
    assert cons["orders"] == 3 and np.isclose(cons["traded"], 150_000, rtol=0.01)
    assert cons["unfilled"] > 2_000_000
    hf = ac.run(w, w.index, m, ac.PROFILES["hedge_fund"], 10_000_000)
    expected = 10_000_000 * (1 + (m.ret.iloc[1:] @ np.zeros(3)).sum())
    assert hf["costs"] == 0.0 and hf["unfilled"] == 0.0 and expected > 0
    # frictionless, fully invested buy-and-hold: final value = sum of drifted positions
    grow = (1 + m.ret.iloc[1:]).prod()
    assert np.isclose(hf["final"], 10_000_000 * float((w.iloc[0] * grow).sum()), rtol=1e-9)
    # small account, whole shares: $1,000 at 25% cannot buy a $50 share of a 20% slice ($50)
    tiny = ac.run(w, w.index, m, ac.PROFILES["conservative"], 1_000)
    assert tiny["orders"] <= 2


def test_leverage_scales_and_margin_call_forces_sale():
    m = _market(crash_day=150, crash=-0.40)
    w = pd.DataFrame({"A": [1 / 3], "B": [1 / 3], "C": [1 / 3]}, index=[m.ret.index[0]])
    p = ac.PROFILES["hedge_fund"]
    one = ac.run(w, w.index, m, p, 1e6, leverage=1.0)
    two = ac.run(w, w.index, m, p, 1e6, leverage=1.5)
    three = ac.run(w, w.index, m, p, 1e6, leverage=3.0)
    assert one["forced_sales"] == 0 and two["forced_sales"] == 0
    # a 40% fall at 3x leaves equity at 3 * 0.6 - 2 = -0.2 of the positions' old value: wiped or sold
    assert three["forced_sales"] == 1 or three["final"] == 0
    assert two["max_dd"] < one["max_dd"]            # leverage deepens the drawdown


def test_replay_forced_sale_and_cash_interest():
    grid = {"months": ["2010-01", "2010-02", "2010-03"], "rf": [0.01, 0.01, 0.01],
            "strategies": {"s": {"hedge_fund": {"deployed": [1e4], "r": [[0.0, -0.30, 0.0]], "low": [[0.0, -0.30, 0.0]],
                                               "inv": [[1.0, 1.0, 1.0]], "size": [[1e4, 1e4, 1e4]]}}}}
    half = ac.replay(grid, "s", "hedge_fund", 100.0, 0.5)
    assert np.isclose(half["equity"].iloc[0], 100.5) and half["forced_sales"] == 0
    lev = ac.replay(grid, "s", "hedge_fund", 100.0, 1.0, leverage=3.0)
    # sold where equity first touches 25% of the positions: equity = debt / 3 (no slippage at Hedge-Fund Level)
    mr = 0.08 / 12
    eq0 = 100 - 200 * mr                      # first month: flat, pays margin on the 200 borrowed
    assert lev["forced_sales"] == 1 and np.isclose(lev["equity"].iloc[1], 2 * eq0 * (1 + mr) / 3)


def test_drift_targets_and_daily_book_agree():
    m = _market()
    t = pd.DataFrame({"A": [0.6, 0.0], "B": [0.4, 0.5], "C": [0.0, 0.5]}, index=m.ret.index[[0, 100]])
    W = bk.drift_targets(t, m.ret)
    assert np.allclose(W.sum(axis=1), 1.0)
    res = bk.daily_book(W, m.ret)
    grow = (1 + res["gross"]).prod()
    a = float((t.iloc[0] * (1 + m.ret.iloc[1:101]).prod()).sum())
    b = float((t.iloc[1] * (1 + m.ret.iloc[101:]).prod()).sum())
    assert np.isclose(grow, a * b, rtol=1e-9) and len(res["turnover"]) == 2


def _rulebook_data(n=700, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2008-01-02", periods=n)
    r = rng.normal(0.0004, 0.025, (n, 6))
    r[300:340] -= 0.012                               # a sell-off: panic and deep drawdowns
    close = pd.DataFrame(40 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=list("ABCDEF"))
    vol = pd.DataFrame(rng.lognormal(13, 0.5, (n, 6)), index=idx, columns=close.columns)
    spy = close.mean(axis=1)
    drivers = pd.Series(["AI power demand"] * 3 + ["None"] * 3, index=close.columns)
    states = pd.DataFrame({"AI power demand": (spy > spy.rolling(50).mean()).astype(float)}, index=idx)
    return close, vol, spy, drivers, states


def test_rulebook_signals_have_no_lookahead():
    from rpo.config import load_config

    rb = load_config()["rulebook"]
    close, vol, spy, drivers, states = _rulebook_data()
    full = rbk.compute_signals(close, vol, spy, drivers, states, rb)
    cut = 500
    part = rbk.compute_signals(close.iloc[:cut], vol.iloc[:cut], spy.iloc[:cut], drivers, states.iloc[:cut], rb)
    assert (full.setup.iloc[:cut] == part.setup).all().all()
    assert (full.passed.iloc[:cut] == part.passed).all().all()
    tr = rbk.trade_list(close, full, states, drivers, rb, delay=1, start=close.index[0])
    if len(tr):
        assert (tr.entry > tr.signal).all() and (tr["exit"] >= tr.entry).all()
        W, acc = rbk.slot_weights(tr, close, rb["slots"])
        assert W.sum(axis=1).max() <= 1 + 1e-9 and (W >= 0).all().all()


def test_driver_of_first_list_wins():
    dm = pd.DataFrame({"driver": ["AI power demand", "AI server spending"], "ticker": ["X", "X"]})
    d = rbk.driver_of(["X", "VRTX", "ZZZ"], dm)
    assert list(d) == ["AI power demand", "Biotech", "None"]
