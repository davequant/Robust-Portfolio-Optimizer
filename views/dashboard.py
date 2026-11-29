"""Dashboard: today's allocation, the Allocation Lab and the account simulator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rpo import account as ac
from rpo import allocators as al
from rpo.config import load_config
from rpo.report import RULE_LABEL, STRATEGY_LABEL
from rpo.risk import DAYS, ledoit_wolf, market_variance_forecast, single_index_cov
from rpo.rulebook import driver_of

ROOT = Path(__file__).resolve().parents[1]
cfg = load_config(ROOT / "configs" / "default.toml")
REP = cfg.reports_dir
COLORS = {"conservative": "#3cc3b2", "baseline": "#7aa2ff", "aggressive": "#f0955b", "hedge_fund": "#b393f5"}
SLEEVE = {"w_equity": ("Stocks", "#7aa2ff"), "w_bonds": ("Treasuries (IEF)", "#5cc08a"),
          "w_pairs": ("Pairs sleeve", "#e0a54b"), "cash": ("Cash", "#8590a6")}


def fig_layout(fig, h=360, **kw):
    fig.update_layout(height=h, margin=dict(l=50, r=10, t=20, b=40), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2), **kw)
    return fig


@st.cache_data
def load_reports():
    w = pd.read_csv(REP / "mix_weights_portfolio.csv", index_col=0, parse_dates=True)
    latest = pd.read_csv(REP / "latest_book.csv")
    dm = pd.read_csv(ROOT / "configs" / cfg["rulebook"]["drivers_file"])
    latest["driver"] = driver_of(latest.ticker, dm).replace({"None": "No named driver"}).to_numpy()
    trades = pd.read_csv(REP / "rulebook_trades.csv", parse_dates=["signal", "entry", "exit"], keep_default_na=False,
                         na_values=[""])
    grid = json.loads((REP / "sim_grid.json").read_text())
    return w, latest, trades, grid


weights, latest, trades, grid = load_reports()
universe = pd.read_csv(ROOT / "configs" / f"universe_{cfg['data']['universe']}.csv")

st.title("FoliOpt dashboard")
tab1, tab2, tab3 = st.tabs(["Today's allocation", "Allocation Lab", "Account simulator"])

# ----------------------------------------------------------------------------- today's allocation
with tab1:
    w = weights
    last = w.iloc[-1]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f"**FoliOpt portfolio at the {w.index[-1].date()} rebalance**")
        rows = [(SLEEVE[k][0], last[k]) for k in SLEEVE]
        st.dataframe(pd.DataFrame(rows, columns=["Sleeve", "Weight"]).style.format({"Weight": "{:.1%}"}),
                     hide_index=True, use_container_width=True)
        st.caption(f"Target volatility {cfg['profiles']['portfolio']['target_vol']:.0%} (halved while the drawdown "
                   "brake is on). An account invests its profile's share of capital in this mix.")
    with c2:
        fig = go.Figure()
        for k, (lab, col) in SLEEVE.items():
            fig.add_scatter(x=w.index, y=w[k], name=lab, mode="lines", line=dict(color=col, width=1.6))
        fig_layout(fig, 320, yaxis=dict(tickformat=".0%", title="Weight"))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Robust stock book (robust mean-variance on forecast inputs)**")
    c3, c4 = st.columns([1, 1])
    with c3:
        cols = [c for c in ("ticker", "name", "driver", "weight", "price") if c in latest]
        st.dataframe(latest[cols].head(40).style.format({"weight": "{:.2%}", "price": "${:,.2f}"}), hide_index=True,
                     use_container_width=True, height=420)
    with c4:
        sec = latest.groupby("driver")["weight"].sum().sort_values(ascending=False)
        fig = go.Figure(go.Bar(x=sec.index, y=sec.values, marker_color="#7aa2ff", text=[f"{v:.0%}" for v in sec.values],
                               textposition="outside"))
        fig_layout(fig, 420, yaxis=dict(tickformat=".0%", title="Share of the stock book"), xaxis=dict(tickangle=0))
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Rulebook v2: positions open in the five-slot book**")
    op = trades[trades.in_book & (trades.reason == "open")]
    if len(op):
        st.dataframe(op[["ticker", "driver", "setup", "entry", "entry_px", "k"]].rename(columns={
            "entry_px": "entry price", "k": "slots"}).style.format({"entry price": "${:,.2f}", "slots": "{:.1f}"}),
            hide_index=True, use_container_width=True)
    else:
        st.caption(f"No open position on {trades['exit'].max().date()}.")

# ----------------------------------------------------------------------------- allocation lab
with tab2:
    st.markdown("Pick stocks and a rule; the Lab downloads two years of prices and computes today's weights with the "
                "same code the study uses. *Historical* inputs use a Ledoit-Wolf covariance; *forecast* inputs use the "
                "VIX-HAR market risk model with each stock's beta and recent stock-specific risk.")
    default = list(universe.ticker[:12])
    c1, c2, c3 = st.columns([3, 1.4, 1])
    tickers = c1.multiselect("Stocks (any Yahoo Finance tickers)", sorted(set(universe.ticker) | set(default)),
                             default=default, accept_new_options=True)
    method = c2.selectbox("Rule", al.METHODS, index=al.METHODS.index("risk_parity"), format_func=RULE_LABEL.get)
    mode = c3.radio("Inputs", ["forecast", "historical"], horizontal=False)
    cap = st.slider("Maximum weight per stock", 0.05, 1.0, 0.25, 0.05)

    @st.cache_data(ttl=6 * 3600, show_spinner="Downloading prices...")
    def lab_prices(tick: tuple[str, ...]) -> pd.DataFrame:
        import yfinance as yf

        px = yf.download(list(tick) + ["SPY"], period="3y", auto_adjust=True, progress=False)["Close"]
        px.index = pd.DatetimeIndex(px.index).tz_localize(None)
        return px.dropna(how="all")

    @st.cache_data(ttl=6 * 3600, show_spinner="Downloading the VIX...")
    def lab_vix() -> pd.Series:
        from rpo.data.sources import cboe_series

        return cboe_series("VIX")

    if len(tickers) >= 2 and st.button("Compute weights", type="primary"):
        try:
            px = lab_prices(tuple(sorted(tickers)))
            ret = px.pct_change(fill_method=None).iloc[-252:].dropna(axis=1, thresh=200).dropna()
            names = [t for t in tickers if t in ret.columns]
            r, m = ret[names].to_numpy(), ret["SPY"].to_numpy()
            if mode == "historical":
                sigma = ledoit_wolf(r) * DAYS
            else:
                vix = lab_vix()
                spy = px["SPY"].pct_change(fill_method=None)
                mv = market_variance_forecast(vix, spy, 22, 21, 756).dropna()
                idio = np.var(r - np.outer(m, np.ones(len(names))), axis=0) * DAYS
                sigma, _ = single_index_cov(r, m, float(mv.iloc[-1]), idio, 0.5)
            n = len(names)
            prior = 4 * sigma @ np.full(n, 1 / n)
            inp = al.BookInputs(sigma=sigma, mu=r.mean(0) * DAYS if mode == "historical" else prior, prior=prior,
                                omega=np.diag(sigma), scenarios=r, w_prev=np.full(n, 1 / n), cap=max(cap, 1 / n),
                                cost=0.0, risk_aversion=4.0, kappa=1.0, dro_radius=0.005, cvar_alpha=0.95)
            wv = al.allocate(method, inp)
            rc = wv * (sigma @ wv)
            rc = rc / rc.sum()
            df = pd.DataFrame({"Weight": wv, "Risk share": rc, "Forecast vol": np.sqrt(np.diag(sigma))}, index=names)
            df = df.sort_values("Weight", ascending=False)
            c1, c2 = st.columns([1, 1])
            with c1:
                st.metric("Portfolio volatility (annual)", f"{np.sqrt(wv @ sigma @ wv):.1%}")
                st.dataframe(df.style.format("{:.1%}"), use_container_width=True)
            with c2:
                fig = go.Figure()
                fig.add_bar(y=df.index, x=df["Weight"], orientation="h", name="Weight", marker_color="#7aa2ff")
                fig.add_bar(y=df.index, x=df["Risk share"], orientation="h", name="Risk share", marker_color="#f0955b")
                fig_layout(fig, 30 * len(df) + 120, barmode="group", xaxis=dict(tickformat=".0%"),
                           yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, use_container_width=True)
            if mode == "forecast" and method in al.USES_RETURNS:
                st.caption("With forecast inputs the return-based rules use the equilibrium prior: in the study, momentum "
                           "views never earned enough credibility to move weights.")
        except Exception as e:
            st.error(f"Could not compute weights: {e}")

# ----------------------------------------------------------------------------- simulator
with tab3:
    st.markdown("Trade a strategy through one of the Portfolio Engine's account profiles. The profile sets the share of "
                "capital invested, the order caps (dollar ticket and share of daily dollar volume), slippage, the $1 fee "
                "and whole shares; leverage multiplies the share invested, borrowing costs 8% a year and the account is "
                "sold out if equity falls below 25% of its positions.")
    c1, c2, c3 = st.columns(3)
    strat = c1.selectbox("Strategy", list(STRATEGY_LABEL), format_func=STRATEGY_LABEL.get)
    prof = c1.selectbox("Profile", list(ac.PROFILES), index=1, format_func=lambda k: ac.PROFILES[k].label)
    P = ac.PROFILES[prof]
    capital = c2.number_input("Starting capital ($)", 1_000, 10_000_000_000, int(P.default_capital), step=10_000,
                              key=f"cap_{prof}")
    share = c2.number_input("Share of capital invested, before leverage (%)", 1, 100, int(P.alloc * 100),
                            key=f"share_{prof}") / 100
    lev = c3.selectbox("Leverage", ac.LEVERAGE, format_func=lambda x: "None" if x == 1 else f"{x:g}x")
    years = c3.slider("Holding period for the start-month test (years)", 1, 15, 5)
    daily_ok = (cfg.data_dir / "prices.csv.gz").exists() and (REP / "account_targets.csv.gz").exists()
    use_daily = st.toggle("Daily account engine (needs the downloaded data: run `make data` locally)", value=daily_ok,
                          disabled=not daily_ok)
    a = cfg["accounts"]

    @st.cache_resource(show_spinner="Loading prices and volumes...")
    def daily_inputs():
        from rpo.data import sources as S
        from rpo.portfolio import load_market

        px, mac = S.load_prices(cfg), S.load_macro(cfg)
        md = load_market(cfg, px, mac)
        vol = S.load_volume(cfg).reindex(index=px.index, columns=px.columns)
        ret = px.pct_change(fill_method=None)
        ret["PAIRS"] = md.pairs.reindex(px.index) + md.rf
        price = px.copy()
        price["PAIRS"] = np.nan
        mkt = ac.Market(ret=ret, price=price, dollar_volume=px * vol, rf=md.rf)
        t = pd.read_csv(REP / "account_targets.csv.gz", parse_dates=["date"])
        targets = {k: g.pivot(index="date", columns=t.columns[2], values="weight").fillna(0.0)
                   for k, g in t.groupby("strategy")}
        return mkt, targets

    if use_daily:
        mkt, targets = daily_inputs()
        wt = targets[strat]
        with st.spinner("Running the daily account engine..."):
            o = ac.run(wt, wt.index, mkt, P, float(capital), alloc=share, leverage=float(lev),
                       margin_rate=a["margin_rate"], maintenance=a["maintenance"], start=a["start"])
            o1 = ac.run(wt, wt.index, mkt, P, float(capital), alloc=share, leverage=1.0,
                        margin_rate=a["margin_rate"], maintenance=a["maintenance"], start=a["start"]) if lev > 1 else o
        eq, eq1, forced = o["equity"], o1["equity"], o["forced_sales"]
    else:
        o = ac.replay(grid, strat, prof, float(capital), share, float(lev), a["margin_rate"], a["maintenance"])
        o1 = ac.replay(grid, strat, prof, float(capital), share, 1.0, a["margin_rate"], a["maintenance"])
        eq, eq1, forced = o["equity"], o1["equity"], o["forced_sales"]
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    fin = float(eq.iloc[-1])
    dd = float((eq / eq.cummax() - 1).min())
    m = st.columns(5)
    m[0].metric(f"Value on {eq.index[-1].date()}", f"${fin:,.0f}")
    m[1].metric("Return / yr", f"{(fin / capital) ** (1 / yrs) - 1:.1%}" if fin > 0 else "wiped out")
    m[2].metric("Worst drawdown", f"{dd:.0%}")
    m[3].metric("Forced sales", forced)
    m[4].metric("Exposure", f"{share * lev:.0%} of capital")
    fig = go.Figure()
    fig.add_scatter(x=eq.index, y=eq.where(eq > 0), mode="lines", line=dict(color=COLORS[prof], width=2.4),
                    name="Your settings")
    if lev > 1:
        fig.add_scatter(x=eq1.index, y=eq1.where(eq1 > 0), mode="lines", line=dict(color="#8590a6", width=1.2, dash="dot"),
                        name="Same without leverage")
    fig_layout(fig, 380, yaxis=dict(type="log", title="Account value ($)", tickprefix="$"))
    st.plotly_chart(fig, use_container_width=True)
    # every start month, from the monthly replay (fast enough to repeat ~250 times)
    H = years * 12
    nmon = len(grid["months"])
    cg = []
    for s0 in range(0, nmon - H + 1):
        v = ac.replay(grid, strat, prof, float(capital), share, float(lev), a["margin_rate"], a["maintenance"],
                      t0=s0, n=H)["equity"].iloc[-1]
        cg.append((v / capital) ** (1 / years) - 1 if v > 0 else -1.0)
    if cg:
        cg = np.array(cg)
        st.caption(f"Over {years} years from each of {len(cg)} start months: median {np.median(cg):.1%} a year, "
                   f"5th percentile {np.quantile(cg, 0.05):.1%}, a loss in {np.mean(cg < 0):.0%} of them.")
        fig = go.Figure(go.Histogram(x=cg, nbinsx=30, marker_color=COLORS[prof]))
        fig_layout(fig, 280, xaxis=dict(tickformat=".0%", title=f"Return / yr over {years} years, every start month"),
                   yaxis=dict(title="Start months"))
        st.plotly_chart(fig, use_container_width=True)
    st.caption(("Daily engine: every order is capped by the profile and by that day's dollar volume, whole shares, "
                "slippage and fees, margin checked at every close." if use_daily else
                "Monthly replay of accounts run through the daily engine at sizes from $10k to $10B (the same as the "
                "results page). Run the app locally after `make data` for the daily engine.")
               + " Past returns: not a forecast.")
