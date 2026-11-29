"""Every input the study needs, downloaded once and cached as gzipped CSV under data/.

Sources (all free, no key):

- Yahoo Finance: adjusted daily closes for the stock universe and a few ETFs
  (SPY market proxy, IEF Treasury sleeve, SHY), plus highs and lows for an
  Abdi-Ranaldo bid-ask spread estimate used in the cost stress test.
- FRED: the 3-month T-bill rate (cash return and financing).
- CBOE: VIX, VIX3M and VIX9D closes (inputs to the forward market-risk model).
- Sibling projects, read from their public GitHub repositories at a pinned commit:
  CurveCast's out-of-sample bond excess-return forecasts and realised returns, and
  PairTrade's daily ETF Kalman pairs-sleeve accounting.

Vendor data stays local and is never committed.
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config

log = logging.getLogger(__name__)

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"


def http_get(url: str, timeout: float = 60.0, retries: int = 5) -> bytes:
    """GET with exponential backoff. Default requests user agent (FRED drops custom ones)."""
    import requests

    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.content
        except Exception as e:  # network hiccup
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")


# ----------------------------------------------------------------------------- universe

def load_universe(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(cfg.configs_dir / f"universe_{cfg['data']['universe']}.csv")
    if "symbol" not in df:
        df["symbol"] = df["ticker"]
    if "sector" not in df:
        df["sector"] = "Unknown"
    return df.set_index("ticker")


# ----------------------------------------------------------------------------- Yahoo

def _yahoo(symbols: list[str], start: str) -> pd.DataFrame:
    import yfinance as yf

    for attempt in range(4):
        try:
            raw = yf.download(symbols, start=start, auto_adjust=True, progress=False, threads=True,
                              group_by="column")
            if len(raw):
                if not isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = pd.MultiIndex.from_product([raw.columns, symbols])
                return raw
        except Exception as e:
            log.warning("Yahoo download failed (%s), retry %d", e, attempt + 1)
        time.sleep(2 ** attempt)
    raise RuntimeError("Yahoo Finance download failed after 4 attempts")


def abdi_ranaldo(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Bid-ask spread from daily high, low and close (Abdi & Ranaldo 2017), as a fraction of price.

    Uses data up to day t+1 and is lagged one more day, so the value on day t is known at t.
    """
    c, eta = np.log(close), (np.log(high) + np.log(low)) / 2
    prod = (c - eta) * (c - eta.shift(-1))
    s2 = 4 * prod.rolling(window, min_periods=window // 2).mean()
    return np.sqrt(s2.clip(lower=0)).shift(1)


def dollar_volume(close: pd.DataFrame, volume: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Trailing median daily dollar volume (price times shares traded), known at t."""
    dv = (close * volume).where(volume > 0)
    return dv.rolling(window, min_periods=window // 2).median()


def _clean_index(f: pd.DataFrame) -> pd.DataFrame:
    f.index = pd.DatetimeIndex(f.index).tz_localize(None).normalize()
    return f.sort_index()


def download_prices(cfg: Config) -> pd.DataFrame:
    uni = load_universe(cfg)
    etfs = list(cfg["data"]["etfs"])
    symbols = list(uni.symbol) + [e for e in etfs if e not in set(uni.symbol)]
    names = list(uni.index) + [e for e in etfs if e not in set(uni.symbol)]
    raw = _yahoo(symbols, cfg["data"]["start"])
    out = {}
    for k in ("Close", "High", "Low", "Volume"):
        f = raw[k].reindex(columns=symbols)
        f.columns = names
        out[k] = _clean_index(f)
    close = out["Close"]
    keep = (close.index.dayofweek < 5) & (close.notna().mean(axis=1) >= 0.3)
    close = close[keep]
    close = close.loc[:, close.notna().sum() >= 300]
    missing = sorted(set(names) - set(close.columns))
    if missing:
        log.warning("no usable Yahoo data for %s", ", ".join(missing))
    spread = abdi_ranaldo(out["High"], out["Low"], out["Close"]).reindex(index=close.index, columns=close.columns)
    close.round(6).to_csv(cfg.data_dir / "prices.csv.gz", compression="gzip")
    out["Volume"].reindex(index=close.index, columns=close.columns).round(0) \
        .to_csv(cfg.data_dir / "volume.csv.gz", compression="gzip")
    dollar_volume(out["Close"], out["Volume"]).reindex(index=close.index, columns=close.columns) \
        .round(0).to_csv(cfg.data_dir / "dollar_volume.csv.gz", compression="gzip")
    spread.round(6).to_csv(cfg.data_dir / "spread.csv.gz", compression="gzip")
    log.info("prices: %d series, %s to %s", close.shape[1], close.index[0].date(), close.index[-1].date())
    return close


# ----------------------------------------------------------------------------- FRED, CBOE

def fred_series(sid: str, start: str) -> pd.Series:
    df = pd.read_csv(io.BytesIO(http_get(FRED_URL.format(sid=sid, start=start))), index_col=0,
                     parse_dates=True, na_values=".")
    return df.iloc[:, 0].astype(float).rename(sid)


def cboe_series(symbol: str) -> pd.Series:
    df = pd.read_csv(io.BytesIO(http_get(CBOE_URL.format(symbol=symbol))))
    df.columns = [c.strip().upper() for c in df.columns]
    col = "CLOSE" if "CLOSE" in df.columns else df.columns[-1]
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"), name=symbol)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s > 0]


def download_macro(cfg: Config) -> pd.DataFrame:
    cols = {"bill": fred_series(cfg["data"]["fred"]["bill"], cfg["data"]["start"])}
    for s in cfg["data"]["cboe"]:
        cols[s] = cboe_series(s)
    df = pd.DataFrame(cols).sort_index()
    df.round(6).to_csv(cfg.data_dir / "macro.csv.gz", compression="gzip")
    log.info("macro: %s", {c: str(df[c].first_valid_index().date()) for c in df})
    return df


# ----------------------------------------------------------------------------- siblings

def _raw(repo: str, sha: str, path: str) -> bytes:
    return http_get(RAW_URL.format(repo=repo, sha=sha, path=path))


def download_siblings(cfg: Config) -> None:
    s = cfg["siblings"]
    d = cfg.data_dir
    for name, path in (("curvecast_forecasts", "reports/forecasts.csv.gz"),
                       ("curvecast_realised", "reports/realised.csv.gz")):
        (d / f"{name}.csv.gz").write_bytes(_raw(s["curvecast_repo"], s["curvecast_sha"], path))
    (d / "pairtrade_daily.csv.gz").write_bytes(
        _raw(s["pairtrade_repo"], s["pairtrade_sha"], f"reports/daily/{s['pairtrade_file']}.csv.gz"))
    log.info("sibling forecasts saved (CurveCast %s, PairTrade %s)", s["curvecast_sha"][:7], s["pairtrade_sha"][:7])


def load_drivers(cfg: Config) -> pd.DataFrame:
    """Driver map from the Portfolio Engine project: driver, ticker, company (a ticker may sit in two lists)."""
    return pd.read_csv(cfg.configs_dir / cfg["rulebook"]["drivers_file"])


def download_drivers(cfg: Config) -> pd.DataFrame:
    """Closes of every stock on the driver lists (for driver indices and breadth) plus the bitcoin price."""
    dm = load_drivers(cfg)
    syms = sorted(set(dm.ticker)) + [cfg["rulebook"]["bitcoin_symbol"]]
    raw = _yahoo(syms, cfg["data"]["start"])
    close = _clean_index(raw["Close"].reindex(columns=syms))
    close = close.loc[:, close.notna().sum() >= 60]
    close.round(6).to_csv(cfg.data_dir / "driver_prices.csv.gz", compression="gzip")
    log.info("driver prices: %d series", close.shape[1])
    return close


def download_all(cfg: Config) -> None:
    download_macro(cfg)
    download_siblings(cfg)
    download_prices(cfg)
    download_drivers(cfg)


# ----------------------------------------------------------------------------- loading

def _read(p: Path) -> pd.DataFrame:
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run `rpo download` (or `make data`) first")
    return pd.read_csv(p, index_col=0, parse_dates=True)


def load_prices(cfg: Config) -> pd.DataFrame:
    return _read(cfg.data_dir / "prices.csv.gz")


def load_volume(cfg: Config) -> pd.DataFrame:
    return _read(cfg.data_dir / "volume.csv.gz")


def load_driver_prices(cfg: Config) -> pd.DataFrame:
    return _read(cfg.data_dir / "driver_prices.csv.gz")


def load_dollar_volume(cfg: Config) -> pd.DataFrame:
    return _read(cfg.data_dir / "dollar_volume.csv.gz")


def load_spread(cfg: Config) -> pd.DataFrame:
    return _read(cfg.data_dir / "spread.csv.gz")


def load_macro(cfg: Config) -> pd.DataFrame:
    return _read(cfg.data_dir / "macro.csv.gz")


def load_bond_forecasts(cfg: Config) -> pd.DataFrame:
    """CurveCast forecast and realised 12-month excess log return for the configured model and maturity.

    Monthly, dated at the forecast origin t: ``forecast`` is made with data to t for the
    return from t to t+12 months, ``actual`` is that return once it has realised (NaN for
    the last 12 months), and ``known`` is the date the actual becomes public (t + 12 months).
    """
    s = cfg["siblings"]
    f = pd.read_csv(cfg.data_dir / "curvecast_forecasts.csv.gz", parse_dates=["date"])
    f = f[(f.model == s["curvecast_model"]) & (f.maturity == s["curvecast_maturity"])]
    f = f.set_index("date")["forecast"].sort_index()
    r = _read(cfg.data_dir / "curvecast_realised.csv.gz")
    act = r[f"rx{s['curvecast_maturity']}"]
    # realised.csv stores rx(n) at the forecast date t (the bond is bought at t), like the forecasts.
    act = act.reindex(f.index)
    out = pd.DataFrame({"forecast": f, "actual": act})
    out["known"] = out.index + pd.offsets.MonthEnd(12)
    return out


def load_pairs_sleeve(cfg: Config) -> pd.Series:
    """Daily net return of PairTrade's ETF Kalman sleeve on committed capital (its own accounting)."""
    s = cfg["siblings"]
    d = _read(cfg.data_dir / "pairtrade_daily.csv.gz")
    full = d.slots >= s["pairtrade_full_slots"]
    d = d.loc[full.idxmax():] if full.any() else d
    net = d.pnl - s["pairtrade_cost_bps"] / 1e4 * d.tc_units - s["pairtrade_borrow_bps"] / 1e4 / 252 * d.short
    return (net / d.slots).rename("pairs")
