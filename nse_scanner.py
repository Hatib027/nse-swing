#!/usr/bin/env python3
"""
NSE end-of-day scanner  (run daily after ~6:15 PM IST)

Pipeline
  1. Download NSE full bhavcopy (price + volume + DELIVERY data) for the last ~120 days (cached).
  2. Sector engine  : 1-month sector momentum, breadth, money-flow  -> LEADING / IMPROVING / WEAKENING / LAGGING
  3. Whale engine   : volume spike + delivery spike + big average trade size + accumulation days
  4. Hype engine    : price/volume frenzy with LOW delivery (speculative, avoid chasing)
  5. Trend + Safety : EMA stack, RSI, ATR%, liquidity, extension, delivery quality
  6. Swing planner  : entry / stop / T1 / T2 / T3 / risk-reward / position size
  7. Writes out/latest.json (+ CSVs) that dashboard.html reads.

Usage
  python nse_scanner.py                 # live: fetch from NSE
  python nse_scanner.py --demo          # synthetic data, no network (for testing the dashboard)
  python nse_scanner.py --capital 500000 --risk-pct 1

Only needs: pandas, numpy  (stdlib urllib for download).
NOT investment advice. Whale = *inferred* from volume/delivery footprints, not actual identities.
"""
import argparse, io, json, sys, time, urllib.request, urllib.error
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import swing_engine as eng

BHAV_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv"
BULK_URL = "https://nsearchives.nseindia.com/content/equities/bulk.csv"
BLOCK_URL = "https://nsearchives.nseindia.com/content/equities/block.csv"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Accept": "text/csv,*/*",
    "Referer": "https://www.nseindia.com/",
}
# Sector constituent lists (niftyindices.com). Used once to build sectors.csv; edit freely.
SECTOR_LISTS = {
    "Bank": "ind_niftybanklist.csv", "IT": "ind_niftyitlist.csv", "Auto": "ind_niftyautolist.csv",
    "Pharma": "ind_niftypharmalist.csv", "FMCG": "ind_niftyfmcglist.csv", "Metal": "ind_niftymetallist.csv",
    "Realty": "ind_niftyrealtylist.csv", "Energy": "ind_niftyenergylist.csv",
    "Fin Services": "ind_niftyfinancelist.csv", "Media": "ind_niftymedialist.csv",
    "PSU Bank": "ind_niftypsubanklist.csv", "Healthcare": "ind_niftyhealthcarelist.csv",
    "Consumer Durables": "ind_niftyconsumerdurableslist.csv", "Oil & Gas": "ind_niftyoilgaslist.csv",
}
MIN_HISTORY = 50
MAX_POSITION = 0.30        # max share of the account in one stock
COST = 0.0030              # round trip: STT, stamp duty, brokerage, GST
POT_HOLDS = (20, 30)       # extra horizons for mean-reversion setups
WARN = []


def warn(msg):
    WARN.append(msg.strip()[:160]); print(msg, file=sys.stderr)


IST = timezone(timedelta(hours=5, minutes=30))   # NSE time; CI runners are UTC, so never trust the local clock


# ───────────────────────── data layer ─────────────────────────
def http_get(url, timeout=25, tries=3):
    """GET with retry/backoff on transient errors. 404 is raised immediately (holiday / not published)."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == tries - 1:
                raise
        except Exception:
            if k == tries - 1:
                raise
        time.sleep(2 * (k + 1))


def parse_bhav(raw: bytes, d: date) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), skipinitialspace=True)
    df.columns = [c.strip().upper() for c in df.columns]
    df = df[df["SERIES"].astype(str).str.strip() == "EQ"].copy()
    num = ["PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
           "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES", "DELIV_QTY", "DELIV_PER"]
    for c in num:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace("-", np.nan), errors="coerce")
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
    out = pd.DataFrame({
        "symbol": df["SYMBOL"], "date": pd.Timestamp(d),
        "open": df["OPEN_PRICE"], "high": df["HIGH_PRICE"], "low": df["LOW_PRICE"],
        "close": df["CLOSE_PRICE"], "prev_close": df["PREV_CLOSE"],
        "qty": df["TTL_TRD_QNTY"], "turnover_cr": df["TURNOVER_LACS"] / 100.0,
        "trades": df["NO_OF_TRADES"], "deliv_qty": df["DELIV_QTY"], "deliv_per": df["DELIV_PER"],
    })
    return out.dropna(subset=["close", "qty"])


def load_history(cache: Path, end: date, calendar_days=420, polite_sleep=0.6, offline=False) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    frames, d = [], end
    while d >= end - timedelta(days=calendar_days):
        if d.weekday() < 5:
            f, none = cache / f"{d:%Y%m%d}.csv", cache / f"{d:%Y%m%d}.none"
            if f.exists():
                frames.append(parse_bhav(f.read_bytes(), d))
            elif not none.exists() and not offline:
                try:
                    raw = http_get(BHAV_URL.format(d=f"{d:%d%m%Y}"))
                    f.write_bytes(raw)
                    frames.append(parse_bhav(raw, d))
                    time.sleep(polite_sleep)
                except urllib.error.HTTPError as e:
                    if e.code == 404:           # holiday / not yet published
                        if d != end:            # today's file may simply not be out yet
                            none.write_text("holiday")
                    else:
                        warn(f"  ! {d} HTTP {e.code}")
                except Exception as e:
                    warn(f"  ! {d} {e}")
        d -= timedelta(days=1)
    if not frames:
        sys.exit("No bhavcopy data loaded. Check network / NSE availability.")
    return pd.concat(frames).sort_values(["symbol", "date"]).reset_index(drop=True)


def load_sectors(path: Path) -> pd.DataFrame:
    if not path.exists():
        print("Building sectors.csv from niftyindices.com ...")
        rows = []
        for sec, fn in SECTOR_LISTS.items():
            try:
                raw = http_get(f"https://niftyindices.com/IndexConstituent/{fn}")
                t = pd.read_csv(io.BytesIO(raw))
                rows += [(s.strip(), sec) for s in t["Symbol"]]
            except Exception as e:
                warn(f"  ! sector {sec}: {e}")
        # first listing wins (a stock in 'Bank' and 'Fin Services' stays 'Bank')
        pd.DataFrame(rows, columns=["symbol", "sector"]).drop_duplicates("symbol").to_csv(path, index=False)
    return pd.read_csv(path)


NAMES_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
INDEX_URL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{d}.csv"


def load_names(cache: Path) -> dict:
    """symbol -> company name (EQUITY_L.csv). Falls back to the symbol itself if NSE does not serve it."""
    f = cache / "EQUITY_L.csv"
    try:
        if not f.exists() or time.time() - f.stat().st_mtime > 7 * 86400:
            f.write_bytes(http_get(NAMES_URL))
    except Exception as e:
        warn(f"  ! company names: {e}")
    try:
        t = pd.read_csv(f, skipinitialspace=True)
        t.columns = [c.strip().upper() for c in t.columns]
        return dict(zip(t["SYMBOL"].astype(str).str.strip(), t["NAME OF COMPANY"].astype(str).str.strip()))
    except Exception:
        return {}


def load_index(cache: Path, dates, index_name="NIFTY 50"):
    """NIFTY 50 open/close per session from NSE's daily index file. Returns None (-> proxy benchmark) if unavailable."""
    d = cache / "index"; d.mkdir(parents=True, exist_ok=True)
    rows, fails = {}, 0
    for dt in sorted(dates, reverse=True):
        dt = pd.Timestamp(dt)
        f = d / f"{dt:%Y%m%d}.csv"
        if not f.exists():
            if fails >= 3 and not rows:
                break
            try:
                f.write_bytes(http_get(INDEX_URL.format(d=f"{dt:%d%m%Y}"), tries=2)); time.sleep(0.3)
            except Exception:
                fails += 1
                continue
        try:
            t = pd.read_csv(f, skipinitialspace=True)
            t.columns = [c.strip().upper() for c in t.columns]
            r = t[t["INDEX NAME"].astype(str).str.strip().str.upper() == index_name].iloc[0]
            oc = next(c for c in t.columns if "OPEN" in c)
            cc = next(c for c in t.columns if "CLOS" in c)
            rows[dt] = (float(pd.to_numeric(r[oc], errors="coerce")), float(pd.to_numeric(r[cc], errors="coerce")))
        except Exception:
            continue
    if len(rows) < 60:
        warn("  ! NIFTY 50 index file unavailable -> using equal-weight NSE proxy as benchmark")
        return None
    return pd.DataFrame(rows, index=["open", "close"]).T.sort_index().dropna()


def _norm_deals(t: pd.DataFrame, kind: str, fallback: date) -> pd.DataFrame:
    """Normalise NSE bulk/block csv (column names vary slightly) -> symbol,date,side,value_cr,client,kind."""
    t = t.copy()
    t.columns = [str(c).strip().upper() for c in t.columns]
    col = lambda *keys: next((c for c in t.columns if all(k in c for k in keys)), None)
    cs, cd, cb, cq, cp, cc = col("SYMBOL"), col("DATE"), col("BUY"), col("QUANTITY"), col("PRICE"), col("CLIENT")
    if not (cs and cb and cq and cp):
        return pd.DataFrame()
    dt = pd.to_datetime(t[cd], format="%d-%b-%Y", errors="coerce") if cd else pd.Series(pd.NaT, index=t.index)
    out = pd.DataFrame({
        "symbol": t[cs].astype(str).str.strip(),
        "date": dt.fillna(pd.Timestamp(fallback)),
        "side": t[cb].astype(str).str.strip().str.upper().str[0].map({"B": "BUY", "S": "SELL"}),
        "value_cr": pd.to_numeric(t[cq].astype(str).str.replace(",", ""), errors="coerce")
                    * pd.to_numeric(t[cp].astype(str).str.replace(",", ""), errors="coerce") / 1e7,
        "client": t[cc].astype(str).str.strip() if cc else "", "kind": kind,
    })
    return out.dropna(subset=["side", "value_cr"])


def update_deals(cache: Path, today: date) -> None:
    """NSE only serves the LATEST day's bulk/block file, so archive it daily -> data/deals/ builds real history."""
    d = cache / "deals"; d.mkdir(parents=True, exist_ok=True)
    for kind, url in (("BULK", BULK_URL), ("BLOCK", BLOCK_URL)):
        try:
            t = _norm_deals(pd.read_csv(io.BytesIO(http_get(url)), skipinitialspace=True), kind, today)
        except Exception as e:
            warn(f"  ! {kind} deals: {e}"); continue
        for day, g in t.groupby(t["date"].dt.date):
            g.to_csv(d / f"{day:%Y%m%d}_{kind}.csv", index=False)


def load_deals(cache: Path, asof: pd.Timestamp, lookback_days=7) -> pd.DataFrame:
    frames = []
    for f in sorted((cache / "deals").glob("*.csv")) if (cache / "deals").exists() else []:
        try:
            t = pd.read_csv(f, parse_dates=["date"])
        except Exception:
            continue
        frames.append(t)
    if not frames:
        return pd.DataFrame(columns=["symbol", "date", "side", "value_cr", "client", "kind"])
    t = pd.concat(frames).drop_duplicates()
    return t[(t.date <= asof) & (t.date > asof - pd.Timedelta(days=lookback_days))]


def deal_summary(deals: pd.DataFrame) -> pd.DataFrame:
    if deals is None or deals.empty:
        return pd.DataFrame(columns=["symbol", "deal_net_cr", "deal_buy_cr"]).set_index("symbol")
    sign = np.where(deals.side == "BUY", 1.0, -1.0)
    t = deals.assign(net=sign * deals.value_cr, buy=np.where(deals.side == "BUY", deals.value_cr, 0.0))
    g = t.groupby("symbol")
    return pd.DataFrame({"deal_net_cr": g.net.sum(), "deal_buy_cr": g.buy.sum()})


# ───────────────────────── indicators ─────────────────────────
def rsi(close: pd.Series, n=14) -> float:
    if len(close) < 3:
        return 50.0
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return float(100 - 100 / (1 + rs.iloc[-1])) if pd.notna(rs.iloc[-1]) else 50.0


def atr(g: pd.DataFrame, n=14) -> float:
    pc = g["close"].shift(1)
    tr = pd.concat([g["high"] - g["low"], (g["high"] - pc).abs(), (g["low"] - pc).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


def clip01(x):
    return float(min(max(x, 0.0), 1.0))


def features(sym: str, g: pd.DataFrame):
    if len(g) < MIN_HISTORY:
        return None
    g = g.reset_index(drop=True)
    c, last = g["close"], g.iloc[-1]
    prev20 = g.iloc[-21:-1]
    ema = lambda n: float(c.ewm(span=n, adjust=False).mean().iloc[-1])
    e10, e20, e50 = ema(10), ema(20), ema(50)
    avg_qty = prev20["qty"].mean()
    avg_del = prev20["deliv_per"].mean()
    ats = g["qty"] / g["trades"].replace(0, np.nan)
    avg_ats = ats.iloc[-21:-1].mean()
    rng = last["high"] - last["low"]
    last10 = g.iloc[-10:]
    acc_mask = (last10["close"] > last10["prev_close"]) & (last10["qty"] > 1.2 * avg_qty) & \
               (last10["deliv_per"] > avg_del)
    turn5, turn20 = g["turnover_cr"].iloc[-5:].mean(), g["turnover_cr"].iloc[-25:-5].mean()
    a = atr(g)
    hi120, lo120 = float(g["high"].iloc[-120:].max()), float(g["low"].iloc[-120:].min())
    rsi_now, rsi_3 = rsi(c), rsi(c.iloc[:-3])
    f = dict(
        high120=hi120, low120=lo120,
        range_pos=float((last["close"] - lo120) / (hi120 - lo120)) if hi120 > lo120 else 0.5,
        drawdown=float(1 - last["close"] / hi120), rsi_chg3=rsi_now - rsi_3,
        ema5=float(c.ewm(span=5, adjust=False).mean().iloc[-1]),
        higher_low=bool(g["low"].iloc[-5:].min() >= g["low"].iloc[-15:-5].min()),
        above_prev5_high=bool(last["close"] > g["high"].iloc[-6:-1].max()),
        symbol=sym, close=float(last["close"]),
        ret1=float(last["close"] / last["prev_close"] - 1) if last["prev_close"] else 0.0,
        ret5=float(c.iloc[-1] / c.iloc[-6] - 1), ret21=float(c.iloc[-1] / c.iloc[-22] - 1),
        ema10=e10, ema20=e20, ema50=e50, rsi=rsi(c), atr=a, atr_pct=a / float(last["close"]),
        vol_ratio=float(last["qty"] / avg_qty) if avg_qty else 1.0,
        deliv_per=float(last["deliv_per"]) if pd.notna(last["deliv_per"]) else np.nan,
        deliv_ratio=float(last["deliv_per"] / avg_del) if avg_del and pd.notna(last["deliv_per"]) else 1.0,
        ats_ratio=float(ats.iloc[-1] / avg_ats) if pd.notna(avg_ats) and avg_ats else 1.0,
        turnover_cr=float(g["turnover_cr"].iloc[-20:].mean()),
        flow_ratio=float(turn5 / turn20) if turn20 else 1.0,
        high20=float(g["high"].iloc[-21:-1].max()), low10=float(g["low"].iloc[-10:].min()),
        close_loc=float((last["close"] - last["low"]) / rng) if rng > 0 else 0.5,
        dist_ema20=float(last["close"] / e20 - 1), acc_days10=int(acc_mask.sum()),
        above50=bool(last["close"] > e50),
    )
    return f


# ───────────────────────── scoring ─────────────────────────
def score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["deliv_per"] = df["deliv_per"].fillna(df["deliv_per"].median())

    # WHALE: footprints of large, delivery-backed buying (+ real bulk/block-deal net buying when available)
    df["deal_net_cr"] = df.get("deal_net_cr", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["deal_ratio"] = (df.deal_net_cr / df.turnover_cr.replace(0, np.nan)).fillna(0.0)
    w = (35 * df.vol_ratio.sub(1).div(2).clip(0, 1) + 25 * df.deliv_ratio.sub(1).div(.5).clip(0, 1)
         + 20 * df.ats_ratio.sub(1).clip(0, 1) + 10 * df.close_loc.clip(0, 1)
         + 10 * df.acc_days10.clip(upper=3) / 3
         + 15 * df.deal_ratio.div(.25).clip(0, 1))
    df["whale_score"] = (np.minimum(w, 100) * np.where(df.ret1 >= 0, 1.0, 0.5)).round(1)
    df["whale"] = (((df.whale_score >= 55) | ((df.deal_ratio >= .10) & (df.whale_score >= 40)))
                   & (df.deliv_per >= 40) & (df.turnover_cr >= 2) & (df.ret1 > -0.01))

    # HYPE: speculative frenzy -> big volume + big 5d move + thin delivery
    h = (40 * (df.vol_ratio / 4).clip(0, 1) + 30 * (df.ret5 / .15).clip(0, 1)
         + 30 * ((50 - df.deliv_per) / 30).clip(0, 1))
    df["hype_score"] = h.round(1)
    df["hype"] = (df.hype_score >= 55) & (df.deliv_per < 40)

    # TREND
    rsi_ok = np.where(df.rsi.between(50, 70), 1.0, np.where(df.rsi.between(45, 75), .5, 0.0))
    df["trend_score"] = (25 * (df.close > df.ema20) + 20 * (df.ema20 > df.ema50) + 15 * (df.ema10 > df.ema20)
                         + 20 * rsi_ok + 20 * (df.ret21 > 0)).round(0)

    # SAFETY: 6 binary checks
    checks = pd.DataFrame({
        "volatility_ok": df.atr_pct <= 0.04, "liquid": df.turnover_cr >= 5,
        "not_extended": df.dist_ema20 <= 0.10, "delivery_ok": df.deliv_per >= 35,
        "not_hype": ~df.hype, "no_circuit_spike": df.ret1 < 0.15,
    })
    df["safety_score"] = (checks.mean(axis=1) * 100).round(0)
    df["safety_flags"] = checks.apply(lambda r: [k for k, v in r.items() if not v], axis=1)

    # POTENTIAL / REVERSAL: stocks sitting LOW in their 6-month range that are starting to turn up with buyers showing up
    p = (25 * ((0.45 - df.range_pos) / 0.40).clip(0, 1)                 # cheap vs own 120-day range
         + 10 * ((df.drawdown - 0.10) / 0.25).clip(0, 1)                # has actually fallen from the high
         + 15 * (df.rsi_chg3 / 8).clip(0, 1) * df.rsi.between(30, 58)   # momentum turning up from weak zone
         + 10 * df.higher_low + 5 * df.above_prev5_high + 5 * (df.close > df.ema5)
         + 30 * (df.whale_score / 60).clip(0, 1))                       # buyers / delivery / bulk deals
    df["potential_score"] = p.round(1)
    df["is_potential"] = ((df.range_pos <= 0.40) & (df.drawdown >= 0.15) & df.rsi.between(30, 58) &
                          (df.rsi_chg3 > 0) & df.higher_low & (df.close > df.ema5) &
                          (df.whale | (df.vol_ratio >= 1.3) | (df.acc_days10 >= 2)) &
                          ~df.hype & (df.deliv_per >= 35) & (df.atr_pct <= 0.05) & (df.turnover_cr >= 3) &
                          (df.ret1 < 0.10) & (df.potential_score >= 45))
    # EARLY tier (relaxed) so the list is never empty: still low, base forming, buyers not yet confirmed
    loose = ((df.range_pos <= 0.50) & (df.drawdown >= 0.10) & df.rsi.between(28, 62) & (df.rsi_chg3 > -1) &
             (df.close > df.ema5 * 0.985) & ~df.hype & (df.deliv_per >= 30) & (df.atr_pct <= 0.06) &
             (df.turnover_cr >= 2) & (df.ret1 < 0.10) & (df.potential_score >= 25))
    df["potential_pool"] = df.is_potential | loose
    df["potential_tier"] = np.where(df.is_potential, "CONFIRMED", np.where(loose, "EARLY", ""))
    return df


def sector_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("sector")
    s = pd.DataFrame({
        "stocks": g.size(), "ret21": g.ret21.median(), "ret5": g.ret5.median(),
        "breadth50": g.above50.mean(), "flow": g.flow_ratio.median(),
        "whales": g.whale.sum(), "hype": g.hype.sum(), "deliv": g.deliv_per.median(),
    })
    s = s[s.stocks >= 3]
    pr = lambda x: x.rank(pct=True)
    s["score"] = (100 * (0.40 * pr(s.ret21) + 0.20 * pr(s.ret5) + 0.25 * pr(s.breadth50) + 0.15 * pr(s.flow))).round(0)

    def status(r):
        if r.score >= 65 and r.ret5 > 0: return "LEADING"
        if r.ret5 > 0 and r.score < 65 and r.ret5 > s.ret5.median(): return "IMPROVING"
        if r.score >= 50 and r.ret5 <= 0: return "WEAKENING"
        return "LAGGING"
    s["status"] = s.apply(status, axis=1)
    return s.sort_values("score", ascending=False)


def position_qty(entry, stop, account, max_risk_pct, size_mult=1.0):
    """Shares limited by BOTH rupee risk and a 30%-of-account cap per stock."""
    risk = entry - stop
    if risk <= 0 or entry <= 0:
        return 0
    return int(min(account * max_risk_pct / 100 * size_mult / risk, account * MAX_POSITION / entry))


def trade_plan(r, account, max_risk_pct, size_mult=1.0):
    entry = r.close
    stop = max(entry - 1.5 * r.atr, r.low10 * 0.995)
    if stop >= entry - 0.5 * r.atr:
        stop = entry - 1.5 * r.atr
    risk = entry - stop
    qty = position_qty(round(entry, 2), round(stop, 2), account, max_risk_pct, size_mult)
    return dict(entry=round(entry, 2), stop=round(stop, 2),
                t1=round(entry + 1.5 * risk, 2), t2=round(entry + 2.5 * risk, 2),
                t3=round(entry + 4.0 * risk, 2), risk_pct=round(100 * risk / entry, 2),
                rr_t2=2.5, qty=qty, capital_used=round(qty * entry))


# ───────────────────────── analysis pipeline ─────────────────────────
def build(hist, sec, args, deals=None):
    """Run the full scoring stack on `hist` (as of its last date). Used for the live run AND every backtest day."""
    feats = [f for s_, g in hist.groupby("symbol") if (f := features(s_, g))]
    df = pd.DataFrame(feats)
    df = df.merge(sec, on="symbol", how="left")
    df["sector"] = df["sector"].fillna("Other")
    df = df[(df.close >= args.min_price) & (df.turnover_cr >= args.min_turnover_cr)].reset_index(drop=True)
    ds = deal_summary(deals)
    df = df.merge(ds, left_on="symbol", right_index=True, how="left")
    df = score(df)

    secs = sector_table(df[df.sector != "Other"])
    df = df.merge(secs[["score", "status"]].rename(columns={"score": "sector_score", "status": "sector_status"}),
                  left_on="sector", right_index=True, how="left")
    df["sector_score"] = df.sector_score.fillna(0)
    top_sectors = list(secs.head(5).index)
    df["in_top_sector"] = df.sector.isin(top_sectors)
    df["composite"] = (0.35 * df.trend_score + 0.25 * df.whale_score + 0.20 * df.safety_score
                       + 0.20 * df.sector_score).round(1)
    df["is_safe"] = (df.trend_score >= 75) & (df.safety_score == 100) & df.in_top_sector
    df["is_swing"] = ((df.trend_score >= 60) & (df.rsi < 75) & (df.close >= 0.98 * df.high20) &
                      (df.whale | (df.vol_ratio >= 1.5)) & ~df.hype & (df.safety_score >= 66))
    df["pick_type"] = ""
    df["rank_in_sector"] = 0
    return df, secs, top_sectors


def kind_of(r):
    if r.get("is_potential", False) and not (r.is_swing or r.is_safe):
        return "REVERSAL"
    return "SWING" if r.is_swing else "SAFE" if r.is_safe else "TREND"


def pick_sector_leaders(df, top_sectors):
    """Best stock of each top-5 sector (swing > safe > best trend)."""
    picks = []
    for sec_name in top_sectors:
        d = df[df.sector == sec_name]
        for m in (d.is_swing, d.is_safe, (d.trend_score >= 60) & ~d.hype):
            c = d[m].sort_values("composite", ascending=False)
            if len(c):
                picks.append(c.index[0]); break
    return picks


def pick_overall_v1(df, n=5, per_sector=2):
    """Top-N across the whole market. Swing/safe setups get a ranking bonus; max `per_sector` per sector."""
    pool = df[(~df.hype) & (df.trend_score >= 60) & (df.safety_score >= 66)].copy()
    pool["_rank"] = pool.composite + 8 * pool.is_swing + 4 * pool.is_safe
    picks, cnt = [], {}
    for idx, r in pool.sort_values("_rank", ascending=False).iterrows():
        if cnt.get(r.sector, 0) >= per_sector and r.sector != "Other":
            continue
        picks.append(idx); cnt[r.sector] = cnt.get(r.sector, 0) + 1
        if len(picks) == n: break
    return picks


def breadth_of(df):
    return float(df.above50.mean()) * 100


def regime_of(breadth):
    return "BULLISH" if breadth >= 55 else "CHOPPY" if breadth >= 40 else "RISK_OFF"


def pick_overall(df, n=5, per_sector=2):
    """v2: regime-gated. SWING first; SAFE only in LEADING sectors with whale >= 65; no picks when breadth < 40%."""
    breadth = breadth_of(df)
    regime = regime_of(breadth)
    if regime == "RISK_OFF":
        return []
    pool = df[(~df.hype) & (df.trend_score >= 60) & (df.safety_score >= 66)]
    leading = pool.sector_status == "LEADING"
    if regime == "CHOPPY":
        pool = pool[leading & pool.is_swing & (pool.whale_score >= 60)]
    else:
        pool = pool[pool.is_swing | (pool.is_safe & leading & (pool.whale_score >= 65))]
        if breadth <= 60:                      # above 60% breadth the sector-status gate is lifted
            pool = pool[pool.sector_status.isin(["LEADING", "IMPROVING"])]
    picks, cnt = [], {}
    for idx, r in pool.sort_values(["is_swing", "composite"], ascending=False).iterrows():
        if cnt.get(r.sector, 0) >= per_sector:
            continue
        picks.append(idx); cnt[r.sector] = cnt.get(r.sector, 0) + 1
        if len(picks) == n: break
    return picks


def pick_potential(df, n=5, per_sector=2):
    pool = df[df.potential_pool].assign(_k=lambda x: x.potential_score + 100 * x.is_potential)
    pool = pool.sort_values("_k", ascending=False)
    picks, cnt = [], {}
    for idx, r in pool.iterrows():
        if cnt.get(r.sector, 0) >= per_sector and r.sector != "Other":
            continue
        picks.append(idx); cnt[r.sector] = cnt.get(r.sector, 0) + 1
        if len(picks) == n: break
    return picks


# ───────────────────────── backtest (walk-forward on cached history) ─────────────────────────
def simulate(arr, d, plan, hold, slip):
    """Enter next session's open; exit at stop / T2 / time-stop. Stop is checked first (conservative).
    Gross = raw open fill, no costs. Net = open fill worsened by `slip`, minus round-trip COST."""
    dates, o, h, l, c = arr
    i = int(dates.searchsorted(np.datetime64(d), side="right"))
    if i + hold > len(dates):
        return None
    entry, stop, t1, t2 = o[i], plan["stop"], plan["t1"], plan["t2"]
    risk = plan["entry"] - plan["stop"]
    if risk <= 0 or entry <= stop:
        gross = entry / plan["entry"] - 1
        net, base_risk = gross - slip - COST, max(risk, 1e-9)
        return dict(ret_gross=gross, ret=net, r=net * plan["entry"] / base_risk, why="gap_stop", t1=False)
    hit1 = False
    for k in range(i, i + hold):
        if l[k] <= stop:
            px, why = min(o[k], stop), "stop"; break
        if h[k] >= t1: hit1 = True
        if h[k] >= t2:
            px, why = max(o[k], t2), "target"; break
    else:
        px, why = c[i + hold - 1], "time"
    fill = entry * (1 + slip)
    net = px / fill - 1 - COST
    return dict(ret_gross=px / entry - 1, ret=net, r=net * fill / risk, why=why, t1=hit1)


def max_drawdown(x, hold, step):
    """Closed-trade equity curve. Capital is split into overlapping cohorts of 5 slots; unused slots stay in cash."""
    cohorts = max(1, -(-hold // step))
    eq = (1 + (x.ret * x.w).groupby(x.date).sum().sort_index() / 5 / cohorts).cumprod()
    return float((eq / np.maximum(eq.cummax(), 1) - 1).min())


def backtest(hist, sec, args, P=None):
    arrs = {s_: (g["date"].values, g["open"].values, g["high"].values, g["low"].values, g["close"].values)
            for s_, g in hist.groupby("symbol")}
    dates = np.sort(hist["date"].unique())
    hold = args.hold
    if len(dates) < MIN_HISTORY + hold + 5:
        return None
    cand = dates[max(MIN_HISTORY, len(dates) - hold - args.bt_days):len(dates) - hold:args.bt_step]
    trades, base = [], []
    ebase, eregs = {5: [], 15: [], 30: []}, {}
    for d in cand:
        d = pd.Timestamp(d)
        try:
            df, secs, tops = build(hist[hist.date <= d], sec, args, deals=None)
        except Exception as e:
            warn(f"  ! backtest {d:%F}: {e}"); continue
        if df.empty: continue
        rets = []
        for x in df.symbol.head(400):                       # baseline: same entry/exit timing, every liquid stock
            dts, o_, _, _, c_ = arrs[x]
            i = int(dts.searchsorted(d.to_datetime64(), side="right"))
            if i + hold <= len(dts):
                rets.append(c_[i + hold - 1] / o_[i] - 1)
        if rets:
            base.append(float(np.mean(rets)))
        regime = regime_of(breadth_of(df))
        books = [("v1", pick_overall_v1(df), hold, 1.0),
                 ("overall", pick_overall(df), hold, 0.5 if regime == "CHOPPY" else 1.0),
                 ("sector_leaders", pick_sector_leaders(df, tops), hold, 1.0)]
        if P is not None:                                    # AI Swing Report engine (same zero look-ahead rules)
            try:
                reg5, cands = eng.evaluate(df, secs, P, d, None, verbose_text=False)
                epicks, _ = eng.select(cands, reg5)
                eregs[reg5["label"]] = eregs.get(reg5["label"], 0) + 1
            except Exception as e:
                warn(f"  ! engine backtest {d:%F}: {e}"); epicks = pd.DataFrame()
            for hh in ebase:
                rr_ = []
                for x in df.symbol.head(400):
                    dts, o_, _, _, c_ = arrs[x]
                    i = int(dts.searchsorted(d.to_datetime64(), side="right"))
                    if i + hh <= len(dts): rr_.append(c_[i + hh - 1] / o_[i] - 1)
                ib = int(P["c"].index.searchsorted(d, side="right"))
                nb = (float(P["bench_c"].iloc[ib + hh - 1] / P["bench_o"].iloc[ib] - 1) if ib + hh <= len(P["c"]) else np.nan)
                if rr_: ebase[hh].append((float(np.mean(rr_)), nb))
            for _, r in epicks.iterrows():
                res = simulate(arrs[r.symbol], d.to_datetime64(), dict(entry=r.entry, stop=r.stop, t1=r.t1, t2=r.t2),
                               int(r.max_hold), args.slippage_pct / 100)
                if res: trades.append(dict(book=f"engine_{r.setup_code}", date=f"{d:%Y-%m-%d}", symbol=r.symbol,
                                           sector=r.sector, type=r.setup, w=1.0, hold=int(r.max_hold), **res))
        pots = pick_potential(df)
        books += [(f"potential_{h}", pots, h, 1.0) for h in (hold, *POT_HOLDS)]
        for book, idxs, h, w in books:
            for idx in idxs:
                r = df.loc[idx]
                arr = arrs[r.symbol]
                if book.startswith("potential"):          # same entries for 10/20/30, so horizons compare fairly
                    i = int(arr[0].searchsorted(d.to_datetime64(), side="right"))
                    if i + max(POT_HOLDS) > len(arr[0]):
                        continue
                res = simulate(arr, d.to_datetime64(), trade_plan(r, args.account, args.max_risk_pct), h,
                               args.slippage_pct / 100)
                if res: trades.append(dict(book=book, date=f"{d:%Y-%m-%d}", symbol=r.symbol, sector=r.sector,
                                           type=kind_of(r), w=w, hold=h, **res))
    if not trades:
        return None
    t = pd.DataFrame(trades)

    def stats(x, hold=None):
        if not len(x):
            return None
        gain, loss = float(x.ret[x.ret > 0].sum()), float(-x.ret[x.ret < 0].sum())
        return dict(trades=int(len(x)), days=int(x.date.nunique()), win_rate=round(float((x.ret > 0).mean()), 3),
                    gross_ret=round(float(x.ret_gross.mean()), 4), avg_ret=round(float(x.ret.mean()), 4),
                    avg_r=round(float(x.r.mean()), 2), profit_factor=round(gain / loss, 2) if loss else None,
                    max_dd=round(max_drawdown(x, hold or int(x.hold.iloc[0]), args.bt_step), 4),
                    t1_hit=round(float(x.t1.mean()), 3),
                    stopped=round(float(x.why.isin(["stop", "gap_stop"]).mean()), 3),
                    target=round(float((x.why == "target").mean()), 3))
    book = lambda name: stats(t[t.book == name])
    ov = t[t.book == "overall"]
    et = t[t.book.str.startswith("engine_")]
    slip_ = args.slippage_pct / 100
    engine = None
    if len(et):
        days = sorted(et.date.unique()); cut = days[int(len(days) * 0.6)]
        bm = {}
        for hh, v in ebase.items():
            if v:
                u = float(np.mean([a for a, _ in v])); nn = [b for _, b in v if np.isfinite(b)]
                bm[str(hh)] = dict(universe_net=round((1 + u) / (1 + slip_) - 1 - COST, 4),
                                   nifty_net=round(float(np.mean(nn)) - slip_ - COST, 4) if nn else None)
        engine = dict(
            overall=stats(et, 15), by_setup={k.split("_")[1]: stats(g) for k, g in et.groupby("book")},
            in_sample=stats(et[et.date < cut], 15), out_of_sample=stats(et[et.date >= cut], 15), split_date=cut,
            regime_days=eregs, benchmark=bm, benchmark_source=P["bench_src"],
            note="AI Swing Report rules were fixed from the written specification BEFORE this window was examined and have not "
                 "been tuned on it; the 60/40 split is shown for transparency. Picks follow the live regime cap. Fundamentals are "
                 "not part of the backtest. Small samples (<30 trades) are statistically meaningless.")
    uni = float(np.mean(base)) if base else None
    slip = args.slippage_pct / 100
    return dict(
        hold_days=hold, signal_days=len(cand), first=f"{pd.Timestamp(cand[0]):%Y-%m-%d}",
        last=f"{pd.Timestamp(cand[-1]):%Y-%m-%d}", cost_pct=COST * 100, slippage_pct=args.slippage_pct,
        universe_avg_ret=round(uni, 4) if uni is not None else None,
        universe_net_ret=round((1 + uni) / (1 + slip) - 1 - COST, 4) if uni is not None else None,
        engine=engine, overall_v1=book("v1"), overall=book("overall"), sector_leaders=book("sector_leaders"),
        potential={str(h): book(f"potential_{h}") for h in (hold, *POT_HOLDS)},
        by_type={k: stats(g) for k, g in ov.groupby("type")},
        recent=json.loads(ov.sort_values("date").tail(25).round(4).to_json(orient="records")),
        note="Walk-forward on cached bhavcopy: each past day re-scored using only data up to that day; entry = next open; "
             "exit at stop, T2 (2.5R) or after hold days. Bulk/block deals are not in the backtest (no history). "
             "v2 rules were chosen after seeing this window, so its v2 result is in-sample. "
             "Past results do not guarantee future results.")


# ───────────────────────── main ─────────────────────────
def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        import demo_data
        cache = demo_data.make(Path(args.cache) / "demo")
        sec_path = cache / "sectors.csv"
        hist = load_history(cache, demo_data.LAST_DAY, polite_sleep=0, offline=True)
        asof_ts = hist["date"].max()
        deals = _norm_deals(pd.read_csv(cache / "deals.csv"), "BULK", asof_ts.date())
    else:
        end = datetime.now(IST).date()          # today in IST; a 404 for today just means "not published yet"
        cache = Path(args.cache)
        hist = load_history(cache, end)
        sec_path = Path(args.sectors)
        asof_ts = hist["date"].max()
        if not args.no_deals:
            update_deals(cache, asof_ts.date())
        deals = load_deals(cache, asof_ts)

    asof = asof_ts
    print(f"Loaded {hist.symbol.nunique()} symbols, {hist.date.nunique()} sessions, as of {asof:%d-%b-%Y}")
    sec = load_sectors(sec_path)

    # shrink to liquid names once (keeps backtest fast)
    last = hist[hist.date > asof - pd.Timedelta(days=30)].groupby("symbol").agg(t=("turnover_cr", "mean"), p=("close", "last"))
    keep = last[(last.t >= args.min_turnover_cr) & (last.p >= args.min_price)].index
    full_hist = hist          # backtest filters liquidity day by day, never by today's survivors
    hist = hist[hist.symbol.isin(keep)]

    df, secs, top_sectors = build(hist, sec, args, deals)
    breadth = breadth_of(df)
    regime = regime_of(breadth)
    size_mult = 0.5 if regime == "CHOPPY" else 1.0
    plans = df.apply(lambda r: trade_plan(r, args.account, args.max_risk_pct, size_mult), axis=1, result_type="expand")
    df = pd.concat([df, plans], axis=1)

    cols = ["symbol", "sector", "sector_status", "close", "ret1", "ret5", "ret21", "rsi", "atr_pct",
            "vol_ratio", "deliv_per", "deliv_ratio", "ats_ratio", "acc_days10", "turnover_cr", "deal_net_cr",
            "whale_score", "hype_score", "potential_score", "is_potential", "potential_tier", "range_pos", "drawdown", "rsi_chg3", "trend_score", "safety_score", "safety_flags", "composite",
            "whale", "hype", "is_safe", "is_swing", "entry", "stop", "t1", "t2", "t3", "risk_pct", "qty",
            "capital_used", "pick_type", "rank_in_sector"]
    rec = lambda d: json.loads(d[cols].round(4).to_json(orient="records"))
    top = lambda m, by, n: rec(df[m].sort_values(by, ascending=False).head(n))

    sector_picks = pick_sector_leaders(df, top_sectors)
    overall_picks = pick_overall(df)
    for i in set(sector_picks) | set(overall_picks):
        df.loc[i, "pick_type"] = kind_of(df.loc[i])
    pot_picks = pick_potential(df)
    for i in pot_picks:
        if not df.loc[i, "pick_type"]:          # keep SWING/SAFE label on Top 5 picks
            df.loc[i, "pick_type"] = "REVERSAL"
    pot_rows = []
    for sec_name in df.sector.unique():
        d = df[(df.sector == sec_name) & df.potential_pool].assign(_k=lambda x: x.potential_score + 100 * x.is_potential)
        d = d.sort_values("_k", ascending=False).head(5)
        for k, idx in enumerate(d.index, 1):
            pot_rows.append(idx); df.loc[idx, "rank_in_sector"] = k
    potential_top5 = rec(df.loc[pot_picks]) if pot_picks else []
    potential_by_sector = rec(df.loc[pot_rows].sort_values(["sector", "rank_in_sector"])) if pot_rows else []
    top5 = rec(df.loc[sector_picks]) if sector_picks else []
    top5_overall = rec(df.loc[overall_picks]) if overall_picks else []

    rows = []
    for sec_name in secs.index:
        d = df[(df.sector == sec_name) & (df.trend_score >= 50) & ~df.hype].sort_values("composite", ascending=False).head(5)
        for i, idx in enumerate(d.index, 1):
            rows.append(idx); df.loc[idx, "rank_in_sector"] = i
            if not df.loc[idx, "pick_type"]: df.loc[idx, "pick_type"] = kind_of(df.loc[idx])
    by_sector = rec(df.loc[rows]) if rows else []

    prev, run_log = None, []
    try:
        old = json.loads((out / 'latest.json').read_text())['meta']
        prev, run_log = old['asof'], old.get('run_log', [])
    except Exception: pass
    now = datetime.now(IST)
    today_status = None
    if not args.demo:
        if asof.date() == now.date():
            today_status = "published"
        elif now.weekday() >= 5:
            today_status = "no_session"
        elif any(str(now.date()) in w for w in WARN):
            today_status = "download_failed"
        else:
            today_status = "not_published"      # NSE 404: not uploaded yet, or market holiday
        run_log = ([dict(time=f"{now:%Y-%m-%d %H:%M}", status=today_status, asof=f"{asof:%Y-%m-%d}")] + run_log)[:20]
    names = {} if args.demo else load_names(cache)
    bench = None if args.demo else load_index(cache, full_hist.date.unique())
    P = eng.make_panels(full_hist, bench)
    ereg, ecands = eng.evaluate(df, secs, P, asof, names)
    epicks, ewatch = eng.select(ecands, ereg)
    jr = lambda d_: json.loads(d_.to_json(orient="records")) if len(d_) else []
    swing_report = dict(
        asof=f"{asof:%Y-%m-%d}", price_timestamp=f"NSE end-of-day close, {asof:%d-%b-%Y}", source="NSE daily bhavcopy (price, volume, delivery), "
        "bulk/block deals, NSE index file; sector map from niftyindices constituents", regime=ereg, picks=jr(epicks), watch=jr(ewatch),
        message=eng.NO_SETUP_MSG if not len(epicks) else "", benchmark=P["bench_src"],
        assumptions="End-of-day data only (no intraday/live quotes). Entry assumed near next session; stops/targets are rule-based from "
                    "technical invalidation, ATR and resistance. Score is out of 80 available points rescaled to 100 because fundamentals are not available.",
        limitations="No fundamentals, results, pledging or news were checked. No survivorship-free universe. Costs/slippage are modelled only in the backtest. "
                    "All decisions need your own approval; this is research support, not advice.")
    bt = None if args.no_backtest else backtest(full_hist, sec, args, P)

    mkt = dict(
        run_date=f"{now:%Y-%m-%d}", today_status=today_status, run_log=run_log,
        asof=f"{asof:%Y-%m-%d}", generated=datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        universe=int(len(df)), advancers=int((df.ret1 > 0).sum()), decliners=int((df.ret1 < 0).sum()),
        pct_above_ema50=round(float(df.above50.mean()) * 100, 1), top_sectors=top_sectors,
        demo=bool(args.demo), account=args.account, max_risk_pct=args.max_risk_pct, regime=regime,
        size_mult=size_mult,
        deals_used=int(len(deals)) if deals is not None else 0,
        sessions=int(hist.date.nunique()), new_session=(prev != f"{asof:%Y-%m-%d}"), warnings=WARN[:8],
    )
    # per-stock snapshot (public market data only, NO personal data) used by kite_portfolio.py to judge your holdings
    emap = {r.symbol: (r.status, int(r.score), r.setup) for r in ecands.itertuples()} if len(ecands) else {}
    ucols = ["symbol", "sector", "sector_status", "close", "ret1", "ret5", "ret21", "rsi", "atr", "atr_pct", "ema10", "ema20",
             "ema50", "trend_score", "safety_score", "composite", "hype", "whale", "turnover_cr", "stop", "t2"]
    uni = json.loads(df[ucols].round(4).to_json(orient="records"))
    for u in uni:
        u["engine"] = dict(zip(("status", "score", "setup"), emap[u["symbol"]])) if u["symbol"] in emap else None
    (out / "universe.json").write_text(json.dumps(dict(asof=f"{asof:%Y-%m-%d}", rows=uni), separators=(",", ":")))
    payload = dict(
        meta=mkt,
        sectors=json.loads(secs.reset_index().round(4).to_json(orient="records")),
        top5_overall=top5_overall, top5=top5, by_sector=by_sector,
        potential_top5=potential_top5, potential=rec(df[df.potential_pool].assign(_k=lambda x: x.potential_score + 100 * x.is_potential).sort_values("_k", ascending=False).head(40)),
        potential_by_sector=potential_by_sector,
        whales=top(df.whale, "whale_score", 25),
        hype=top(df.hype, "hype_score", 20),
        safe=top(df.is_safe, "composite", 25),
        swing=top(df.is_swing, "composite", 25),
        leaders=rec(df.sort_values("composite", ascending=False).head(60)),
        swing_report=swing_report,
        backtest=bt,
    )
    (out / "latest.json").write_text(json.dumps(payload, indent=1))
    hdir = out / "history"; hdir.mkdir(exist_ok=True)
    (hdir / f"{asof:%Y%m%d}.json").write_text(json.dumps(dict(meta=mkt, top5_overall=top5_overall, top5=top5)))
    pd.DataFrame(swing_report["picks"]).to_csv(out / "swing_report.csv", index=False)
    for k in ("top5_overall", "potential_top5", "potential_by_sector", "top5", "by_sector", "whales", "hype", "safe", "swing"):
        pd.DataFrame(payload[k]).to_csv(out / f"{k}.csv", index=False)
    print(f"Top sectors: {top_sectors}")
    print("Potential (low, turning):", [(r["symbol"], r["potential_score"]) for r in potential_top5], "| confirmed", int(df.is_potential.sum()), "early", int((df.potential_pool & ~df.is_potential).sum()))
    print("Top 5 overall:", [(r["symbol"], r["pick_type"]) for r in top5_overall])
    print(f"AI Swing Report: regime {ereg['label']} ({ereg['points']:+d} pts, cap {ereg['max_picks']}) | "
          f"BUY {len(epicks)} WAIT {len(ewatch)} | candidates {len(ecands)}")
    for _, r in epicks.iterrows():
        print(f"   {r.symbol:12s} {r.setup:22s} score {r.score} entry {r.entry_lo}-{r.entry_hi} SL {r.stop} T1 {r.t1} T2 {r.t2} RR {r.rr2}")
    if bt and bt.get("engine"):
        e_ = bt["engine"]
        print("Engine backtest by setup:", {k: (v["trades"], v["win_rate"], v["avg_ret"], v["profit_factor"]) for k, v in e_["by_setup"].items()})
    if bt:
        rows = {"Before (v1)": bt["overall_v1"], "After (v2)": bt["overall"],
                **{f"Potential {h}d": v for h, v in bt["potential"].items()}}
        table = pd.DataFrame({k: v for k, v in rows.items() if v}).T
        table.to_csv(out / "backtest_compare.csv", index_label="book")
        print(f"Backtest {bt['first']}..{bt['last']} (net of {bt['cost_pct']:.2f}% cost, {bt['slippage_pct']}% slippage)")
        print(table[["trades", "days", "win_rate", "gross_ret", "avg_ret", "avg_r", "profit_factor", "max_dd"]].to_string())
    print(f"Whales {len(payload['whales'])} | Hype {len(payload['hype'])} | Safe {len(payload['safe'])} | "
          f"Swing {len(payload['swing'])}  -> {out/'latest.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic data, no network")
    ap.add_argument("--cache", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--sectors", default="sectors.csv")
    ap.add_argument("--account", "--capital", type=float, default=16000, help="account size in rupees")
    ap.add_argument("--max-risk-pct", "--risk-pct", type=float, default=1.5, help="%% of account risked per trade")
    ap.add_argument("--slippage-pct", type=float, default=0.10, help="worse fill on next-day open entry, %%")
    ap.add_argument("--min-price", type=float, default=20)
    ap.add_argument("--min-turnover-cr", type=float, default=2.0)
    ap.add_argument("--hold", type=int, default=10, help="backtest max holding sessions")
    ap.add_argument("--bt-days", type=int, default=120, help="backtest window (sessions)")
    ap.add_argument("--bt-step", type=int, default=2, help="backtest every Nth session")
    ap.add_argument("--no-backtest", action="store_true")
    ap.add_argument("--no-deals", action="store_true")
    run(ap.parse_args())
