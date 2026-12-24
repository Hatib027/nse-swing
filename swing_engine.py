"""
swing_engine.py -- rule-based "AI Swing Report" engine (no LLM, nothing invented).

Design rules
  * Every indicator is computed ONCE on wide (date x symbol) panels using only causal operations
    (ewm / rolling / shift).  Reading row `d` therefore can never see data after `d` -> zero look-ahead by
    construction, both in the live run and in the walk-forward backtest.
  * Score = Technical 30 + Sector 20 + Fundamentals 20 + Momentum/Volume 20 + Risk/Reward 10.
    Free NSE end-of-day files contain NO fundamentals, so the 20 fundamental points are left out and the
    remaining 80 are rescaled to 100.  Every candidate is labelled "Fundamentals: NOT CHECKED".
  * Stops use technical invalidation capped by ATR; targets come from real resistance levels or a measured
    move / ATR projection (basis is shown), never from arbitrary multiples.
Research / decision support only.  Not investment advice.
"""
import numpy as np
import pandas as pd

# code -> (name, holding-window label, max sessions used by the backtest)
SETUPS = {
    "A": ("Breakout", "Normal swing, 5-15 sessions", 15),
    "B": ("Breakout Retest", "Normal swing, 5-15 sessions", 15),
    "C": ("Trend Following", "Positional swing, 15-30 sessions", 30),
    "D": ("Pullback Entry", "Normal swing, 5-15 sessions", 15),
    "E": ("Momentum Continuation", "Short swing, 2-5 sessions", 5),
    "F": ("Reversal", "Positional swing, 15-30 sessions", 30),
}
ORDER = ["A", "B", "D", "E", "C", "F"]          # first match wins
REGIMES = {                                      # label: (max picks, min score for BUY CANDIDATE)
    "Strong Bullish": (10, 75), "Mild Bullish": (7, 75), "Sideways": (5, 80),
    "Mild Bearish": (3, 85), "Strong Bearish": (0, 101),
}
NO_SETUP_MSG = "NO HIGH-CONFIDENCE SWING SETUP AVAILABLE — WAIT FOR BETTER OPPORTUNITIES."
MIN_SESSIONS = 120


def clip01(x):
    return np.clip(x, 0.0, 1.0)


# ───────────────────────── panels (causal) ─────────────────────────
def make_panels(hist: pd.DataFrame, bench: pd.DataFrame | None = None) -> dict:
    """hist: long frame (symbol, date, open, high, low, close, qty, turnover_cr, deliv_per).
    bench: optional frame indexed by date with columns open, close (NIFTY 50). Falls back to an equal-weight proxy."""
    h = hist.drop_duplicates(["date", "symbol"])
    pv = lambda col: h.pivot(index="date", columns="symbol", values=col).sort_index()
    o, hi, lo, c, v = pv("open"), pv("high"), pv("low"), pv("close"), pv("qty")
    P = dict(o=o, h=hi, l=lo, c=c, v=v)
    ew = lambda s, n, mp=None: s.ewm(span=n, adjust=False, min_periods=mp or n).mean()
    for n in (9, 20, 50):
        P[f"e{n}"] = ew(c, n)
    P["e200"] = ew(c, 200, MIN_SESSIONS)            # needs >=120 sessions (documented limitation)
    P["n"] = c.notna().cumsum()                     # sessions of history per symbol so far

    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    P["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    P["rsi3"] = P["rsi"].shift(3)

    macd = ew(c, 12) - ew(c, 26)
    P["mh"] = macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()
    P["mh1"] = P["mh"].shift(1)

    pc = c.shift(1)
    tr = np.maximum(np.maximum(hi - lo, (hi - pc).abs()), (lo - pc).abs())
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    P["atr"] = atr
    um, dm = hi - hi.shift(1), lo.shift(1) - lo
    pdm = um.where((um > dm) & (um > 0), 0.0)
    mdm = dm.where((dm > um) & (dm > 0), 0.0)
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    P["adx"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    P["bbw"] = 4 * sd20 / sma20                      # (upper-lower)/mid
    P["bbw_min60"] = P["bbw"].rolling(60, min_periods=30).min()
    P["volr"] = v / v.rolling(20).mean().shift(1)
    P["high20"] = hi.rolling(20).max().shift(1)      # prior 20-day high (excludes today)
    P["res60"] = hi.rolling(60, min_periods=40).max().shift(1)
    P["res120"] = hi.rolling(120, min_periods=80).max().shift(1)
    P["resall"] = hi.rolling(250, min_periods=100).max().shift(1)
    P["base_h"] = hi.rolling(20).max() - lo.rolling(20).min()
    P["low5"], P["low10"] = lo.rolling(5).min(), lo.rolling(10).min()
    P["low3"] = lo.rolling(3).min()
    P["hl"] = (P["low5"] >= lo.shift(5).rolling(10).min()).astype(float)
    P["cloc"] = ((c - lo) / (hi - lo).replace(0, np.nan)).fillna(0.5)
    for k in (1, 5, 21, 63):
        P[f"r{k}"] = c.pct_change(k, fill_method=None)

    # breakout memory: level of the most recent volume-confirmed breakout (<=12 sessions old) and its age
    bo = (c > P["high20"]) & (P["volr"] >= 1.3) & (c > P["e50"])
    pos = pd.DataFrame(np.broadcast_to(np.arange(len(c))[:, None], c.shape).astype(float), index=c.index, columns=c.columns)
    P["bo_level"] = P["high20"].where(bo).ffill(limit=12)
    P["bo_age"] = pos - pos.where(bo).ffill(limit=12)

    # benchmark (NIFTY 50 when available, else an equal-weight proxy of the whole universe)
    if bench is not None and len(bench) > 60:
        b = bench.reindex(c.index).ffill()
        bc, bo_ = b["close"], b["open"]
        P["bench_src"] = "NIFTY 50"
    else:
        bc = (1 + c.pct_change(fill_method=None).median(axis=1).fillna(0)).cumprod() * 1000
        bo_ = bc.shift(1).fillna(bc.iloc[0])
        P["bench_src"] = "equal-weight proxy of NSE liquid universe (NIFTY index file unavailable)"
    P["bench_c"], P["bench_o"] = bc, bo_
    P["bench_e50"] = bc.ewm(span=50, adjust=False, min_periods=50).mean()
    P["bench_e200"] = bc.ewm(span=200, adjust=False, min_periods=MIN_SESSIONS).mean()
    rv = bc.pct_change().rolling(20).std() * np.sqrt(252)
    P["bench_vol"], P["bench_vol_med"] = rv, rv.rolling(120, min_periods=60).median()
    P["bench_r21"], P["bench_r63"] = bc.pct_change(21), bc.pct_change(63)
    return P


# ───────────────────────── market regime (5 levels) ─────────────────────────
def regime5(df: pd.DataFrame, secs: pd.DataFrame, P: dict, d: pd.Timestamp) -> dict:
    pts, why = 0, []
    breadth = float(df.above50.mean()) * 100
    b = 2 if breadth >= 65 else 1 if breadth >= 55 else 0 if breadth >= 40 else -1 if breadth >= 30 else -2
    pts += b; why.append(f"breadth {breadth:.0f}% above EMA50 ({b:+d})")
    bc, e50, e200 = (float(P[k].get(d, np.nan)) for k in ("bench_c", "bench_e50", "bench_e200"))
    if np.isfinite(e50):
        if bc > e50 and (not np.isfinite(e200) or e50 > e200): t = 2
        elif bc > e50: t = 1
        elif bc < e50 and np.isfinite(e200) and e50 < e200: t = -2
        else: t = -1
        pts += t; why.append(f"benchmark vs EMA50/200 ({t:+d})")
    part = float(secs.status.isin(["LEADING", "IMPROVING"]).mean()) if len(secs) else 0.5
    s = 1 if part >= 0.6 else -1 if part <= 0.25 else 0
    pts += s; why.append(f"{part:.0%} of sectors LEADING/IMPROVING ({s:+d})")
    vol, med = float(P["bench_vol"].get(d, np.nan)), float(P["bench_vol_med"].get(d, np.nan))
    volhi = bool(np.isfinite(vol) and np.isfinite(med) and vol > 1.5 * med)
    if volhi: pts -= 1; why.append("volatility elevated (-1)")
    label = ("Strong Bullish" if pts >= 4 else "Mild Bullish" if pts >= 2 else "Sideways" if pts >= -1
             else "Mild Bearish" if pts >= -3 else "Strong Bearish")
    mx, mn = REGIMES[label]
    if volhi: mx = max(0, mx - 2)
    return dict(label=label, points=int(pts), max_picks=int(mx), min_score=int(mn), breadth=round(breadth, 1),
                volatility_high=volhi, sector_participation=round(part, 2), reasons=why, benchmark=P["bench_src"])


# ───────────────────────── evaluation ─────────────────────────
def evaluate(df: pd.DataFrame, secs: pd.DataFrame, P: dict, d: pd.Timestamp, names: dict | None = None,
             per_sector: int = 2, top_n: int = 10, verbose_text: bool = True):
    """df = rows from nse_scanner.build() for date d.  Returns (regime dict, candidates DataFrame)."""
    reg = regime5(df, secs, P, d)
    if d not in P["c"].index or df.empty:
        return reg, pd.DataFrame()
    syms = df.symbol.values
    g = lambda k: P[k].loc[d].reindex(syms).values.astype(float)
    c, o, hi, lo = g("c"), g("o"), g("h"), g("l")
    e9, e20, e50, e200 = g("e9"), g("e20"), g("e50"), g("e200")
    rsi, rsi3, mh, mh1, adx, atr = g("rsi"), g("rsi3"), g("mh"), g("mh1"), g("adx"), g("atr")
    volr, high20, base_h, cloc = g("volr"), g("high20"), g("base_h"), g("cloc")
    low3, low5, low10, hl = g("low3"), g("low5"), g("low10"), g("hl")
    bo_level, bo_age, nobs = g("bo_level"), g("bo_age"), g("n")
    res = {k: g(k) for k in ("res60", "res120", "resall")}
    r1, r5, r21, r63 = g("r1"), g("r5"), g("r21"), g("r63")
    b21, b63 = float(P["bench_r21"].get(d, 0) or 0), float(P["bench_r63"].get(d, 0) or 0)
    rs63 = r63 - b63
    sec_med = df.groupby("sector").ret21.transform("median").values
    rs_sec = df.ret21.values - sec_med

    ok = np.isfinite(c) & np.isfinite(e200) & np.isfinite(adx) & np.isfinite(atr) & np.isfinite(rsi) & (nobs >= MIN_SESSIONS)
    up = (c > e20) & (e20 > e50) & (e50 > e200)
    A = ok & (c > high20) & (volr >= 1.5) & (cloc >= 0.6) & (c > e50) & (rsi < 76) & (c <= high20 * 1.05) & (adx >= 15)
    B = ok & (bo_age >= 2) & (bo_age <= 12) & (low3 <= bo_level * 1.01) & (c > bo_level) & (c > e20) & (rsi >= 42) & (rsi <= 68)
    D = ok & (e20 > e50) & (e50 > e200 * 0.98) & (c >= e50) & (c <= e20 * 1.02) & (lo <= e20 * 1.01) & (rsi >= 38) & \
        (rsi <= 58) & (c > o) & (adx >= 16) & (volr < 1.3)
    E = ok & (rsi >= 58) & (rsi <= 74) & (mh > 0) & (mh > mh1) & (r5 > 0) & (volr >= 1.2) & (c > e20) & \
        (c >= 0.97 * high20) & (adx >= 25)
    C = ok & up & (adx >= 22) & (mh > 0) & (rsi >= 50) & (rsi <= 68) & (r21 > 0) & (c <= e20 * 1.08)
    F = ok & df.is_potential.values
    flags = dict(A=A, B=B, C=C, D=D, E=E, F=F)
    code = np.full(len(df), "", dtype=object)
    for k in reversed(ORDER):
        code[flags[k]] = k
    failed_bo = (bo_age >= 1) & (bo_age <= 8) & (c < bo_level * 0.995)

    idx = np.where(code != "")[0]
    if not len(idx):
        return reg, pd.DataFrame()
    rows = []
    for i in idx:
        k = code[i]
        lvl = high20[i] if k == "A" else bo_level[i] if k == "B" else np.nan
        # --- stop: technical invalidation, tighter of structure and 2.5 ATR, but never closer than 0.75 ATR
        s = {"A": lvl - .5 * atr[i], "B": min(low5[i], lvl) - .25 * atr[i], "C": e50[i] - .25 * atr[i],
             "D": min(lo[i], low5[i]) - .25 * atr[i], "E": max(e20[i] - .25 * atr[i], c[i] - 2 * atr[i]),
             "F": low10[i] - .25 * atr[i]}[k]
        stop = min(max(s, c[i] - 2.5 * atr[i]), c[i] - .75 * atr[i])
        risk = c[i] - stop
        # --- entry zone (do not chase beyond it)
        if k == "A": z = (lvl, min(c[i] * 1.01, lvl + atr[i]))
        elif k == "B": z = (lvl, lvl + .75 * atr[i])
        elif k in "CE": z = (max(e20[i], c[i] - .75 * atr[i]), c[i] * 1.005)
        elif k == "D": z = (e20[i] * .995, c[i] * 1.005)
        else: z = (c[i] - .5 * atr[i], c[i] * 1.005)
        # --- targets: real resistance first, then measured move, then ATR projection; need >= 1R reward
        cand = [(res[n][i], n) for n in ("res60", "res120", "resall")]
        mm_base = lvl if np.isfinite(lvl) else c[i]
        cand += [(mm_base + base_h[i], "measured move"), (c[i] + 3 * atr[i], "3×ATR projection")]
        cand = sorted((p, n) for p, n in cand if np.isfinite(p) and p >= c[i] + risk)
        tg = []
        for p, n in cand:
            if not tg or p >= tg[-1][0] * 1.015:
                tg.append((p, n))
        t1, t2, t3 = [(tg[j] if j < len(tg) else (np.nan, "")) for j in range(3)]
        rr1 = (t1[0] - c[i]) / risk if np.isfinite(t1[0]) else np.nan
        rr2 = (t2[0] - c[i]) / risk if np.isfinite(t2[0]) else np.nan

        # --- score (out of 80 available points, rescaled to 100)
        if k == "F":
            tech = (12 * clip01((0.45 - df.range_pos.values[i]) / 0.40) + 6 * clip01(df.rsi_chg3.values[i] / 8) +
                    4 * (c[i] > df.ema5.values[i]) + 4 * (hl[i] > 0) + 4 * (cloc[i] > 0.6))
        else:
            tech = (4 * (c[i] > e20[i]) + 5 * (e20[i] > e50[i]) + 5 * (e50[i] > e200[i]) +
                    (6 if adx[i] >= 25 else 4 if adx[i] >= 20 else 0) + 4 * (mh[i] > 0) +
                    4 * (45 <= rsi[i] <= 70) + 2 * (hl[i] > 0))
        sec_pts = 14 * np.nan_to_num(df.sector_score.values[i]) / 100 + 6 * clip01((rs_sec[i] + .03) / .06)
        mom = (7 * clip01((volr[i] - 1) / 1.5) + 4 * clip01((df.deliv_ratio.values[i] - 1) / .5) +
               5 * clip01((rs63[i] + .02) / .12) + 4 * clip01(df.whale_score.values[i] / 60))
        rr_pts = 10 * clip01(((rr2 if np.isfinite(rr2) else 1) - 1) / 2)
        score = round((min(tech, 30) + sec_pts + mom + rr_pts) / 80 * 100)
        cls = "STRONG" if score >= 85 else "GOOD" if score >= 75 else "WATCHLIST" if score >= 65 else "REJECT"

        # --- hard rejection rules
        rej = []
        if df.turnover_cr.values[i] < 5: rej.append("poor liquidity (<₹5 cr avg turnover)")
        if not np.isfinite(rr1) or rr1 < 1.0: rej.append("no technical target giving ≥1R (negative/poor risk-reward)")
        if failed_bo[i]: rej.append("failed breakout (closed back below breakout level)")
        if df.hype.values[i]: rej.append("hype / low-delivery frenzy")
        if r1[i] >= .15: rej.append("circuit-type spike today")
        if atr[i] / c[i] > .06: rej.append("ATR >6% — too volatile / gap risk")
        extended = (c[i] > z[1] * 1.0001) or ((c[i] / e20[i] - 1) > .10) or (r5[i] > .12)
        if rej or cls == "REJECT": status = "AVOID"
        elif cls == "WATCHLIST" or extended or not (np.isfinite(rr2) and rr2 >= 2) or score < reg["min_score"]: status = "WAIT"
        else: status = "BUY CANDIDATE"
        wait_why = []
        if status == "WAIT":
            if cls == "WATCHLIST": wait_why.append("score in watchlist band (65–74)")
            if extended: wait_why.append("price already above ideal entry zone — do not chase")
            if not (np.isfinite(rr2) and rr2 >= 2): wait_why.append("reward to Target 2 below 1:2")
            if score < reg["min_score"] and cls != "WATCHLIST": wait_why.append(f"regime '{reg['label']}' needs score ≥ {reg['min_score']}")

        sec_status = df.sector_status.values[i]
        cat, risks = [], []
        if verbose_text:
            cat.append({"A": lambda: f"Closed above the 20-day high {lvl:.2f} on {volr[i]:.1f}× average volume",
                        "B": lambda: f"Retested breakout level {lvl:.2f} and held ({int(bo_age[i])} sessions after breakout)",
                        "C": lambda: f"EMA20 > EMA50 > EMA200 with ADX {adx[i]:.0f}",
                        "D": lambda: f"Pullback to EMA20 ({e20[i]:.2f}) inside an intact uptrend, bullish candle",
                        "E": lambda: f"RSI {rsi[i]:.0f}, MACD histogram rising, volume {volr[i]:.1f}× average",
                        "F": lambda: f"{df.drawdown.values[i]:.0%} below 6-month high, RSI turning up, higher low formed"}[k]())
            if sec_status in ("LEADING", "IMPROVING"): cat.append(f"Sector {df.sector.values[i]} is {sec_status} (score {df.sector_score.values[i]:.0f})")
            if rs63[i] > .03: cat.append(f"Outperforming the benchmark by {rs63[i]:.1%} over 63 sessions")
            if df.deliv_ratio.values[i] >= 1.2: cat.append(f"Delivery {df.deliv_per.values[i]:.0f}% ({df.deliv_ratio.values[i]:.1f}× normal)")
            if df.deal_net_cr.values[i] > 0: cat.append(f"Bulk/block-deal net buying ₹{df.deal_net_cr.values[i]:.1f} cr (7 days)")
            if np.isfinite(bbw := g("bbw")[i]) and bbw <= g("bbw_min60")[i] * 1.25 and k in "AB": cat.append("Breakout from a tight Bollinger squeeze")
            risks.append("Fundamentals, results, pledging and news were NOT checked — verify before trading")
            if rsi[i] >= 70: risks.append(f"RSI {rsi[i]:.0f} — near overbought")
            if adx[i] < 20 and k != "F": risks.append(f"ADX {adx[i]:.0f} — weak trend")
            if np.isfinite(t1[0]) and (t1[0] / c[i] - 1) < .03: risks.append(f"Nearest target only {(t1[0] / c[i] - 1):.1%} away")
            if sec_status in ("WEAKENING", "LAGGING"): risks.append(f"Sector {df.sector.values[i]} is {sec_status}")
            if atr[i] / c[i] > .04: risks.append(f"ATR {atr[i] / c[i]:.1%} — gap risk")
            if reg["label"] in ("Sideways", "Mild Bearish", "Strong Bearish"): risks.append(f"Market regime: {reg['label']}")
            if k == "F": risks.append("Counter-trend setup — needs more time and a smaller position")
        inval = {"A": f"Close back below the breakout level {lvl:.2f}, or below stop {stop:.2f}",
                 "B": f"Close below the retest low / stop {stop:.2f}",
                 "C": f"Close below EMA50 ({e50[i]:.2f}) / stop {stop:.2f}",
                 "D": f"Close below the pullback low / stop {stop:.2f}",
                 "E": f"MACD histogram turns negative, close below EMA20 ({e20[i]:.2f}) or stop {stop:.2f}",
                 "F": f"Lower low below {stop:.2f}"}[k]
        sym = syms[i]
        rows.append(dict(
            symbol=sym, name=(names or {}).get(sym, sym), sector=df.sector.values[i], sector_status=sec_status,
            close=round(c[i], 2), entry=round(c[i], 2), score=int(score), score_class=cls,
            setup_code=k, setup=SETUPS[k][0], holding=SETUPS[k][1], max_hold=SETUPS[k][2], status=status,
            wait_reason="; ".join(wait_why), reject_reasons=rej,
            entry_lo=round(z[0], 2), entry_hi=round(z[1], 2), stop=round(stop, 2), risk_pct=round(100 * risk / c[i], 2),
            t1=round(t1[0], 2) if np.isfinite(t1[0]) else None, t1_basis=t1[1],
            t2=round(t2[0], 2) if np.isfinite(t2[0]) else None, t2_basis=t2[1],
            t3=round(t3[0], 2) if np.isfinite(t3[0]) else None, t3_basis=t3[1],
            rr1=round(rr1, 2) if np.isfinite(rr1) else None, rr2=round(rr2, 2) if np.isfinite(rr2) else None,
            tech_pts=round(min(tech, 30), 1), sector_pts=round(sec_pts, 1), momvol_pts=round(mom, 1), rr_pts=round(rr_pts, 1),
            fundamentals="NOT CHECKED (no free automated source) — score rescaled from 80 to 100 points",
            technicals=f"RSI {rsi[i]:.0f} · ADX {adx[i]:.0f} · MACD hist {'+' if mh[i] > 0 else '−'} · "
                       f"EMA20/50/200 {e20[i]:.0f}/{e50[i]:.0f}/{e200[i]:.0f} · vol {volr[i]:.1f}×",
            catalysts=cat[:4], risks=risks[:5], invalidation=inval,
            rs63=round(float(rs63[i]), 4), whale_score=float(df.whale_score.values[i]),
            deal_net_cr=float(df.deal_net_cr.values[i]), sector_score=float(np.nan_to_num(df.sector_score.values[i])),
            atr_pct=round(atr[i] / c[i], 4), turnover_cr=round(float(df.turnover_cr.values[i]), 1)))
    out = pd.DataFrame(rows)
    return reg, out


def select(cands: pd.DataFrame, reg: dict, per_sector: int = 2, top_n: int = 10):
    """Apply the regime cap: BUY CANDIDATEs ranked by score, max `per_sector` per sector, max min(top_n, regime cap).
    Everything else that is not AVOID stays visible as WAIT (watch list)."""
    if cands is None or cands.empty:
        return pd.DataFrame(), pd.DataFrame()
    cap = min(top_n, reg["max_picks"])
    buy = cands[cands.status == "BUY CANDIDATE"].sort_values(["score", "rr2"], ascending=False)
    picks, cnt = [], {}
    for idx, r in buy.iterrows():
        if len(picks) >= cap: break
        if cnt.get(r.sector, 0) >= per_sector and r.sector != "Other": continue
        picks.append(idx); cnt[r.sector] = cnt.get(r.sector, 0) + 1
    rest = cands[(cands.status != "AVOID") & ~cands.index.isin(picks)].copy()
    rest.loc[rest.status == "BUY CANDIDATE", "status"] = "WAIT"
    rest.loc[rest.wait_reason == "", "wait_reason"] = "outside the regime pick limit / sector cap"
    return cands.loc[picks].reset_index(drop=True), rest.sort_values("score", ascending=False).head(15).reset_index(drop=True)
