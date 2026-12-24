#!/usr/bin/env python3
"""
kite_portfolio.py -- READ-ONLY Zerodha portfolio analyzer.  It can NOT place, modify or cancel orders.

How login works (official Kite Connect OAuth):
  * Your browser opens ZERODHA'S OWN login page.  You type your user ID, password and TOTP THERE.
    This script never sees, asks for, or stores your Zerodha password / PIN / TOTP.
  * Zerodha redirects to your Redirect URL with a one-time `request_token`.  You paste that address back here.
  * The script exchanges it (with your API secret, typed hidden or taken from the KITE_API_SECRET env var) for a
    daily access token that lives only in memory.  Nothing is written to disk except portfolio_report.html.

Your holdings stay on YOUR computer.  Never commit portfolio_report.html or publish it on the website.

Usage
  python kite_portfolio.py --universe public/universe.json            # after the bot has produced it
  python kite_portfolio.py --site https://YOUR-SITE.vercel.app        # fetches <site>/universe.json
  python kite_portfolio.py --demo --universe public/universe.json     # fake holdings, no Zerodha needed
Env (optional): KITE_API_KEY, KITE_API_SECRET.

Research support only. Not investment advice; every action is your own decision.
"""
import argparse, getpass, hashlib, html, json, os, re, sys, urllib.error, urllib.parse, urllib.request, webbrowser
from pathlib import Path

API = "https://api.kite.trade"
LOGIN = "https://kite.zerodha.com/connect/login"
MAX_WEIGHT = 25.0        # % of portfolio in one stock before we flag it


# ───────────────────────── Kite Connect (official REST API) ─────────────────────────
def kite(path, api_key, token=None, data=None):
    headers = {"X-Kite-Version": "3"}
    if token:
        headers["Authorization"] = f"token {api_key}:{token}"
    body = urllib.parse.urlencode(data).encode() if data else None
    try:
        with urllib.request.urlopen(urllib.request.Request(API + path, data=body, headers=headers), timeout=30) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Kite API error {e.code} on {path}: {e.read()[:300]!r}")
    if j.get("status") != "success":
        raise SystemExit(f"Kite API error on {path}: {j}")
    return j["data"]


def checksum(api_key, request_token, api_secret):
    return hashlib.sha256((api_key + request_token + api_secret).encode()).hexdigest()


def login(api_key, api_secret):
    url = f"{LOGIN}?v=3&api_key={urllib.parse.quote(api_key)}"
    print("\nOpening Zerodha's own login page. Enter user ID, password and TOTP THERE - never in this window.")
    print("If the browser does not open, visit:\n  " + url)
    webbrowser.open(url)
    back = input("\nAfter logging in you are redirected to your Redirect URL (the page may fail to load - that is fine).\n"
                 "Paste the FULL address from the browser bar here: ").strip()
    q = urllib.parse.parse_qs(urllib.parse.urlparse(back).query)
    rt = (q.get("request_token") or [""])[0]
    if not rt or (q.get("status") or ["success"])[0] != "success":
        raise SystemExit("No request_token found in that address - login was not completed.")
    return kite("/session/token", api_key, data=dict(api_key=api_key, request_token=rt,
                                                     checksum=checksum(api_key, rt, api_secret)))["access_token"]


# ───────────────────────── analysis (pure rules, no LLM) ─────────────────────────
def norm(sym):
    return re.sub(r"-(BE|BZ|SM|ST|T0|X|N\d)$", "", str(sym).upper())


def load_universe(src):
    if str(src).startswith("http"):
        with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
            u = json.load(r)
    else:
        u = json.loads(Path(src).read_text())
    return u["asof"], {r["symbol"]: r for r in u["rows"]}


def verdict(u, ltp):
    """Rule-based status for one holding. Returns (label, css, note, trail_stop)."""
    atr = u["atr"] or 0
    trail = round(min(max(u["close"] - 2 * atr, u["ema20"] - 0.5 * atr), ltp - 0.75 * atr), 2)   # always below the live price
    eng = u.get("engine")
    trail_note = f"trail stop {trail} ({(ltp - trail) / ltp:.1%} below live price)"
    if u["hype"]:
        return "REVIEW", "warn", f"Hype / low-delivery spike - consider booking profit; {trail_note}", trail
    if u["close"] < u["ema50"] and u["trend_score"] < 50:
        return "WEAK", "bad", f"Below EMA50 with a broken trend - review; exit if it closes lower; {trail_note}", trail
    if u["close"] < u["ema20"]:
        return "CAUTION", "warn", f"Below EMA20 - tighten stop; {trail_note}", trail
    if eng and eng.get("status") == "BUY CANDIDATE":
        return "STRONG", "good", f"Fresh {eng['setup']} setup (score {eng['score']}) - hold; {trail_note}", trail
    if u["trend_score"] >= 60 and u["close"] > u["ema20"] > u["ema50"]:
        return "HOLD", "good", f"Uptrend intact - hold; {trail_note}", trail
    return "NEUTRAL", "mu", f"Sideways / no edge - hold only with a stop; {trail_note}", trail


def analyze(holdings, uni):
    rows, total = [], sum((h["quantity"] + h.get("t1_quantity", 0)) * h["last_price"] for h in holdings) or 1.0
    for h in holdings:
        qty = h["quantity"] + h.get("t1_quantity", 0)
        if qty <= 0:
            continue
        sym, ltp, avg = norm(h["tradingsymbol"]), h["last_price"], h["average_price"]
        value, invested = qty * ltp, qty * avg
        r = dict(symbol=sym, exch=h.get("exchange", ""), qty=qty, avg=avg, ltp=ltp, value=value, invested=invested,
                 pnl=value - invested, pnl_pct=(ltp / avg - 1) if avg else 0, day_pct=h.get("day_change_percentage", 0) / 100,
                 weight=100 * value / total, sector="Unclassified")
        u = uni.get(sym) if r["exch"] in ("NSE", "") else None
        if u is None:
            r.update(label="NOT ANALYSED", css="mu", note="Not in the NSE liquid-stock data (BSE-only, illiquid or new listing)", trail=None)
        else:
            r["sector"] = u["sector"]
            r["label"], r["css"], r["note"], r["trail"] = verdict(u, ltp)
            r["risk_rs"] = max(0.0, qty * (ltp - r["trail"])) if r["trail"] else None
        rows.append(r)
    return sorted(rows, key=lambda r: -r["value"]), total


def summarize(rows, total):
    inv, pnl = sum(r["invested"] for r in rows), sum(r["pnl"] for r in rows)
    sec = {}
    for r in rows:
        sec[r["sector"]] = sec.get(r["sector"], 0) + r["weight"]
    actions = []
    for r in rows:
        if r["label"] == "WEAK":
            actions.append(f"{r['symbol']}: trend broken (below EMA50) - decide whether to exit; {r['note'].split(';')[-1].strip()}.")
        elif r["label"] in ("CAUTION", "REVIEW"):
            actions.append(f"{r['symbol']}: {r['note']}.")
        if r["weight"] > MAX_WEIGHT:
            actions.append(f"{r['symbol']} is {r['weight']:.0f}% of the portfolio (limit {MAX_WEIGHT:.0f}%) - consider trimming for diversification.")
    for s, w in sorted(sec.items(), key=lambda x: -x[1]):
        if w > 40 and s != "Unclassified":
            actions.append(f"Sector {s} is {w:.0f}% of the portfolio - concentration risk.")
    return dict(value=total, invested=inv, pnl=pnl, pnl_pct=pnl / inv if inv else 0, sectors=sec,
                weak=sum(r["label"] == "WEAK" for r in rows), n=len(rows),
                risk_rs=sum(r.get("risk_rs") or 0 for r in rows), actions=actions)


# ───────────────────────── report ─────────────────────────
def inr(x):
    return f"₹{x:,.0f}"


def report(rows, s, positions, asof, out):
    e = html.escape
    sign = lambda x: "up" if x >= 0 else "dn"
    tr = "".join(
        f"<tr><td class=l><b>{e(r['symbol'])}</b></td><td class=l>{e(r['sector'])}</td><td>{r['qty']}</td><td>{r['avg']:.2f}</td><td>{r['ltp']:.2f}</td>"
        f"<td>{inr(r['value'])}</td><td>{r['weight']:.0f}%</td><td class={sign(r['pnl'])}>{inr(r['pnl'])} ({r['pnl_pct']:.1%})</td>"
        f"<td class={sign(r['day_pct'])}>{r['day_pct']:.1%}</td><td class=l><span class='pill {r['css']}'>{r['label']}</span></td>"
        f"<td class=l>{e(r['note'])}</td></tr>" for r in rows)
    sec = "".join(f"<div class=sec><span>{e(k)}</span><i style='width:{min(100, v):.0f}%'></i><b>{v:.0f}%</b></div>"
                  for k, v in sorted(s["sectors"].items(), key=lambda x: -x[1]))
    pos = "".join(f"<tr><td class=l>{e(p['tradingsymbol'])}</td><td class=l>{e(p['product'])}</td><td>{p['quantity']}</td><td>{p['average_price']:.2f}</td>"
                  f"<td>{p['last_price']:.2f}</td><td class={sign(p['pnl'])}>{inr(p['pnl'])}</td></tr>" for p in positions if p["quantity"])
    act = "".join(f"<li>{e(a)}</li>" for a in s["actions"]) or "<li>No rule-based warnings today.</li>"
    page = f"""<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>My Portfolio - read-only analysis</title><style>
:root{{--bg:#0f1216;--card:#171b21;--tx:#e8ebef;--mu:#8b94a1;--bd:#262c35;--g:#34c27a;--r:#f0605a;--a:#f2b533}}
body{{margin:0;background:var(--bg);color:var(--tx);font:14px/1.45 system-ui,sans-serif}}.w{{max-width:1250px;margin:auto;padding:18px}}
.k{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:12px 0}}.k div,.c{{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px 14px}}
.k b{{display:block;font-size:20px}}.k span,.sub{{color:var(--mu);font-size:12px}}.c{{margin-bottom:14px}}table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{text-align:right;padding:6px 8px;border-bottom:1px solid var(--bd)}}th{{color:var(--mu);font-size:12px}}.l{{text-align:left}}.up{{color:var(--g)}}.dn{{color:var(--r)}}
.pill{{padding:2px 9px;border-radius:999px;font-size:11px;font-weight:700}}.good{{background:#0b6b3a;color:#d9f3e4}}.warn{{background:#8a5b00;color:#fdecc4}}.bad{{background:#9b241c;color:#fbdcd9}}.mu{{background:var(--bd)}}
.sec{{display:grid;grid-template-columns:150px 1fr 50px;gap:8px;align-items:center;margin:4px 0}}.sec i{{height:8px;background:var(--a);border-radius:4px}}
.warnbox{{border:1px solid var(--a);color:var(--a);border-radius:10px;padding:8px 12px;margin-bottom:12px;font-size:12px}}</style><div class=w>
<h1 style="margin:0">My Portfolio <span class=sub>read-only analysis · market data as of {e(asof)} (NSE end of day) · live prices from Kite</span></h1>
<div class=warnbox>Private page: it contains your holdings. Keep it on your computer - never commit or publish it. This tool cannot place orders.</div>
<div class=k><div><b>{inr(s['value'])}</b><span>Current value</span></div><div><b>{inr(s['invested'])}</b><span>Invested</span></div>
<div><b class={sign(s['pnl'])}>{inr(s['pnl'])} ({s['pnl_pct']:.1%})</b><span>Total P&amp;L</span></div><div><b>{s['n']}</b><span>Holdings</span></div>
<div><b class={'dn' if s['weak'] else 'up'}>{s['weak']}</b><span>Weak (broken trend)</span></div><div><b>{inr(s['risk_rs'])}</b><span>Open risk to trail stops</span></div></div>
<div class=c><h3 style="margin:0 0 6px">Suggested actions (rules, not advice)</h3><ul>{act}</ul></div>
<div class=c><h3 style="margin:0 0 6px">Holdings</h3><div style="overflow-x:auto"><table><tr><th class=l>Stock</th><th class=l>Sector</th><th>Qty</th><th>Avg</th><th>LTP</th><th>Value</th><th>Weight</th><th>P&amp;L</th><th>Today</th><th class=l>Status</th><th class=l>Why / trail stop</th></tr>{tr}</table></div></div>
<div class=c><h3 style="margin:0 0 6px">Sector exposure</h3>{sec}</div>
{('<div class=c><h3 style="margin:0 0 6px">Open positions</h3><table><tr><th class=l>Symbol</th><th class=l>Product</th><th>Qty</th><th>Avg</th><th>LTP</th><th>P&amp;L</th></tr>'+pos+'</table></div>') if pos else ''}
<div class=sub>Status rules: WEAK = below EMA50 and trend score &lt; 50 · CAUTION = below EMA20 · REVIEW = hype/low-delivery spike · STRONG/HOLD = uptrend or active engine setup. Trail stop = higher of (close − 2×ATR) and (EMA20 − 0.5×ATR), never closer than 0.75×ATR to the live price.
Fundamentals, results and news are not checked. Research support only - not investment advice; every decision is yours.</div></div></html>"""
    Path(out).write_text(page, encoding="utf-8")


# ───────────────────────── main ─────────────────────────
def demo_holdings(uni):
    picks = sorted(uni.values(), key=lambda r: -r["turnover_cr"])[:8]
    return [dict(tradingsymbol=p["symbol"], exchange="NSE", quantity=10 + i * 5, t1_quantity=0, average_price=round(p["close"] * (0.8 + 0.05 * i), 2),
                 last_price=p["close"], day_change_percentage=p["ret1"] * 100) for i, p in enumerate(picks)], []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", default="public/universe.json", help="path or URL of universe.json produced by the bot")
    ap.add_argument("--site", help="your deployed site, e.g. https://xyz.vercel.app (uses <site>/universe.json)")
    ap.add_argument("--out", default="portfolio_report.html")
    ap.add_argument("--demo", action="store_true", help="fake holdings, no Zerodha login")
    a = ap.parse_args()
    src = a.site.rstrip("/") + "/universe.json" if a.site else a.universe
    asof, uni = load_universe(src)
    if a.demo:
        holdings, positions = demo_holdings(uni)
    else:
        key = os.environ.get("KITE_API_KEY") or input("Kite API key: ").strip()
        secret = os.environ.get("KITE_API_SECRET") or getpass.getpass("Kite API secret (hidden, never saved): ").strip()
        token = login(key, secret)
        holdings = kite("/portfolio/holdings", key, token)
        positions = kite("/portfolio/positions", key, token).get("net", [])
    rows, total = analyze(holdings, uni)
    s = summarize(rows, total)
    report(rows, s, positions, asof, a.out)
    print(f"\n{s['n']} holdings · value {inr(s['value'])} · P&L {inr(s['pnl'])} ({s['pnl_pct']:.1%}) · weak {s['weak']}")
    for x in s["actions"][:8]:
        print(" -", x)
    print(f"\nReport written to {a.out} (private - do not publish).")
    webbrowser.open(Path(a.out).resolve().as_uri())


if __name__ == "__main__":
    main()
