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
import argparse, getpass, os, sys, webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "api"))
from _core import *                      # noqa: F401,F403  (shared analysis + Kite client)
from _core import KiteError, kite, exchange, login_url, analyze, summarize, report_html, inr


def login(api_key, api_secret):
    import urllib.parse
    url = login_url(api_key)
    print("\nOpening Zerodha's own login page. Enter user ID, password and TOTP THERE - never in this window.\nIf the browser does not open, visit:\n  " + url)
    webbrowser.open(url)
    back = input("\nPaste the FULL address you were redirected to: ").strip()
    q = urllib.parse.parse_qs(urllib.parse.urlparse(back).query)
    rt = (q.get("request_token") or [""])[0]
    if not rt or (q.get("status") or ["success"])[0] != "success":
        raise SystemExit("No request_token found in that address - login was not completed.")
    return exchange(api_key, api_secret, rt)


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
        try:
            token = login(key, secret)
            holdings = kite("/portfolio/holdings", key, token)
            positions = kite("/portfolio/positions", key, token).get("net", [])
        except KiteError as e:
            raise SystemExit(str(e))
    rows, total = analyze(holdings, uni)
    s = summarize(rows, total)
    Path(a.out).write_text(report_html(rows, s, positions, asof), encoding="utf-8")
    print(f"\n{s['n']} holdings · value {inr(s['value'])} · P&L {inr(s['pnl'])} ({s['pnl_pct']:.1%}) · weak {s['weak']}")
    for x in s["actions"][:8]:
        print(" -", x)
    print(f"\nReport written to {a.out} (private - do not publish).")
    webbrowser.open(Path(a.out).resolve().as_uri())


if __name__ == "__main__":
    main()
