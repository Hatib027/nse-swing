# NSE Swing Scanner (fully automatic)

Nothing to upload. A GitHub Actions bot runs every weekday evening (18:00, 18:45, 20:15, 22:00 IST — later runs are retries
if NSE hasn't published yet), downloads the NSE bhavcopy (price + volume + delivery) and bulk/block deals, scores everything,
backtests the rules on past data, and commits `public/latest.json` + `public/index.html`. Netlify (or GitHub Pages) redeploys.

## Output (dashboard tabs)
- **Top 5 overall** – best 5 in the whole market (max 2 per sector) with entry / stop / T1-T3 / qty.
- **Sector leaders** – best stock in each of the top-5 sectors.
- **Top 5 per sector** – 5 best non-hype stocks in *every* sector.
- Swing, Safe, Whale (incl. real bulk/block-deal net buying), Hype, Leaders.
- **Track record** panel – walk-forward backtest of the same rules on the last ~120 sessions vs buying every liquid stock.

## One-time setup
1. Push this folder to a GitHub repo. Settings → Actions → General → Workflow permissions: *Read and write*.
2. Actions tab → **nse-eod-sync** → *Run workflow* once (first run downloads ~230 days of bhavcopy, ~5-10 min).
3. Netlify → Import from Git → publish dir `public` (already in `netlify.toml`). Or enable GitHub Pages on `/public`.

## Local
`pip install -r requirements.txt` · `python nse_scanner.py` (live) · `python nse_scanner.py --demo` (offline test)
Flags: `--account` (16000), `--max-risk-pct` (1.5), `--slippage-pct` (0.10), `--hold`, `--bt-days`, `--no-backtest`, `--no-deals`.

## Notes
- "Whale" is inferred from volume/delivery/trade-size footprints plus bulk/block deals; NSE only serves the latest day's
  deal file, so the bot archives it daily and history builds up over time (the backtest does not use deals).
- If NSE blocks GitHub's IPs (possible), runs will log HTTP errors and keep the previous data; run locally on a cron instead:
  `15 18 * * 1-5 cd /path/nse_swing && python nse_scanner.py --out public && python build_site.py`.
- Not investment advice.

## AI Swing Report (rule-based, `swing_engine.py`)
First tab of the dashboard. Implements the written spec on the free NSE end-of-day data the bot already downloads:
- **Indicators:** EMA 9/20/50/200, RSI 14, MACD, ADX 14, ATR 14, Bollinger width, volume vs 20-day average, relative strength vs NIFTY 50
  (equal-weight proxy if NSE's index file is unavailable), sector-relative strength.
- **Setups:** A Breakout · B Breakout retest · C Trend following · D Pullback · E Momentum continuation · F Reversal, each with a holding window.
- **Score (100):** technical 30, sector 20, momentum/volume 20, risk/reward 10 — **fundamentals (20) are NOT available from free NSE files**, so the
  other 80 points are rescaled to 100 and every stock says "Fundamentals: NOT CHECKED". 85+ strong · 75–84 good · 65–74 watchlist · <65 reject.
- **Stops/targets:** technical invalidation capped by ATR; targets from real resistance, measured move or ATR projection (basis shown); Target 3 only if justified.
- **Status:** BUY CANDIDATE / WAIT (extended, R:R < 1:2, watchlist score, regime cap) / AVOID (hard rejects). Never forces picks:
  with none it prints "NO HIGH-CONFIDENCE SWING SETUP AVAILABLE — WAIT FOR BETTER OPPORTUNITIES."
- **5-level market regime** (breadth, benchmark trend, sector participation, volatility) caps the number of picks: 10 / 7 / 5 / 3 / 0.
- **Backtest:** per-setup, walk-forward, zero look-ahead (indicators are causal panels), net of 0.30% cost + slippage, with profit factor, max drawdown,
  expectancy (avg R), sample size, 60/40 in-sample / out-of-sample split and a NIFTY/universe benchmark.

Zerodha/Kite Connect is intentionally **not** used: its access token expires every morning and needs an interactive login (never give an AI or a script your
Kite password/OTP), and the free NSE end-of-day files already contain everything a daily swing report needs. Research support only — not investment advice.

## Portfolio analyzer (`kite_portfolio.py`, read-only, runs on YOUR computer)
Official Zerodha Kite Connect login: Zerodha's own page asks for your password/TOTP; this script never sees them.
1. developers.kite.trade -> Create app -> plan **Personal (free)** is enough (holdings/positions API; no historical or live data needed).
   Redirect URL: `http://localhost`. Copy the API key and secret (keep the secret out of GitHub).
2. `python kite_portfolio.py --site https://YOUR-SITE.vercel.app` (it reads `universe.json` the bot publishes) and follow the prompts.
3. Opens `portfolio_report.html` (private: holdings, status per stock, trail stops, sector/concentration warnings). Never commit or publish it.
It cannot place or modify orders.

### Portfolio on the deployed site (no localhost)
`api/portfolio.py` is a Vercel serverless function. Setup once:
1. Kite developer console -> your app -> **Redirect URL** = `https://YOUR-DOMAIN/api/portfolio` (your real Vercel domain).
2. Vercel -> Project -> Settings -> Environment Variables: `KITE_API_KEY` and `KITE_API_SECRET` (never put them in code or GitHub). Redeploy.
3. Open the dashboard -> **My portfolio →** (or `/api/portfolio`). Zerodha's own page asks for your user ID, password and TOTP; you are sent back
   to a private, read-only report. Nothing is stored; the function cannot place orders; only your own Zerodha client ID can log in to your app.
`kite_portfolio.py` is the optional command-line version of the same analysis.
