"""Vercel serverless function:  /api/portfolio
  * no request_token  -> redirects to Zerodha's OWN login page (you type password + TOTP there, never on this site)
  * with request_token -> exchanges it for a daily access token IN MEMORY, reads holdings/positions, returns a private report.
Nothing is stored. Read-only: it never places orders.
Environment variables (Vercel -> Project Settings -> Environment Variables):  KITE_API_KEY, KITE_API_SECRET
Kite app Redirect URL must be:  https://<your-domain>/api/portfolio
"""
import html
import os
import sys
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(__file__))
import _core as core  # noqa: E402

STYLE = ("<meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><meta name=robots content=noindex>"
         "<body style='background:#0f1216;color:#e8ebef;font:15px system-ui;max-width:640px;margin:40px auto;padding:0 16px'>")


def msg(title, body, link=True):
    again = "<p><a style='color:#6b9cff' href='/api/portfolio'>Log in with Zerodha again</a> · <a style='color:#6b9cff' href='/'>Dashboard</a></p>" if link else ""
    return f"{STYLE}<h2>{html.escape(title)}</h2><p>{body}</p>{again}"


class handler(BaseHTTPRequestHandler):
    def _send(self, code, page, location=None):
        data = page.encode()
        self.send_response(code)
        if location:
            self.send_header("Location", location)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Robots-Tag", "noindex")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        key, secret = os.environ.get("KITE_API_KEY", "").strip(), os.environ.get("KITE_API_SECRET", "").strip()
        if not key or not secret:
            return self._send(500, msg("Not configured yet", "Add <b>KITE_API_KEY</b> and <b>KITE_API_SECRET</b> in Vercel → Project → Settings → "
                                       "Environment Variables, then redeploy.", link=False))
        q = parse_qs(urlparse(self.path).query)
        rt = (q.get("request_token") or [""])[0]
        if not rt:
            return self._send(302, "", location=core.login_url(key))
        if (q.get("status") or ["success"])[0] != "success":
            return self._send(400, msg("Login was not completed", "Zerodha did not confirm the login."))
        try:
            token = core.exchange(key, secret, rt)
            holdings = core.kite("/portfolio/holdings", key, token)
            positions = core.kite("/portfolio/positions", key, token).get("net", [])
            host = self.headers.get("x-forwarded-host") or self.headers.get("host")
            asof, uni = core.load_universe(f"https://{host}/universe.json")
            rows, total = core.analyze(holdings, uni)
            return self._send(200, core.report_html(rows, core.summarize(rows, total), positions, asof))
        except core.KiteError as e:
            return self._send(502, msg("Zerodha refused the request", html.escape(str(e)) +
                                       "<br>A login link can be used only once - do not refresh this page."))
        except Exception as e:  # universe.json missing, network, etc.
            return self._send(502, msg("Could not build the report", html.escape(f"{type(e).__name__}: {e}") +
                                       "<br>If universe.json is missing, wait for the next bot run to publish it."))
