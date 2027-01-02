"""הפעלה: python app.py  (דמו: python app.py --demo). בשרת: CLOUD=1 ו-APP_PASSWORD."""
import hashlib, hmac, io, json, logging, os, re, secrets, sqlite3, sys, tempfile, threading, time, webbrowser, zipfile
from datetime import date, timedelta
from urllib.parse import urlsplit
from dotenv import load_dotenv
from flask import Flask, abort, flash, jsonify, redirect, render_template, request, send_file, session, url_for
from fund import backtest as BT, medium as M
from fund.engine import fmt
from fund.service import Service
from fund.store import ROOT, Store

DEMO = "--demo" in sys.argv or os.environ.get("FUND_DEMO") == "1"
PORT = int(os.environ.get("FUND_PORT", "8777"))


MIN_PASSWORD = 12


def cloud_mode():
    return any(os.environ.get(k) for k in ("CLOUD", "RENDER", "RAILWAY_ENVIRONMENT_ID", "RAILWAY_PUBLIC_DOMAIN"))


def data_folder():
    """FUND_DATA אם הוגדר, אחרת הדיסק של Railway אם מחובר. None: תיקיית data רגילה."""
    return os.environ.get("FUND_DATA") or os.environ.get("RAILWAY_VOLUME_MOUNT_PATH") or None


def no_disk():
    """ב-Railway בלי דיסק הנתונים נמחקים בכל הפעלה מחדש, וחייבים להגיד את זה."""
    return bool(os.environ.get("RAILWAY_ENVIRONMENT_ID")) and not data_folder()


def session_key(store, password):
    """נשמר בדיסק כדי שהפעלה מחדש לא תנתק אותך. החלפת סיסמה מנתקת את כל המכשירים."""
    f = store.dir / "session.key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
        f.chmod(0o600)
    return hashlib.sha256((f.read_text() + password).encode()).digest()


def create(store, demo, cloud=False):
    password = os.environ.get("APP_PASSWORD", "")
    if cloud and len(password) < MIN_PASSWORD:
        raise SystemExit(f"APP_PASSWORD חסרה או קצרה מ-{MIN_PASSWORD} תווים. האפליקציה לא עולה לרשת בלי סיסמה.")
    hosts = {"127.0.0.1", "localhost"}
    if cloud:
        hosts |= {h.strip().lower() for h in ",".join(os.environ.get(k, "") for k in ("APP_HOST", "RENDER_EXTERNAL_HOSTNAME", "RAILWAY_PUBLIC_DOMAIN")).split(",") if h.strip()}
    fails = []
    app = Flask(__name__, template_folder="fund/templates", static_folder="fund/static")
    app.secret_key = session_key(store, password)
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=cloud,
                      PERMANENT_SESSION_LIFETIME=timedelta(days=30), MAX_CONTENT_LENGTH=64 * 1024)
    svc = app.svc = Service(store, demo)
    app.jinja_env.filters["fmt"] = fmt

    @app.before_request
    def guard():
        if request.endpoint == "healthz":
            return None
        if request.host.split(":")[0].lower() not in hosts:
            abort(403)
        if request.method == "POST":
            src = request.headers.get("Origin") or request.headers.get("Referer")
            if not src or urlsplit(src).netloc != request.host:
                abort(403)
        if password and not session.get("in") and request.endpoint not in ("login", "manifest", "static"):
            return redirect(url_for("login"))

    @app.after_request
    def headers(r):
        r.headers.update({"X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "same-origin"})
        if request.endpoint != "static":
            r.headers["Cache-Control"] = "no-store"
        if cloud:
            r.headers["Strict-Transport-Security"] = "max-age=31536000"
        return r

    @app.get("/healthz")
    def healthz():
        return "ok"

    @app.get("/manifest.json")
    def manifest():
        icon = lambda n: {"src": url_for("static", filename=f"icon-{n}.png"), "sizes": f"{n}x{n}", "type": "image/png", "purpose": "any maskable"}
        return jsonify(name="הקרן של אובי-וואן", short_name="הקרן שלי", lang="he", dir="rtl", start_url="/", scope="/", display="standalone",
                       background_color="#eaf0f3", theme_color="#15293b", icons=[icon(192), icon(512)])

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if not password or session.get("in"):
            return redirect(url_for("today"))
        if request.method == "POST":
            now = time.time()
            fails[:] = [t for t in fails if now - t < 600]
            if len(fails) >= 10:
                flash("יותר מדי ניסיונות. חכה 10 דקות ונסה שוב.", "bad")
                return render_template("login.html"), 429
            if hmac.compare_digest(request.form.get("password", "").encode(), password.encode()):
                session.permanent, session["in"] = True, True
                return redirect(url_for("today"))
            fails.append(now)
            flash("הסיסמה לא נכונה", "bad")
            return render_template("login.html"), 401
        return render_template("login.html")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.get("/backup")
    def backup():
        """המוח, ההגדרות ומסד הנתונים. בלי מפתחות."""
        buf = io.BytesIO()
        with tempfile.TemporaryDirectory() as t, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            copy = sqlite3.connect(f"{t}/fund.db")
            with store.lock:
                store.db.backup(copy)
            copy.close()
            z.write(f"{t}/fund.db", "fund.db")
            for f in [*(store.dir / "brain").rglob("*.md"), store.dir / "settings.json"]:
                if f.exists():
                    z.write(f, f.relative_to(store.dir).as_posix())
        buf.seek(0)
        return send_file(buf, "application/zip", as_attachment=True, download_name=f"fund-backup-{time.strftime('%Y-%m-%d')}.zip")

    @app.context_processor
    def common():
        return {"demo": demo, "cloud": cloud, "locked": bool(password), "no_disk": no_disk(), "busy": (svc.status or svc.bt_status or "מעדכן את הטווח הבינוני") if svc.working() else ""}

    def num(name, lo=0.0, hi=1e12, blank=None):
        raw = (request.form.get(name) or "").replace(",", "").strip()
        if not raw:
            return blank
        try:
            v = float(raw)
        except ValueError:
            raise ValueError(f"הערך {raw} אינו מספר")
        if not lo <= v <= hi:
            raise ValueError(f"הערך {raw} מחוץ לטווח {lo:g} עד {hi:g}")
        return v

    def ticker():
        t = (request.form.get("ticker") or "").strip().upper().removesuffix(".TA")
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,14}", t):
            raise ValueError("סימול לא תקין. ארה\"ב: AAPL. תל אביב: LUMI")
        return t

    def market():
        return "TA" if request.form.get("market") == "TA" else "US"

    def bad(e, page):
        flash(str(e), "bad")
        return redirect(url_for(page))

    @app.get("/")
    def today():
        r = svc.latest("scan")
        f = svc.latest("followup")
        if r and f and f["id"] < r["id"]:
            f = None
        choice = {x["id"]: x["stl_choice"] for x in store.q("SELECT id,stl_choice FROM recs")}
        rows, risk, _ = svc.holdings_view()
        notes = [(h["label"] or h["ticker"], n) for h in rows for n in h["order_notes"] if "מכסה" not in n]
        return render_template("today.html", r=r, f=f, choice=choice, picks=svc.picks(), calm=(svc.medium_report()[0] or {}).get("calm", True), risk=risk, orders=notes, page="today")

    @app.post("/run")
    def run():
        if svc.working():
            flash("ריצה כבר פועלת", "bad")
        else:
            svc.status = "מתחיל"
            threading.Thread(target=svc.cycle, daemon=True).start()
            threading.Event().wait(.3)
        return redirect(url_for("today"))

    @app.get("/status")
    def status():
        return jsonify(busy=svc.working(), text=svc.status)

    @app.route("/backtest", methods=["GET", "POST"])
    def backtest():
        if request.method == "POST":
            if svc.bt_busy.locked() or svc.busy.locked():
                flash("ריצה אחרת פועלת, נסה שוב כשתסתיים", "bad")
            else:
                threading.Thread(target=svc.backtest, daemon=True).start()
                threading.Event().wait(.3)
            return redirect(url_for("backtest"))
        r, err = svc.bt_report()
        return render_template("backtest.html", r=r, err=err, running=svc.bt_busy.locked(), text=svc.bt_status, E=BT.ENTRIES, X=BT.EXITS, ME=M.ENTRIES, MX=M.EXITS, page="medium")

    @app.route("/medium", methods=["GET", "POST"])
    def medium():
        if request.method == "POST":
            if svc.bt_busy.locked() or svc.busy.locked():
                flash("ריצה אחרת פועלת, נסה שוב כשתסתיים", "bad")
            else:
                threading.Thread(target=svc.medium_update, daemon=True).start()
                threading.Event().wait(.3)
            return redirect(url_for("medium"))
        r, conf = svc.medium_report()
        return render_template("medium.html", r=r, conf=conf, running=svc.bt_busy.locked(), ME=M.ENTRIES, MX=M.EXITS, page="medium")

    @app.get("/backtest/status")
    def backtest_status():
        return jsonify(busy=svc.bt_busy.locked(), text=svc.bt_status)

    @app.post("/stl/<int:rid>")
    def stl(rid):
        c = "yes" if request.form.get("use") == "yes" else "no"
        rec = store.q("SELECT * FROM recs WHERE id=?", rid)
        if not rec:
            abort(404)
        store.x("UPDATE recs SET stl_choice=? WHERE id=?", c, rid)
        if not rec[0]["demo"]:
            store.brain_trade(f"[[{rec[0]['ticker']}]] STL ב-{rec[0]['stop']}: {'החלטתי להשתמש' if c == 'yes' else 'החלטתי לא להשתמש'}")
        return redirect(url_for("today") + f"#rec{rid}")

    @app.route("/watch", methods=["GET", "POST"])
    def watch():
        if request.method == "POST":
            try:
                mk = market()
                lim = 50 if mk == "US" else 20
                if len(store.q("SELECT 1 FROM watch WHERE market=?", mk)) >= lim:
                    raise ValueError(f"אפשר לעקוב אחרי עד {lim} ניירות בשוק הזה")
                store.x("INSERT INTO watch(ticker,market,above,below) VALUES(?,?,?,?) ON CONFLICT(ticker) DO UPDATE SET "
                        "market=excluded.market, above=excluded.above, below=excluded.below", ticker(), mk, num("above"), num("below"))
            except ValueError as e:
                return bad(e, "watch")
            return redirect(url_for("watch"))
        return render_template("watch.html", rows=store.q("SELECT * FROM watch ORDER BY ticker"),
                               alerts=store.q("SELECT * FROM alerts WHERE demo=? ORDER BY id DESC LIMIT 30", int(demo)), page="watch")

    @app.route("/portfolio", methods=["GET", "POST"])
    def portfolio():
        if request.method == "POST":
            try:
                t, q = ticker(), num("qty", .0001)
                if q is None:
                    raise ValueError("חסרה כמות")
                day = lambda k: date.fromisoformat(request.form[k]).isoformat() if request.form.get(k) else None
                row = {"ticker": t, "market": market(), "qty": q, "cost": num("cost"), "stop": num("stop"), "bought": day("bought"),
                       "label": (request.form.get("label") or "").strip()[:60] or None, "keep": int(bool(request.form.get("keep"))),
                       "lev": num("lev", 1, 5, 1.0), "stl_limit": num("stl_limit"), "stl_qty": num("stl_qty"), "stl_until": day("stl_until"),
                       "last": num("last")}
                if row["stl_limit"] and (not row["stop"] or row["stl_limit"] > row["stop"]):
                    raise ValueError("מחיר המימוש צריך להיות שווה לסטופ או נמוך ממנו")
                if (row["stl_qty"] or 0) > q:
                    raise ValueError("כמות הפקודה גדולה מהאחזקה")
                old = store.q("SELECT last,last_at FROM holdings WHERE ticker=?", t)
                row["last_at"] = (old[0]["last_at"] if old and old[0]["last"] == row["last"] else date.today().isoformat()) if row["last"] else None
                cols = list(row)
                store.x(f"INSERT INTO holdings({','.join(cols)}) VALUES({','.join('?' * len(cols))}) ON CONFLICT(ticker) DO UPDATE SET "
                        + ",".join(f"{c}=excluded.{c}" for c in cols if c != "ticker"), *row.values())
            except ValueError as e:
                return bad(e, "portfolio")
            return redirect(url_for("portfolio"))
        rows, risk, blank = svc.holdings_view()
        e = next((h for h in rows if str(h["id"]) == request.args.get("edit")), {})
        return render_template("portfolio.html", rows=rows, risk=risk, blank=blank, e=e, cur="₪" if store.settings()["currency"] == "ILS" else "$", page="portfolio")

    @app.post("/delete/<table>/<int:i>")
    def delete(table, i):
        if table not in ("watch", "holdings"):
            abort(404)
        store.x(f"DELETE FROM {table} WHERE id=?", i)
        return redirect(url_for("watch" if table == "watch" else "portfolio"))

    @app.get("/history")
    def history():
        return render_template("history.html", recs=store.q("SELECT * FROM recs WHERE demo=? ORDER BY id DESC LIMIT 100", int(demo)),
                               runs=[{**x, "r": json.loads(x["report"])} for x in store.q(
                                   "SELECT * FROM runs WHERE demo=? ORDER BY id DESC LIMIT 20", int(demo))], page="history")

    @app.route("/settings", methods=["GET", "POST"])
    def settings():
        if request.method == "POST":
            try:
                old, new = store.settings(), {}
                new["equity"], new["cash"] = num("equity", blank=0.0), num("cash")
                new["currency"] = "USD" if request.form.get("currency") == "USD" else "ILS"
                new["risk_pct"] = num("risk_pct", .1, 5, 1.0)
                new["max_position_pct"] = num("max_position_pct", 1, 100, 10.0)
                new["max_sector_pct"] = num("max_sector_pct", 5, 100, 25.0)
                new["stop_atr"] = num("stop_atr", 1, 5, 2.0)
                new["min_score"] = num("min_score", 0, 100, 70)
                times = [x.strip() for x in request.form.get("run_times", "").split(",") if x.strip()]
                if not times or any(not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", x) for x in times):
                    raise ValueError("שעות הריצה צריכות להיראות כך: 10:15, 16:45")
                new["run_times"] = times
                if new["currency"] != old["currency"] or request.form.get("reset_peak"):
                    store.x("DELETE FROM equity_log WHERE demo=?", int(demo))
                store.save_settings(new)
                flash("ההגדרות נשמרו", "good")
            except ValueError as e:
                return bad(e, "settings")
            return redirect(url_for("settings"))
        return render_template("settings.html", s=store.settings(), checks=None, page="settings")

    @app.post("/check")
    def check():
        return render_template("settings.html", s=store.settings(), checks=svc.check_sources(), page="settings")

    @app.get("/claude")
    def claude():
        r = svc.latest("scan")
        rows = (r["buys"] + r["watch"]) if r and not r.get("failed") else []
        return render_template("claude.html", rows=rows, page="today")

    return app


if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    store = Store(ROOT / "data-demo" if DEMO else data_folder())
    CLOUD = cloud_mode()
    app = create(store, DEMO, CLOUD)
    app.svc.start()
    if CLOUD:
        from waitress import serve
        logging.info("cloud mode")
        serve(app, host="0.0.0.0", port=int(os.environ.get("PORT", "10000")), threads=6)
        sys.exit()
    url = f"http://127.0.0.1:{PORT}"
    print(f"\n  הקרן פועלת: {url}\n  החלון הזה צריך להישאר פתוח. לעצירה: Ctrl+C\n")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.2, webbrowser.open, [url]).start()
    try:
        from waitress import serve
        serve(app, host="127.0.0.1", port=PORT, threads=6)
    except ImportError:
        app.run("127.0.0.1", PORT)
