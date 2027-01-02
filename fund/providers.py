"""R2-D2: מקורות נתונים. כל ערך חוזר עם שעה ומקור. מקור שנכשל מדווח, אף פעם לא ממציאים נתון."""
import json
import io, os, re, time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests

NY, IL = ZoneInfo("America/New_York"), ZoneInfo("Asia/Jerusalem")
UA = {"User-Agent": "ObiWanFund/1.0 (personal research app)"}

US_ETFS = {t: "תעודת סל" for t in (
    "SPY VOO IVV QQQ QQQM DIA IWM VTI RSP MDY IJH IJR VUG VTV SCHD VIG DVY XLK XLF XLV XLE XLI XLY XLP XLU XLB XLRE XLC "
    "SMH SOXX IGV XBI IBB ITA XAR KRE KBE XHB ITB XRT XME XOP OIH TAN ICLN PAVE HACK CIBR SKYY BOTZ ARKK "
    "VEA VWO EFA EEM INDA EWJ EWZ EWG FXI MCHI EWY EWT EIS GLD SLV GDX USO TLT IEF SHY LQD HYG AGG BND TIP").split()}


class SourceError(Exception):
    pass


def http(url, params=None, headers=None, tries=3, timeout=30):
    """הודעות השגיאה לא כוללות את הכתובת, כדי שמפתח לא יגיע ליומן."""
    host = url.split("/")[2]
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers or UA, timeout=timeout)
        except requests.RequestException as e:
            if i == tries - 1:
                raise SourceError(f"אין תקשורת עם {host} ({type(e).__name__})") from None
            time.sleep(1 + i)
            continue
        if (r.status_code == 429 or r.status_code >= 500) and i < tries - 1:
            time.sleep(min(float(r.headers.get("Retry-After") or 5 * (i + 1)), 60))
            continue
        return r
    return r


def ok(r, host):
    if r.status_code in (401, 403):
        raise SourceError(f"{host}: המפתח נדחה או שהמנוי לא כולל את הנתון (קוד {r.status_code})")
    if r.status_code != 200:
        raise SourceError(f"{host}: שגיאה {r.status_code}")
    try:
        return r.json()
    except ValueError:
        raise SourceError(f"{host}: תשובה לא צפויה") from None


def chunks(xs, n):
    xs = list(xs)
    return [xs[i:i + n] for i in range(0, len(xs), n)]


# ---------- הרכב מדדים
def parse_constituents(html, lo, hi):
    for t in pd.read_html(io.StringIO(html)):
        t.columns = [str(c[-1] if isinstance(c, tuple) else c) for c in t.columns]
        sym = next((c for c in t.columns if c.strip().lower() in ("symbol", "ticker")), None)
        if sym is None or not lo <= len(t) <= hi:
            continue
        sec = next((c for c in t.columns if "sector" in c.lower() or "industry" in c.lower()), None)
        name = next((c for c in t.columns if c.lower() in ("security", "company")), None)
        out = {}
        for _, r in t.iterrows():
            s = str(r[sym]).strip().upper()
            if re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", s):
                out[s] = {"sector": str(r[sec]) if sec else None, "name": str(r[name]) if name else None}
        if len(out) >= lo:
            return out
    raise SourceError("הרכב המדד לא זוהה בדף המקור")


INDEXES = (("S&P 500", 480, 520, ("List_of_S%26P_500_companies",)),
           ("Nasdaq 100", 95, 110, ("List_of_NASDAQ-100_companies", "Nasdaq-100")))
ICB = {"Technology": "Information Technology", "Telecommunications": "Communication Services", "Basic Materials": "Materials"}


def index_members(lo, hi, pages):
    """הדף הראשון שיש בו טבלת הרכב תקינה. ויקיפדיה מעבירה לפעמים את הטבלה בין דפים."""
    err = None
    for page in pages:
        try:
            r = http(f"https://en.wikipedia.org/wiki/{page}")
            if r.status_code != 200:
                raise SourceError(f"ויקיפדיה: שגיאה {r.status_code}")
            return parse_constituents(r.text, lo, hi)
        except (SourceError, ValueError) as e:
            err = e
    raise SourceError(str(err))


def us_universe(cache):
    """S&P 500 ו-Nasdaq 100 מוויקיפדיה, נשמר לשבוע. כשל: רשימה שמורה, ואם אין, המדד שכן נקרא. תמיד מדווחים."""
    import json
    f, notes, res = cache / "us_universe.json", [], {}
    old = json.loads(f.read_text("utf-8")) if f.exists() else None
    if old and time.time() - old["at"] < 7 * 86400:
        return old["items"], notes
    for name, lo, hi, pages in INDEXES:
        try:
            for k, v in index_members(lo, hi, pages).items():
                res.setdefault(k, {**v, "sector": ICB.get(v["sector"], v["sector"])})
        except SourceError as e:
            notes.append(f"הרכב {name} לא נקרא ({e})")
    if not notes:
        f.write_text(json.dumps({"at": time.time(), "items": res}, ensure_ascii=False), "utf-8")
        return res, notes
    if old:
        return old["items"], [*notes, "משתמש ברשימת המדדים השמורה"]
    if res:
        return res, [*notes, "המדד הזה לא נסרק בריצה הזו"]
    raise SourceError("אין הרכב מדדים לארה\"ב: " + ". ".join(notes))


# ---------- ארה"ב
class Alpaca:
    name = "Alpaca"
    base = "https://data.alpaca.markets/v2/stocks"

    def __init__(self, key, secret):
        self.h = {**UA, "APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    def _bars(self, symbols, timeframe, start, end):
        out, bad = {}, []
        for group in chunks(symbols, 50):
            rows, token = {}, None
            while group:
                p = {"symbols": ",".join(group), "timeframe": timeframe, "start": start, "end": end,
                     "limit": 10000, "adjustment": "split", "feed": "sip"}
                if token:
                    p["page_token"] = token
                r = http(self.base + "/bars", p, self.h)
                if r.status_code == 400 and "invalid symbol" in r.text.lower():
                    hit = [s for s in group if re.search(rf"(?<![A-Z.]){re.escape(s)}(?![A-Z.])", r.text)]
                    if hit:
                        bad += hit
                        group, token = [s for s in group if s not in hit], None
                        continue
                j = ok(r, "Alpaca")
                for s, bs in (j.get("bars") or {}).items():
                    rows.setdefault(s, {}).update({b["t"]: b for b in bs})
                token = j.get("next_page_token")
                if not token:
                    break
            for s, bs in rows.items():
                d = pd.DataFrame(sorted(bs.values(), key=lambda b: b["t"]))
                d.index = pd.to_datetime(d.t, utc=True, format="ISO8601").dt.tz_convert(NY)
                out[s] = d.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})[
                    ["open", "high", "low", "close", "volume"]]
        return out, bad

    def history(self, symbols, start, now, progress=lambda i, n: None):
        """שנים של ימי מסחר, מתואם לפיצולים ולדיבידנדים. נשמר כמערכים קטנים ולא כרשומות, בגלל הזיכרון בשרת."""
        out, done, symbols = {}, 0, list(symbols)
        end = (now.astimezone(NY) - timedelta(days=1)).strftime("%Y-%m-%d")  # בלי היום, שאולי עוד לא הסתיים
        for group in chunks(symbols, 20):
            size, parts, token = len(group), {}, None
            while group:
                q = {"symbols": ",".join(group), "timeframe": "1Day", "start": start, "end": end,
                     "limit": 10000, "adjustment": "all", "feed": "sip"}
                if token:
                    q["page_token"] = token
                r = http(self.base + "/bars", q, self.h)
                if r.status_code == 400 and "invalid symbol" in r.text.lower():
                    hit = [s for s in group if re.search(rf"(?<![A-Z.]){re.escape(s)}(?![A-Z.])", r.text)]
                    if hit:
                        group, token, parts = [s for s in group if s not in hit], None, {}
                        continue
                j = ok(r, "Alpaca")
                for s, bs in (j.get("bars") or {}).items():
                    parts.setdefault(s, []).append((np.array([b["t"][:10] for b in bs], "S10"),
                                                    np.array([[b["o"], b["h"], b["l"], b["c"], b["v"]] for b in bs], np.float32)))
                token = j.get("next_page_token")
                if not token:
                    break
            for s, ps in parts.items():
                out[s] = {"d": np.concatenate([a for a, _ in ps]), "x": np.concatenate([x for _, x in ps])}
            done += size
            progress(done, len(symbols))
        return out

    @staticmethod
    def _cut(now):
        return (now - timedelta(minutes=16)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def daily(self, symbols, now):
        """רק ימים שהסתיימו."""
        ny = now.astimezone(NY)
        out, bad = self._bars(symbols, "1Day", (ny - timedelta(days=400)).strftime("%Y-%m-%d"), self._cut(now))
        done_today = (ny.hour, ny.minute) >= (16, 20)
        for s, d in out.items():
            d.index = [t.date() for t in d.index]
            out[s] = d[[x < ny.date() or (x == ny.date() and done_today) for x in d.index]]
        return out, bad

    def live(self, symbols, now):
        """מחיר אחרון מבורסת IEX. נחשב חי רק אם הוא מ-20 הדקות האחרונות."""
        out = {}
        for group in chunks(symbols, 200):
            j = ok(http(self.base + "/trades/latest", {"symbols": ",".join(group), "feed": "iex"}, self.h), "Alpaca")
            for s, t in (j.get("trades") or {}).items():
                at = pd.to_datetime(t["t"], utc=True).floor("us").to_pydatetime()
                if now - at <= timedelta(minutes=20):
                    out[s] = {"price": float(t["p"]), "at": at, "source": "Alpaca IEX, חי"}
        return out

    def rel_volume(self, symbols, now):
        """נפח מצטבר היום מול ממוצע אותה שעה ב-20 הימים הקודמים, כל הבורסות, בעיכוב של 15 דקות."""
        if not symbols:
            return {}
        ny = now.astimezone(NY)
        bars, _ = self._bars(symbols, "15Min", (ny - timedelta(days=32)).strftime("%Y-%m-%d"), self._cut(now))
        return {s: same_time_ratio(d, ny) for s, d in bars.items()}


def same_time_ratio(d, ny):
    d = d.between_time("09:30", "15:59")
    avail = ny - timedelta(minutes=16)
    d = d[d.index + pd.Timedelta(minutes=15) <= avail]  # רק נרות שהושלמו
    today = d[d.index.date == ny.date()]
    if today.empty:
        return None
    last = today.index[-1].time()
    past = d[(d.index.date < ny.date()) & (d.index.time <= last)]
    days = past.groupby(past.index.date).volume.sum().iloc[-20:]
    return float(today.volume.sum() / days.mean()) if len(days) >= 10 and days.mean() > 0 else None


class Finnhub:
    base = "https://finnhub.io/api/v1"

    def __init__(self, key):
        self.h = {**UA, "X-Finnhub-Token": key}

    def quote(self, symbol):
        j = ok(http(self.base + "/quote", {"symbol": symbol}, self.h), "Finnhub")
        if not j.get("c") or not j.get("t"):
            raise SourceError(f"אין מחיר ל-{symbol} ב-Finnhub")
        return {"price": float(j["c"]), "prev_close": j.get("pc"),
                "at": datetime.fromtimestamp(j["t"], timezone.utc), "source": "Finnhub, חי"}

    def earnings(self, now):
        """{סימול: תאריך הדוח הקרוב} לשבועיים הקרובים."""
        d = now.astimezone(NY).date()
        j = ok(http(self.base + "/calendar/earnings", {"from": str(d), "to": str(d + timedelta(days=14))}, self.h), "Finnhub")
        out = {}
        for e in j.get("earningsCalendar") or []:
            if e.get("symbol") and e.get("date"):
                out[e["symbol"]] = min(out.get(e["symbol"], "9999"), e["date"])
        return out


# ---------- תל אביב
class Eodhd:
    base = "https://eodhd.com/api"

    def __init__(self, key, cache):
        self.key, self.cache = key, cache

    def _get(self, path, **p):
        return ok(http(f"{self.base}/{path}", {**p, "api_token": self.key, "fmt": "json"}), "EODHD")

    def symbols(self):
        return self._get("exchange-symbol-list/TA")

    def codes(self, tickers):
        """מספר נייר ישראלי לסימול של הספק, לפי ה-ISIN: IL, תשע ספרות של מספר הנייר, וספרת ביקורת."""
        nums = [t for t in tickers if t.isdigit()]
        if not nums:
            return {}
        f = self.cache / "ta_isin.json"
        if f.exists() and time.time() - f.stat().st_mtime < 7 * 86400:
            by = json.loads(f.read_text("utf-8"))
        else:
            by = {x["Isin"][2:11]: x["Code"] for x in self.symbols() if re.fullmatch(r"IL\d{10}", str(x.get("Isin") or ""))}
            if by:
                f.write_text(json.dumps(by), "utf-8")
        return {t: by[t.zfill(9)] for t in nums if t.zfill(9) in by}

    def universe(self, min_turnover_ils):
        """המניות והקרנות הנסחרות ביותר בתל אביב לפי מחזור. זה קירוב נזיל לת"א-125, לא ההרכב הרשמי."""
        bulk = self._get("eod-bulk-last-day/TA", filter="extended")   # קודם, כי בחשבון חינמי זה נכשל ואסור לבזבז קריאות
        info = {x["Code"]: x for x in self.symbols()}
        out = {}
        for b in bulk:
            c, x = b.get("code"), info.get(b.get("code"), {})
            kind = str(x.get("Type") or b.get("type") or "")
            turn = float(b.get("close") or 0) / 100 * float(b.get("avgvol_50d") or 0)
            if turn >= min_turnover_ils and ("stock" in kind.lower() or "etf" in kind.lower()):
                out[c] = {"name": x.get("Name") or b.get("name"), "turn": turn,
                          "sector": "תעודת סל" if "etf" in kind.lower() else None}
        stocks = sorted((k for k in out if not out[k]["sector"]), key=lambda k: -out[k]["turn"])[:125]
        etfs = sorted((k for k in out if out[k]["sector"]), key=lambda k: -out[k]["turn"])[:60]
        return {k: out[k] for k in stocks + etfs}

    def daily(self, symbols, now):
        il = now.astimezone(IL)
        done = (il.hour, il.minute) >= ((14, 30) if il.weekday() == 4 else (18, 0))
        out, bad = {}, []
        for s in symbols:
            f = self.cache / f"ta_{re.sub(r'[^A-Za-z0-9.-]', '_', s)}_{il.date()}_{int(done)}.pkl"
            if f.exists():
                out[s] = pd.read_pickle(f)
                continue
            try:
                j = self._get(f"eod/{s}.TA", **{"from": str(il.date() - timedelta(days=420))})
            except SourceError as e:
                if "404" in str(e):
                    bad.append(s)
                    continue
                raise
            if not j:
                bad.append(s)
                continue
            d = pd.DataFrame(j)
            d.index = pd.to_datetime(d.date).dt.date
            d = split_adjust(d)
            d = d[[x < il.date() or (x == il.date() and done) for x in d.index]]
            d.to_pickle(f)
            out[s] = d
        for old in self.cache.glob("ta_*.pkl"):
            if time.time() - old.stat().st_mtime > 3 * 86400:
                old.unlink(missing_ok=True)
        return out, bad

    def live(self, symbols, now):
        out = {}
        for group in chunks(symbols, 15):
            p = {"s": ",".join(f"{x}.TA" for x in group[1:])} if len(group) > 1 else {}
            j = self._get(f"real-time/{group[0]}.TA", **p)
            for q in (j if isinstance(j, list) else [j]):
                try:
                    at = datetime.fromtimestamp(int(q["timestamp"]), timezone.utc)
                    price = float(q["close"])
                except (TypeError, ValueError, KeyError):
                    continue  # הספק מחזיר NA כשאין נתון
                if at.astimezone(IL).date() == now.astimezone(IL).date() and price > 0:
                    pc, v = q.get("previousClose"), q.get("volume")
                    num = lambda x: float(x) if isinstance(x, (int, float)) else None
                    out[q["code"].removesuffix(".TA")] = {
                        "price": price, "at": at, "prev_close": num(pc), "volume": num(v),
                        "source": "EODHD, בעיכוב של כ-20 דקות"}
        return out

    @staticmethod
    def rel_volume(quote, avg_vol):
        """אין נפח לפי שעה, ולכן הערכה: הנפח עד כה חלקי החלק היחסי של יום המסחר. רק אחרי 90 דקות."""
        at = quote["at"].astimezone(IL)
        length = 225 if at.weekday() == 4 else 455
        gone = min((at.hour * 60 + at.minute) - 600, length)
        if gone < 90 or not quote.get("volume") or not avg_vol:
            return None
        return quote["volume"] / (avg_vol * gone / length)


def split_adjust(d):
    f = d.adjusted_close / d.close
    step = (f / f.shift()).fillna(1)
    step = step.where((step - 1).abs() > 0.2, 1.0)  # פיצולים בלבד, לא דיבידנדים
    factor = step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    for c in ("open", "high", "low", "close"):
        d[c] = d[c].astype(float) / factor
    d["volume"] = d.volume.astype(float) * factor
    return d[["open", "high", "low", "close", "volume"]]


def usd_ils():
    """שער יציג של בנק ישראל."""
    j = ok(http("https://boi.org.il/PublicApi/GetExchangeRates"), "בנק ישראל")
    for r in j.get("exchangeRates", []):
        if r.get("key") == "USD" and 1 < float(r.get("currentExchangeRate") or 0) < 10:
            return float(r["currentExchangeRate"])
    raise SourceError("בנק ישראל: לא נמצא שער דולר")


# ---------- דמו
class Demo:
    """מחירים מומצאים לניירות מומצאים, רק כדי להכיר את המסכים."""
    def __init__(self):
        self.h, self.info, self.lv, self.rv = {}, {}, {}, {}
        rng = np.random.default_rng(66)
        days = pd.bdate_range(end=pd.Timestamp.now().normalize() - pd.Timedelta(days=1), periods=270).date
        for i in range(44):
            ta = i >= 30
            code = f"{'TLV' if ta else 'DEMO'}{i + 1:02d}"
            drift = rng.normal(0.0006, 0.0009)
            c = (4000 if ta else 90) * rng.uniform(.5, 2) * np.exp(np.cumsum(rng.normal(drift, .014, 270)))
            vol = rng.uniform(3e5, 3e6) * rng.uniform(.7, 1.3, 270)
            if i in (2, 7, 31):      # פריצה מאושרת בסגירה האחרונה
                c[-60:] = np.linspace(c[-61], c[-61] * 1.06, 60) * (1 + .004 * np.sin(np.arange(60)))
                c[:-60] *= np.linspace(.72, 1, 210)
                c[-1] = c[-56:-1].max() * 1.022
                vol[-1] *= 2.3
            if i in (4, 11, 35):     # קרובה או פורצת תוך היום
                c[:-60] *= np.linspace(.75, 1, 210)
                c[-60:] = np.linspace(c[-61], c[-61] * 1.05, 60) * (1 + .003 * np.cos(np.arange(60)))
            d = pd.DataFrame({"open": c * .998, "high": c * 1.006, "low": c * .992, "close": c, "volume": vol}, index=days)
            self.h[code] = d
            self.info[code] = {"market": "TA" if ta else "US", "name": f"חברת דמה {i + 1}",
                               "sector": ["טכנולוגיה", "בריאות", "תעשייה", "פיננסים"][i % 4]}
            self.lv[code] = float(c[-1] * (1 + rng.normal(.001, .005)))
            self.rv[code] = float(rng.uniform(.6, 1.4))
        for code, r in (("DEMO05", 1.9), ("DEMO12", 1.1)):
            self.lv[code], self.rv[code] = float(self.h[code].high.iloc[-55:].max() * 1.008), r
        for code in ("DEMO03", "DEMO08", "TLV32"):
            self.lv[code] = float(self.h[code].close.iloc[-1] * 1.003)
