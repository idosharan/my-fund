"""Obi-Wan: מתאם את הריצות, המעקב הרציף וההתראות."""
import json, logging, os, threading, time
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
from . import backtest as BT
from . import engine as E
from . import medium as M
from . import providers as P
from . import research as RS
from .providers import IL, NY, SourceError
from .store import now_iso

log = logging.getLogger("fund")
KIND_HE = {"confirmed": "פריצה מאושרת", "initial": "פריצה ראשונית", "unverified": "מעל הרמה, נפח טרם אומת",
           "weak": "מעל הרמה, נפח חלש", "near": "לקראת פריצה", "extended": "מתוחה מדי", "no_trend": "פריצה בלי מגמה",
           "none": "אין פריצה"}


def env(k):
    return (os.environ.get(k) or "").strip()


class Service:
    def __init__(self, store, demo=False):
        RS.default_repo()
        self.s, self.demo = store, demo
        self.busy = threading.Lock()
        self.status = ""
        self.demo_data = P.Demo() if demo else None
        self.stop = threading.Event()
        f = store.dir / "pending.json"
        self.pending = json.loads(f.read_text()) if f.exists() else []
        self.closes, self.ta_free = {}, False
        self.bt_busy, self.bt_status = threading.Lock(), ""
        if self.bt_file("running").exists():
            self.bt_file("running").unlink()
            self.bt_fail("השרת הופעל מחדש באמצע המבחן. אם זה חוזר, כנראה נגמר לו הזיכרון")

    # --- טווח בינוני ותיק הדמה
    def freeze_paper(self, out, sectors, st):
        """נקבע פעם אחת. הרצה חוזרת של המבחן לא מחליפה שיטה באמצע, אחרת תיק הדמה לא מוכיח כלום."""
        f = self.s.dir / "paper.json"
        if f.exists() and json.loads(f.read_text("utf-8")).get("rule") == 2:
            return  # הקפאה מכלל הבחירה הראשון מוחלפת, לפני שנצבר בה אפילו יום אחד
        b, first = out["medium"]["best"], out["medium"]["first"]
        keep = ("risk_pct", "max_position_pct", "max_sector_pct", "stop_atr", "min_score", "max_buys", "min_turnover_usd")
        f.write_text(json.dumps({"rule": 2, "freeze": out["test"][1], "method": {k: b[k] for k in ("entry", "exit", "regime")},
                                 "first": {k: first[k] for k in ("entry", "exit", "regime")},
                                 "settings": {k: st[k] for k in keep}, "sectors": sectors}, ensure_ascii=False), "utf-8")

    def medium_report(self):
        f, c = self.s.dir / "paper-report.json", self.s.dir / "paper.json"
        return json.loads(f.read_text("utf-8")) if f.exists() else None, json.loads(c.read_text("utf-8")) if c.exists() else None

    @staticmethod
    def cash_cap(st):
        """הכסף הפנוי מתחלק שווה בין חמש קניות, כדי שהמניה הראשונה לא תבלע את הכול."""
        return None if st.get("cash") is None else max(st["cash"], 0) / 5

    def picks(self, n=5):
        """המלצות הקנייה לטווח בינוני: בלי מה שנפסל בכללי הסיכון או אצל הצוות האדום."""
        rep, _ = self.medium_report()
        if not rep:
            return []
        known = self.known({i["ticker"] for i in rep["candidates"]})
        out = [{**i, "ai": known.get(i["ticker"])} for i in rep["candidates"] if not i.get("veto")]
        return [i for i in out if not (i["ai"] and i["ai"]["verdict"] == "fail")][:n]

    def cycle(self, kind="scan"):
        """סריקה, ואחריה עדכון הטווח הבינוני ושליחה אחת נוספת לצוות האדום."""
        self.run(kind)
        if kind == "scan" and not self.demo:
            self.medium_update()
            try:
                self.request_research("medium")
            except SourceError as e:
                log.warning("research: %s", e)

    def working(self):
        return self.busy.locked() or self.bt_busy.locked()

    def holdings_view(self):
        """האחזקות עם שווי, משקל ואזהרות על הפקודות. המחיר מהסריקה האחרונה, ואם אין, המחיר שהוזן ידנית."""
        r, st = self.latest("scan") or {}, self.s.settings()
        adv, rows = {p["ticker"]: p for p in r.get("portfolio", [])}, []
        today = datetime.now(IL).date()
        for h in self.s.q("SELECT * FROM holdings ORDER BY keep DESC, ticker"):
            a = adv.get(h["ticker"]) or {}
            p = a.get("price") or h["last"]
            fx = self.rate(h["market"], st["currency"], r.get("usdils"))
            rows.append({**h, "adv": a, "price": p, "manual": not a.get("price") and bool(h["last"]), "value": p * h["qty"] * fx if p and fx else None,
                         "gain": p / h["cost"] - 1 if p and h["cost"] else None, "order_notes": E.order_notes(h, today, p),
                         "order": E.stl_order(h["ticker"], h["market"], h["stl_qty"] or h["qty"], h["stop"], h["stl_limit"], h["stl_until"]) if h["stop"] else None})
        risk = E.exposure([x for x in rows if x["value"]])
        for x in rows:
            x["weight"] = x["value"] / risk["total"] if risk and x["value"] else None
        return rows, risk, [x["label"] or x["ticker"] for x in rows if not x["value"]]

    def medium_update(self, now=None):
        """אחרי סריקת הבוקר: מועמדות לפי הסגירה האחרונה, לפני שהמסחר בארה"ב נפתח."""
        if self.demo or not (self.s.dir / "paper.json").exists() or not self.bt_busy.acquire(blocking=False):
            return
        try:
            self._medium(now or datetime.now(timezone.utc), lambda t: None)
            if (best := self.picks()):
                self.notify("המלצות לטווח בינוני, בניסיון:\n" + "\n".join(
                    f"{i['ticker']} ב-{E.fmt(i['price'])} $, כמות {i['qty'] or 'לא חושבה'}, STL: {i['stl']['text']}" for i in best) + "\nמחקר אוטומטי, לא ייעוץ השקעות.")
        except (SourceError, ValueError) as e:
            log.warning("medium: %s", e)
        except Exception:
            log.exception("medium")
        finally:
            BT.free_memory()
            self.bt_busy.release()

    def _medium(self, now, say):
        api = self.alpaca()
        if not api:
            raise SourceError("חסר מפתח Alpaca")
        conf = json.loads((self.s.dir / "paper.json").read_text("utf-8"))
        say("מעדכן את תיק הדמה")
        start = (datetime.fromisoformat(conf["freeze"]) - timedelta(days=420)).date().isoformat()
        bars = BT.load(api, ["SPY", *conf["sectors"]], self.s.dir / "cache", now, say, start, "recent")
        if "SPY" not in bars:
            raise SourceError("לא התקבלה היסטוריה של SPY")
        rep = M.paper(bars, conf)
        st, notes, state = self.s.settings(), [], rep.pop("state")
        rate = self.rate("US", st["currency"], self.fx(notes))
        earn = {}
        if self.finnhub():
            try:
                earn = self.finnhub().earnings(now)
            except SourceError as e:
                notes.append(f"תאריכי דוחות לא נבדקו: {e}")
        value, sector, mine = {}, {}, []
        for h in self.s.q("SELECT * FROM holdings WHERE market='US' ORDER BY ticker"):
            x = state.get(h["ticker"])
            mine.append({"ticker": h["ticker"], "keep": bool(h["keep"]), "state": None if not x else "weak" if x["weak"] else "ok", "price": x and x["price"]})
            if x and rate:
                value[h["ticker"]] = x["price"] * h["qty"] * rate
                k = conf["sectors"].get(h["ticker"])
                sector[k] = sector.get(k, 0) + value[h["ticker"]]
        peak = self.s.q("SELECT MAX(equity) p FROM equity_log WHERE demo=0")[0]["p"] or 0
        down = max(0.0, 1 - st["equity"] / peak) if peak and st["equity"] > 0 else 0.0
        for i in rep["candidates"]:
            e = earn.get(i["ticker"])
            r = E.size_and_stl(i["ticker"], "US", i["price"], i["atr"], {**st, "stop_atr": M.STOP_ATR}, rate, {
                "cash_cap": self.cash_cap(st), "drawdown": down, "held_value": value.get(i["ticker"], 0), "sector_value": sector.get(i["sector"], 0), "sector_known": bool(i["sector"]),
                "earnings_days": int(np.busday_count(now.astimezone(NY).date(), e)) if e else None, "earnings_known": bool(earn)})
            i.update({k: r.get(k) for k in ("stop", "qty", "cost", "max_loss", "stl", "veto", "notes")})
        rep.update(at=now_iso(), notes=notes, mine=mine, currency=st["currency"])
        (self.s.dir / "paper-report.json").write_text(json.dumps(rep, ensure_ascii=False, default=str), "utf-8")
        return rep

    # --- המבחן על נתוני עבר
    def bt_file(self, name):
        return self.s.dir / f"backtest-{name}"

    def bt_fail(self, text):
        self.bt_file("error.txt").write_text(text, "utf-8")

    def bt_report(self):
        r, e = self.bt_file("result.json"), self.bt_file("error.txt")
        return (json.loads(r.read_text("utf-8")) if r.exists() else None, e.read_text("utf-8") if e.exists() else None)

    def backtest(self, now=None):
        """רץ ברקע. לא משנה המלצות, הגדרות או אחזקות: רק כותב את התוצאה."""
        if not self.bt_busy.acquire(blocking=False):
            return
        now = now or datetime.now(timezone.utc)

        def say(t):
            self.bt_status = t
        try:
            self.bt_file("running").write_text(now_iso())
            self.bt_file("error.txt").unlink(missing_ok=True)
            say("מתחיל")
            api = self.alpaca()
            if self.demo or not api:
                raise SourceError("המבחן צריך נתונים אמיתיים ומפתח Alpaca")
            uni, notes = P.us_universe(self.s.dir / "cache")
            bars = BT.load(api, ["SPY", *uni], self.s.dir / "cache", now, say)
            if "SPY" not in bars:
                raise SourceError("לא התקבלה היסטוריה של SPY")
            st = self.s.settings()
            out = BT.run(bars, {t: i["sector"] for t, i in uni.items()}, st, say)
            out.update(at=now_iso(), notes=notes, rules={k: st[k] for k in ("risk_pct", "max_position_pct", "max_sector_pct", "stop_atr", "min_score", "max_buys")})
            self.bt_file("result.json").write_text(json.dumps(out, ensure_ascii=False, default=str), "utf-8")
            bars = None
            self.freeze_paper(out, {t: i["sector"] for t, i in uni.items()}, st)
            self._medium(now, say)
        except (SourceError, ValueError) as e:
            log.exception("backtest")
            self.bt_fail(str(e) if isinstance(e, SourceError) or "נתונים" in str(e) else "שגיאה פנימית (ValueError)")
        except Exception as e:
            log.exception("backtest")
            self.bt_fail(f"שגיאה פנימית ({type(e).__name__})")
        finally:
            self.bt_file("running").unlink(missing_ok=True)
            self.bt_status, bars, out = "", None, None
            BT.free_memory()
            self.bt_busy.release()

    # --- מקורות
    def alpaca(self):
        return P.Alpaca(env("ALPACA_KEY"), env("ALPACA_SECRET")) if env("ALPACA_KEY") and env("ALPACA_SECRET") else None

    def finnhub(self):
        return P.Finnhub(env("FINNHUB_KEY")) if env("FINNHUB_KEY") else None

    def eodhd(self):
        return P.Eodhd(env("EODHD_KEY"), self.s.dir / "cache") if env("EODHD_KEY") else None

    def research_on(self):
        return not self.demo and bool(env("GITHUB_REPO") and env("GITHUB_TOKEN"))

    def mailbox(self):
        return None if self.demo else RS.from_env()

    # --- מחקר וצוות אדום על מנוי Claude
    def known(self, tickers):
        """מחקר מ-3 הימים האחרונים."""
        out = {}
        for r in self.s.q("SELECT ticker,body FROM ai_research WHERE at>datetime('now','-3 days') ORDER BY at"):
            if r["ticker"] in tickers:
                out[r["ticker"]] = json.loads(r["body"])
        return out

    def reports(self):
        """הסריקה האחרונה, ובדיקת האימות שבאה אחריה."""
        a, b = self.latest("scan"), self.latest("followup")
        return [r for r in (a, b if a and b and b["id"] > a["id"] else None) if r and not r.get("failed")]

    def request_research(self, kind="scan"):
        """אחרי ריצה: שולח לתור עד 5 מניות שעוד לא נחקרו. קניות, מועמדות, ואז מי שקרובה לפריצה.
        כך המחקר כבר מוכן כשהפריצה מאומתת חצי שעה אחר כך."""
        box = self.mailbox()
        if not box:
            return
        rs, todo = self.reports(), {}
        near = [x for r in rs for x in r["all_near"] if x["kind"] in ("unverified", "near")]
        done = self.known({x["ticker"] for x in near})
        medium = [{**x, "market": "US", "unit": "$", "kind_he": "מהחזקות ביותר בחצי שנה עד שנה, לטווח בינוני", "as_of": f"סגירת {x['signal_day']}", "source": "Alpaca"}
                  for x in self.picks(3)]
        for i in [x for r in rs for x in r["buys"]] + medium + [x for r in rs for x in r["watch"]] + near:
            if not i.get("ai") and i["ticker"] not in done and i["sector"] != "תעודת סל":
                todo.setdefault(i["ticker"], {k: i.get(k) for k in RS.FIELDS})
        items = list(todo.values())[:self.s.settings()["ai_max"]]
        names = {x["ticker"] for x in items}
        if kind != "scan" and names <= {t for p in self.pending for t in p["tickers"]}:
            return  # הכול כבר אצל Claude, לא מחליפים לו את התור באמצע
        q = {"id": now_iso(), "items": items}
        box.write("queue.json", q)
        if items:
            self.set_pending([*self.pending, {"id": q["id"], "tickers": sorted(names), "since": time.time()}])

    def set_pending(self, ps):
        """בקשות פתוחות מ-6 השעות האחרונות. נשמר בדיסק כדי לשרוד הפעלה מחדש."""
        self.pending = [p for p in ps if time.time() - p["since"] < 6 * 3600]
        (self.s.dir / "pending.json").write_text(json.dumps(self.pending))

    def collect_research(self):
        """קורא תוצאות רק לבקשה פתוחה ורק לניירות שביקשנו. מחזיר את הניירות שעודכנו."""
        box = self.mailbox()
        self.set_pending(self.pending)
        if not self.pending or not box:
            return []
        res, _ = box.read("results.json")
        p = next((p for p in self.pending if isinstance(res, dict) and p["id"] == res.get("id")), None)
        if not p:
            return []
        found = {}
        for x in res.get("items") or []:
            if isinstance(x, dict) and x.get("ticker") in p["tickers"] and (c := RS.clean(x)):
                found[x["ticker"]] = c
                self.s.x("INSERT INTO ai_research(at,ticker,body) VALUES(datetime('now'),?,?)", x["ticker"], json.dumps(c, ensure_ascii=False))
        self.set_pending([x for x in self.pending if x["id"] != p["id"]])
        hits = {}
        for r in self.reports():
            for i in RS.apply(r, found):
                hits[i["ticker"]] = i
                if i.get("rec_id"):
                    self.s.x("UPDATE recs SET signal=? WHERE id=?", i["signal"], i["rec_id"])
            self.s.x("UPDATE runs SET report=? WHERE id=?", json.dumps({k: v for k, v in r.items() if k != "id"}, ensure_ascii=False, default=str), r["id"])
        L = ["Claude סיים לחקור"]
        for i in hits.values():
            a = i["ai"]
            L.append(f"\n{i['ticker']}: {i['signal'] if i.get('rec_id') else 'למעקב'}, עמידות {a['strength']}/10\nבעד: {a['bull']}\nנגד: {a['bear']}\nלבדוק: {a['check']}")
            self.s.brain_note(i, self.demo)
        for t in sorted(set(found) - set(hits)):
            a = found[t]
            L.append(f"\n{t}, טווח בינוני: {RS.VERDICTS[a['verdict']]}, עמידות {a['strength']}/10\nבעד: {a['bull']}\nנגד: {a['bear']}\nלבדוק: {a['check']}")
        miss = sorted(set(p["tickers"]) - set(found))
        if miss:
            L.append("\nלא נחקרו: " + ", ".join(miss))
        self.notify("\n".join(L) + "\n\nמחקר אוטומטי, לא ייעוץ השקעות.")
        return list(hits.values())

    def _research_loop(self):
        while not self.stop.wait(120):
            try:
                if self.pending and not self.busy.locked():
                    self.collect_research()
            except SourceError as e:
                log.warning("research: %s", e)
            except Exception:
                log.exception("research")

    # --- איסוף לשוק אחד: {ticker: {m, live, rel_vol, info}}, מדד ייחוס, הערות
    def gather(self, market, now, only=None):
        st, notes = self.s.settings(), []
        if self.demo:
            d = self.demo_data
            codes = [c for c, i in d.info.items() if i["market"] == market and (only is None or c in only)]
            ms = {c: E.metrics(d.h[c]) for c in codes}
            bench = {k: float(np.median([m[k] for m in ms.values()])) for k in ("r3", "r6", "r12")}
            return ({c: {"m": ms[c], "info": d.info[c], "rel_vol": d.rv[c],
                         "live": {"price": d.lv[c], "at": now, "source": "דמו"}} for c in codes}, bench, notes)
        held = [h["ticker"] for h in self.s.q("SELECT ticker FROM holdings WHERE market=?", market)]
        if market == "US":
            api = self.alpaca()
            if not api:
                raise SourceError("ארה\"ב: חסר מפתח Alpaca")
            info = {}
            if only is None:
                info, notes = P.us_universe(self.s.dir / "cache")
            info = {**{t: {"sector": x, "name": None} for t, x in P.US_ETFS.items()}, **info}
            floor = st["min_turnover_usd"]
        else:
            api = self.eodhd()
            if not api:
                raise SourceError("תל אביב: חסר מפתח EODHD")
            info, floor = {}, 0
            if only is None:
                try:
                    info = api.universe(st["min_turnover_ils"])
                except SourceError as e:  # חשבון חינמי: בלי סריקת שוק, אבל אפשר למשוך את האחזקות אחת אחת
                    if not held:
                        raise
                    log.warning("TA universe: %s", e)
                    self.ta_free = True
        if only is not None:  # ריצת אימות: רק הניירות שהיו קרובים לפריצה, בלי למשוך שוב את כל היקום
            info = {t: {"sector": x["sector"], "name": x["name"]} for t, x in only.items() if x["market"] == market}
        code = api.codes(held) if market == "TA" else {}
        for t in held:
            info[t] = info.pop(code.get(t, t), None) or {"sector": None, "name": None}
        back = {v: k for k, v in code.items()}
        want = [code.get(t, t) for t in info]
        if market == "US" and "SPY" not in want:
            want.append("SPY")
        hist, bad = api.daily(want, now)
        hist, bad = {back.get(t, t): h for t, h in hist.items()}, [back.get(t, t) for t in bad]
        if market == "TA":
            for t, last in {h["ticker"]: h["last"] for h in self.s.q("SELECT ticker,last FROM holdings WHERE market='TA' AND last>0")}.items():
                if t in hist and len(hist[t]) and not 1 / 3 < hist[t].close.iloc[-1] / last < 3:
                    del hist[t]  # סימול אחר או שקלים במקום אגורות. עדיף בלי נתון מאשר נתון שגוי
                    notes.append(f"{t}: המחיר מהספק רחוק מאוד מהמחיר שהזנת, ולכן לא נעשה בו שימוש")
        if bad:
            notes.append(f"{len(bad)} ניירות בלי נתונים: {', '.join(bad[:6])}")
        ms = {t: m for t, h in hist.items() if (m := E.metrics(h))}
        self.closes.update({t: float(hist[t].close.iloc[-1]) for t in held if t in hist and t not in ms and len(hist[t])})
        if not ms:
            raise SourceError("לא התקבלה היסטוריית מחירים")
        newest = max(m["date"] for m in ms.values())
        if (now.astimezone(IL).date() - newest).days > 6:
            raise SourceError(f"הנתונים ישנים, הסגירה האחרונה היא מ-{newest}")
        stale = [t for t, m in ms.items() if m["date"] < newest]
        if stale:
            notes.append(f"{len(stale)} ניירות עם נתון ישן הושמטו: {', '.join(stale[:6])}")
        if market == "US":
            bench = ms.get("SPY")
        else:  # אין היסטוריית מדד במנוי הבסיסי, ולכן חציון הניירות הנסחרים
            bench = {k: float(np.nanmedian([m[k] if m[k] is not None else np.nan for m in ms.values()])) for k in ("r3", "r6", "r12")}
        ms = {t: m for t, m in ms.items() if t not in stale and (t in held or m["turnover"] >= floor)}
        try:
            live = {} if market == "TA" and self.ta_free else {back.get(t, t): q for t, q in api.live([code.get(t, t) for t in ms], now).items()}
        except SourceError as e:
            live = {}
            notes.append(f"אין מחירים מהיום: {e}")
        over = [t for t, q in live.items() if t in ms and q["price"] > ms[t]["level"]]
        if market == "US":
            try:
                rv = api.rel_volume(over, now)
            except SourceError as e:
                rv = {}
                notes.append(f"נפח היום לא זמין: {e}")
        else:
            rv = {t: api.rel_volume(live[t], ms[t]["avg_vol"]) for t in over}
        return ({t: {"m": m, "info": info.get(t, {}), "live": live.get(t), "rel_vol": rv.get(t)} for t, m in ms.items()}, bench, notes)

    def fx(self, notes):
        if self.demo:
            return 3.5
        try:
            return P.usd_ils()
        except (SourceError, ValueError, TypeError) as e:
            notes.append(f"אין שער דולר: {e}")
            return None

    @staticmethod
    def rate(market, currency, usdils):
        if market == "TA":
            return 0.01 if currency == "ILS" else (0.01 / usdils if usdils else None)
        return 1.0 if currency == "USD" else usdils

    # --- ריצה
    def run(self, kind="scan", now=None):
        if not self.busy.acquire(blocking=False):
            return None
        try:
            return self._run(kind, now or datetime.now(timezone.utc))
        except Exception as e:
            log.exception("run failed")
            msg = str(e) if isinstance(e, SourceError) else f"שגיאה פנימית ({type(e).__name__})"
            rep = {"at": now_iso(), "kind": kind, "demo": self.demo, "failed": msg, "notes": [], "markets": {},
                   "buys": [], "watch": [], "breakouts": [], "portfolio": [], "rejected": []}
            rid = self.s.x("INSERT INTO runs(at,kind,demo,report) VALUES(?,?,?,?)", rep["at"], kind, int(self.demo), json.dumps(rep, ensure_ascii=False))
            self.notify(f"הריצה נכשלה: {msg}")
            return rid
        finally:
            self.status = ""
            self.busy.release()

    def _run(self, kind, now):
        st = self.s.settings()
        notes, items, markets, holds = [], [], {}, {h["ticker"]: h for h in self.s.q("SELECT * FROM holdings")}
        only, self.closes, self.ta_free = None, {}, False   # closes: אחזקות שנסחרות מעט מדי זמן לניתוח, אבל יש להן מחיר
        if kind == "followup":
            only = {x["ticker"]: x for x in (self.latest("scan") or {}).get("all_near", [])}
            if not only:
                return None
        earnings = {}
        if not self.demo and self.finnhub():
            try:
                earnings = self.finnhub().earnings(now)
            except SourceError as e:
                notes.append(f"תאריכי דוחות לא נבדקו: {e}")
        earn_ok = bool(earnings) or self.demo
        usdils = self.fx(notes)
        for mk, he in (("TA", "תל אביב"), ("US", "ארה\"ב")):
            if only is not None and not any(x["market"] == mk for x in only.values()):
                continue
            self.status = f"סורק את {he}"
            try:
                data, bench, n = self.gather(mk, now, only)
                notes += [f"{he}: {x}" for x in n]
            except SourceError as e:
                markets[mk] = {"ok": False, "text": str(e)}
                continue
            ranks = E.rs_ranks({t: d["m"] for t, d in data.items()}, bench)
            if only is not None:  # בריצת אימות אין יקום מלא, ולכן הדירוג נלקח מהסריקה הקודמת
                ranks = {t: x["rs"] for t, x in only.items()}
            live_n = sum(1 for d in data.values() if d["live"])
            dates = max(d["m"]["date"] for d in data.values())
            markets[mk] = {"ok": True, "text": f"{len(data)} ניירות. סגירה אחרונה {dates}. " +
                           (f"מחירים מהיום ל-{live_n}" if live_n else "אין מחירים מהיום, הניתוח לפי הסגירה")}
            for t, d in data.items():
                b = E.breakout(d["m"], d["live"]["price"] if d["live"] else None, d["rel_vol"])
                items.append({**self.item(t, mk, d, b, ranks.get(t, 0), now), "held_only": mk == "TA" and self.ta_free})
            if mk == "TA" and self.ta_free:
                markets[mk]["text"] = f"נבדקו {len(data)} מהאחזקות שלך, לפי הסגירה של {dates}. החשבון ב-EODHD לא כולל סריקה של כל הבורסה"
        if markets and not any(m["ok"] for m in markets.values()):
            raise SourceError(". ".join(m["text"] for m in markets.values()))
        by = {i["ticker"]: i for i in items}

        # שווי אחזקות, ירידה מהשיא, חשיפה לסקטור
        value, sector = {}, {}
        for t, h in holds.items():
            r = self.rate(h["market"], st["currency"], usdils)
            p = by[t]["price"] if t in by else self.closes.get(t) or h["last"]
            if p and r:
                value[t] = p * h["qty"] * r
                sec = by[t]["sector"] if t in by else None
                sector[sec] = sector.get(sec, 0) + value[t]
        dd = 0.0
        if st["equity"] > 0:
            self.s.x("INSERT INTO equity_log VALUES(?,?,?)", now_iso(), int(self.demo), st["equity"])
            peak = self.s.q("SELECT MAX(equity) p FROM equity_log WHERE demo=?", int(self.demo))[0]["p"]
            dd = max(0.0, 1 - st["equity"] / peak)

        def risk(i, planned=0.0):
            e = earnings.get(i["ticker"])
            days = int(np.busday_count(now.astimezone(NY).date(), e)) if e else None
            is_etf = i["sector"] == "תעודת סל"  # קרן מפוזרת לא נספרת במגבלת הסקטור
            r = E.size_and_stl(i["ticker"], i["market"], i["price"], i["atr"], st, self.rate(i["market"], st["currency"], usdils), {
                "cash_cap": self.cash_cap(st), "drawdown": dd, "held_value": value.get(i["ticker"], 0), "sector_value": 0 if is_etf else sector.get(i["sector"], 0) + planned,
                "sector_known": bool(i["sector"]), "earnings_days": days,
                "earnings_known": is_etf or (i["market"] == "US" and earn_ok) or self.demo})
            i.update({k: r.get(k) for k in ("stop", "target", "qty", "cost", "max_loss", "stl")})
            i["notes"], i["veto"] = r["notes"], r["veto"]

        for i in items:
            risk(i)

        scan = [i for i in items if not i["held_only"]]   # אחזקות בלבד לא הופכות להמלצות קנייה
        broke = [i for i in scan if i["kind"] in ("confirmed", "initial")]
        ready = sorted((i for i in broke if not i["veto"] and i["score"] >= st["min_score"]), key=lambda i: -i["score"])
        buys, planned = [], {}
        for i in ready:  # מהחזקה לחלשה. מה שכבר הומלץ בריצה הזו נספר במגבלת הסקטור
            if len(buys) == st["max_buys"]:
                break
            risk(i, planned.get(i["sector"], 0))
            if not i["veto"]:
                buys.append(i)
                planned[i["sector"]] = planned.get(i["sector"], 0) + (i["cost"] or 0)
        taken = {i["ticker"] for i in buys}
        for i in buys:
            i["signal"] = "קנייה טכנית"
        rejected = []
        for i in broke:
            if i["ticker"] in taken:
                continue
            i["reason"] = i["veto"] or (f"ציון טכני {i['score']}, מתחת לסף {st['min_score']}" if i["score"] < st["min_score"]
                                        else f"מעבר ל-{st['max_buys']} הקניות החזקות")
            i["signal"] = "נדחתה"
            rejected.append(i)
        rej = {i["ticker"] for i in rejected}
        pool = [i for i in scan if i["ticker"] not in taken | rej and i["kind"] not in ("extended",) and i["price"] >= i["level"] * .85]
        watch = sorted(pool, key=lambda i: (len(i["missing"]), -i["score"]))[:3]
        for i in watch:
            i["signal"] = "למעקב"
            i["trigger"] = E.tick(i["level"], i["market"], down=False) if i["price"] <= i["level"] else i["price"]
        near = sorted((i for i in scan if i["kind"] in ("near", "unverified", "weak")),
                      key=lambda i: (i["kind"] != "unverified", -i["score"]))  # מעל הרמה ומחכה לנפח: ראשונה

        port = []
        for t, h in holds.items():
            if t not in by:
                c = self.closes.get(t)
                port.append({"ticker": t, "action": "לא למכור" if h["keep"] else "אין ניתוח" if c or h["last"] else "אין נתון", "change": "", "qty": h["qty"], "price": c,
                             "why": "נסחרת פחות מ-210 ימי מסחר, מעט מדי לניתוח מגמה" if c else
                                    "אין מקור נתונים לנייר הזה, המחיר הוזן ידנית" if h["last"] else "לא התקבל מחיר מהמקור"})
                continue
            i, d = by[t], by[t]["_raw"]
            w = value[t] / st["equity"] if st["equity"] > 0 and t in value else None
            a, why, ch = E.holding_action(d["m"], {"price": i["price"], "kind": i["kind"], "level": i["level"]}, h, w, st)
            port.append({"ticker": t, "market": h["market"], "action": a, "why": why, "change": ch, "qty": h["qty"], "price": i["price"],
                         "gain": i["price"] / h["cost"] - 1 if h["cost"] else None, "weight": w,
                         "stl": E.stl_order(t, h["market"], h["qty"], i["stop"]) if not h["stop"] and not h["keep"] and a in ("להחזיק", "לחזק", "לצמצם") else None,
                         "raise_to": None if h["keep"] else E.trailing_stop(d["m"], h["market"], h, i["price"])})
        etfs = sorted((i for i in items if i["sector"] == "תעודת סל" and i["market"] == "US"), key=lambda i: -i["rs"])
        up = lambda i: i["price"] > i["_raw"]["m"]["sma50"] > i["_raw"]["m"]["sma200"]
        etfs = [{k: i[k] for k in ("ticker", "price", "unit", "rs", "stl", "as_of")} | {"up": up(i)}
                for i in [x for x in etfs if up(x)][:5] + [x for x in etfs if x["ticker"] in ("IBB", "XBI") and x not in [y for y in etfs if up(y)][:5]]]
        for i in items:
            i.pop("_raw", None)
        self.holding_alerts(holds, port)
        for i in broke:  # ההתראה יוצאת מיד, לפני המחקר
            self.breakout_alert(i, i["ticker"] in taken)
        rep = {"at": now_iso(), "kind": kind, "demo": self.demo, "ai": self.research_on(), "markets": markets, "notes": notes, "buys": buys, "watch": watch,
               "breakouts": sorted(broke, key=lambda i: (i["kind"] != "confirmed", -i["score"])), "near": near[:12],
               "all_near": near[:60] + broke, "rejected": rejected, "portfolio": port, "etfs": etfs, "usdils": usdils, "currency": st["currency"]}
        if not self.demo:
            RS.apply(rep, self.known({i["ticker"] for i in buys + watch}))
        rid = self.s.x("INSERT INTO runs(at,kind,demo,report) VALUES(?,?,?,?)", rep["at"], kind, int(self.demo),
                       json.dumps(rep, ensure_ascii=False, default=str))
        for i in buys:
            i["rec_id"] = self.s.x("INSERT INTO recs(run_id,at,ticker,market,signal,entry,stop,target,qty,demo,body) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                                   rid, rep["at"], i["ticker"], i["market"], i["signal"], i["price"], i["stop"], i["target"], i["qty"],
                                   int(self.demo), json.dumps(i, ensure_ascii=False, default=str))
        self.s.x("UPDATE runs SET report=? WHERE id=?", json.dumps(rep, ensure_ascii=False, default=str), rid)
        for i in buys + watch + rejected:
            self.s.brain_note(i, self.demo)
        if kind == "scan" or buys:
            self.notify(self.summary(rep))
        self.refresh_watch(by)
        try:
            self.request_research(kind)
        except SourceError as e:
            log.warning("research: %s", e)
            self.notify(f"הסריקה הושלמה, אבל המחקר לא נשלח ל-Claude. {e}")
        return rid

    def item(self, t, mk, d, b, rs, now):
        m, lv = d["m"], d["live"]
        return {"ticker": t, "market": mk, "name": d["info"].get("name"), "sector": d["info"].get("sector"),
                "kind": b["kind"], "kind_he": KIND_HE[b["kind"]], "price": round(b["price"], 2), "level": round(b["level"], 2),
                "rel_vol": None if b["rel_vol"] is None else round(b["rel_vol"], 2), "missing": ", ".join(b["missing"]),
                "atr": m["atr"], "score": E.technical_score(m, b, rs), "rs": rs, "signal": "",
                "unit": "אג'" if mk == "TA" else "$",
                "as_of": lv["at"].astimezone(IL).strftime("%d.%m.%Y %H:%M") if lv else f"סגירת {m['date']:%d.%m.%Y}",
                "source": lv["source"] if lv else ("דמו" if self.demo else ("Alpaca, כל הבורסות" if mk == "US" else "EODHD")), "_raw": d}

    def latest(self, kind=None):
        r = self.s.q("SELECT id,report FROM runs WHERE demo=? AND (? IS NULL OR kind=?) ORDER BY id DESC LIMIT 1", int(self.demo), kind, kind)
        return {**json.loads(r[0]["report"]), "id": r[0]["id"]} if r else None

    # --- הודעות
    def holding_alerts(self, holds, port):
        """תזכורת לפני שפקודה פגה, והצעה להעלות סטופ. כל אחת נשלחת פעם אחת."""
        today, adv = datetime.now(IL).date(), {p["ticker"]: p for p in port}
        for t, h in holds.items():
            name = h["label"] or t
            for n in E.order_notes(h, today):
                if "פגה" in n:
                    aid = self.s.alert(t, f"stl-until-{h['stl_until']}-{'late' if 'צריך' in n else 'soon'}", f"{name}: {n}", self.demo)
                    if aid:
                        self.notify(f"{name}: {n}", aid)
            new = adv.get(t, {}).get("raise_to")
            if new:
                txt = f"{name}: אפשר להעלות את הסטופ ל-{E.fmt(new)}" + (f" (עכשיו {E.fmt(h['stop'])})" if h["stop"] else "")
                aid = self.s.alert(t, "raise-stop", txt, self.demo, days=7)
                if aid:
                    self.notify(txt, aid)

    def breakout_alert(self, i, bought=False):
        vol = "נפח לא אומת" if i["rel_vol"] is None else f"נפח פי {i['rel_vol']:.1f} מהרגיל"
        if bought:
            tail = "עומדת בתנאי הקנייה הטכניים"
        else:
            tail = f"לא המלצת קנייה: {i.get('reason') or i['missing'] or 'טרם נחקרה'}"
        txt = (f"{i['kind_he']}: {i['ticker']}\nמחיר {E.fmt(i['price'])} {i['unit']}, רמה {E.fmt(i['level'])}, {vol}\n{tail}\n"
               f"STL אם תקנה: {i['stl']['text']}\nשעת הנתון: {i['as_of']}. {i['source']}")
        aid = self.s.alert(i["ticker"], i["kind"], txt, self.demo)
        if aid:
            self.notify(txt, aid)

    def summary(self, r):
        L = [f"דוח {datetime.now(IL):%H:%M}"]
        if r["buys"]:
            for i in r["buys"]:
                L.append(f"\n{i['signal']}: {i['ticker']} ב-{E.fmt(i['price'])} {i['unit']}, יעד {E.fmt(i['target'])}\nכמות {i['qty'] or 'לא חושבה'}\nSTL: {i['stl']['text']}"
                         + (f"\nבעד: {i['ai']['bull']}\nנגד: {i['ai']['bear']}\nלבדוק: {i['ai']['check']}" if i.get("ai") else "\nעוד לא נחקרה" + (". Claude יחקור ויעדכן" if self.research_on() else "")))
        else:
            L.append("אין כרגע קנייה שעומדת בתנאים.")
        if r["watch"]:
            L.append("\nלמעקב: " + "; ".join(f"{i['ticker']} (חסר: {i['missing'] or 'ציון'})" for i in r["watch"]))
        if not r["breakouts"]:
            L.append("אין פריצות כרגע.")
        act = [p for p in r["portfolio"] if p["action"] not in ("להחזיק", "לא למכור", "אין ניתוח")]
        if act:
            L.append("\nהתיק: " + "; ".join(f"{p['ticker']} {p['action']}" for p in act))
        bad = [m["text"] for m in r["markets"].values() if not m["ok"]]
        if bad:
            L.append("\nלא נסרק: " + "; ".join(bad))
        gone = [i for i in r["rejected"] if i.get("ai")]
        if gone:
            L.append("\nנפסלו במחקר: " + "; ".join(f"{i['ticker']} ({i['ai']['bear']})" for i in gone))
        L.append("\nמחקר אוטומטי, לא ייעוץ השקעות.")
        return "\n".join(L)

    def notify(self, text, alert_id=None):
        tok, chat = env("TELEGRAM_TOKEN"), env("TELEGRAM_CHAT_ID")
        if self.demo or not (tok and chat):
            return False
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": text[:4000]}, timeout=15)
            good = r.status_code == 200
        except requests.RequestException:
            good = False
        if good and alert_id:
            self.s.x("UPDATE alerts SET sent=1 WHERE id=?", alert_id)
        if not good:
            log.warning("telegram message was not delivered")
        return good

    # --- מעקב רציף, רק אחרי מה שהמשתמש ביקש
    def refresh_watch(self, by=None):
        for w in self.s.q("SELECT * FROM watch"):
            i = (by or {}).get(w["ticker"])
            if i:
                self.s.x("UPDATE watch SET atr=? WHERE id=?", i["atr"], w["id"])

    def load_levels(self, w, now):
        """רמת 55 יום ו-ATR לנייר שבמעקב, פעם ביום."""
        if self.demo:
            m = E.metrics(self.demo_data.h[w["ticker"]]) if w["ticker"] in self.demo_data.h else None
        else:
            api = self.alpaca() if w["market"] == "US" else self.eodhd()
            if not api:
                raise SourceError("חסר מפתח " + ("Alpaca" if w["market"] == "US" else "EODHD") + " לחישוב רמת הפריצה")
            h, _ = api.daily([w["ticker"]], now)
            m = E.metrics(h[w["ticker"]]) if w["ticker"] in h else None
        if not m:
            raise SourceError("אין מספיק היסטוריה, בדוק את הסימול")
        self.s.x("UPDATE watch SET level=?,atr=?,prev_close=? WHERE id=?", m["level"], m["atr"], m["close"], w["id"])

    def watch_quote(self, w, now):
        if self.demo:
            p = self.demo_data.lv.get(w["ticker"])
            if p is None:
                raise SourceError("הסימול לא קיים בדמו")
            return {"price": p * (1 + np.random.default_rng().normal(0, .002)), "at": now, "source": "דמו"}
        if w["market"] == "TA":
            if not self.eodhd():
                raise SourceError("חסר מפתח EODHD")
            q = self.eodhd().live([w["ticker"]], now).get(w["ticker"])
        elif self.finnhub():
            q = self.finnhub().quote(w["ticker"])
        elif self.alpaca():
            q = self.alpaca().live([w["ticker"]], now).get(w["ticker"])
        else:
            raise SourceError("חסר מפתח Finnhub או Alpaca")
        if not q or now - q["at"] > timedelta(minutes=45):
            raise SourceError("אין מחיר עדכני, ייתכן שהשוק סגור")
        return q

    def check_watch(self, w, now):
        """בדיקה אחת. מחזיר את ההתראות שנוצרו."""
        made = []
        try:
            q = self.watch_quote(w, now)
        except SourceError as e:
            self.s.x("UPDATE watch SET error=? WHERE id=?", str(e), w["id"])
            return made
        p, unit = q["price"], "אג'" if w["market"] == "TA" else "$"
        day = now.astimezone(IL).date().isoformat()
        hits = []
        if w["level"] and p > w["level"]:
            hits.append((f"watch-level-{round(w['level'], 2)}", f"פרצה את רמת 55 הימים ({E.fmt(w['level'])}). נפח לא אומת, לא המלצת קנייה", True))
        if w["above"] and p >= w["above"]:
            hits.append((f"watch-above-{w['above']}", f"הגיעה למחיר שביקשת, מעל {E.fmt(w['above'])}", True))
        if w["below"] and p <= w["below"]:
            hits.append((f"watch-below-{w['below']}", f"ירדה למחיר שביקשת, מתחת ל-{E.fmt(w['below'])}", False))
        if w["prev_close"] and abs(p / w["prev_close"] - 1) >= .05:
            hits.append((f"watch-move-{day}", f"זזה {p / w['prev_close'] - 1:+.1%} מהסגירה הקודמת", False))
        for kind, why, stl in hits:
            txt = f"מעקב: {w['ticker']} {why}\nמחיר {E.fmt(p)} {unit}"
            if stl and w["atr"]:
                stop = E.tick(p - self.s.settings()["stop_atr"] * w["atr"], w["market"])
                txt += f"\nSTL אם תקנה: {E.stl_order(w['ticker'], w['market'], 0, stop)['text']}"
            txt += f"\nשעת הנתון: {q['at'].astimezone(IL):%d.%m.%Y %H:%M}. {q['source']}"
            aid = self.s.alert(w["ticker"], kind, txt, self.demo)
            if aid:
                made.append(txt)
                self.notify(txt, aid)
        self.s.x("UPDATE watch SET last=?,last_at=?,source=?,error=NULL WHERE id=?", p, q["at"].astimezone(IL).strftime("%d.%m %H:%M"), q["source"], w["id"])
        return made

    @staticmethod
    def session(market, now):
        """שעות מסחר רגילות. חגים מתגלים לפי שעת הנתון עצמו."""
        t = now.astimezone(NY if market == "US" else IL)
        n = t.hour * 60 + t.minute
        if t.weekday() > 4:
            return False
        return 570 <= n < 965 if market == "US" else 600 <= n < (865 if t.weekday() == 4 else 1080)

    # --- לולאות רקע
    def start(self):
        for f in (self._schedule, self._watch_loop, self._research_loop, self._heartbeat):
            threading.Thread(target=f, daemon=True, name=f.__name__).start()

    def _heartbeat(self):
        """Railway מרדים שירות אחרי 5 דקות בלי תעבורה יוצאת, ואז הסריקות לא היו מתחילות.
        בקשה קטנה כל 4 דקות. זמן הריצה מחויב מתוך השימוש החודשי הכלול בתוכנית."""
        if not os.environ.get("RAILWAY_ENVIRONMENT_ID"):
            return
        while not self.stop.wait(240):
            try:
                requests.head("https://api.github.com/", timeout=10, headers=P.UA)
            except requests.RequestException:
                pass

    def due(self, now, done):
        """ריצות שהגיע זמנן, עם חלון איחור של 20 דקות. done: מפתחות שכבר רצו."""
        t, st, out = now.astimezone(IL), self.s.settings(), []
        if t.weekday() > 4:
            return out
        for hm in st["run_times"]:
            h, m = map(int, hm.split(":"))
            base = t.replace(hour=h, minute=m, second=0, microsecond=0)
            for kind, at in (("scan", base), ("followup", base + timedelta(minutes=st["followup_minutes"]))):
                k = f"{t.date()} {hm} {kind}"
                if timedelta(0) <= t - at < timedelta(minutes=20) and k not in done:
                    out.append((k, kind))
        return out

    def _schedule(self):
        f = self.s.dir / "schedule.json"
        done = set(json.loads(f.read_text())) if f.exists() else set()
        while not self.stop.wait(10):
            try:
                for k, kind in self.due(datetime.now(timezone.utc), done):
                    if self.busy.locked():
                        break
                    done = {x for x in done if x[:10] >= k[:10]} | {k}
                    f.write_text(json.dumps(sorted(done)))
                    self.cycle(kind)
            except Exception:
                log.exception("scheduler")

    def _watch_loop(self):
        next_at, level_day = {}, {}
        while not self.stop.wait(2):
            for w in self.s.q("SELECT * FROM watch"):
                now = datetime.now(timezone.utc)
                if (not self.demo and not self.session(w["market"], now)) or time.time() < next_at.get(w["id"], 0):
                    continue
                # Finnhub: 60 קריאות לדקה. 50 ניירות פעם בדקה, בפער של שנייה. תל אביב: פעם ב-5 דקות.
                next_at[w["id"]] = time.time() + (60 if w["market"] == "US" else 300)
                try:
                    today = now.astimezone(IL).date()
                    if level_day.get(w["id"]) != today or not w["level"]:
                        level_day[w["id"]] = today
                        try:
                            self.load_levels(w, now)
                        except SourceError as e:
                            log.warning("levels %s: %s", w["ticker"], e)
                        w = self.s.q("SELECT * FROM watch WHERE id=?", w["id"])[0]
                    self.check_watch(w, now)
                except Exception:
                    log.exception("watch %s", w["ticker"])
                if self.stop.wait(1.1):
                    return

    # --- בדיקת חיבורים
    def check_sources(self):
        now, out = datetime.now(timezone.utc), []
        def t(name, have, f):
            if not have:
                out.append({"name": name, "state": "off", "text": "לא הוגדר מפתח"})
                return
            try:
                out.append({"name": name, "state": "ok", "text": f()})
            except SourceError as e:
                out.append({"name": name, "state": "bad", "text": str(e)})
            except Exception as e:
                out.append({"name": name, "state": "bad", "text": f"תשובה לא צפויה ({type(e).__name__})"})
        def alp():
            h, _ = self.alpaca().daily(["SPY"], now)
            d = h["SPY"]
            return f"עובד. סגירת SPY ב-{d.index[-1]}: {d.close.iloc[-1]:,.2f} $"
        def fin():
            q = self.finnhub().quote("AAPL")
            return f"עובד. AAPL: {q['price']:,.2f} $, נכון ל-{q['at'].astimezone(IL):%d.%m %H:%M}"
        def eod():
            api = self.eodhd()
            n = len(api.symbols())
            if not n:
                raise SourceError("הספק לא מחזיר ניירות מתל אביב. אל תשלם על מנוי לפני שזה עובד")
            nums = [h["ticker"] for h in self.s.q("SELECT ticker FROM holdings WHERE market='TA'") if h["ticker"].isdigit()]
            mine = f" זוהו {len(api.codes(nums))} מתוך {len(nums)} מספרי הנייר שלך." if nums else ""
            h, _ = api.daily(["LUMI"], now)
            if "LUMI" not in h:
                raise SourceError(f"יש {n} ניירות, אבל אין היסטוריה ללאומי")
            d = h["LUMI"]
            return f"{n} ניירות מתל אביב.{mine} סגירת לאומי ב-{d.index[-1]}: {d.close.iloc[-1]:,.0f}. השווה לאתר הבורסה וודא שזה באגורות"
        t("Alpaca", self.alpaca(), alp)
        t("Finnhub", self.finnhub(), fin)
        t("EODHD", self.eodhd(), eod)
        def gh():
            self.mailbox().ensure_branch()
            return "עובד. הצוות האדום רץ על מנוי Claude שלך"
        t("מחקר, דרך GitHub", env("GITHUB_REPO") and env("GITHUB_TOKEN") and not self.demo, gh)
        t("שער דולר, בנק ישראל", True, lambda: f"עובד. {P.usd_ils():.3f} ₪")
        def tg():
            if not self.notify("בדיקת חיבור מהקרן של אובי-וואן"):
                raise SourceError("ההודעה לא נשלחה, בדוק את הטוקן ואת מספר הצ'אט")
            return "נשלחה הודעת בדיקה"
        t("טלגרם", env("TELEGRAM_TOKEN") and env("TELEGRAM_CHAT_ID") and not self.demo, tg)
        return out
