"""המסלול המלא עם מפתחות, מול תשובות בפורמט של הספקים."""
import json, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fund import providers as P, service as S
from fund.store import Store
from test_fund import R

def sym(i): return "S" + chr(65 + i // 26) + chr(65 + i % 26)

def fake(now):
    ny, il = now.astimezone(P.NY), now.astimezone(P.IL); calls = []
    def series(s):
        r = np.random.default_rng(sum(map(ord, s))); n = 275
        c = 100 * np.exp(np.cumsum(r.normal(.0004, .01, n)))
        if s in ("SAB", "LUMI"): c = np.linspace(70, 110, n)
        return c
    def days(end): return pd.bdate_range(end=end, periods=275)
    def get(url, params=None, headers=None, timeout=None):
        calls.append(url); p = params or {}
        if "wikipedia" in url:
            n = 500 if "500" in url else 100
            return R2("<table><tr><th>Symbol</th><th>GICS Sector</th></tr>" + "".join(f"<tr><td>{sym(i)}</td><td>Tech</td></tr>" for i in range(n)) + "</table>")
        if "trades/latest" in url:
            t = (now - timedelta(seconds=20)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
            return R({"trades": {s: {"t": t, "p": 111.5 if s == "SAB" else float(series(s)[-1])} for s in p["symbols"].split(",")}})
        if "stocks/bars" in url:
            out = {}
            for s in p["symbols"].split(","):
                if p["timeframe"] == "1Day":
                    out[s] = [dict(t=f"{d.date()}T05:00:00Z", o=c, h=c * 1.002, l=c * .99, c=c, v=2e6) for d, c in zip(days(ny.date()), series(s))]
                else:
                    out[s] = []
                    for d in pd.bdate_range(end=ny.date(), periods=22):
                        for x in pd.date_range(d + pd.Timedelta("9h30min"), periods=26, freq="15min", tz=P.NY):
                            if x <= ny: out[s].append(dict(t=x.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), o=1, h=1, l=1, c=1, v=300 if d.date() == ny.date() else 100))
            return R({"bars": out, "next_page_token": None})
        if "calendar/earnings" in url: return R({"earningsCalendar": [{"symbol": "SAC", "date": str(ny.date())}]})
        if "GetExchangeRates" in url: return R({"exchangeRates": [{"key": "USD", "currentExchangeRate": 3.5}]})
        if "exchange-symbol-list" in url: return R([{"Code": c, "Name": c, "Type": t, "Currency": "ILS"} for c, t in (("LUMI", "Common Stock"), ("FUND", "ETF"), ("TINY", "Common Stock"))])
        if "bulk" in url: return R([{"code": c, "close": 11000, "avgvol_50d": v} for c, v in (("LUMI", 1e6), ("FUND", 1e5), ("TINY", 10))])
        if "/eod/" in url:
            s = url.split("/")[-1][:-3]
            return R([dict(date=str(d.date()), open=c * 100, high=c * 100.2, low=c * 99, close=c * 100, adjusted_close=c * 100, volume=1e6) for d, c in zip(days(il.date() - timedelta(days=1)), series(s))])
        if "real-time" in url:
            return R([{"code": "LUMI.TA", "timestamp": int((now - timedelta(minutes=20)).timestamp()), "close": 11150, "volume": 2e6, "previousClose": 11000}, {"code": "FUND.TA", "timestamp": "NA", "close": "NA"}])
        raise AssertionError(url)
    return get, calls

class R2(R):
    def __init__(s, t): s.text, s.status_code, s.headers = t, 200, {}

def go(tmp_path, monkeypatch, when):
    for k in ("ALPACA_KEY", "ALPACA_SECRET", "FINNHUB_KEY", "EODHD_KEY"): monkeypatch.setenv(k, "k")
    monkeypatch.delenv("TELEGRAM_TOKEN", raising=False)
    get, calls = fake(when); monkeypatch.setattr(P.requests, "get", get)
    st = Store(tmp_path); st.save_settings({"equity": 100000.0, "max_buys": 200, "max_sector_pct": 9999.0}); return S.Service(st), st, calls

def test_16_45_then_followup(tmp_path, monkeypatch):
    t = datetime(2027, 1, 5, 16, 45, tzinfo=P.IL).astimezone(timezone.utc)
    sv, st, calls = go(tmp_path, monkeypatch, t); sv.run("scan", t); r = sv.latest("scan")
    assert not r.get("failed"), r
    assert all(m["ok"] for m in r["markets"].values()), r["markets"]
    sab = next(i for i in r["all_near"] if i["ticker"] == "SAB")
    assert sab["kind"] == "unverified" and "Alpaca IEX" in sab["source"]          # ב-16:45 עוד אין נפח
    lumi = next(i for i in r["buys"] if i["ticker"] == "LUMI")                     # תל אביב: נפח מספיק, סטופ באגורות
    assert lumi["kind"] == "initial" and lumi["stl"]["unit"] == "אגורות" and lumi["cost"] <= 10000 and lumi["notes"]
    t2 = t + timedelta(minutes=30); get, calls = fake(t2); monkeypatch.setattr(P.requests, "get", get)
    sv.run("followup", t2); f = sv.latest("followup")
    assert next(i for i in f["buys"] if i["ticker"] == "SAB")["kind"] == "initial"
    assert not any("wikipedia" in c or "bulk" in c for c in calls)
    assert sv.latest("scan")["id"] == r["id"] and list((st.dir / "brain" / "tickers").iterdir())

def test_10_15_uses_last_close_for_us(tmp_path, monkeypatch):
    t = datetime(2027, 1, 5, 10, 15, tzinfo=P.IL).astimezone(timezone.utc)
    sv, st, _ = go(tmp_path, monkeypatch, t); real = P.requests.get
    def get(url, **k):
        k.setdefault("params", None)
        if "trades/latest" in url: return R({"trades": {"SAB": {"t": "2027-01-04T20:59:00Z", "p": 200}}})
        return real(url, **k)
    monkeypatch.setattr(P.requests, "get", lambda url, params=None, headers=None, timeout=None: get(url, params=params, headers=headers, timeout=timeout))
    sv.run("scan", t); r = sv.latest("scan"); assert not r.get("failed"), r
    assert "אין מחירים מהיום" in r["markets"]["US"]["text"] and not any(i["ticker"] == "SAB" and i["price"] == 200 for i in r["all_near"])

def test_free_eodhd_prices_only_holdings(tmp_path, monkeypatch):
    """חשבון חינמי: אין סריקת שוק, אבל האחזקות מקבלות מחיר לפי מספר הנייר, ולא הופכות להמלצות."""
    t = datetime(2027, 1, 5, 10, 15, tzinfo=P.IL).astimezone(timezone.utc); sv, st, calls = go(tmp_path, monkeypatch, t); base = P.requests.get
    def get(url, params=None, headers=None, timeout=None):
        if "bulk" in url: r = R({}); r.status_code = 403; calls.append(url); return r
        if "exchange-symbol-list" in url: calls.append(url); return R([{"Code": "LUMI", "Isin": "IL0099900012", "Type": "ETF"}, {"Code": "FUND", "Isin": "IL0099900020", "Type": "ETF"}])
        return base(url, params, headers, timeout)
    monkeypatch.setattr(P.requests, "get", get)
    for n, last in (("9990001", 11000), ("9990002", 1), ("9990003", 50)): st.x("INSERT INTO holdings(ticker,market,qty,cost,last,lev) VALUES(?,'TA',10,9000,?,3)", n, last)
    sv.run("scan", t); r = sv.latest("scan"); assert not r.get("failed"), r
    assert r["markets"]["TA"]["ok"] and "האחזקות שלך" in r["markets"]["TA"]["text"] and not any("real-time" in u for u in calls)
    p = {x["ticker"]: x for x in r["portfolio"]}; assert abs(p["9990001"]["price"] - 11000) < 1 and p["9990001"]["action"] != "אין ניתוח"
    assert p["9990002"]["action"] == "אין ניתוח" and any("רחוק מאוד" in n for n in r["notes"])      # מחיר לא סביר נזרק
    assert not {"9990001"} & {i["ticker"] for k in ("buys", "breakouts", "watch", "near", "rejected") for i in r[k]}
    v = {h["ticker"]: h for h in sv.holdings_view()[0]}; assert not v["9990001"]["manual"] and v["9990003"]["manual"]
    n = len(calls); sv.run("scan", t); assert not any("/eod/LUMI" in u or "symbol-list" in u for u in calls[n:])      # נשמר ליום, כדי לא לבזבז את המכסה

def test_repo_name_from_railway(monkeypatch):
    from fund import research as RS
    monkeypatch.setenv("GITHUB_REPO", ""); monkeypatch.setenv("RAILWAY_GIT_REPO_OWNER", "me"); monkeypatch.setenv("RAILWAY_GIT_REPO_NAME", "fund"); monkeypatch.setenv("GITHUB_TOKEN", "x")
    RS.default_repo(); assert RS.from_env().u.endswith("/me/fund")

def test_missing_eodhd_still_scans_us(tmp_path, monkeypatch):
    t = datetime(2027, 1, 5, 16, 45, tzinfo=P.IL).astimezone(timezone.utc)
    sv, st, _ = go(tmp_path, monkeypatch, t); monkeypatch.setenv("EODHD_KEY", ""); sv.run("scan", t); r = sv.latest()
    assert r["markets"]["US"]["ok"] and not r["markets"]["TA"]["ok"]

def test_sector_cap_counts_same_run_buys(tmp_path, monkeypatch):
    t = datetime(2027, 1, 5, 17, 15, tzinfo=P.IL).astimezone(timezone.utc)
    sv, st, _ = go(tmp_path, monkeypatch, t); st.save_settings({"max_sector_pct": 25.0}); sv.run("scan", t); r = sv.latest()
    tech = [i for i in r["buys"] if i["sector"] == "Tech"]
    assert len(tech) >= 3 and sum(i["cost"] for i in tech) <= 25000
    assert any("מגבלות הסיכון" in i["reason"] for i in r["rejected"])


import base64
from fund import research as RS
class GH:
    """GitHub בזיכרון: ענף research עם קבצים."""
    def __init__(s): s.files, s.branch, s.log = {}, False, []
    def __call__(s, method, url, headers=None, timeout=None, params=None, json=None):
        s.log.append((method, url)); assert url.startswith("https://api.github.com/repos/u/my-fund/")
        if url.endswith("/git/ref/heads/research"): return R({"object": {"sha": "r"}}, 200 if s.branch else 404)
        if url.endswith("/git/ref/heads/main"): return R({"object": {"sha": "m"}})
        if url.endswith("/git/refs"): assert json == {"ref": "refs/heads/research", "sha": "m"}; s.branch = True; return R({}, 201)
        n = url.split("/contents/")[1]
        if method == "GET":
            assert params == {"ref": "research"}
            return R({"content": base64.encodebytes(s.files[n].encode()).decode(), "sha": "x"}) if n in s.files else R({}, 404)
        assert json["branch"] == "research" and ("sha" in json) == (n in s.files)
        s.files[n] = base64.b64decode(json["content"]).decode(); return R({}, 201)

def res(t, v, **k): return {"ticker": t, "verdict": v, "strength": 14, "bull": "ב", "bear": "חוב גבוה", "check": "דוח", "text": "<script>x</script> צמיחה",
                            "sources": [{"title": "10-Q", "url": "https://sec.gov/a"}, {"title": "x", "url": "javascript:alert(1)"}], **k}

def rs_go(tmp_path, monkeypatch):
    t = datetime(2027, 1, 5, 17, 15, tzinfo=P.IL).astimezone(timezone.utc)
    monkeypatch.setenv("GITHUB_REPO", "u/my-fund"); monkeypatch.setenv("GITHUB_TOKEN", "TOK"); gh = GH(); monkeypatch.setattr(RS.requests, "request", gh)
    sv, st, _ = go(tmp_path, monkeypatch, t); st.save_settings({"max_buys": 5}); st.x("INSERT INTO holdings(ticker,market,qty,cost) VALUES('SAB','US',777,50)")
    sv.run("scan", t); r = sv.latest(); assert not r.get("failed"), r
    return sv, st, gh, json.loads(gh.files["queue.json"]), t

def test_queue_has_no_private_data(tmp_path, monkeypatch):
    sv, st, gh, q, _ = rs_go(tmp_path, monkeypatch); raw = gh.files["queue.json"]
    assert 1 <= len(q["items"]) <= 5 and set(q["items"][0]) == set(RS.FIELDS)
    assert not any(x in raw for x in ("100000", "777", "qty", "cost", "max_loss", "TOK")) and sv.pending[0]["id"] == q["id"]

def test_results_update_report_once(tmp_path, monkeypatch):
    sv, st, gh, q, t = rs_go(tmp_path, monkeypatch); buys = [i["ticker"] for i in sv.latest()["buys"]]
    qb = [i["ticker"] for i in q["items"] if i["ticker"] in buys]; a, b = qb[:2]
    gh.files["results.json"] = json.dumps({"id": "old", "items": [res(a, "fail")]}); assert sv.collect_research() == [] and sv.pending
    sent = []; monkeypatch.setattr(sv, "notify", lambda x, *_: sent.append(x))
    gh.files["results.json"] = json.dumps({"id": q["id"], "items": [res(a, "pass"), res(b, "fail"), res("HACK", "pass"), "junk"]})
    assert {i["ticker"] for i in sv.collect_research()} == {a, b} and sv.pending == [] and sv.collect_research() == []
    r = sv.latest(); A_ = next(i for i in r["buys"] if i["ticker"] == a)
    assert A_["signal"] == "קנייה, עברה מחקר" and A_["ai"]["strength"] == 10 and [s["url"] for s in A_["ai"]["sources"]] == ["https://sec.gov/a"]
    assert b not in [i["ticker"] for i in r["buys"]] and "חוב גבוה" in next(i for i in r["rejected"] if i["ticker"] == b)["reason"]
    assert "HACK" not in json.dumps(r) and "חוב גבוה" in sent[0]
    assert st.q("SELECT signal FROM recs WHERE ticker=?", b)[0]["signal"] == "נפסלה במחקר"
    import app; h = app.create(st, False).test_client().get("/").get_data(as_text=True); assert "&lt;script&gt;x" in h and "ממתינה למחקר" in h or len(qb) == 2
    sv.run("scan", t); q2 = json.loads(gh.files["queue.json"]); assert a not in [i["ticker"] for i in q2["items"]]      # נשמר ל-3 ימים
    assert next(i for i in sv.latest()["buys"] if i["ticker"] == a)["ai"]

def test_bad_result_is_not_a_pass():
    assert RS.clean(res("A", "pass")) and not any(RS.clean(x) for x in (res("A", "pass", sources=[]), res("A", "maybe"), res("A", "pass", bear=""), {"ticker": "A"}))

def test_pending_survives_restart(tmp_path, monkeypatch):
    sv, st, gh, q, _ = rs_go(tmp_path, monkeypatch); assert S.Service(st).pending == sv.pending != []

def test_github_failure_does_not_break_scan(tmp_path, monkeypatch):
    t = datetime(2027, 1, 5, 17, 15, tzinfo=P.IL).astimezone(timezone.utc)
    monkeypatch.setenv("GITHUB_REPO", "u/my-fund"); monkeypatch.setenv("GITHUB_TOKEN", "TOK"); monkeypatch.setattr(RS.requests, "request", lambda *a, **k: R({}, 401))
    sv, st, _ = go(tmp_path, monkeypatch, t); assert sv.run("scan", t) and not sv.latest().get("failed")

def test_followup_keeps_running_request_and_uses_early_research(tmp_path, monkeypatch):
    t = datetime(2027, 1, 5, 16, 45, tzinfo=P.IL).astimezone(timezone.utc)
    monkeypatch.setenv("GITHUB_REPO", "u/my-fund"); monkeypatch.setenv("GITHUB_TOKEN", "TOK"); gh = GH(); monkeypatch.setattr(RS.requests, "request", gh)
    sv, st, _ = go(tmp_path, monkeypatch, t); st.save_settings({"ai_max": 200}); sv.run("scan", t)
    q = json.loads(gh.files["queue.json"]); assert "SAB" in [i["ticker"] for i in q["items"]] and "SAB" not in [i["ticker"] for i in sv.latest()["buys"]]
    t2 = t + timedelta(minutes=30); get, _ = fake(t2); monkeypatch.setattr(P.requests, "get", get); sv.run("followup", t2)
    assert sv.pending[0]["id"] == q["id"]                                                       # הבקשה המקורית עדיין פתוחה
    gh.files["results.json"] = json.dumps({"id": q["id"], "items": [res("SAB", "fail")]})       # תוצאה שמגיעה אחרי האימות
    sv.collect_research(); f = sv.latest("followup")
    assert "SAB" not in [i["ticker"] for i in f["buys"]] and any(i["ticker"] == "SAB" and i.get("ai") for i in f["rejected"])
    sv.run("followup", t2); assert any(i["ticker"] == "SAB" and i.get("ai") for i in sv.latest("followup")["rejected"])   # מחקר מוכן מראש
