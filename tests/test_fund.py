import json, sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fund import engine as E, providers as P, service as S
from fund.store import Store, DEFAULTS
import app as A

def m(**k):
    return {**dict(date=date(2027,1,4), close=99, prior_level=100, level=100, sma50=90, sma200=80, sma20=95, atr=2, avg_vol=1000, last_vol=1000,
            turnover=1e9, r3=.1, r6=.1, r12=.1), **k}

@pytest.mark.parametrize("mm,live,rv,kind", [
    (m(), 101, 1.6, "initial"), (m(), 101, None, "unverified"), (m(), 101, 1.2, "weak"), (m(), 98, None, "near"), (m(), 90, None, "none"),
    (m(), 106, 3, "extended"), (m(sma200=95), 101, 2, "no_trend"),
    (m(close=102, level=103, last_vol=2000), None, None, "confirmed"), (m(close=102, level=103, last_vol=2000), 101, None, "confirmed"),
    (m(close=102, level=103, last_vol=2000), 99.5, None, "none"), (m(close=102, level=103, last_vol=1100), None, None, "weak")])
def test_breakout(mm, live, rv, kind):
    b = E.breakout(mm, live, rv); assert b["kind"] == kind
    assert bool(b["missing"]) == (kind not in ("initial", "confirmed"))

def test_metrics_excludes_last_bar():
    ix = pd.bdate_range("2026-01-01", periods=230).date
    h = pd.DataFrame({"open": 10., "high": 10., "low": 9., "close": 9.5, "volume": 100.}, index=ix)
    h.iloc[-1] = [12, 13, 11, 12.5, 300]
    x = E.metrics(h); assert x["prior_level"] == 10 and x["level"] == 13 and x["avg_vol"] == 100
    assert E.metrics(h.iloc[:100]) is None

S0 = {**DEFAULTS, "equity": 100000.0, "currency": "USD"}
OK = dict(earnings_known=True, sector_known=True)
def test_size_and_stl():
    r = E.size_and_stl("X", "US", 100, 2, S0, 1.0, OK)       # סיכון 4 למניה: 1000/4=250, תקרת 10% -> 100
    assert (r["stop"], r["target"], r["qty"], r["veto"]) == (96, 108, 100, None)
    assert r["stl"]["text"] == "SELL 100 X STOP 96 GTC" and r["max_loss"] == 400
    r = E.size_and_stl("X", "US", 100, 10, S0, 1.0, OK); assert r["qty"] == 50
    assert E.size_and_stl("X", "US", 100, 10, S0, 1.0, {**OK, "drawdown": .06})["qty"] == 25
    assert E.size_and_stl("X", "US", 100, 10, S0, 1.0, {**OK, "drawdown": .08})["veto"]
    assert E.size_and_stl("X", "US", 100, 10, S0, 1.0, {**OK, "earnings_days": 2})["veto"]
    assert E.size_and_stl("X", "US", 100, 2, S0, 1.0, {**OK, "held_value": 9500})["qty"] == 5
    assert E.size_and_stl("X", "US", 100, 2, S0, 1.0, {**OK, "sector_value": 24900})["qty"] == 1

def test_agorot_sizing():
    s = {**DEFAULTS, "equity": 100000.0}                      # LUMI ב-7000 אג' = 70 ש"ח, סיכון 2.8 ש"ח
    r = E.size_and_stl("LUMI", "TA", 7000, 140, s, 0.01, OK)
    assert r["stop"] == 6720 and r["qty"] == 142 and r["cost"] == 9940

def test_no_equity_has_no_qty():
    r = E.size_and_stl("X", "US", 100, 2, DEFAULTS, 1.0, OK); assert r["qty"] == 0 and "[QTY]" in r["stl"]["text"] and not r["veto"]

class R:
    def __init__(s, j, code=200): s.j, s.status_code, s.text, s.headers = j, code, json.dumps(j), {}
    def json(s): return s.j

def test_alpaca_paging_invalid_symbol_and_completed_days(monkeypatch):
    calls = []
    bar = lambda t, c: dict(t=t, o=c, h=c, l=c, c=c, v=10)
    def get(url, params=None, **k):
        calls.append(params)
        if "BAD" in params["symbols"]: return R({"message": "invalid symbol: BAD"}, 400)
        if "page_token" not in params: return R({"bars": {"AA": [bar("2027-01-04T05:00:00Z", 1)]}, "next_page_token": "t"})
        return R({"bars": {"AA": [bar("2027-01-05T05:00:00Z", 2)]}, "next_page_token": None})
    monkeypatch.setattr(P.requests, "get", get)
    out, bad = P.Alpaca("k", "s").daily(["AA", "BAD"], datetime(2027,1,5,14,45,tzinfo=timezone.utc))
    assert bad == ["BAD"] and list(out["AA"].index) == [date(2027,1,4)]   # היום החלקי לא נכלל
    assert calls[0]["end"] == "2027-01-05T14:29:00Z" and calls[0]["feed"] == "sip"

def test_iex_old_trade_is_not_live(monkeypatch):
    now = datetime(2027,1,5,14,45,tzinfo=timezone.utc)
    monkeypatch.setattr(P.requests, "get", lambda *a, **k: R({"trades": {"A": {"t": "2027-01-05T14:44:00.123456789Z", "p": 5}, "B": {"t": "2027-01-04T20:59:00Z", "p": 6}}}))
    assert list(P.Alpaca("k", "s").live(["A", "B"], now)) == ["A"]

def test_same_time_volume():
    ix = []
    for d in pd.bdate_range("2026-12-01", "2027-01-05"):
        ix += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=26, freq="15min", tz=P.NY))
    d = pd.DataFrame({"volume": 100.}, index=pd.DatetimeIndex(ix)); d.loc[d.index.date == date(2027,1,5), "volume"] = 200
    assert P.same_time_ratio(d, datetime(2027,1,5,10,15,tzinfo=P.NY)) == 2       # 17:15 בישראל: נר אחד הושלם
    assert P.same_time_ratio(d, datetime(2027,1,5,9,45,tzinfo=P.NY)) is None     # 16:45: עוד אין נפח

def test_split_adjust_ignores_dividends():
    d = pd.DataFrame({"open": [100., 50, 50], "high": [100., 50, 50], "low": [100., 50, 50], "close": [100., 50, 50], "adjusted_close": [49., 49, 50], "volume": [10, 20, 20]})
    a = P.split_adjust(d); assert list(a.close) == [50, 50, 50] and a.volume.iloc[0] == 20

def test_constituents():
    rows = "".join(f"<tr><td>AA{chr(65+i//26)}{chr(65+i%26)}</td><td>Tech</td></tr>" for i in range(100))
    html = f"<table><tr><th>x</th></tr><tr><td>1</td></tr></table><table><tr><th>Ticker</th><th>GICS Sector</th></tr>{rows}</table>"
    assert len(P.parse_constituents(html, 95, 110)) == 100
    with pytest.raises(P.SourceError): P.parse_constituents("<table><tr><th>x</th></tr><tr><td>1</td></tr></table>", 95, 110)

def test_universe_survives_moved_page(monkeypatch, tmp_path):
    """ינואר 2027: טבלת Nasdaq 100 עברה לדף נפרד."""
    page = lambda n, pre, h: f"<table><tr><th>{h}</th><th>ISIN</th><th>ICB Industry[2]</th></tr>" + "".join(
        f"<tr><td>{pre}{chr(65+i//26)}{chr(65+i%26)}</td><td>1</td><td>Technology</td></tr>" for i in range(n)) + "</table>"
    web = {"List_of_S%26P_500_companies": page(503, "S", "Symbol"), "List_of_NASDAQ-100_companies": page(101, "N", "Ticker")}
    class Resp:
        def __init__(s, t): s.text, s.status_code = t or "<table><tr><th>Year</th></tr><tr><td>1</td></tr></table>", 200
    monkeypatch.setattr(P, "http", lambda u, *a, **k: Resp(web.get(u.split("/wiki/")[1])))
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    items, notes = P.us_universe(tmp_path / "a")
    assert len(items) == 604 and not notes and items["NAA"]["sector"] == "Information Technology"
    del web["List_of_NASDAQ-100_companies"]
    items, notes = P.us_universe(tmp_path / "b")
    assert len(items) == 503 and "Nasdaq 100" in notes[0] and not (tmp_path / "b" / "us_universe.json").exists()
    web.clear()
    with pytest.raises(P.SourceError): P.us_universe(tmp_path / "b")

def test_key_never_in_errors(monkeypatch, tmp_path):
    def boom(*a, **k): raise P.requests.ConnectionError("https://eodhd.com/?api_token=SECRET")
    monkeypatch.setattr(P.requests, "get", boom); monkeypatch.setattr(P.time, "sleep", lambda *_: None)
    with pytest.raises(P.SourceError) as e: P.Eodhd("SECRET", tmp_path).symbols()
    assert "SECRET" not in str(e.value)

def test_schedule_uses_israel_time_and_skips_weekend(tmp_path):
    sv = S.Service(Store(tmp_path), True)
    at = lambda *a: [x[1] for x in sv.due(datetime(*a, tzinfo=P.IL), set())]
    assert at(2027,1,5,10,15) == ["scan"] and at(2027,7,5,16,46) == ["scan"] and at(2027,1,5,17,15) == ["followup"]
    assert at(2027,1,9,10,15) == [] and at(2027,1,5,12,0) == []

@pytest.fixture
def demo(tmp_path):
    st = Store(tmp_path); st.save_settings({"equity": 200000.0}); a = A.create(st, True); return a, a.test_client(), st

def test_demo_run_and_pages(demo):
    a, c, st = demo; H = {"Origin": "http://localhost"}
    st.x("INSERT INTO holdings(ticker,market,qty,cost) VALUES('DEMO03','US',10,50)"); st.x("INSERT INTO holdings(ticker,market,qty,cost) VALUES('NOPE','US',10,50)")
    assert a.svc.run() and a.svc.run("followup")
    r = a.svc.latest("scan"); assert not r.get("failed"), r
    assert r["buys"] and len(r["watch"]) == 3 and len(r["buys"]) <= 5
    for b in r["buys"]:
        assert b["stl"]["text"].startswith("SELL") and b["stop"] < b["price"] < b["target"] and b["score"] >= 70 and b["rel_vol"] >= 1.5
    assert all(w["missing"] or w["score"] < 70 for w in r["watch"])
    n = len(st.q("SELECT * FROM alerts")); a.svc.run(); assert n and len(st.q("SELECT * FROM alerts")) == n
    for p in ("/", "/watch", "/portfolio", "/history", "/settings", "/claude"): assert c.get(p).status_code == 200, p
    rid = r["buys"][0]["rec_id"]
    assert c.post(f"/stl/{rid}", data={"use": "yes"}, headers=H).status_code == 302 and st.q("SELECT stl_choice x FROM recs WHERE id=?", rid)[0]["x"] == "yes"
    assert c.post(f"/stl/{rid}", data={"use": "no"}).status_code == 403
    assert c.post(f"/stl/{rid}", headers={"Origin": "http://evil.com"}).status_code == 403
    assert c.get("/", headers={"Host": "evil.com"}).status_code == 403
    assert not list((st.dir / "brain" / "tickers").iterdir())

def test_watch_alerts_once(demo):
    a, c, st = demo; H = {"Origin": "http://localhost"}
    c.post("/watch", data={"ticker": "demo05", "market": "US", "above": "1"}, headers=H)
    w = st.q("SELECT * FROM watch")[0]; now = datetime.now(timezone.utc); a.svc.load_levels(w, now); w = st.q("SELECT * FROM watch")[0]
    first = a.svc.check_watch(w, now); assert any("מעל" in x for x in first) and all("STL" in x for x in first[:1])
    assert not a.svc.check_watch(w, now)

def test_all_sources_missing_is_reported(tmp_path, monkeypatch):
    for k in ("ALPACA_KEY", "EODHD_KEY", "TELEGRAM_TOKEN", "FINNHUB_KEY"): monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(P, "usd_ils", lambda: 3.5); sv = S.Service(Store(tmp_path), False); sv.run()
    assert "חסר מפתח" in sv.latest()["failed"]
