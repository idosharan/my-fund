"""אחזקות: לא למכור, פקודה מלאה, חשיפה, סטופ עולה, ושדרוג מסד קיים. המספרים כאן מומצאים."""
import json, sqlite3, sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fund import engine as E, service as S
from fund.store import DEFAULTS, Store

DOWN = {"sma200": 120, "sma50": 110, "sma20": 100, "atr": 2, "top": 130}
B = {"price": 100, "kind": "none", "level": 130}

def test_keep_never_says_sell_but_shows_risk():
    h = {"cost": 90, "stop": None}
    assert E.holding_action(DOWN, B, {**h, "keep": 0}, .02, DEFAULTS)[0] == "למכור"
    a, why, _ = E.holding_action(DOWN, B, {**h, "keep": 1}, .02, DEFAULTS); assert a == "לא למכור" and "מגמת ירידה" in why
    up = {**DOWN, "sma200": 80, "sma50": 90}; assert E.holding_action(up, B, {**h, "keep": 1}, .5, DEFAULTS)[0] == "לא למכור"
    assert E.holding_action(up, B, {**h, "keep": 1}, .02, DEFAULTS)[0] == "להחזיק"

def test_order_notes():
    d = date(2027, 1, 10); h = {"qty": 100, "stop": 50, "stl_qty": 40, "stl_limit": 48, "stl_until": "2027-01-12"}
    n = E.order_notes(h, d, 47); assert any("בעוד 2 ימים" in x for x in n) and any("40 מתוך 100" in x for x in n) and any("מימוש" in x for x in n)
    assert "פגה" in E.order_notes({**h, "stl_until": "2027-01-09"}, d)[0] and not E.order_notes({"qty": 5, "stop": None}, d, 3)
    assert not any("פגה" in x for x in E.order_notes({**h, "stl_until": "2027-01-20"}, d, 60))
    assert E.stl_order("X", "US", 5, 50, 48, "2027-01-12")["text"] == "SELL 5 X STOP 50 LIMIT 48 UNTIL 2027-01-12" and E.stl_order("X", "US", 5, 50)["text"] == "SELL 5 X STOP 50 GTC"

def test_exposure_counts_leverage():
    r = E.exposure([{"value": 500, "lev": 3}, {"value": 500, "lev": 1}]); assert r["ratio"] == 2 and r["lev_share"] == .5 and r["crash"] == 200 and r["crash_pct"] == .2
    assert E.exposure([]) is None

def test_trailing_stop_only_goes_up():
    m = {"top": 130, "atr": 2}; assert E.trailing_stop(m, "US", {"stop": 100}, 125) == 120
    assert E.trailing_stop(m, "US", {"stop": 121}, 125) is None and E.trailing_stop(m, "US", {"stop": None}, 119) is None

def test_cash_limits_quantity():
    ctx = {"earnings_known": True, "sector_known": True}; s = {**DEFAULTS, "equity": 100000.0}
    assert E.size_and_stl("X", "US", 100, 1, s, 1, ctx)["cost"] == 10000 and E.size_and_stl("X", "US", 100, 1, s, 1, {**ctx, "cash_cap": 2000})["cost"] == 2000
    assert E.size_and_stl("X", "US", 100, 1, s, 1, {**ctx, "cash_cap": 50})["veto"]
    assert S.Service.cash_cap({"cash": None}) is None and S.Service.cash_cap({"cash": 500}) == 100

def test_old_database_is_upgraded(tmp_path):
    db = sqlite3.connect(tmp_path / "fund.db"); db.execute("CREATE TABLE holdings(id INTEGER PRIMARY KEY, ticker TEXT UNIQUE, market TEXT, qty REAL, cost REAL, stop REAL, bought TEXT)")
    db.execute("INSERT INTO holdings(ticker,market,qty) VALUES('OLD','US',3)"); db.commit(); db.close()
    for _ in range(2): h = Store(tmp_path).q("SELECT * FROM holdings")[0]; assert h["ticker"] == "OLD" and h["keep"] == 0 and h["lev"] == 1

def test_form_view_and_picks(tmp_path, monkeypatch):
    monkeypatch.delenv("APP_PASSWORD", raising=False); import app as A
    st = Store(tmp_path); a = A.create(st, False); c = a.test_client(); H = {"Origin": "http://localhost"}
    post = lambda **k: c.post("/portfolio", data=k, headers=H, follow_redirects=True).text
    soon = (date.today() + timedelta(days=1)).isoformat()
    t = post(ticker="9990001", label="קרן לדוגמה", market="TA", qty="10", cost="1000", last="1200", lev="3", keep="1", stop="1100", stl_limit="1080", stl_qty="4", stl_until=soon)
    assert "פי 3" in t and "4 מתוך 10" in t and "1,080.00" in t and "3.00" in t and "לא למכור" in t
    assert "נמוך ממנו" in post(ticker="ZZ", market="US", qty="1", stop="10", stl_limit="11") and "גדולה מהאחזקה" in post(ticker="ZZ", market="US", qty="1", stl_qty="2")
    i = st.q("SELECT id FROM holdings")[0]["id"]; e = c.get(f"/portfolio?edit={i}").text; assert 'value="1080"' in e and "checked" in e and f'value="{soon}"' in e
    sv = a.svc; cand = lambda t, **k: {"ticker": t, "sector": "x", "price": 10.0, "atr": 1, "rs": .9, "signal_day": "2027-01-04", "stop": 7, "qty": 3, "cost": 30, "max_loss": 9, "stl": {"text": f"SELL 3 {t} STOP 7 GTC"}, "veto": None, "notes": [], **k}
    (tmp_path / "paper-report.json").write_text(json.dumps({"calm": True, "candidates": [cand("AAA"), cand("BAD", veto="דוח"), cand("RED"), cand("CCC")]}))
    st.x("INSERT INTO ai_research(at,ticker,body) VALUES(datetime('now'),'RED',?)", json.dumps({"verdict": "fail", "strength": 1, "bull": "a", "bear": "b", "check": "c", "text": "d", "sources": []}))
    assert [p["ticker"] for p in sv.picks()] == ["AAA", "CCC"]
    rep = {"at": "2027-01-04T08:00:00+00:00", "markets": {}, "buys": [], "watch": [], "breakouts": [], "near": [], "all_near": [], "rejected": [], "notes": [], "portfolio": [], "etfs": [{"ticker": "IBB", "price": 1, "rs": .5, "up": False, "stl": None}], "currency": "ILS", "usdils": 3}
    st.x("INSERT INTO runs(at,kind,demo,report) VALUES(?,?,?,?)", rep["at"], "scan", 0, json.dumps(rep))
    p = c.get("/").text; assert "2 המלצות קנייה" in p and "AAA" in p and "BAD" not in p and "IBB" in p and "פי 3.0 לשוק" in p
    class Box:
        q = None
        def write(s, n, o): s.q = o
    box = Box(); monkeypatch.setattr(sv, "mailbox", lambda: box); sv.request_research("medium"); raw = json.dumps(box.q, ensure_ascii=False)
    assert [i["ticker"] for i in box.q["items"]] == ["AAA", "CCC"] and not {"qty", "cost", "max_loss"} & set(box.q["items"][0]) and "9990001" not in raw
    sent = []; monkeypatch.setattr(sv, "notify", lambda t, a=None: sent.append(t)); hs = {h["ticker"]: h for h in st.q("SELECT * FROM holdings")}
    sv.holding_alerts(hs, []); sv.holding_alerts(hs, []); assert len(sent) == 1 and "מחר" in sent[0]
