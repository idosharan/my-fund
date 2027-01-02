"""המבחן: אותם אותות כמו במנוע החי, בלי הצצה לעתיד, וחשבון עסקאות שנבדק ביד."""
import json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fund import backtest as B, engine as E, medium as M, providers as P, service as S
from fund.store import DEFAULTS, Store

def fake(n=900, names=40, seed=1, start="2019-06-03"):
    r = np.random.default_rng(seed); d = np.array([str(x.date()) for x in pd.bdate_range(start, periods=n)]); out = {}
    for i, t in enumerate(["SPY"] + [f"A{k:02d}" for k in range(names)]):
        c = 50 * np.exp(np.cumsum(r.normal(.0007, .008 if i == 0 else .018, n))); o = c * np.exp(r.normal(0, .004, n))
        x = np.stack([o, np.maximum(o, c) * (1 + r.random(n) * .01), np.minimum(o, c) * (1 - r.random(n) * .01), c, 1e6 * np.exp(r.normal(0, .5, n))], 1)
        out[t] = {"d": d, "x": x.astype(np.float32)}
    return out

def test_signals_match_live_engine():
    bars = fake(); p = B.panel(bars); f = B.features(p); hits = 0
    for t in range(300, 900, 7):
        ms = {n: E.metrics(pd.DataFrame({k: p[a][:t + 1, j].astype(float) for k, a in zip(("open", "high", "low", "close", "volume"), "ohlcv")}, index=p["dates"][:t + 1])) for j, n in enumerate(p["names"])}
        rs = E.rs_ranks(ms, {"r3": 0, "r6": 0, "r12": 0})
        for j, n in enumerate(p["names"]):
            b = E.breakout(ms[n]); assert (b["kind"] == "confirmed") == bool(f["breakout"][t, j]), (t, n, b)
            assert abs(ms[n]["atr"] / f["atr"][t, j] - 1) < 1e-4 and abs(rs[n] - f["rs"][t, j]) < 1e-5
            if b["kind"] == "confirmed": hits += 1; assert abs(E.technical_score(ms[n], b, rs[n]) - f["score"][t, j]) <= 1
    assert hits > 10

def test_no_peeking_at_the_future():
    a, b = fake(), fake(); cut = 700
    for t in b: b[t]["x"][cut:] *= np.float32(3)
    out = []
    for bars in (a, b):
        p = B.panel(bars); f = B.features(p); sec = list(range(40))
        out.append((f, [B.simulate(p, f, sec, e, x, g, 252, cut, DEFAULTS)[0] for e in B.ENTRIES for x in B.EXITS for g in (False, True)]))
    for k in out[0][0]: assert np.array_equal(out[0][0][k][:cut], out[1][0][k][:cut], equal_nan=True), k
    for x, y in zip(out[0][1], out[1][1]): assert np.array_equal(x, y)
    p = B.panel(a); f = B.features(p); long = B.simulate(p, f, list(range(40)), "all", "trail", False, 252, 900, DEFAULTS)[0]
    short = B.simulate(p, f, list(range(40)), "all", "trail", False, 252, cut, DEFAULTS)[0]; assert np.allclose(long[:cut - 252 - 0], short)

def test_medium_no_peeking():
    a, b = fake(names=60), fake(names=60); cut = 700; sec = [f"s{i % 6}" for i in range(60)]; out = []
    for t in b: b[t]["x"][cut:] *= np.float32(2 if t < "A30" else .5)
    for bars in (a, b):
        p = B.panel(bars); f = M.features(p, sec)
        out.append([B.trade(p, sec, M.rules(f, e, x, g), 252, cut, DEFAULTS) for e in M.ENTRIES for x in M.EXITS for g in (False, True)])
    for x, y in zip(*out): assert np.array_equal(x[0], y[0]) and x[1] == y[1]
    assert sum(len(x[1]) for x in out[0]) > 100

def test_medium_picks_planted_leaders():
    """סקטור אחד שעולה בעקביות: השיטות צריכות למצוא אותו."""
    bars = fake(names=60, seed=5); up = np.exp(np.arange(900) * .002)[:, None]
    for i in range(0, 60, 6): bars[f"A{i:02d}"]["x"][:, :4] *= up.astype(np.float32)
    p = B.panel(bars); sec = [f"s{i % 6}" for i in range(60)]; f = M.features(p, sec)
    for e in ("high", "momentum", "sectors"):
        hit = np.nonzero(f["sig"][e][500:])[1]; assert len(hit) > 20 and np.mean(hit % 6 == 0) > .6, e
    rep = np.nanmean(f["rs"][600:, ::6]); assert rep > .8

def test_paper_is_replay_of_same_code():
    """תיק הדמה: לא קונה ביום ההקפאה, ולא משתנה בדיעבד כשמתווספים ימים."""
    bars = fake(names=60, seed=7); sec = {f"A{i:02d}": f"s{i % 6}" for i in range(60)}; d = bars["SPY"]["d"]
    conf = {"freeze": str(d[500]), "method": {"entry": "momentum", "exit": "weak", "regime": False}, "settings": DEFAULTS, "sectors": sec}
    cut = lambda n: {t: {"d": x["d"][:n], "x": x["x"][:n]} for t, x in bars.items()}
    r0 = M.paper(cut(501), conf); assert r0["days"] == 0 and r0["results"]["medium"]["gain"] == 0 and not r0["held"]
    r1, r2 = M.paper(cut(560), conf), M.paper(cut(600), conf); assert r1["days"] == 59 and r1["held"] and all(h["since"] > conf["freeze"] for h in r1["held"])
    p = B.panel(cut(600)); s = [sec[t] for t in p["names"]]; f = M.features(p, s, DEFAULTS["min_turnover_usd"])
    cv = B.trade(p, s, M.rules(f, "momentum", "weak", False), 500, 600, DEFAULTS)[0]; assert cv[-1] - 1 == pytest.approx(r2["results"]["medium"]["gain"]) and cv[59] - 1 == pytest.approx(r1["results"]["medium"]["gain"])
    assert r2["results"]["spy"]["gain"] == pytest.approx(p["spy"][-1] / p["spy"][500] - 1)

def test_yearly():
    y = M.yearly(["2020-01-02", "2020-12-31", "2021-12-31"], np.array([1.1, 1.2, .6])); assert y["2020"] == pytest.approx(.2) and y["2021"] == pytest.approx(-.5)

def one(o, h, l, c, exit_, cost=0.0):
    n = len(c); A = lambda x: np.array(x, np.float32).reshape(n, 1); sig = np.zeros((n, 1), bool); sig[0] = True
    p = {"o": A(o), "h": A(h), "l": A(l), "c": A(c)}
    f = {"leader": sig, "rs": A([1] * n), "atr": A([5] * n), "calm": np.ones(n, bool)}
    return B.simulate(p, f, ["x"], "leader", exit_, False, 0, n, {**DEFAULTS, "max_position_pct": 10.0}, cost)

def test_trade_arithmetic():
    # אות ב-100, סטופ 90, יעד 120. 1% סיכון = 0.1% יחידות = 10% מהתיק
    cv, tr, _ = one([100, 100, 110], [100, 105, 125], [100, 99, 108], [100, 104, 121], "target"); assert tr == [(pytest.approx(.2), 1)] and cv[-1] == pytest.approx(1.02)
    cv, tr, _ = one([100, 100, 85], [100, 105, 130], [100, 99, 80], [100, 104, 82], "target"); assert tr[0][0] == pytest.approx(-.15) and cv[-1] == pytest.approx(.985)   # נפתחה מתחת לסטופ
    cv, tr, _ = one([100, 100, 100], [100, 105, 125], [100, 99, 89], [100, 104, 121], "target"); assert tr[0][0] == pytest.approx(-.1)                                      # גם וגם: הסטופ קודם
    cv, tr, _ = one([100, 88, 95], [100, 99, 99], [100, 80, 90], [100, 95, 95], "target"); assert not tr and cv[-1] == 1                                                   # פער מתחת לסטופ: לא קונים
    cv, tr, _ = one([100, 100, 130, 130], [100, 130, 131, 130], [100, 99, 120, 110], [100, 130, 130, 112], "trail"); assert tr[0][0] == pytest.approx(.15)                  # 130 פחות 3 ATR
    cv, tr, _ = one([100] * 60, [101] * 60, [99] * 60, [100] * 60, "trail_time", .01); assert len(tr) == 1 and tr[0][1] == 41 and tr[0][0] == pytest.approx(.99 / 1.01 - 1)

def test_limits_cash_and_cost():
    p = B.panel(fake(seed=3)); f = B.features(p); s = {**DEFAULTS, "max_sector_pct": 25.0}
    cv, tr, ex = B.simulate(p, f, ["one"] * 40, "all", "trail", False, 252, 900, s); assert 0 < ex <= .30        # סקטור אחד: עד רבע מהתיק, פלוס עליות
    free = B.simulate(p, f, list(range(40)), "all", "trail", False, 252, 900, s, 0)[0][-1]; paid = B.simulate(p, f, list(range(40)), "all", "trail", False, 252, 900, s, .01)[0][-1]
    assert paid < free and B.simulate(p, f, list(range(40)), "all", "trail", False, 252, 900, s)[2] <= 1.0001

def test_stats():
    x = B.stats(np.array([1.1] * 126 + [.55] * 126)); assert x["cagr"] == pytest.approx(-.45) and x["dd"] == pytest.approx(.5)

def test_full_run_through_app(tmp_path, monkeypatch):
    bars = fake(n=1500, names=30, start="2018-06-01"); calls = []
    def get(url, params=None, headers=None, timeout=None):
        class R: status_code, headers, text = 200, {}, ""
        r = R(); calls.append(params); syms = params["symbols"].split(",")
        if "BAD" in syms: r.status_code, r.text = 400, '{"message":"invalid symbol: BAD"}'; return r
        cut = 700; rows = lambda s: [dict(t=f"{d}T05:00:00Z", o=float(x[0]), h=float(x[1]), l=float(x[2]), c=float(x[3]), v=float(x[4])) for d, x in zip(bars[s]["d"], bars[s]["x"])]
        two = "page_token" in params
        r.json = lambda: {"bars": {s: rows(s)[cut:] if two else rows(s)[:cut] for s in syms if s in bars}, "next_page_token": None if two else "x"}; return r
    monkeypatch.setattr(P.requests, "get", get); monkeypatch.setenv("ALPACA_KEY", "k"); monkeypatch.setenv("ALPACA_SECRET", "k"); monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.setattr(P, "us_universe", lambda c: ({**{t: {"sector": f"s{i % 9}", "name": t} for i, t in enumerate(bars) if t != "SPY"}, "BAD": {"sector": "x", "name": ""}}, []))
    import app as A
    st = Store(tmp_path); a = A.create(st, False); c = a.test_client(); H = {"Origin": "http://localhost"}
    assert "הרץ את המבחן" in c.get("/backtest").text
    a.svc.backtest(datetime(2026, 1, 3, tzinfo=timezone.utc)); r, err = a.svc.bt_report(); assert not err, err
    assert len(r["grid"]) == 24 and len(r["picks"]) == 4 and r["stocks"] == 30 and r["test"][0] >= "2023" > r["dev"][1]
    assert len(r["medium"]["grid"]) == 20 and r["medium"]["first"]["edge"] == max(x["edge"] for x in r["medium"]["grid"])
    fam = r["medium"]["family"]; assert r["medium"]["best"]["entry"] == max(fam, key=fam.get)
    rep, conf = a.svc.medium_report(); assert conf["freeze"] == r["test"][1] and rep["days"] == 0 and rep["asof"] == conf["freeze"]
    st.x("INSERT INTO holdings(ticker,market,qty) VALUES('A01','US',5)"); st.save_settings({"equity": 50000.0, "currency": "USD"})
    monkeypatch.setattr(a.svc, "fx", lambda n: 3.5); a.svc.medium_update(datetime(2026, 1, 3, tzinfo=timezone.utc)); rep, c2 = a.svc.medium_report()
    assert "first" in rep["results"]; old = {k: v for k, v in conf.items() if k != "rule"}; (tmp_path / "paper.json").write_text(json.dumps(old))
    a.svc.freeze_paper(r, {"Z": "q"}, st.settings()); assert a.svc.medium_report()[1]["sectors"] == {"Z": "q"}                                    # הקפאה ישנה מוחלפת
    a.svc.freeze_paper(r, {"Y": "q"}, st.settings()); assert a.svc.medium_report()[1]["sectors"] == {"Z": "q"}; (tmp_path / "paper.json").write_text(json.dumps(conf))  # חדשה לא
    assert c2 == conf and rep["mine"][0]["state"] in ("ok", "weak")
    for i in rep["candidates"]: assert i["stop"] == pytest.approx(i["price"] - 3 * i["atr"], abs=.02) and (i["veto"] or i["qty"] * (i["price"] - i["stop"]) <= 500.01)
    m = c.get("/medium").text; assert "תיק הדמה" in m and "A01" in m
    assert all(q["adjustment"] == "all" and q["end"] in ("2026-01-01", "2026-01-02") for q in calls if q and "symbols" in q)
    h = c.get("/backtest").text; assert "החזקה שווה" in h and "{{" not in h
    n = len(calls); a.svc.backtest(datetime(2026, 1, 3, tzinfo=timezone.utc)); assert len(calls) == n          # פעם שנייה מהדיסק
    assert a.svc.bt_report()[0]["grid"] == r["grid"]
    (tmp_path / "backtest-running").write_text("x"); assert "הופעל מחדש" in S.Service(st).bt_report()[1]
