"""המבחן: אותם אותות כמו במנוע החי, בלי הצצה לעתיד, וחשבון עסקאות שנבדק ביד."""
import json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fund import backtest as B, engine as E, providers as P, service as S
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
    assert all(q["adjustment"] == "all" and q["end"] == "2026-01-01" for q in calls)
    h = c.get("/backtest").text; assert "החזקה שווה" in h and "{{" not in h
    n = len(calls); a.svc.backtest(datetime(2026, 1, 3, tzinfo=timezone.utc)); assert len(calls) == n          # פעם שנייה מהדיסק
    assert a.svc.bt_report()[0]["grid"] == r["grid"]
    (tmp_path / "backtest-running").write_text("x"); assert "הופעל מחדש" in S.Service(st).bt_report()[1]
