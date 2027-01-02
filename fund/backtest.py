"""המבחן: אותם כללים על שנות העבר, כולל עלויות, מול S&P 500 ומול החזקה שווה של אותן מניות.
הכללים ותנאי המעבר נקבעו לפני שראינו תוצאות. בוחרים לפי תקופת הבחירה, ושופטים רק לפי תקופת המבחן."""
import ctypes, gc, sys
import numpy as np
import pandas as pd
from . import engine as E

START = "2016-01-01"
WARMUP = 252
SPLIT = "2023-01-01"      # לפני: בחירה. מכאן והלאה: מבחן
COST = 0.0015             # עמלה, מרווח והחלקה, לכל צד
TRAIL_ATR = 3.0
TIME_DAYS = 40
MIN_TRADES = 30
ENTRIES = {"breakout": "פריצה", "pullback": "תיקון במגמה עולה", "leader": "מובילת שוק", "all": "שלושתם יחד"}
EXITS = {"target": "יעד קבוע, פי 2 מהסיכון", "trail": "סטופ שעולה עם המחיר", "trail_time": "סטופ עולה, ויציאה ממניה תקועה"}


def panel(bars, bench="SPY"):
    """bars: {סימול: {"d": תאריכים, "x": מערך ימים על 5}}. מיישר הכול ללוח המסחר של SPY."""
    cal = np.array(sorted(bars[bench]["d"]))
    names = sorted(t for t in bars if t != bench)
    out = {k: np.full((len(cal), len(names)), np.nan, np.float32) for k in "ohlcv"}
    pos = {d: i for i, d in enumerate(cal)}
    for j, t in enumerate(names):
        keep = [(pos[d], i) for i, d in enumerate(bars[t]["d"]) if d in pos]
        if keep:
            r, s = np.array(keep).T
            for n, k in enumerate("ohlcv"):
                out[k][r, j] = bars[t]["x"][s, n]
    c = pd.DataFrame(out["c"]).ffill(limit=5).to_numpy(np.float32)   # יום בלי מסחר: המחיר האחרון, נפח 0
    gap = np.isnan(out["c"]) & ~np.isnan(c)
    for k in "ohl":
        out[k][gap] = c[gap]
    out["v"][gap], out["c"] = 0, c
    order = np.argsort(bars[bench]["d"])
    return {"dates": cal.astype("U10"), "names": names, **out, "spy": np.asarray(bars[bench]["x"], float)[order, 3]}


def features(p, floor=0.0):
    """כל ערך בשורה t משתמש רק בנתונים עד הסגירה של t. אותן נוסחאות כמו ב-engine.metrics."""
    D = lambda a: pd.DataFrame(a, dtype=float)
    c, h, l, v = D(p["c"]), D(p["h"]), D(p["l"]), D(p["v"])
    roll = lambda x, n: x.rolling(n, min_periods=n)
    A = lambda x: x.to_numpy(np.float32)
    s20, s50, s200 = (A(roll(c, n).mean()) for n in (20, 50, 200))
    prev = c.shift()
    tr = np.fmax(np.fmax((h - l).to_numpy(), (h - prev).abs().to_numpy()), (l - prev).abs().to_numpy())
    atr = A(roll(D(tr), 14).mean())
    level = A(roll(h, E.LOOKBACK).max().shift())
    vol = A(v / roll(v, 20).mean().shift())
    ok = A(roll(c * v, 20).mean()) >= floor
    ok &= c.shift(WARMUP - 1).notna().to_numpy() & ~np.isnan(s200) & (atr > 0)
    rs = A(((c / c.shift(63) + c / c.shift(126) + c / c.shift(250)) / 3 - 1).where(ok).rank(axis=1, pct=True))
    low5, prevhi = A(roll(l, 5).min()), A(h.shift())
    c = p["c"]
    with np.errstate(invalid="ignore", divide="ignore"):
        trend = ok & (c > s50) & (c > s200) & (s50 > s200)
        ext = c / level - 1
        score = np.round(40 * rs + 10 * (c > s50) + 10 * (s50 > s200) + 5 * (c > s20) + 20 * np.minimum(vol / 2, 1)
                         + 15 * np.maximum(0, 1 - np.abs(ext) / 0.10))
        brk = trend & (c > level) & (vol >= E.VOL_MIN) & (ext <= E.MAX_EXT)
        pull = trend & (rs >= .70) & (c <= level) & ((low5 <= s20) | (low5 <= s50)) & (c > prevhi)
        lead = trend & (rs >= .90) & (c <= s50 * 1.10)
    spy = pd.Series(p["spy"])
    return {"atr": atr, "rs": rs, "score": score, "ok": ok, "breakout": brk, "pullback": pull, "leader": lead,
            "calm": (spy > spy.rolling(200).mean()).to_numpy()}


def simulate(p, f, sec, entry, exit_, regime, a, b, s, cost=COST):
    """אות בסגירה של t, ביצוע בפתיחה של t+1. סטופ ויעד באותו יום: מניחים שהסטופ קרה קודם."""
    O, H, L, C, atr = p["o"], p["h"], p["l"], p["c"], f["atr"]
    sig = f[entry] if entry != "all" else f["breakout"] | f["pullback"] | f["leader"]
    if entry == "breakout":
        sig, key = sig & (f["score"] >= s["min_score"]), f["score"] + f["rs"]
    else:
        key = f["rs"]
    cash, held, curve, trades, queue, late = 1.0, {}, [], [], [], []
    eq, invested = 1.0, 0.0

    def close(j, px, day):
        nonlocal cash
        x = held.pop(j)
        cash += x["n"] * px * (1 - cost)
        trades.append((px * (1 - cost) / (x["in"] * (1 + cost)) - 1, day - x["day"]))

    for t in range(a, b):
        for j in late:
            if j in held:
                px = float(O[t, j])
                close(j, held[j]["last"] if np.isnan(px) else px, t)
        for j, ref, stop, risk, n, want in queue:
            px = float(O[t, j])
            if np.isnan(px) or px <= stop or (exit_ == "target" and px >= ref + 2 * risk):
                continue
            n = min(n, max(cash, 0) / (px * (1 + cost)))
            if n * px < .002 * eq:
                continue
            cash -= n * px * (1 + cost)
            held[j] = {"n": n, "in": px, "stop": stop, "risk": risk, "goal": ref + 2 * risk, "top": px, "day": t}
        late, queue = [], []
        for j in list(held):
            x, o = held[j], float(O[t, j])
            if L[t, j] <= x["stop"]:
                close(j, min(o, x["stop"]), t)
            elif exit_ == "target" and H[t, j] >= x["goal"]:
                close(j, max(o, x["goal"]), t)
        stock = 0.0
        for j, x in held.items():
            c = float(C[t, j])
            if np.isnan(c):
                c = x.get("last", x["in"])
            x["last"] = c
            stock += x["n"] * c
            if exit_ != "target":
                x["top"] = max(x["top"], c)
                if atr[t, j] > 0:
                    x["stop"] = max(x["stop"], x["top"] - TRAIL_ATR * float(atr[t, j]))
                if exit_ == "trail_time" and t - x["day"] >= TIME_DAYS and c < x["in"] + x["risk"]:
                    late.append(j)
        eq = cash + stock
        curve.append(eq)
        invested += stock / eq
        if t + 1 >= b or (regime and not f["calm"][t]):
            continue
        cand = np.flatnonzero(sig[t])
        if not len(cand):
            continue
        by = {}
        for j, x in held.items():
            by[sec[j]] = by.get(sec[j], 0) + x["n"] * x["last"]
        for j in cand[np.argsort(-key[t, cand], kind="stable")]:
            j = int(j)
            if len(queue) == s["max_buys"]:
                break
            if j in held:
                continue
            c = float(C[t, j])
            risk = s["stop_atr"] * float(atr[t, j])
            room = eq * s["max_sector_pct"] / 100 - by.get(sec[j], 0)
            n = min(eq * s["risk_pct"] / 100 / risk, eq * s["max_position_pct"] / 100 / c, max(room, 0) / c)
            if risk >= c or n * c < .002 * eq:
                continue
            queue.append((j, c, c - risk, risk, n, n * c))
            by[sec[j]] = by.get(sec[j], 0) + n * c
    return np.array(curve), trades, invested / max(b - a, 1)


def stats(curve, trades=None, exposure=1.0):
    r = np.diff(np.concatenate([[1.0], curve])) / np.concatenate([[1.0], curve[:-1]])
    years = len(curve) / 252
    top = np.maximum.accumulate(np.concatenate([[1.0], curve]))[1:]
    out = {"cagr": float(curve[-1] ** (1 / years) - 1), "dd": float((1 - curve / top).max()),
           "sharpe": float(r.mean() / r.std() * 252 ** .5) if r.std() > 0 else 0.0, "exposure": float(exposure)}
    if trades is not None:
        x = np.array([t[0] for t in trades]) if trades else np.zeros(0)
        out.update(n=len(x), win=float((x > 0).mean()) if len(x) else 0.0,
                   avg_win=float(x[x > 0].mean()) if (x > 0).any() else 0.0,
                   avg_loss=float(x[x <= 0].mean()) if (x <= 0).any() else 0.0,
                   days=float(np.median([t[1] for t in trades])) if trades else 0.0)
    return out


def verdict(r, spy, equal):
    """שלושת התנאים על תקופת המבחן. ההשוואה להחזקה שווה מקזזת חלק מהיתרון של 'רק מי ששרד'."""
    why = []
    if r["n"] < MIN_TRADES:
        why.append(f"רק {r['n']} עסקאות, פחות מדי כדי לשפוט")
    if r["cagr"] <= spy["cagr"]:
        why.append("תשואה נמוכה מ-S&P 500")
    if r["sharpe"] <= spy["sharpe"]:
        why.append("תשואה ביחס לתנודות נמוכה מ-S&P 500")
    if r["sharpe"] <= equal["sharpe"]:
        why.append("תשואה ביחס לתנודות נמוכה מהחזקה שווה של אותן מניות")
    return why


def run(bars, sectors, s, say=lambda t: None):
    p = panel(bars)
    bars.clear()
    gc.collect()
    say("מחשב מדדים טכניים")
    f = features(p, s["min_turnover_usd"])
    sec = [sectors.get(t) or t for t in p["names"]]
    T, mid = len(p["dates"]), int(np.searchsorted(p["dates"], SPLIT))
    if mid < WARMUP + 252 or T - mid < 252:
        raise ValueError("אין מספיק שנות נתונים למבחן")
    spans = {"dev": (WARMUP, mid), "test": (mid, T)}
    bench = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = p["c"][1:] / p["c"][:-1] - 1
    for k, (a, b) in spans.items():
        was = np.where(f["ok"][a - 1:b - 1], ret[a - 1:b - 1], np.nan)
        bench[k] = {"spy": stats(p["spy"][a:b] / p["spy"][a - 1]),
                    "equal": stats(np.cumprod(1 + np.nan_to_num(np.nanmean(was, axis=1))))}
    del ret
    grid, i, total = [], 0, len(ENTRIES) * len(EXITS) * 2
    for e in ENTRIES:
        for x in EXITS:
            for g in (False, True):
                i += 1
                say(f"בודק שיטה {i} מתוך {total}")
                row = {"entry": e, "exit": x, "regime": g}
                for k, (a, b) in spans.items():
                    row[k] = stats(*simulate(p, f, sec, e, x, g, a, b, s))
                grid.append(row)
    picks = []
    for e in ENTRIES:
        r = dict(max((r for r in grid if r["entry"] == e), key=lambda r: r["dev"]["sharpe"]))
        r["why"] = verdict(r["test"], bench["test"]["spy"], bench["test"]["equal"])
        r["passed"] = not r["why"]
        r["double_cost"] = stats(*simulate(p, f, sec, e, r["exit"], r["regime"], mid, T, s, cost=2 * COST))["cagr"]
        picks.append(r)
    now = next(r for r in grid if (r["entry"], r["exit"], r["regime"]) == ("breakout", "target", False))
    return {"bench": bench, "grid": grid, "picks": picks, "now": now, "stocks": len(p["names"]),
            "dev": [str(p["dates"][i]) for i in (WARMUP, mid - 1)], "test": [str(p["dates"][i]) for i in (mid, -1)],
            "cost": COST, "trail": TRAIL_ATR, "time_days": TIME_DAYS}


def free_memory():
    """מחזיר לשרת את הזיכרון של המבחן, כדי שהסריקה הבאה לא תיתקע."""
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def load(api, tickers, cache, now, say):
    """מוריד פעם ביום ושומר. קובץ קודם נמחק כדי לא למלא את הדיסק."""
    day = now.date().isoformat()
    f = cache / f"history-{day}.npz"
    if f.exists():
        z = np.load(f)
        names, ends, d, x = z["names"], z["ends"], z["d"], z["x"]
        return {str(t): {"d": d[a:b], "x": x[a:b]} for t, a, b in zip(names, [0, *ends[:-1]], ends)}
    bars = api.history(tickers, START, now, lambda i, n: say(f"מוריד היסטוריה: {i} מתוך {n} ניירות"))
    for old in cache.glob("history-*"):
        old.unlink()
    tmp = cache / "history-tmp.npz"
    np.savez(tmp, names=np.array(list(bars)), ends=np.cumsum([len(b["d"]) for b in bars.values()]),
             d=np.concatenate([b["d"] for b in bars.values()]), x=np.concatenate([b["x"] for b in bars.values()]))
    tmp.replace(f)
    return bars
