"""טווח בינוני, שבועות עד חודשים. חמש שיטות, שתי דרכי מכירה, עם ובלי סינון שוק: 20 צירופים שנקבעו לפני ההרצה.
הבחירה: היתרון מול החזקה שווה של אותן מניות, בתקופה החלשה מבין 2017-2019 ו-2020-2022. כך מנצחת שיטה עקבית ולא שנה אחת טובה.
תיק הדמה: אותו קוד בדיוק, על ימים שבאו אחרי שהשיטה הוקפאה."""
import numpy as np
import pandas as pd
from . import backtest as B
from . import engine as E

STOP_ATR = 3.0
SLIDE_ATR = 5.0
TOP_SECTORS = 4
MID = "2020-01-01"
ENTRIES = {"power": "פריצה בנפח, במניה חזקה מסקטור מוביל", "high": "שיא שנתי, במניה חזקה מסקטור מוביל",
           "momentum": "המניות החזקות ביותר בחצי שנה עד שנה", "smooth": "חזקות שעולות ביציבות, בלי תנודות חדות",
           "sectors": "המניות המובילות בסקטורים המובילים"}
EXITS = {"weak": "מוכרים כשהמגמה נשברת או שהמניה נחלשת מול השוק", "slide": "סטופ רחב שעולה עם המחיר"}


def features(p, sec, floor=0.0):
    """שורה t משתמשת רק בנתונים עד הסגירה של t. החודש האחרון לא נספר בחוזק, כמקובל במדידת מומנטום."""
    D = lambda a: pd.DataFrame(a, dtype=float)
    A = lambda x: x.to_numpy(np.float32)
    c, h, l, v = D(p["c"]), D(p["h"]), D(p["l"]), D(p["v"])
    mean = lambda x, n: A(x.rolling(n, min_periods=n).mean())
    prev = c.shift()
    tr = np.fmax(np.fmax((h - l).to_numpy(), (h - prev).abs().to_numpy()), (l - prev).abs().to_numpy())
    atr = mean(D(tr), 14)
    level = A(h.rolling(E.LOOKBACK).max().shift())
    vol = A(v / v.rolling(20).mean().shift())
    del tr, h, l
    s50, s100, s200 = mean(c, 50), mean(c, 100), mean(c, 200)
    ok = (mean(c * v, 20) >= floor) & c.shift(251).notna().to_numpy() & ~np.isnan(s200) & (atr > 0)
    mom = ((c.shift(21) / c.shift(126) + c.shift(21) / c.shift(251)) / 2 - 1).where(ok)
    rank = lambda x: A(x.rank(axis=1, pct=True))
    rs = rank(mom)
    calmness = rank(mom / np.log(c / prev).rolling(126, min_periods=100).std())
    r6 = (c / c.shift(126) - 1).where(ok)
    spy = pd.Series(p["spy"], dtype=float)
    beats = r6.gt(spy / spy.shift(126) - 1, axis=0).to_numpy()
    group = r6.T.groupby(np.array(sec, dtype=object))
    by_sector = group.mean().T.where(group.count().T >= 3)      # סקטור לא ידוע או זעיר לא יכול להוביל
    order = by_sector.rank(axis=1, ascending=False, method="first")
    strong = (order <= TOP_SECTORS)[list(sec)].to_numpy()
    year = A(c.rolling(252, min_periods=252).max())
    del prev, mom, r6, v
    day = pd.to_datetime(pd.Series(p["dates"]))
    week = day.dt.strftime("%G%V")
    monday = (week != week.shift()).to_numpy()[:, None]     # יום המסחר הראשון בשבוע, ידוע באותו יום
    c = p["c"]
    with np.errstate(invalid="ignore", divide="ignore"):
        trend = ok & (c > s50) & (c > s200) & (s50 > s200)
        near = c <= s50 * 1.15
        sig = {"power": trend & strong & (rs >= .70) & (c > level) & (vol >= E.VOL_MIN) & (c / level - 1 <= E.MAX_EXT),
               "high": trend & strong & (rs >= .80) & (c >= year) & near,
               "momentum": trend & beats & (rs >= .90) & near & monday,
               "smooth": trend & beats & (calmness >= .90) & near & monday,
               "sectors": trend & beats & strong & (rs >= .80) & near & monday}
        weak = monday & ((c < s100) | (rs < .50))
        weak_now = (c < s100) | (rs < .50)
    return {"sig": sig, "rs": rs, "calmness": calmness, "atr": atr, "weak": weak, "weak_now": weak_now, "strong": strong, "ok": ok,
            "calm": (spy > spy.rolling(200).mean()).to_numpy()}


def rules(f, entry, exit_, regime, stop=STOP_ATR, slide=SLIDE_ATR):
    return {"sig": f["sig"][entry], "key": f["calmness"] if entry == "smooth" else f["rs"], "atr": f["atr"],
            "calm": f["calm"] if regime else None, "stop_atr": stop, "trail": slide if exit_ == "slide" else None,
            "target": False, "stuck": None, "weak": f["weak"] if exit_ == "weak" else None}


def equal_curve(p, ok, a, b):
    """החזקה שווה של כל המניות הכשירות, בלי עלויות."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = p["c"][a:b] / p["c"][a - 1:b - 1] - 1
    r = np.where(ok[a - 1:b - 1] & ~np.isnan(r), r, 0)
    n = np.maximum(ok[a - 1:b - 1].sum(axis=1), 1)
    return np.cumprod(1 + r.sum(axis=1) / n)


def yearly(dates, curve):
    """תשואה לכל שנה קלנדרית. curve מתחיל מ-1 לפני היום הראשון."""
    out, last = {}, 1.0
    y = np.array([d[:4] for d in dates])
    for k in sorted(set(y)):
        end = curve[np.flatnonzero(y == k)[-1]]
        out[k], last = float(end / last - 1), end
    return out


def choose(grid):
    """קודם השיטה שארבעת הצירופים שלה חזקים בממוצע, ואז הצירוף הטוב שלה. רק לפי 2017-2022.
    הכלל הראשון בחר את הצירוף הבודד הטוב ביותר. הוא הוחלף ב-2.1.2027, אחרי שראינו שהצירוף ההוא קרס מ-2023."""
    family = {e: float(np.mean([r["edge"] for r in grid if r["entry"] == e])) for e in ENTRIES}
    top = max(family, key=family.get)
    return dict(max((r for r in grid if r["entry"] == top), key=lambda r: r["edge"])), dict(max(grid, key=lambda r: r["edge"])), family


def research(p, sec, s, test, bench, say):
    say("טווח בינוני: מחשב חוזק וסקטורים")
    f = features(p, sec, s["min_turnover_usd"])
    mid = int(np.searchsorted(p["dates"], MID))
    halves = [(B.WARMUP, mid), (mid, test[0])]
    base = [B.stats(equal_curve(p, f["ok"], *w))["sharpe"] for w in halves]
    grid = []
    for e in ENTRIES:
        say(f"טווח בינוני: {ENTRIES[e]}")
        for x in EXITS:
            for g in (False, True):
                r = rules(f, e, x, g)
                h = [B.stats(*B.trade(p, sec, r, *w, s)) for w in halves]
                grid.append({"entry": e, "exit": x, "regime": g, "halves": h, "edge": min(q["sharpe"] - z for q, z in zip(h, base)),
                             "test": B.stats(*B.trade(p, sec, r, *test, s))})
    best, first, family = choose(grid)
    best["why"] = B.verdict(best["test"], bench["spy"], bench["equal"])
    best["passed"] = not best["why"]
    args = best["entry"], best["exit"], best["regime"]
    best["double_cost"] = B.stats(*B.trade(p, sec, rules(f, *args), *test, s, 2 * B.COST))["cagr"]
    near = [B.stats(*B.trade(p, sec, rules(f, *args, stop=a, slide=b), *test, s))["cagr"] for a, b in ((2.5, 4), (2.5, 6), (3.5, 4), (3.5, 6))]
    best["range"] = [min(near), max(near)]
    a, b = B.WARMUP, len(p["dates"])
    mine = B.trade(p, sec, rules(f, *args), a, b, s)[0]
    days = p["dates"][a:b]
    rows = [yearly(days, c) for c in (mine, p["spy"][a:b] / p["spy"][a - 1], equal_curve(p, f["ok"], a, b))]
    best["years"] = [[y, *(r[y] for r in rows)] for y in rows[0]]
    return {"grid": grid, "best": best, "first": first, "family": family, "base": base, "stop": STOP_ATR, "slide": SLIDE_ATR}


# ---------- תיק הדמה והמועמדות להיום
def paper(bars, conf):
    """conf: {freeze, method, settings, sectors}. הכול מחושב מחדש מנתוני המחיר, עם כללים שלא השתנו מאז ההקפאה."""
    p = B.panel(bars)
    s, sectors = conf["settings"], conf["sectors"]
    sec = [sectors.get(t) or t for t in p["names"]]
    b = len(p["dates"])
    a = int(np.searchsorted(p["dates"], conf["freeze"], side="right")) - 1     # הסגירה האחרונה לפני ההתחלה
    if a < 252:
        raise ValueError("אין מספיק נתונים לתיק הדמה")
    f, old, m = features(p, sec, s["min_turnover_usd"]), B.features(p, s["min_turnover_usd"]), conf["method"]
    r = rules(f, m["entry"], m["exit"], m["regime"])
    runs = {"medium": r, "today": B.rules(old, "breakout", "target", False, s), "mix": B.rules(old, "all", "trail", False, s)}
    if (q := conf.get("first")):
        runs["first"] = rules(f, q["entry"], q["exit"], q["regime"])
    out, state = {}, {}
    for k, q in runs.items():
        st = {}
        curve, trades, _ = B.trade(p, sec, q, a, b, s, state=st)
        out[k] = {"gain": float(curve[-1] - 1), "dd": float((1 - curve / np.maximum.accumulate(curve)).max()), "n": len(trades),
                  "win": float(np.mean([t[0] > 0 for t in trades])) if trades else None, "open": len(st["held"])}
        state[k] = st
    for k, curve in (("spy", p["spy"][a:b] / p["spy"][a]), ("equal", np.concatenate([[1.0], equal_curve(p, f["ok"], a + 1, b)]) if b > a + 1 else np.ones(1))):
        out[k] = {"gain": float(curve[-1] - 1), "dd": float((1 - curve / np.maximum.accumulate(curve)).max())}
    t, st, names = b - 1, state["medium"], p["names"]
    # המועמדות לא תלויות במה שכבר מוחזק בתיק הדמה. בשיטות שבועיות מציגים את הרשימה מיום ההחלטה האחרון.
    day = t
    while day > t - 5 and not r["sig"][day].any():
        day -= 1
    calm = r["calm"] is None or bool(r["calm"][t])
    good = [j for j in np.flatnonzero(r["sig"][day]) if not f["weak_now"][t, j]] if calm else []
    good = sorted(good, key=lambda j: -r["key"][day, j])[:10]
    info = lambda j: {"ticker": names[j], "sector": sectors.get(names[j]), "price": float(p["c"][t, j]), "atr": float(f["atr"][t, j]),
                      "rs": float(f["rs"][t, j]), "signal_day": str(p["dates"][day])}
    return {"asof": str(p["dates"][t]), "days": b - 1 - a, "results": out, "calm": calm, "candidates": [info(int(j)) for j in good],
            "held": [{"ticker": names[j], "in": x["in"], "price": x.get("last", x["in"]), "stop": x["stop"], "since": str(p["dates"][x["day"]]),
                      "selling": j in st["late"]} for j, x in st["held"].items()],
            "buying": [names[q[0]] for q in st["queue"]],
            "state": {n: {"price": float(p["c"][t, j]), "weak": bool(f["weak_now"][t, j]), "rs": None if np.isnan(f["rs"][t, j]) else float(f["rs"][t, j])}
                      for j, n in enumerate(names) if not np.isnan(p["c"][t, j])}}
