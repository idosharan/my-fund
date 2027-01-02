"""The Flash (סינון), Spider-Man (פריצות), Captain America (סיכון ו-STL). קוד בלבד, בלי AI."""
import math
import numpy as np
import pandas as pd

LOOKBACK = 55
VOL_MIN = 1.5
MAX_EXT = 0.05
NEAR = 0.03


def metrics(h):
    """h: ימי מסחר שהסתיימו, עמודות open high low close volume, אינדקס תאריך עולה."""
    h = h.dropna(subset=["high", "low", "close"])
    if len(h) < 210:
        return None
    c, hi, lo, v = h.close, h.high, h.low, h.volume.fillna(0)
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    ret = lambda n: float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else None
    return {
        "date": h.index[-1], "close": float(c.iloc[-1]),
        "prior_level": float(hi.iloc[-LOOKBACK - 1:-1].max()),   # לבדיקת הסגירה האחרונה
        "level": float(hi.iloc[-LOOKBACK:].max()),               # לבדיקת מחיר של היום
        "sma50": float(c.iloc[-50:].mean()), "sma200": float(c.iloc[-200:].mean()),
        "sma20": float(c.iloc[-20:].mean()), "atr": float(tr.iloc[-14:].mean()),
        "avg_vol": float(v.iloc[-21:-1].mean()), "last_vol": float(v.iloc[-1]),
        "turnover": float((c * v).iloc[-20:].mean()), "top": float(c.iloc[-63:].max()),
        "r3": ret(63), "r6": ret(126), "r12": ret(250),
    }


def breakout(m, live=None, rel_vol=None):
    """מחזיר kind: confirmed / initial / unverified / near / extended / none, ומה חסר."""
    close_vol = m["last_vol"] / m["avg_vol"] if m["avg_vol"] > 0 else None
    was_confirmed = m["close"] > m["prior_level"] and close_vol is not None and close_vol >= VOL_MIN
    price = live if live else m["close"]
    if was_confirmed and price > m["prior_level"]:
        level, vol, kind = m["prior_level"], close_vol, "confirmed"
    elif live:
        level, vol = m["level"], rel_vol
        if price > level:
            kind = "unverified" if vol is None else ("initial" if vol >= VOL_MIN else "weak")
        else:
            kind = "near" if price >= level * (1 - NEAR) else "none"
    else:
        level, vol = (m["prior_level"], close_vol) if m["close"] > m["prior_level"] else (m["level"], close_vol)
        kind = "weak" if price > level else ("near" if price >= level * (1 - NEAR) else "none")

    missing = []
    if price <= level:
        missing.append(f"מחיר מעל {fmt(level)}")
    if kind == "unverified":
        missing.append("אימות נפח")
    if kind == "weak":
        missing.append(f"נפח של פי {VOL_MIN} מהרגיל (כרגע פי {vol:.1f})" if vol is not None else "אימות נפח")
    trend = price > m["sma50"] and price > m["sma200"] and m["sma50"] > m["sma200"]
    if not trend:
        missing.append("מגמה עולה מעל ממוצע 50 ו-200")
    ext = price / level - 1
    if ext > MAX_EXT:
        missing.append(f"המחיר כבר {ext:.0%} מעל הרמה, מתוח מדי")
        kind = "extended"
    elif not trend and kind in ("confirmed", "initial", "unverified"):
        kind = "no_trend"
    return {"kind": kind, "price": price, "level": level, "rel_vol": vol, "missing": missing}


def technical_score(m, b, rs_pct):
    """0 עד 100: חוזק יחסי 40, מגמה 25, נפח 20, קרבה לרמה 15."""
    p = b["price"]
    trend = 10 * (p > m["sma50"]) + 10 * (m["sma50"] > m["sma200"]) + 5 * (p > m["sma20"])
    vol = 0 if b["rel_vol"] is None else 20 * min(b["rel_vol"] / 2, 1)
    dist = abs(p / b["level"] - 1)
    return round(40 * rs_pct + trend + vol + 15 * max(0, 1 - dist / 0.10))


def rs_ranks(ms, bench):
    """אחוזון חוזק יחסי מול המדד ל-3, 6 ו-12 חודשים."""
    rows = {}
    for t, m in ms.items():
        d = [m[k] - bench[k] for k in ("r3", "r6", "r12") if m.get(k) is not None and bench and bench.get(k) is not None]
        rows[t] = float(np.mean(d)) if d else np.nan
    return pd.Series(rows, dtype=float).rank(pct=True).fillna(0).to_dict()


def fmt(x):
    return "אין נתון" if x is None else f"{x:,.2f}"


def tick(x, market, down=True):
    step = 1.0 if market == "TA" and x >= 100 else (0.1 if market == "TA" else 0.01)
    return round((math.floor if down else math.ceil)(round(x / step, 6)) * step, 4)


def size_and_stl(ticker, market, price, atr, s, fx, ctx):
    """ctx: drawdown, held_value, sector_value (במטבע התיק), earnings_days, earnings_known.
    מחיר בתל אביב באגורות. fx: כמה יחידות ממטבע התיק שווה יחידת מחיר אחת."""
    stop = tick(price - s["stop_atr"] * atr, market)
    risk = price - stop
    target = tick(price + 2 * risk, market, down=False)
    out = {"stop": stop, "target": target, "qty": 0, "veto": None, "notes": [], "stl": None}
    if stop <= 0 or risk <= 0:
        out["veto"] = "אי אפשר לחשב סטופ תקין"
        return out
    d = ctx.get("earnings_days")
    if d is not None and d <= 3:
        out["veto"] = f"דוח צפוי בעוד {d} ימי מסחר"
    elif not ctx.get("earnings_known"):
        out["notes"].append("תאריך הדוח הבא לא נבדק, בדוק לפני קנייה")
    dd = ctx.get("drawdown", 0)
    factor = 1.0
    if dd >= 0.075:
        out["veto"] = f"התיק ירד {dd:.1%} מהשיא, קניות נעצרות עד לבדיקה"
    elif dd >= 0.05:
        factor = 0.5
        out["notes"].append(f"התיק ירד {dd:.1%} מהשיא, הכמות נחתכה בחצי")
    eq = s["equity"]
    if eq > 0 and fx:
        by_risk = eq * s["risk_pct"] / 100 * factor / (risk * fx)
        room = eq * s["max_position_pct"] / 100 - ctx.get("held_value", 0)
        caps = [by_risk, max(room, 0) / (price * fx)]
        if ctx.get("sector_known"):
            caps.append(max(eq * s["max_sector_pct"] / 100 - ctx.get("sector_value", 0), 0) / (price * fx))
        if ctx.get("cash_cap") is not None:
            caps.append(ctx["cash_cap"] / (price * fx))
        else:
            out["notes"].append("הסקטור לא ידוע, מגבלת הסקטור לא נבדקה")
        out["qty"] = int(min(caps))
        if out["qty"] < 1 and not out["veto"]:
            out["veto"] = "מגבלות הסיכון והכסף הפנוי לא משאירים מקום אפילו ליחידה אחת"
        out["cost"] = round(out["qty"] * price * fx, 2)
        out["max_loss"] = round(out["qty"] * risk * fx, 2)
    elif eq > 0:
        out["notes"].append("אין שער דולר עדכני, הכמות לא חושבה")
    else:
        out["notes"].append("הזן שווי תיק בהגדרות כדי לקבל כמות")
    out["stl"] = stl_order(ticker, market, out["qty"], stop)
    return out


def stl_order(ticker, market, qty, trigger, limit=None, until=None):
    unit = "אגורות" if market == "TA" else "$"
    he = f"{qty:g}" if qty else "מספר ה"
    n = f"{qty:g}" if qty else "[QTY]"
    return {"side": "SELL", "type": "STOP", "ticker": ticker, "qty": qty, "trigger": trigger, "tif": "GTC", "unit": unit,
            "text": f"SELL {n} {ticker} STOP {trigger:g}" + (f" LIMIT {limit:g}" if limit else "") + (f" UNTIL {until}" if until else " GTC"),
            "explain": f"מכירה של {he + ' ' if qty else he}יחידות {ticker} אם המחיר יורד ל-{trigger:,.2f} {unit} או פחות" + (f", במחיר {limit:,.2f} ומעלה" if limit else "") + (f", בתוקף עד {until}" if until else ", בתוקף עד ביטול")}


TRAIL_ATR = 5.0
CRASH = 0.10


def trailing_stop(m, market, hold, price):
    """סטופ עולה לאחזקה: 5 ATR מתחת לסגירה הגבוהה ב-63 ימי מסחר. אף פעם לא מתחת לסטופ שכבר נקבע. None אם אין מה להעלות."""
    new = tick(m["top"] - TRAIL_ATR * m["atr"], market)
    return new if 0 < new < price and new > (hold.get("stop") or 0) * 1.005 else None


def order_notes(hold, today, price=None):
    """מה חסר בפקודה שכבר נמצאת בבנק. today: date."""
    from datetime import date
    out = []
    if hold.get("stl_until"):
        days = (date.fromisoformat(hold["stl_until"]) - today).days
        if days < 0:
            out.append("פקודת ה-STL פגה. צריך להזין אותה מחדש בבנק")
        elif days <= 3:
            out.append(f"פקודת ה-STL פגה {'היום' if days == 0 else 'מחר' if days == 1 else f'בעוד {days} ימים'}. חדש אותה בבנק")
    if hold.get("stop") and hold.get("stl_qty") and hold["stl_qty"] < hold["qty"]:
        out.append(f"הפקודה מכסה {hold['stl_qty']:g} מתוך {hold['qty']:g} יחידות")
    if hold.get("stl_limit") and price and price < hold["stl_limit"]:
        out.append("המחיר כבר מתחת למחיר המימוש, ולכן ייתכן שהפקודה לא בוצעה")
    return out


def exposure(rows):
    """rows: [{value, lev}]. כמה שקלים בשוק עומדים מאחורי כל שקל בניירות, ומה קורה בירידה של 10% ביום אחד."""
    total = sum(r["value"] for r in rows)
    if total <= 0:
        return None
    gross = sum(r["value"] * (r["lev"] or 1) for r in rows)
    lev = sum(r["value"] for r in rows if (r["lev"] or 1) > 1)
    return {"total": total, "ratio": gross / total, "lev_share": lev / total, "crash": gross * CRASH, "crash_pct": gross * CRASH / total}


def holding_action(m, b, hold, weight, s):
    """אחזקה שסומנה 'לא למכור' לא מקבלת המלצת מכירה. הסיכון עדיין מוצג."""
    a, why, change = portfolio_action(m, b, hold, weight, s)
    if hold.get("keep") and a in ("למכור", "לצמצם"):
        return "לא למכור", f"לפי בקשתך. לידיעה: {why}", change
    return a, why, change


def portfolio_action(m, b, hold, weight, s):
    """הכלל הטכני לכל אחזקה. מחזיר פעולה, סיבה, ומה ישנה אותה."""
    p = b["price"]
    gain = p / hold["cost"] - 1 if hold.get("cost") else None
    if hold.get("stop") and p <= hold["stop"]:
        return "למכור", f"המחיר ירד אל הסטופ שלך ({fmt(hold['stop'])})", "חזרה מעל הסטופ לא מבטלת את האות"
    if p < m["sma200"] and m["sma50"] < m["sma200"]:
        return "למכור", "מגמת ירידה: מתחת לממוצע 200, וממוצע 50 מתחתיו", f"סגירה מעל {fmt(m['sma200'])}"
    if weight is not None and weight > s["max_position_pct"] / 100:
        return "לצמצם", f"{weight:.0%} מהתיק, מעל התקרה של {s['max_position_pct']:g}%", "ירידה מתחת לתקרה"
    if p < m["sma50"] and p < m["sma200"]:
        return "לצמצם", "המחיר מתחת לממוצע 50 ו-200", f"סגירה מעל {fmt(m['sma50'])}"
    if b["kind"] in ("confirmed", "initial") and gain is not None and gain > 0:
        return "לחזק", "פריצה בנפח גבוה באחזקה שכבר ברווח", f"ירידה מתחת ל-{fmt(b['level'])}"
    return "להחזיק", "המגמה לא נשברה ואין אות חדש", f"סגירה מתחת ל-{fmt(m['sma50'])}"
