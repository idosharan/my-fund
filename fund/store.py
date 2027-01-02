"""הגדרות, מסד נתונים והמוח (Professor X)."""
import json, os, re, sqlite3, threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("FUND_DATA", ROOT / "data"))

DEFAULTS = {
    "equity": 0.0, "cash": None, "currency": "ILS", "risk_pct": 1.0, "max_position_pct": 10.0,
    "max_sector_pct": 25.0, "stop_atr": 2.0, "min_score": 70, "max_buys": 5,
    "min_turnover_usd": 5_000_000, "min_turnover_ils": 2_000_000,
    "ai_max": 5,
    "run_times": ["10:15", "16:45"], "followup_minutes": 30,
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, at TEXT, kind TEXT, demo INT, report TEXT);
CREATE TABLE IF NOT EXISTS recs(id INTEGER PRIMARY KEY, run_id INT, at TEXT, ticker TEXT, market TEXT,
  signal TEXT, entry REAL, stop REAL, target REAL, qty INT, stl_choice TEXT, demo INT, body TEXT);
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY, at TEXT, ticker TEXT, kind TEXT, text TEXT, demo INT, sent INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS watch(id INTEGER PRIMARY KEY, ticker TEXT UNIQUE, market TEXT, above REAL, below REAL,
  level REAL, atr REAL, prev_close REAL, last REAL, last_at TEXT, source TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS holdings(id INTEGER PRIMARY KEY, ticker TEXT UNIQUE, market TEXT, qty REAL, cost REAL,
  stop REAL, bought TEXT);
CREATE TABLE IF NOT EXISTS ai_research(at TEXT, ticker TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS equity_log(at TEXT, demo INT, equity REAL);
"""


# label שם לתצוגה, keep לא למכור, lev מינוף, stl_* הפקודה שכבר נמצאת בבנק, last מחיר שהוזן ידנית
HOLDING_EXTRA = {"label": "TEXT", "keep": "INT DEFAULT 0", "lev": "REAL DEFAULT 1", "stl_limit": "REAL", "stl_qty": "REAL",
                 "stl_until": "TEXT", "last": "REAL", "last_at": "TEXT"}


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, folder=None):
        self.dir = Path(folder or DATA)
        (self.dir / "brain" / "tickers").mkdir(parents=True, exist_ok=True)
        (self.dir / "cache").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.dir / "fund.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        have = {r["name"] for r in self.db.execute("PRAGMA table_info(holdings)")}
        for k, t in HOLDING_EXTRA.items():  # עמודות שנוספו אחרי שכבר היו אחזקות שמורות
            if k not in have:
                self.db.execute(f"ALTER TABLE holdings ADD COLUMN {k} {t}")
        self.db.commit()

    def q(self, sql, *a):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, a).fetchall()]

    def x(self, sql, *a):
        with self.lock:
            cur = self.db.execute(sql, a)
            self.db.commit()
            return cur.lastrowid

    # --- הגדרות
    def settings(self):
        f = self.dir / "settings.json"
        s = dict(DEFAULTS)
        if f.exists():
            s.update(json.loads(f.read_text("utf-8")))
        return s

    def save_settings(self, new):
        s = self.settings()
        s.update({k: v for k, v in new.items() if k in DEFAULTS})
        (self.dir / "settings.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), "utf-8")
        self.brain_profile(s)

    # --- התראות: אותה פריצה לא נשלחת פעמיים בתוך 14 יום, אלא אם הסוג השתנה
    def alert(self, ticker, kind, text, demo, days=14):
        with self.lock:
            dup = self.q("SELECT 1 FROM alerts WHERE ticker=? AND kind=? AND demo=? AND at>datetime('now',?)",
                         ticker, kind, int(demo), f"-{days} days")
            if dup:
                return None
            return self.x("INSERT INTO alerts(at,ticker,kind,text,demo) VALUES(datetime('now'),?,?,?,?)",
                          ticker, kind, text, int(demo))

    # --- המוח: קובצי Markdown שנפתחים ב-Obsidian
    def brain_profile(self, s):
        (self.dir / "brain" / "פרופיל השקעה.md").write_text(
            "# פרופיל השקעה\n\n- סגנון: סווינג לצד ליבה לטווח ארוך, לונג בלבד\n"
            f"- סיכון לעסקה: {s['risk_pct']}%\n- מניה בודדת: עד {s['max_position_pct']}%\n"
            f"- סקטור: עד {s['max_sector_pct']}%\n- סטופ: {s['stop_atr']} ATR\n", "utf-8")

    def brain_note(self, item, demo):
        if demo:
            return  # נתוני דמה לא נכנסים למוח
        name = re.sub(r"[^\w.\-]", "_", item["ticker"])
        f = self.dir / "brain" / "tickers" / f"{name}.md"
        if not f.exists():
            f.write_text(f"# {item['ticker']}\n\n{item.get('name') or ''}\n\nסקטור: [[{item.get('sector') or 'לא ידוע'}]]\n", "utf-8")
        why = item.get("missing") or item.get("reason") or "עברה את כל התנאים הטכניים"
        with f.open("a", encoding="utf-8") as h:
            h.write(f"\n## {item['as_of']}\n- סימון: {item['signal']}, ציון טכני {item['score']}\n"
                    f"- מחיר {item['price']}, רמה {item['level']}, סטופ {item['stop']}\n"
                    f"- סיבה: {why}\n- מקור: {item['source']}\n")
            if (ai := item.get("ai")):
                h.write(f"- הצוות האדום: {ai['verdict']}, עמידות {ai['strength']}/10\n- בעד: {ai['bull']}\n- נגד: {ai['bear']}\n"
                        "- מקורות (מחקר AI, לא מאומת ידנית): " + ", ".join(x["url"] for x in ai["sources"]) + "\n")
            else:
                h.write("- לא נחקר פונדמנטלית\n")

    def brain_trade(self, text):
        with (self.dir / "brain" / "יומן מסחר.md").open("a", encoding="utf-8") as h:
            h.write(f"- {now_iso()} {text}\n")
