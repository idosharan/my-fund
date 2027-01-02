"""המחקר והצוות האדום רצים על מנוי Claude, בלי API בתשלום.
האפליקציה כותבת queue.json לענף research בריפו. הריפו ציבורי. משימה מתוזמנת ב-Claude חוקרת, תוקפת וכותבת results.json.
לתור נכנסים רק נתוני שוק. שווי התיק, הכמויות והאחזקות לא יוצאים מהשרת."""
import base64, json, os, re
import requests
from .providers import SourceError

BRANCH = "research"
VERDICTS = {"pass": "קנייה, עברה מחקר", "conditional": "קנייה בתנאי", "fail": "נפסלה במחקר"}
FIELDS = ("ticker", "market", "name", "sector", "price", "unit", "level", "kind_he", "rel_vol", "score", "stop", "missing", "as_of", "source")


class Mailbox:
    def __init__(self, repo, token):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise SourceError("GITHUB_REPO צריך להיראות כך: שם-משתמש/my-fund")
        self.u = f"https://api.github.com/repos/{repo}"
        self.h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "ObiWanFund"}

    def _req(self, method, path, allow=(200, 201), **k):
        try:
            r = requests.request(method, self.u + path, headers=self.h, timeout=30, **k)
        except requests.RequestException as e:
            raise SourceError(f"אין תקשורת עם GitHub ({type(e).__name__})") from None
        if r.status_code not in allow:
            why = {401: "הטוקן נדחה או פג", 403: "לטוקן אין הרשאת Contents: Read and write", 404: "הריפו לא נמצא או שלטוקן אין גישה אליו"}
            raise SourceError(f"GitHub: {why.get(r.status_code, 'שגיאה')} (קוד {r.status_code})")
        return r

    def ensure_branch(self):
        if self._req("GET", f"/git/ref/heads/{BRANCH}", (200, 404)).status_code == 404:
            sha = self._req("GET", "/git/ref/heads/main").json()["object"]["sha"]
            self._req("POST", "/git/refs", json={"ref": f"refs/heads/{BRANCH}", "sha": sha})

    def read(self, name):
        r = self._req("GET", f"/contents/{name}", (200, 404), params={"ref": BRANCH})
        if r.status_code == 404:
            return None, None
        j = r.json()
        try:
            return json.loads(base64.b64decode(j["content"])), j["sha"]
        except (ValueError, KeyError):
            raise SourceError(f"הקובץ {name} לא תקין") from None

    def write(self, name, obj):
        self.ensure_branch()
        sha = self._req("GET", f"/contents/{name}", (200, 404), params={"ref": BRANCH}).json().get("sha")
        body = {"message": f"update {name}", "branch": BRANCH,
                "content": base64.b64encode(json.dumps(obj, ensure_ascii=False, indent=1).encode()).decode()}
        if sha:
            body["sha"] = sha
        self._req("PUT", f"/contents/{name}", json=body)


def default_repo():
    """ב-Railway שם הריפו כבר ידוע, ולכן מספיק להזין את הטוקן."""
    o, n = (os.environ.get(k, "").strip() for k in ("RAILWAY_GIT_REPO_OWNER", "RAILWAY_GIT_REPO_NAME"))
    if o and n and not os.environ.get("GITHUB_REPO", "").strip():
        os.environ["GITHUB_REPO"] = f"{o}/{n}"


def from_env():
    repo, tok = (os.environ.get(k, "").strip() for k in ("GITHUB_REPO", "GITHUB_TOKEN"))
    return Mailbox(repo, tok) if repo and tok else None


def clean(x):
    """בודק תוצאה של נייר אחד. תוצאה בלי מקורות או במבנה שגוי נזרקת, ולא נחשבת כמעבר."""
    try:
        src = [{"url": s["url"], "title": str(s.get("title") or s["url"])[:200]} for s in x["sources"]
               if isinstance(s.get("url"), str) and s["url"].startswith("https://")][:10]
        if x["verdict"] not in VERDICTS or not src:
            return None
        txt = {k: str(x[k]).strip()[:n] for k, n in (("bull", 400), ("bear", 400), ("check", 400), ("text", 6000))}
        if not all(txt.values()):
            return None
        return {"verdict": x["verdict"], "strength": min(max(int(x["strength"]), 0), 10), "sources": src, **txt}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def apply(rep, found):
    """משבץ מחקר בדוח. המחיר, הסטופ והכמות לא משתנים. נפסלה: יוצאת מרשימת הקניות."""
    hit = []
    for i in list(rep["buys"]) + rep["watch"]:
        a = found.get(i["ticker"])
        if not a or i.get("ai"):
            continue
        i["ai"] = a
        hit.append(i)
        if i in rep["buys"]:
            i["signal"] = VERDICTS[a["verdict"]]
            if a["verdict"] == "fail":
                rep["buys"].remove(i)
                i["reason"] = f"הצוות האדום: {a['bear']}"
                rep["rejected"].append(i)
    return hit
