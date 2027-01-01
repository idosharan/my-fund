import io, sys, zipfile
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as A
from fund.store import Store
PW, H = "correct-horse-battery", {"Origin": "https://my.onrender.com"}
B = "https://my.onrender.com"

@pytest.fixture
def cl(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", PW); monkeypatch.setenv("RENDER_EXTERNAL_HOSTNAME", "my.onrender.com")
    st = Store(tmp_path); return A.create(st, True, True), st

def test_refuses_to_start_without_password(tmp_path, monkeypatch):
    for pw in ("", "short"):
        monkeypatch.setenv("APP_PASSWORD", pw)
        with pytest.raises(SystemExit): A.create(Store(tmp_path), True, True)

def test_everything_is_behind_login(cl):
    a, st = cl; c = a.test_client()
    open_ = {"login", "manifest", "static", "healthz"}
    for r in a.url_map.iter_rules():
        if r.endpoint in open_: continue
        url = r.rule.replace("<int:rid>", "1").replace("<int:i>", "1").replace("<table>", "watch")
        for m in r.methods & {"GET", "POST"}:
            x = c.open(url, method=m, base_url=B, headers=H); assert x.status_code == 302 and x.location == "/login", (url, m)
    assert c.get("/healthz", base_url="http://10.0.0.5").data == b"ok" and c.get("/manifest.json", base_url=B).status_code == 200

def test_login_cookie_logout_and_backup(cl):
    a, st = cl; c = a.test_client()
    assert c.post("/login", data={"password": "x"}, base_url=B, headers=H).status_code == 401
    assert c.post("/login", data={"password": PW}, base_url=B, headers={"Origin": "https://evil.com"}).status_code == 403
    r = c.post("/login", data={"password": PW}, base_url=B, headers=H); ck = r.headers["Set-Cookie"]
    assert all(x in ck for x in ("Secure", "HttpOnly", "SameSite=Lax"))
    st.save_settings({"equity": 5.0}); p = c.get("/", base_url=B); assert p.status_code == 200 and p.headers["Cache-Control"] == "no-store"
    z = zipfile.ZipFile(io.BytesIO(c.get("/backup", base_url=B).data)); assert "fund.db" in z.namelist() and not any("key" in n or "env" in n for n in z.namelist())
    assert c.get("/", base_url="https://evil.com").status_code == 403
    c.post("/logout", base_url=B, headers=H); assert c.get("/", base_url=B).status_code == 302

def test_lockout(cl):
    c = cl[0].test_client()
    for _ in range(10): c.post("/login", data={"password": "x"}, base_url=B, headers=H)
    assert c.post("/login", data={"password": PW}, base_url=B, headers=H).status_code == 429

def test_session_survives_restart_but_not_password_change(tmp_path, monkeypatch):
    s = Store(tmp_path); assert A.session_key(s, "a") == A.session_key(s, "a") != A.session_key(s, "b")
