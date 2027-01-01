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

def test_railway_settings(tmp_path, monkeypatch):
    for k in ("FUND_DATA", "CLOUD", "RENDER", "RENDER_EXTERNAL_HOSTNAME"): monkeypatch.delenv(k, raising=False)
    assert not A.cloud_mode() and not A.no_disk() and A.data_folder() is None
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID", "e"); monkeypatch.setenv("RAILWAY_PUBLIC_DOMAIN", "my.up.railway.app"); monkeypatch.setenv("APP_PASSWORD", PW)
    assert A.cloud_mode() and A.no_disk()
    b = "https://my.up.railway.app"; c = A.create(Store(tmp_path), True, True).test_client()
    assert c.post("/login", data={"password": PW}, base_url=b, headers={"Origin": b}).status_code == 302
    assert "אין דיסק מחובר" in c.get("/", base_url=b).get_data(as_text=True) and c.get("/", base_url="https://other.up.railway.app").status_code == 403
    monkeypatch.setenv("RAILWAY_VOLUME_MOUNT_PATH", "/data"); assert A.data_folder() == "/data" and not A.no_disk()
    assert "אין דיסק מחובר" not in c.get("/", base_url=b).get_data(as_text=True)

def test_heartbeat_only_on_railway(tmp_path, monkeypatch):
    import fund.service as S
    sv = S.Service(Store(tmp_path), True); n = []; monkeypatch.setattr(S.requests, "head", lambda *a, **k: n.append(1))
    monkeypatch.setattr(sv.stop, "wait", lambda s: len(n) >= 2); monkeypatch.delenv("RAILWAY_ENVIRONMENT_ID", raising=False)
    sv._heartbeat(); assert not n
    monkeypatch.setenv("RAILWAY_ENVIRONMENT_ID", "e"); sv._heartbeat(); assert len(n) == 2
