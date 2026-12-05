"""User sign-in: password hashing, lockout, set-up/reset links."""

from datetime import timedelta
from urllib.parse import parse_qs, urlsplit

import pytest

from src.common import auth as A
from src.common import users as U


@pytest.fixture(autouse=True)
def no_real_email(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("tests must not send real email")

    monkeypatch.setattr(A, "_default_sender", refuse)


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "users.sqlite")
    uid = U.add_user("Jane Smith", "Jane@Example.com", "Physician", db_path=path)
    return {"path": path, "uid": uid}


class Outbox(list):
    def __call__(self, to, subject, text, html):
        self.append({"to": to, "subject": subject, "text": text, "html": html})

    def token(self, i=-1):
        url = next(w for w in self[i]["text"].split() if w.startswith("http"))
        return parse_qs(urlsplit(url).query)[A.RESET_PARAM][0]


def _set_password(db, pw="correct horse battery"):
    out = Outbox()
    A.admin_send_link(db["uid"], "https://app.test/", send=out, db_path=db["path"])
    A.set_password_with_link(out.token(), pw, db_path=db["path"])
    return pw


def test_hash_round_trip_and_salted():
    h1, h2 = A.hash_password("s3cret pass"), A.hash_password("s3cret pass")
    assert h1 != h2 and h1.startswith("scrypt$")
    assert A.verify_password("s3cret pass", h1)
    assert not A.verify_password("wrong pass", h1)
    assert not A.verify_password("x", None) and not A.verify_password("x", "junk")


def test_password_rules():
    assert A.password_problem("short") is not None
    assert A.password_problem(" leading space ok?") is not None
    assert A.password_problem("jane@example.com", "Jane@Example.com") is not None
    assert A.password_problem("a long enough phrase") is None


def test_existing_db_gets_auth_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(U._SCHEMA)
    conn.execute(
        "INSERT INTO users (name,email,user_type,active,source,created_ts,updated_ts)"
        " VALUES ('A','a@x.org','Admin',1,'manual','t','t')"
    )
    conn.commit()
    conn.close()
    (u,) = U.list_users(str(path))
    assert u["has_password"] is False and u["last_login_ts"] is None
    assert "password_hash" not in u


def test_no_password_yet_cannot_sign_in(db):
    user, err = A.authenticate("jane@example.com", "anything at all", db["path"])
    assert user is None and err == A.BAD_LOGIN


def test_unknown_email_same_message(db):
    assert A.authenticate("nobody@x.org", "whatever pass", db["path"]) == (
        None,
        A.BAD_LOGIN,
    )


def test_setup_link_then_sign_in(db):
    out = Outbox()
    to = A.admin_send_link(
        db["uid"], "https://app.test/", "admin@x.org", send=out, db_path=db["path"]
    )
    assert to == "jane@example.com"
    assert out[0]["subject"] == "Create your Evidence Gap password"
    assert "24 hours" in out[0]["text"]
    token = out.token()
    info = A.check_link(token, db["path"])
    assert info["email"] == "jane@example.com" and info["has_password"] is False

    user = A.set_password_with_link(token, "correct horse battery", db["path"])
    assert user.email == "jane@example.com"
    # one use only
    assert A.check_link(token, db["path"]) is None
    with pytest.raises(A.AuthError):
        A.set_password_with_link(token, "another long password", db["path"])

    user, err = A.authenticate(
        " JANE@example.com ", "correct horse battery", db["path"]
    )
    assert err is None and user.name == "Jane Smith"
    (row,) = U.list_users(db["path"])
    assert row["has_password"] and row["last_login_ts"]


def test_reset_subject_when_password_exists(db):
    _set_password(db)
    out = Outbox()
    A.admin_send_link(db["uid"], "https://app.test/", send=out, db_path=db["path"])
    assert out[0]["subject"] == "Reset your Evidence Gap password"


def test_new_link_cancels_older_link(db):
    out = Outbox()
    for _ in range(2):
        A.admin_send_link(db["uid"], "https://app.test/", send=out, db_path=db["path"])
    assert A.check_link(out.token(0), db["path"]) is None
    assert A.check_link(out.token(1), db["path"]) is not None


def test_expired_link(db):
    token = A.create_link_token(
        db["uid"], "reset", timedelta(seconds=-1), db_path=db["path"]
    )
    assert A.check_link(token, db["path"]) is None


def test_inactive_user_blocked(db):
    pw = _set_password(db)
    U.update_user(
        db["uid"], "Jane Smith", "jane@example.com", "Physician", False, db["path"]
    )
    assert A.authenticate("jane@example.com", pw, db["path"])[0] is None
    with pytest.raises(A.AuthError):
        A.admin_send_link(
            db["uid"], "https://app.test/", send=Outbox(), db_path=db["path"]
        )
    assert (
        A.request_link("jane@example.com", "https://app.test/", Outbox(), db["path"])
        is False
    )


def test_lockout_after_failed_attempts(db):
    pw = _set_password(db)
    for _ in range(A.MAX_FAILED_LOGINS):
        assert (
            A.authenticate("jane@example.com", "wrong password!", db["path"])[0] is None
        )
    user, err = A.authenticate("jane@example.com", pw, db["path"])
    assert user is None and "Too many wrong passwords" in err
    # a reset link clears the lock
    out = Outbox()
    A.request_link("jane@example.com", "https://app.test/", out, db["path"])
    A.set_password_with_link(out.token(), "a brand new phrase", db["path"])
    assert A.authenticate("jane@example.com", "a brand new phrase", db["path"])[0]


def test_self_service_link_unknown_email_and_rate_limit(db):
    out = Outbox()
    assert A.request_link("nobody@x.org", "https://app.test/", out, db["path"]) is False
    sent = [
        A.request_link("jane@example.com", "https://app.test/", out, db["path"])
        for _ in range(A.MAX_LINKS_PER_HOUR + 1)
    ]
    assert sent == [True] * A.MAX_LINKS_PER_HOUR + [False]
    assert "60 minutes" in out[0]["text"]


def test_delete_user_removes_links(db):
    out = Outbox()
    A.admin_send_link(db["uid"], "https://app.test/", send=out, db_path=db["path"])
    U.delete_user(db["uid"], db["path"])
    assert A.check_link(out.token(), db["path"]) is None


def test_reset_url_and_base_url(monkeypatch):
    assert A.reset_url("https://app.test", "abc") == "https://app.test/?reset=abc"
    monkeypatch.delenv("APP_BASE_URL", raising=False)
    assert A.app_base_url("https://h.test/x?view=config") == "https://h.test/x"
    assert A.app_base_url("") == ""
    monkeypatch.setenv("APP_BASE_URL", "https://boldwave.test")
    assert A.app_base_url("http://internal:8501/") == "https://boldwave.test"


def test_email_html_escapes_name(db):
    U.update_user(
        db["uid"], "<b>Jane</b>", "jane@example.com", "Physician", True, db["path"]
    )
    out = Outbox()
    A.admin_send_link(db["uid"], "https://app.test/", send=out, db_path=db["path"])
    assert "<b>Jane" not in out[0]["html"] and "&lt;b&gt;Jane" in out[0]["html"]


def test_get_user_and_admin_rule(db):
    u = A.get_user(db["uid"], db["path"])
    assert u.email == "jane@example.com" and u.user_type == "Physician"
    assert not A.is_admin_type(u.user_type)
    assert A.is_admin_type("Admin")
    assert not A.is_admin_type(None)
    U.update_user(
        db["uid"], "Jane Smith", "jane@example.com", "Admin", True, db["path"]
    )
    assert A.get_user(db["uid"], db["path"]).user_type == "Admin"
    # another Admin, so Jane can be made inactive and deleted
    U.add_user("Other Admin", "other@example.com", "Admin", db_path=db["path"])
    U.update_user(
        db["uid"], "Jane Smith", "jane@example.com", "Admin", False, db["path"]
    )
    assert A.get_user(db["uid"], db["path"]) is None
    U.delete_user(db["uid"], db["path"])
    assert A.get_user(db["uid"], db["path"]) is None
