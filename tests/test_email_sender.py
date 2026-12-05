"""Sender settings: separate SMTP login, display name, Reply-To (no-reply mailer)."""

import pytest

import src.common.email_briefing as eb

_KEYS = (
    "EMAIL_SMTP_HOST",
    "EMAIL_SMTP_PORT",
    "EMAIL_FROM",
    "EMAIL_PASSWORD",
    "EMAIL_DEFAULT_TO",
    "EMAIL_USERNAME",
    "EMAIL_FROM_NAME",
    "EMAIL_REPLY_TO",
)


@pytest.fixture
def env(monkeypatch):
    # Keep the real .env out of these tests.
    monkeypatch.setattr(eb, "load_dotenv", lambda *a, **k: None)
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("EMAIL_SMTP_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_FROM", "noreply@example.test")
    monkeypatch.setenv("EMAIL_PASSWORD", "not-a-real-secret")
    return monkeypatch


class _FakeSMTP:
    instances = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port = host, port
        self.login_args = None
        self.sent = None
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def ehlo(self):
        pass

    def starttls(self):
        pass

    def login(self, user, password):
        self.login_args = (user, password)

    def sendmail(self, from_addr, to_addr, data):
        self.sent = (from_addr, to_addr, data)


def test_login_defaults_to_from_address(env):
    cfg = eb.load_smtp_config()
    assert cfg.username == "" and cfg.login == "noreply@example.test"
    assert cfg.from_name == "" and cfg.reply_to == ""


def test_optional_sender_settings_load(env):
    env.setenv("EMAIL_USERNAME", "apikey")
    env.setenv("EMAIL_FROM_NAME", "Endometriosis News")
    env.setenv("EMAIL_REPLY_TO", "team@example.test")
    cfg = eb.load_smtp_config()
    assert cfg.login == "apikey"
    assert cfg.from_name == "Endometriosis News"
    assert cfg.reply_to == "team@example.test"


def test_message_headers_without_optional_settings():
    msg = eb.build_message("a@x.org", "b@x.org", "S", "T", "m", "Hi")
    assert msg["From"] == "a@x.org"
    assert msg["Reply-To"] is None
    assert msg["Date"] and msg["Message-ID"].endswith("@x.org>")


def test_message_headers_with_display_name_and_reply_to():
    msg = eb.build_message(
        "noreply@x.org",
        "b@x.org",
        "S",
        "T",
        "m",
        "Hi",
        from_name="Endometriosis News",
        reply_to="team@x.org",
    )
    assert msg["From"] == "Endometriosis News <noreply@x.org>"
    assert msg["Reply-To"] == "team@x.org"


def test_send_uses_separate_login_and_from_address(env, monkeypatch):
    env.setenv("EMAIL_USERNAME", "apikey")
    env.setenv("EMAIL_FROM_NAME", "Endometriosis News")
    env.setenv("EMAIL_REPLY_TO", "team@example.test")
    _FakeSMTP.instances.clear()
    monkeypatch.setattr(eb.smtplib, "SMTP", _FakeSMTP)

    eb.send_briefing("reader@example.test", "Subj", "T", "m", "Hello")

    (server,) = _FakeSMTP.instances
    assert server.login_args == ("apikey", "not-a-real-secret")
    from_addr, to_addr, data = server.sent
    assert from_addr == "noreply@example.test"
    assert to_addr == "reader@example.test"
    assert "From: Endometriosis News <noreply@example.test>" in data
    assert "Reply-To: team@example.test" in data
