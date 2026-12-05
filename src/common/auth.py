"""Sign-in for app users: email + password, set-up and reset links by email.

Passwords are stored only as scrypt hashes (salted, from Python's standard
library). A user with no password yet, or who forgot it, asks for a link by
email; the link carries a random one-time token. Only a SHA-256 hash of each
token is stored, every token expires, and using one (or asking for a new one)
cancels the user's other open links.

Sign-in answers never say whether an email has an account or a password, and
"email me a link" answers the same way for every address. After
MAX_FAILED_LOGINS wrong passwords in a row an account is locked for
LOCK_MINUTES.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlencode, urlsplit, urlunsplit

from src.common.users import _connect

MIN_PASSWORD_LEN = 10
MAX_PASSWORD_LEN = 128
MAX_FAILED_LOGINS = 5
LOCK_MINUTES = 15
SELF_LINK_MINUTES = 60  # link the user asks for on the sign-in screen
ADMIN_LINK_HOURS = 24  # link an admin sends from Settings
MAX_LINKS_PER_HOUR = 3  # per user, for links asked for on the sign-in screen
RESET_PARAM = "reset"
APP_NAME = "Evidence Gap"

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1
# Compared against when an email has no password, so a wrong email takes as
# long to check as a wrong password.
_DUMMY_HASH: Optional[str] = None


class AuthError(ValueError):
    """A password or link could not be used; the message is safe to show."""


@dataclass
class SignedInUser:
    id: int
    name: str
    email: str
    user_type: str


# ── Password hashing ─────────────────────────────────────────────────────────


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=32,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(dk)}"


def verify_password(password: str, stored: Optional[str]) -> bool:
    if not stored:
        return False
    try:
        algo, n, r, p, salt, dk = stored.split("$")
        if algo != "scrypt":
            return False
        expected = base64.b64decode(dk)
        got = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.b64decode(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


def _dummy_verify(password: str) -> None:
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password(secrets.token_hex(16))
    verify_password(password, _DUMMY_HASH)


def password_problem(password: str, email: str = "") -> Optional[str]:
    """Why a new password can't be used, or None if it's fine."""
    if len(password) < MIN_PASSWORD_LEN:
        return f"Use at least {MIN_PASSWORD_LEN} characters."
    if len(password) > MAX_PASSWORD_LEN:
        return f"Use at most {MAX_PASSWORD_LEN} characters."
    if password.strip() != password:
        return "The password can't start or end with a space."
    if email and password.lower() == email.strip().lower():
        return "The password can't be your email address."
    return None


# ── Helpers ──────────────────────────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _parse(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _user(row) -> SignedInUser:
    return SignedInUser(row["id"], row["name"], row["email"], row["user_type"])


# ── Who can see what ─────────────────────────────────────────────────────────

ADMIN_TYPE = "Admin"


def get_user(user_id: int, db_path: Optional[str] = None) -> Optional[SignedInUser]:
    """The user as stored now, or None if deleted or inactive."""
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    finally:
        conn.close()
    if row is None or not row["active"]:
        return None
    return _user(row)


def is_admin_type(user_type: Optional[str]) -> bool:
    """Admins see every feature; other user types see Home and Clinical Trials."""
    return user_type == ADMIN_TYPE


# ── Sign in ──────────────────────────────────────────────────────────────────

BAD_LOGIN = (
    "Email or password is incorrect. If you haven't created a password yet, "
    "or forgot it, use “Set or reset your password” below."
)


def authenticate(
    email: str, password: str, db_path: Optional[str] = None
) -> Tuple[Optional[SignedInUser], Optional[str]]:
    """(user, None) on success, else (None, message to show)."""
    email = (email or "").strip().lower()
    if not email or not password:
        return None, "Enter your email and password."
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if row is None or not row["active"] or not row["password_hash"]:
            _dummy_verify(password)
            return None, BAD_LOGIN
        locked = _parse(row["locked_until"])
        if locked and locked > _now():
            mins = max(1, int((locked - _now()).total_seconds() // 60) + 1)
            return None, (
                f"Too many wrong passwords. Try again in {mins} minute"
                f"{'s' if mins != 1 else ''}, or reset your password below."
            )
        if not verify_password(password, row["password_hash"]):
            fails = int(row["failed_logins"] or 0) + 1
            lock = None
            if fails >= MAX_FAILED_LOGINS:
                lock, fails = _iso(_now() + timedelta(minutes=LOCK_MINUTES)), 0
            conn.execute(
                "UPDATE users SET failed_logins=?, locked_until=? WHERE id=?",
                (fails, lock, row["id"]),
            )
            conn.commit()
            return None, BAD_LOGIN
        conn.execute(
            "UPDATE users SET failed_logins=0, locked_until=NULL, last_login_ts=? "
            "WHERE id=?",
            (_iso(_now()), row["id"]),
        )
        conn.commit()
        return _user(row), None
    finally:
        conn.close()


# ── Set-up / reset links ─────────────────────────────────────────────────────


def create_link_token(
    user_id: int,
    purpose: str,
    ttl: timedelta,
    requested_by: str = "",
    db_path: Optional[str] = None,
) -> str:
    """New one-time token for user_id; cancels the user's other open tokens."""
    token = secrets.token_urlsafe(32)
    now = _now()
    conn = _connect(db_path)
    try:
        conn.execute(
            "UPDATE password_tokens SET used_ts=? WHERE user_id=? AND used_ts IS NULL",
            (_iso(now), user_id),
        )
        conn.execute(
            "INSERT INTO password_tokens (token_hash, user_id, purpose, created_ts, "
            "expires_ts, requested_by) VALUES (?,?,?,?,?,?)",
            (
                _token_hash(token),
                user_id,
                purpose,
                _iso(now),
                _iso(now + ttl),
                requested_by,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return token


def _open_token(conn, token: str):
    if not token:
        return None
    row = conn.execute(
        "SELECT t.*, u.name, u.email, u.user_type, u.active, u.password_hash "
        "FROM password_tokens t JOIN users u ON u.id = t.user_id "
        "WHERE t.token_hash=?",
        (_token_hash(token),),
    ).fetchone()
    if row is None or row["used_ts"] or not row["active"]:
        return None
    exp = _parse(row["expires_ts"])
    if exp is None or exp <= _now():
        return None
    return row


def check_link(token: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The user a link is for (name, email, has_password), or None if it can't
    be used (unknown, used, expired or the user is inactive)."""
    conn = _connect(db_path)
    try:
        row = _open_token(conn, token)
        if row is None:
            return None
        return {
            "user_id": row["user_id"],
            "name": row["name"],
            "email": row["email"],
            "has_password": bool(row["password_hash"]),
        }
    finally:
        conn.close()


LINK_INVALID = (
    "This link has expired or was already used. Ask for a new one on the "
    "sign-in screen."
)


def set_password_with_link(
    token: str, new_password: str, db_path: Optional[str] = None
) -> SignedInUser:
    """Set the password a link is for; the link and the user's other open links
    stop working. Raises AuthError with a message to show."""
    conn = _connect(db_path)
    try:
        row = _open_token(conn, token)
        if row is None:
            raise AuthError(LINK_INVALID)
        problem = password_problem(new_password, row["email"])
        if problem:
            raise AuthError(problem)
        now = _iso(_now())
        conn.execute(
            "UPDATE users SET password_hash=?, password_set_ts=?, failed_logins=0, "
            "locked_until=NULL, last_login_ts=? WHERE id=?",
            (hash_password(new_password), now, now, row["user_id"]),
        )
        conn.execute(
            "UPDATE password_tokens SET used_ts=? WHERE user_id=? AND used_ts IS NULL",
            (now, row["user_id"]),
        )
        conn.commit()
        return SignedInUser(row["user_id"], row["name"], row["email"], row["user_type"])
    finally:
        conn.close()


def reset_url(base_url: str, token: str) -> str:
    parts = urlsplit(base_url.strip() or "/")
    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path or "/",
            urlencode({RESET_PARAM: token}),
            "",
        )
    )


def _link_email(name: str, url: str, has_password: bool, valid_for: str) -> tuple:
    action = "reset your password" if has_password else "create your password"
    subject = (
        f"Reset your {APP_NAME} password"
        if has_password
        else f"Create your {APP_NAME} password"
    )
    first = (name or "").split(" ")[0] or "there"
    text = (
        f"Hi {first},\n\n"
        f"Use this link to {action} for {APP_NAME}:\n{url}\n\n"
        f"The link works once and expires in {valid_for}. If you didn't ask for "
        "it, you can ignore this email; your account has not changed.\n"
    )
    e = html.escape
    body = (
        "<div style=\"font-family:Calibri,'Segoe UI',Arial,sans-serif;"
        'font-size:15px;color:#141210;max-width:520px">'
        f"<p>Hi {e(first)},</p>"
        f"<p>Use the button below to {e(action)} for {e(APP_NAME)}.</p>"
        f'<p style="margin:24px 0"><a href="{e(url)}" style="background:#a8243c;'
        "color:#ffffff;text-decoration:none;padding:10px 20px;border-radius:6px;"
        f'display:inline-block;font-weight:600">{e(action.capitalize())}</a></p>'
        f'<p style="font-size:13px;color:#5f6b7a">The link works once and expires '
        f"in {e(valid_for)}. If you didn't ask for it, you can ignore this email; "
        "your account has not changed.</p>"
        f'<p style="font-size:12px;color:#8a8073;word-break:break-all">{e(url)}</p>'
        "</div>"
    )
    return subject, text, body


def _default_sender(to, subject, text, body):
    from src.common.email_briefing import send_account_email

    send_account_email(to, subject, text, body, from_name=APP_NAME)


def _send_link(
    row,
    base_url: str,
    ttl: timedelta,
    valid_for: str,
    requested_by: str,
    send: Optional[Callable],
    db_path: Optional[str],
) -> None:
    has_pw = bool(row["password_hash"])
    token = create_link_token(
        row["id"], "reset" if has_pw else "setup", ttl, requested_by, db_path
    )
    subject, text, body = _link_email(
        row["name"], reset_url(base_url, token), has_pw, valid_for
    )
    (send if send is not None else _default_sender)(row["email"], subject, text, body)


def request_link(
    email: str,
    base_url: str,
    send: Optional[Callable] = None,
    db_path: Optional[str] = None,
) -> bool:
    """Sign-in screen "email me a link". Sends a set-up or reset link if the
    email belongs to an active user and they haven't hit the hourly limit.
    Returns whether an email was sent; the screen shows the same message
    either way, so it never reveals which emails have accounts."""
    email = (email or "").strip().lower()
    if not email:
        return False
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if row is None or not row["active"]:
            return False
        since = _iso(_now() - timedelta(hours=1))
        recent = conn.execute(
            "SELECT COUNT(*) FROM password_tokens WHERE user_id=? AND created_ts>? "
            "AND requested_by='self'",
            (row["id"], since),
        ).fetchone()[0]
        if recent >= MAX_LINKS_PER_HOUR:
            return False
    finally:
        conn.close()
    _send_link(
        row,
        base_url,
        timedelta(minutes=SELF_LINK_MINUTES),
        f"{SELF_LINK_MINUTES} minutes",
        "self",
        send,
        db_path,
    )
    return True


def admin_send_link(
    user_id: int,
    base_url: str,
    admin_email: str = "",
    send: Optional[Callable] = None,
    db_path: Optional[str] = None,
) -> str:
    """Settings button: email a user a set-up or reset link. Returns the email
    it went to. Raises AuthError if the user is missing or inactive."""
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise AuthError("That user no longer exists.")
    if not row["active"]:
        raise AuthError(f"{row['email']} is inactive. Make them active first.")
    _send_link(
        row,
        base_url,
        timedelta(hours=ADMIN_LINK_HOURS),
        f"{ADMIN_LINK_HOURS} hours",
        f"admin:{admin_email}" if admin_email else "admin",
        send,
        db_path,
    )
    return row["email"]


def app_base_url(page_url: str = "") -> str:
    """Where links point: APP_BASE_URL if set, else the page's own address."""
    configured = os.getenv("APP_BASE_URL", "").strip()
    if configured:
        return configured
    parts = urlsplit(page_url or "")
    if parts.scheme and parts.netloc:
        return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", "", ""))
    return ""
