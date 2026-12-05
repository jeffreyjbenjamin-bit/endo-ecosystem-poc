"""Who can see, edit, share and delete each saved newsletter.

Each newsletter has an owner: the Admin who made it (owner_email). The owner can
share it with other Admins, who can then open and edit it too. Only the owner
can share it or delete it.

Newsletters made before owners existed (and any made while signed in with the
shared access password) have no owner. Every Admin sees those as "unclaimed"
and can claim one, which makes it theirs. A newsletter whose owner is no longer
an active Admin is treated as unclaimed too, so it is never stranded.

All functions take the newsletters.sqlite path so tests can use a temp file.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

OWNER = "owner"
SHARED = "shared"
UNCLAIMED = "unclaimed"


def _norm(email: Optional[str]) -> str:
    return (email or "").strip().lower()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Add the owner column and the shares table to an existing newsletters DB."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(newsletters)")}
    if cols and "owner_email" not in cols:
        conn.execute("ALTER TABLE newsletters ADD COLUMN owner_email TEXT")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS newsletter_shares (
            newsletter_id INTEGER NOT NULL,
            email         TEXT NOT NULL,
            shared_by     TEXT,
            shared_ts     TEXT NOT NULL,
            PRIMARY KEY (newsletter_id, email)
        )
        """
    )
    conn.commit()


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS newsletters (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            created_ts   TEXT NOT NULL,
            updated_ts   TEXT NOT NULL,
            title        TEXT,
            coverage_period TEXT,
            content_md   TEXT,
            sources_json TEXT,
            config_json  TEXT
        )
        """
    )
    ensure_schema(conn)
    return conn


def _effective_owner(owner: Optional[str], active_admins: Optional[set]) -> str:
    """The owner, or "" when there is none or they are no longer an active Admin."""
    owner = _norm(owner)
    if owner and active_admins is not None and owner not in active_admins:
        return ""
    return owner


def role_for(
    db_path: str,
    nid: int,
    email: Optional[str],
    active_admins: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """OWNER, SHARED or UNCLAIMED if this person may open the newsletter, else None.

    email is "" for the shared access password: it reaches unclaimed newsletters
    only.
    """
    admins = {_norm(a) for a in active_admins} if active_admins is not None else None
    me = _norm(email)
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT owner_email FROM newsletters WHERE id=?", (nid,)
        ).fetchone()
        if row is None:
            return None
        owner = _effective_owner(row[0], admins)
        if not owner:
            return UNCLAIMED
        if me and owner == me:
            return OWNER
        if (
            me
            and conn.execute(
                "SELECT 1 FROM newsletter_shares WHERE newsletter_id=? AND email=?",
                (nid, me),
            ).fetchone()
        ):
            return SHARED
        return None
    finally:
        conn.close()


def list_for(
    db_path: str,
    email: Optional[str],
    limit: int = 20,
    active_admins: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """Newsletters this person can open, newest first, each with a "role" and
    "owner_email" ("" when unclaimed)."""
    admins = {_norm(a) for a in active_admins} if active_admins is not None else None
    me = _norm(email)
    conn = _connect(db_path)
    try:
        shared_ids = (
            {
                r[0]
                for r in conn.execute(
                    "SELECT newsletter_id FROM newsletter_shares WHERE email=?", (me,)
                )
            }
            if me
            else set()
        )
        cur = conn.execute(
            "SELECT id, created_ts, updated_ts, title, coverage_period, content_md, "
            "owner_email FROM newsletters ORDER BY id DESC"
        )
        cols = [d[0] for d in cur.description]
        out: List[Dict[str, Any]] = []
        for row in cur:
            nl = dict(zip(cols, row))
            owner = _effective_owner(nl["owner_email"], admins)
            if not owner:
                role = UNCLAIMED
            elif me and owner == me:
                role = OWNER
            elif nl["id"] in shared_ids:
                role = SHARED
            else:
                continue
            nl["owner_email"] = owner
            nl["role"] = role
            out.append(nl)
            if len(out) >= limit:
                break
        return out
    finally:
        conn.close()


def set_owner(db_path: str, nid: int, email: Optional[str]) -> None:
    conn = _connect(db_path)
    try:
        conn.execute(
            "UPDATE newsletters SET owner_email=? WHERE id=?",
            (_norm(email) or None, nid),
        )
        # The owner doesn't also need a share
        conn.execute(
            "DELETE FROM newsletter_shares WHERE newsletter_id=? AND email=?",
            (nid, _norm(email)),
        )
        conn.commit()
    finally:
        conn.close()


def shares_of(db_path: str, nid: int) -> List[str]:
    conn = _connect(db_path)
    try:
        return [
            r[0]
            for r in conn.execute(
                "SELECT email FROM newsletter_shares WHERE newsletter_id=? "
                "ORDER BY email",
                (nid,),
            )
        ]
    finally:
        conn.close()


def set_shares(db_path: str, nid: int, emails: Iterable[str], shared_by: str) -> None:
    """Make the newsletter's share list exactly these emails (owner excluded)."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT owner_email FROM newsletters WHERE id=?", (nid,)
        ).fetchone()
        owner = _norm(row[0]) if row else ""
        want = {_norm(e) for e in emails if _norm(e) and _norm(e) != owner}
        have = {
            r[0]
            for r in conn.execute(
                "SELECT email FROM newsletter_shares WHERE newsletter_id=?", (nid,)
            )
        }
        for e in have - want:
            conn.execute(
                "DELETE FROM newsletter_shares WHERE newsletter_id=? AND email=?",
                (nid, e),
            )
        ts = _now()
        for e in want - have:
            conn.execute(
                "INSERT INTO newsletter_shares (newsletter_id, email, shared_by, "
                "shared_ts) VALUES (?,?,?,?)",
                (nid, e, _norm(shared_by), ts),
            )
        conn.commit()
    finally:
        conn.close()


def delete(db_path: str, nid: int) -> None:
    conn = _connect(db_path)
    try:
        conn.execute("DELETE FROM newsletter_shares WHERE newsletter_id=?", (nid,))
        conn.execute("DELETE FROM newsletters WHERE id=?", (nid,))
        conn.commit()
    finally:
        conn.close()
