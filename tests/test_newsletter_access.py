"""Newsletter owners, sharing, unclaimed newsletters and delete."""

import sqlite3

from src.common import newsletter_access as nla


def _db(tmp_path, owners):
    """A newsletters DB in the pre-owner layout with one row per owner given."""
    path = str(tmp_path / "newsletters.sqlite")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE newsletters (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "created_ts TEXT NOT NULL, updated_ts TEXT NOT NULL, title TEXT, "
        "coverage_period TEXT, content_md TEXT, sources_json TEXT, config_json TEXT)"
    )
    for i, _ in enumerate(owners):
        conn.execute(
            "INSERT INTO newsletters (created_ts, updated_ts, title) VALUES (?,?,?)",
            ("2026-12-01", "2026-12-01", f"NL {i + 1}"),
        )
    conn.commit()
    conn.close()
    for i, owner in enumerate(owners):
        if owner:
            nla.set_owner(path, i + 1, owner)
    return path


ADMINS = {"ann@x.com", "bob@x.com", "cat@x.com"}


def _ids(path, email, admins=ADMINS):
    return [n["id"] for n in nla.list_for(path, email, 50, admins)]


def test_old_newsletters_get_an_owner_column_and_are_unclaimed(tmp_path):
    path = _db(tmp_path, [None])
    assert nla.role_for(path, 1, "ann@x.com", ADMINS) == nla.UNCLAIMED
    assert _ids(path, "bob@x.com") == [1]


def test_admins_see_only_their_own_and_shared(tmp_path):
    path = _db(tmp_path, ["ann@x.com", "bob@x.com", "bob@x.com"])
    assert _ids(path, "ann@x.com") == [1]
    assert nla.role_for(path, 2, "ann@x.com", ADMINS) is None

    nla.set_shares(path, 3, ["ANN@x.com "], shared_by="bob@x.com")
    assert _ids(path, "ann@x.com") == [3, 1]
    assert nla.role_for(path, 3, "ann@x.com", ADMINS) == nla.SHARED
    assert nla.role_for(path, 3, "bob@x.com", ADMINS) == nla.OWNER
    assert nla.role_for(path, 3, "cat@x.com", ADMINS) is None
    roles = {n["id"]: n["role"] for n in nla.list_for(path, "ann@x.com", 50, ADMINS)}
    assert roles == {1: nla.OWNER, 3: nla.SHARED}


def test_unsharing_removes_access(tmp_path):
    path = _db(tmp_path, ["bob@x.com"])
    nla.set_shares(path, 1, ["ann@x.com", "cat@x.com"], shared_by="bob@x.com")
    assert nla.shares_of(path, 1) == ["ann@x.com", "cat@x.com"]
    nla.set_shares(path, 1, ["cat@x.com", "bob@x.com"], shared_by="bob@x.com")
    assert nla.shares_of(path, 1) == ["cat@x.com"]  # owner never listed
    assert nla.role_for(path, 1, "ann@x.com", ADMINS) is None


def test_shared_password_reaches_unclaimed_only(tmp_path):
    path = _db(tmp_path, ["ann@x.com", None])
    assert _ids(path, "") == [2]
    assert nla.role_for(path, 1, "", ADMINS) is None


def test_owner_no_longer_admin_makes_it_unclaimed(tmp_path):
    path = _db(tmp_path, ["dan@x.com"])
    assert nla.role_for(path, 1, "ann@x.com", ADMINS) == nla.UNCLAIMED
    nla.set_owner(path, 1, "ann@x.com")  # claimed
    assert nla.role_for(path, 1, "ann@x.com", ADMINS) == nla.OWNER
    assert nla.role_for(path, 1, "bob@x.com", ADMINS) is None


def test_delete_removes_newsletter_and_shares(tmp_path):
    path = _db(tmp_path, ["ann@x.com", "ann@x.com"])
    nla.set_shares(path, 1, ["bob@x.com"], shared_by="ann@x.com")
    nla.delete(path, 1)
    assert nla.role_for(path, 1, "ann@x.com", ADMINS) is None
    assert nla.shares_of(path, 1) == []
    assert _ids(path, "ann@x.com") == [2]
