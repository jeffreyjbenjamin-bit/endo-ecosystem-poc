"""Admins can view the site as a user who isn't an Admin."""

import pytest
from streamlit.testing.v1 import AppTest

from src.common import users


@pytest.fixture
def people(tmp_path, monkeypatch):
    db = str(tmp_path / "users.sqlite")
    monkeypatch.setattr(users, "USERS_DB", db)
    admin = users.add_user("Ann Admin", "ann@x.com", "Admin")
    phys = users.add_user("Pat Physician", "pat@x.com", "Physician")
    other_admin = users.add_user("Bob Admin", "bob@x.com", "Admin")
    return db, admin, phys, other_admin


def _script(db, signed_in_id, view_id):
    import streamlit as st

    from src.common import auth, users
    from src.ui import login

    users.USERS_DB = db
    if "auth_user" not in st.session_state:
        from dataclasses import asdict

        st.session_state["auth_user"] = asdict(auth.get_user(signed_in_id))
        st.session_state["pw_ok"] = True
        login.start_view_as(view_id)
    login.require_sign_in("", "")
    login.render_view_as_banner()
    st.write(f"admin={login.is_admin()}")
    st.write(f"me={(login.current_user() or {}).get('email')}")


def _run(db, signed_in_id, view_id):
    return AppTest.from_function(_script, args=(db, signed_in_id, view_id)).run()


def _texts(at):
    return [m.value for m in at.markdown]


def test_admin_views_as_physician_then_stops(people):
    db, admin, phys, _ = people
    at = _run(db, admin, phys)
    assert not at.exception
    assert "admin=False" in _texts(at)
    assert "me=pat@x.com" in _texts(at)
    assert any("viewing the site as **Pat Physician**" in t for t in _texts(at))

    at.button(key="view_as_stop").click().run()
    assert "admin=True" in _texts(at)
    assert "me=ann@x.com" in _texts(at)
    assert not any("viewing the site as" in t for t in _texts(at))


def test_cannot_view_as_another_admin(people):
    db, admin, _, other_admin = people
    at = _run(db, admin, other_admin)
    assert "me=ann@x.com" in _texts(at)
    assert "admin=True" in _texts(at)


def test_non_admin_cannot_view_as(people):
    db, admin, phys, _ = people
    at = _run(db, phys, admin)
    assert "me=pat@x.com" in _texts(at)
    assert "admin=False" in _texts(at)


def test_view_as_ends_when_user_becomes_admin(people):
    db, admin, phys, _ = people
    at = _run(db, admin, phys)
    assert "me=pat@x.com" in _texts(at)
    users.update_user(phys, "Pat Physician", "pat@x.com", "Admin", True, db_path=db)
    at.run()
    assert "me=ann@x.com" in _texts(at)
