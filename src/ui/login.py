"""Sign-in screen, password set-up/reset page and the account menu.

Users sign in with their email and password. A user without a password yet,
or who forgot it, asks for a link by email (src/common/auth.py); the link opens
this app with ?reset=<token>, where they choose a new password and are signed
in. The shared access password (APP_PASSWORD) stays available at the bottom of
the sign-in screen for now.

Set SIGN_IN_REQUIRED=0 to skip sign-in entirely (local development).
"""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import Optional

import streamlit as st

from src.common import auth

AUTH_USER_KEY = "auth_user"  # dict of the signed-in user, or None (shared password)
PW_OK_KEY = "pw_ok"  # True once signed in either way


def _sign_in_disabled() -> bool:
    return os.getenv("SIGN_IN_REQUIRED", "1").strip().lower() in ("0", "false", "no")


def current_user() -> Optional[dict]:
    return st.session_state.get(AUTH_USER_KEY)


def is_admin() -> bool:
    """Admins see every feature. The shared access password counts as Admin
    (it had full access before accounts existed)."""
    if not st.session_state.get(PW_OK_KEY):
        return _sign_in_disabled()  # local development: everything visible
    user = current_user()
    if user is None:
        return True
    return auth.is_admin_type(user.get("user_type"))


def _refresh_user() -> None:
    """Re-read the signed-in user so changes in Settings (user type, inactive,
    deleted) apply on their next click, not only at their next sign-in."""
    user = current_user()
    if not user:
        return
    now = auth.get_user(user["id"])
    if now is None:
        _sign_out()
        return
    st.session_state[AUTH_USER_KEY] = asdict(now)


def base_url() -> str:
    try:
        page = st.context.url or ""
    except Exception:
        page = ""
    return auth.app_base_url(page)


def _sign_in_as(user: auth.SignedInUser) -> None:
    st.session_state[AUTH_USER_KEY] = asdict(user)
    st.session_state[PW_OK_KEY] = True


def _sign_out() -> None:
    st.session_state.pop(AUTH_USER_KEY, None)
    st.session_state[PW_OK_KEY] = False
    st.query_params.pop(auth.RESET_PARAM, None)


def _leave_reset_page() -> None:
    st.query_params.pop(auth.RESET_PARAM, None)


def _header(logo_path, title: str) -> None:
    st.image(str(logo_path), width=220)
    st.subheader(title)


def _render_reset_page(token: str, logo_path) -> None:
    info = auth.check_link(token)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        if info is None:
            _header(logo_path, "🔑 Password link")
            st.error(auth.LINK_INVALID)
            st.button("Go to sign in", on_click=_leave_reset_page, type="primary")
            return
        _header(
            logo_path,
            (
                "🔑 Reset your password"
                if info["has_password"]
                else "🔑 Create your password"
            ),
        )
        st.caption(
            f"For **{info['email']}**. Use at least {auth.MIN_PASSWORD_LEN} "
            "characters; a short phrase is easier to remember than symbols."
        )
        with st.form("reset_form"):
            pw1 = st.text_input(
                "New password", type="password", autocomplete="new-password"
            )
            pw2 = st.text_input(
                "Confirm new password", type="password", autocomplete="new-password"
            )
            done = st.form_submit_button(
                "Save password and sign in", type="primary", use_container_width=True
            )
        if done:
            if pw1 != pw2:
                st.error("The two passwords don't match.")
                return
            try:
                user = auth.set_password_with_link(token, pw1)
            except auth.AuthError as exc:
                st.error(str(exc))
                return
            _sign_in_as(user)
            _leave_reset_page()
            st.session_state["signin_flash"] = "Your password is saved."
            st.rerun()


def _render_sign_in(logo_path, app_password: str) -> None:
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        _header(logo_path, "🔒 Sign in")
        with st.form("signin_form"):
            email = st.text_input(
                "Email", autocomplete="email", placeholder="you@example.com"
            )
            pw = st.text_input(
                "Password", type="password", autocomplete="current-password"
            )
            go = st.form_submit_button(
                "Sign in", type="primary", use_container_width=True
            )
        if go:
            user, err = auth.authenticate(email, pw)
            if user:
                _sign_in_as(user)
                st.rerun()
            st.error(err)

        with st.expander("Set or reset your password"):
            st.caption(
                "Signing in for the first time, or forgot your password? Enter "
                "your email and we'll send you a link to choose a new password."
            )
            with st.form("signin_link_form"):
                link_email = st.text_input("Email", autocomplete="email")
                ask = st.form_submit_button("📧 Email me a link")
            if ask:
                addr = (link_email or "").strip()
                url = base_url()
                if "@" not in addr:
                    st.error("Enter the email address you were invited with.")
                elif not url:
                    st.error("Password links can't be sent: APP_BASE_URL is not set.")
                else:
                    try:
                        auth.request_link(addr, url)
                        st.success(
                            f"If **{addr}** belongs to an active account, a link "
                            f"is on its way. It expires in "
                            f"{auth.SELF_LINK_MINUTES} minutes. Check your spam "
                            "folder if it hasn't arrived in a few minutes."
                        )
                    except Exception:
                        st.error(
                            "We couldn't send the email just now. Please try "
                            "again later."
                        )

        if app_password:
            st.divider()
            st.caption("Or use the shared access password (being phased out).")
            with st.form("legacy_signin_form"):
                legacy = st.text_input(
                    "Shared access password",
                    type="password",
                    autocomplete="off",
                    label_visibility="collapsed",
                    placeholder="Shared access password",
                )
                legacy_go = st.form_submit_button("Enter")
            if legacy_go:
                if legacy and legacy == app_password:
                    st.session_state.pop(AUTH_USER_KEY, None)
                    st.session_state[PW_OK_KEY] = True
                    st.rerun()
                st.error("Incorrect password")


def require_sign_in(logo_path, app_password: str) -> None:
    """Show the sign-in or password page and stop the script until signed in."""
    token = st.query_params.get(auth.RESET_PARAM)
    if token:
        _render_reset_page(token, logo_path)
        st.stop()
    if st.session_state.get(PW_OK_KEY):
        _refresh_user()
    if st.session_state.get(PW_OK_KEY):
        return
    if _sign_in_disabled():
        return
    _render_sign_in(logo_path, app_password)
    st.stop()


def render_account_menu() -> None:
    """👤 menu in the top banner: who is signed in, and Sign out."""
    if not st.session_state.get(PW_OK_KEY):
        return
    flash = st.session_state.pop("signin_flash", None)
    if flash:
        st.toast(flash, icon="✅")
    user = current_user()
    with st.popover("👤", help="Your account"):
        if user:
            st.markdown(f"**{user['name']}**  \n{user['email']}")
            st.caption(f"User type: {user['user_type']}")
        else:
            st.caption("Signed in with the shared access password.")
        st.button("Sign out", key="account_sign_out", on_click=_sign_out)
