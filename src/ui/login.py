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


VIEW_AS_KEY = "view_as_user"  # dict of the user an Admin is viewing the site as


def real_user() -> Optional[dict]:
    """Who actually signed in (None for the shared access password)."""
    return st.session_state.get(AUTH_USER_KEY)


def viewing_as() -> Optional[dict]:
    """The user an Admin is currently viewing the site as, or None."""
    return st.session_state.get(VIEW_AS_KEY)


def current_user() -> Optional[dict]:
    """The user the app is drawn for: the one being viewed as, else the signer-in."""
    return viewing_as() or real_user()


def _real_is_admin() -> bool:
    if not st.session_state.get(PW_OK_KEY):
        return _sign_in_disabled()  # local development: everything visible
    user = real_user()
    if user is None:
        return True
    return auth.is_admin_type(user.get("user_type"))


def is_admin() -> bool:
    """Admins see every feature. The shared access password counts as Admin
    (it had full access before accounts existed). While an Admin views the site
    as another user, this is that user's answer."""
    if viewing_as():
        return auth.is_admin_type(viewing_as().get("user_type"))
    return _real_is_admin()


def can_view_as(user: dict) -> bool:
    """Admins can view the site as any active user who isn't an Admin. (Viewing
    as another Admin would open that Admin's private newsletters.)"""
    return (
        _real_is_admin()
        and bool(user.get("active", True))
        and not auth.is_admin_type(user.get("user_type"))
    )


def start_view_as(user_id: int) -> None:
    """Admin only: draw the app as this user until Stop viewing as."""
    target = auth.get_user(user_id)
    if target is None or not can_view_as(asdict(target)):
        return
    st.session_state[VIEW_AS_KEY] = asdict(target)
    st.session_state["view_as_back_to_settings"] = (
        st.query_params.get("view") == "config"
    )
    st.query_params.pop("view", None)  # land on Home, as they would


def stop_view_as() -> None:
    st.session_state.pop(VIEW_AS_KEY, None)
    if st.session_state.pop("view_as_back_to_settings", False):
        st.query_params["view"] = "config"


def _refresh_user() -> None:
    """Re-read the signed-in user so changes in Settings (user type, inactive,
    deleted) apply on their next click, not only at their next sign-in."""
    user = real_user()
    if user:
        now = auth.get_user(user["id"])
        if now is None:
            _sign_out()
            return
        st.session_state[AUTH_USER_KEY] = asdict(now)
    # View as: end it if the Admin no longer is one, or the user is gone,
    # inactive or now an Admin
    target = viewing_as()
    if target:
        now_t = auth.get_user(target["id"])
        if now_t is None or not can_view_as(asdict(now_t)):
            st.session_state.pop(VIEW_AS_KEY, None)
        else:
            st.session_state[VIEW_AS_KEY] = asdict(now_t)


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
    st.session_state.pop(VIEW_AS_KEY, None)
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
    user = real_user()
    with st.popover("👤", help="Your account"):
        if viewing_as():
            v = viewing_as()
            st.caption(f"Viewing the site as {v['name']} ({v['user_type']}).")
        if user:
            st.markdown(f"**{user['name']}**  \n{user['email']}")
            st.caption(f"User type: {user['user_type']}")
        else:
            st.caption("Signed in with the shared access password.")
        st.button("Sign out", key="account_sign_out", on_click=_sign_out)


def render_view_as_banner() -> None:
    """Bar across the top while an Admin views the site as another user."""
    v = viewing_as()
    if not v:
        return
    with st.container(
        key="view_as_bar", horizontal=True, vertical_alignment="center", gap="small"
    ):
        st.markdown(
            f"👁 You're viewing the site as **{v['name']}** ({v['email']}, "
            f"{v['user_type']}). You see what they see.",
            width="stretch",
        )
        st.button(
            "Stop viewing as",
            key="view_as_stop",
            on_click=stop_view_as,
            type="primary",
        )
    st.markdown(
        "<style>.st-key-view_as_bar{background:#fff4d6;border:1px solid #f0c36d;"
        "border-radius:8px;padding:6px 12px;margin-bottom:8px}"
        ".st-key-view_as_bar p{margin:0}</style>",
        unsafe_allow_html=True,
    )
