"""Settings → Users: view, add, edit, deactivate and delete app users, and
email a user a link to set or reset their password."""

from __future__ import annotations

import os
from collections import Counter

import pandas as pd
import streamlit as st

from src.common.auth import ADMIN_LINK_HOURS, AuthError, admin_send_link
from src.common.users import (
    USER_TYPES,
    UserError,
    add_user,
    delete_user,
    ensure_users,
    import_mailing_list,
    list_users,
    set_user_type,
    update_user,
)

_EDITOR_KEY = "users_editor"
_COLS = [
    "id",
    "name",
    "email",
    "user_type",
    "active",
    "has_password",
    "last_login_ts",
    "source",
    "created_ts",
]


def _reset_editor() -> None:
    st.session_state.pop(_EDITOR_KEY, None)


def _save_changes(df: pd.DataFrame, original: pd.DataFrame) -> None:
    errors, n_upd, n_del = [], 0, 0
    orig = original.set_index("id")
    for _, row in df.iterrows():
        uid = int(row["id"])
        if bool(row.get("delete")):
            try:
                delete_user(uid)
                n_del += 1
            except UserError as exc:
                errors.append(f"{row['email']}: {exc}")
            continue
        before = orig.loc[uid]
        if any(row[c] != before[c] for c in ("name", "email", "user_type", "active")):
            try:
                update_user(
                    uid,
                    row["name"],
                    row["email"],
                    row["user_type"],
                    bool(row["active"]),
                )
                n_upd += 1
            except UserError as exc:
                errors.append(f"{row['email']}: {exc}")
    st.session_state["users_msg"] = (n_upd, n_del, errors)
    _reset_editor()


def render_users() -> None:
    seeded = ensure_users()
    if seeded:
        st.toast(f"Users created from the mailing list: {seeded} Admin(s).")
    users = list_users()

    st.markdown("#### 👥 Users")
    counts = Counter(u["user_type"] for u in users if u["active"])
    st.caption(
        f"{len(users)} user{'s' if len(users) != 1 else ''} · "
        + " · ".join(
            f"{counts.get(t, 0)} {t}{'s' if counts.get(t, 0) != 1 else ''}"
            for t in USER_TYPES
        )
        + ". Each user signs in with their email and password. Admins see "
        "every feature; other user types see Home and Clinical Trials."
    )

    msg = st.session_state.pop("users_msg", None)
    if msg:
        n_upd, n_del, errors = msg
        if n_upd or n_del:
            st.success(f"Saved: {n_upd} updated, {n_del} deleted.")
        for e in errors:
            st.error(e)

    # ── Add a user / import ─────────────────────────────────────
    with st.form("users_add_form", clear_on_submit=True, border=True):
        st.markdown("**Add a user**")
        c1, c2, c3, c4 = st.columns([1.3, 1.6, 1, 0.7], vertical_alignment="bottom")
        name = c1.text_input("Name", placeholder="Jane Smith")
        email = c2.text_input("Email", placeholder="jane@example.com")
        utype = c3.selectbox(
            "User type", USER_TYPES, index=USER_TYPES.index("Physician")
        )
        submitted = c4.form_submit_button("➕ Add", use_container_width=True)
    if submitted:
        try:
            add_user(name, email, utype)
            st.session_state["users_flash"] = f"Added {name.strip()} as {utype}."
            _reset_editor()
            st.rerun()  # redraw the counts and the list with the new user
        except UserError as exc:
            st.error(str(exc))
    flash = st.session_state.pop("users_flash", None)
    if flash:
        st.success(flash)

    with st.popover("📥 Import from mailing list"):
        st.caption(
            "Adds everyone on the email mailing list who is not a user yet. "
            "Existing users are not changed."
        )
        imp_type = st.selectbox("Add them as", USER_TYPES, key="users_import_type")
        if st.button("Import", key="users_import_btn", type="primary"):
            n = import_mailing_list(imp_type)
            st.session_state["users_flash"] = (
                f"Imported {n} user(s) as {imp_type}."
                if n
                else "Everyone on the mailing list is already a user."
            )
            _reset_editor()
            st.rerun()

    # ── Edit the list ───────────────────────────────────────────
    if not users:
        st.info("No users yet. Add one above.")
        return
    _render_change_type(users)
    type_filter = st.pills(
        "Show",
        USER_TYPES,
        selection_mode="multi",
        key="users_type_filter",
        on_change=_reset_editor,
        help="Filter by user type (none selected = all)",
    )
    original = pd.DataFrame(users)[_COLS]
    shown = (
        original[original["user_type"].isin(type_filter)] if type_filter else original
    )
    shown = shown.assign(delete=False).reset_index(drop=True)
    edited = st.data_editor(
        shown,
        key=_EDITOR_KEY,
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        column_order=[
            "name",
            "email",
            "user_type",
            "active",
            "has_password",
            "last_login_ts",
            "source",
            "created_ts",
            "delete",
        ],
        column_config={
            "name": st.column_config.TextColumn("Name", required=True),
            "email": st.column_config.TextColumn("Email", required=True),
            "user_type": st.column_config.SelectboxColumn(
                "User type", options=USER_TYPES, required=True
            ),
            "active": st.column_config.CheckboxColumn(
                "Active", help="Inactive users are kept but marked as not current"
            ),
            "has_password": st.column_config.CheckboxColumn(
                "Password set",
                disabled=True,
                help="Users without a password create one from a link by email",
            ),
            "last_login_ts": st.column_config.DatetimeColumn(
                "Last sign-in",
                disabled=True,
                format="MMM D, YYYY h:mm a",
                timezone=os.getenv("SEND_TIMEZONE", "").strip() or "America/New_York",
            ),
            "source": st.column_config.TextColumn("Added from", disabled=True),
            "created_ts": st.column_config.DatetimeColumn(
                "Added", disabled=True, format="MMM D, YYYY"
            ),
            "delete": st.column_config.CheckboxColumn(
                "Delete", help="Tick, then Save changes, to delete the user"
            ),
        },
    )
    changed = not edited.drop(columns=["delete"]).equals(
        shown.drop(columns=["delete"])
    ) or bool(edited["delete"].any())
    n_del = int(edited["delete"].sum())
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    c1.button(
        "💾 Save changes",
        key="users_save_btn",
        type="primary",
        disabled=not changed,
        on_click=_save_changes,
        args=(edited, original),
        use_container_width=True,
    )
    if n_del:
        c2.warning(f"{n_del} user(s) will be deleted when you save.")
    elif changed:
        c2.caption("● Unsaved changes")

    _render_view_as(users)
    _render_password_links(users)


def _change_type(uid: int, label: str) -> None:
    new_type = st.session_state.get("users_type_new")
    try:
        set_user_type(uid, new_type)
        st.session_state["users_flash"] = f"{label} is now {new_type}."
    except UserError as exc:
        st.session_state["users_type_err"] = str(exc)
    _reset_editor()


def _render_change_type(users) -> None:
    """Pick a user and a new user type from dropdowns; applies straight away."""
    from src.ui.login import real_user

    by_id = {u["id"]: u for u in users}
    with st.container(border=True):
        st.markdown("**🔁 Change a user's type**")
        c1, c2, c3 = st.columns([2.4, 1.2, 0.9], vertical_alignment="bottom")
        uid = c1.selectbox(
            "User",
            list(by_id),
            key="users_type_user",
            format_func=lambda i: (
                f"{by_id[i]['name']} · {by_id[i]['email']} · {by_id[i]['user_type']}"
                + ("" if by_id[i]["active"] else " (inactive)")
            ),
        )
        cur = by_id[uid]["user_type"]
        if st.session_state.get("users_type_for") != uid:
            # Start the type dropdown at the picked user's current type
            st.session_state["users_type_for"] = uid
            st.session_state["users_type_new"] = cur
        new_type = c2.selectbox("New user type", USER_TYPES, key="users_type_new")
        c3.button(
            "Change type",
            key="users_type_btn",
            type="primary",
            disabled=new_type == cur,
            on_click=_change_type,
            args=(uid, by_id[uid]["name"]),
            use_container_width=True,
        )
        me = real_user() or {}
        if new_type != cur and by_id[uid]["email"] == me.get("email"):
            st.warning(
                "This is you. If you stop being an Admin you'll lose Settings and "
                "every page except Home and Clinical Trials."
            )
        err = st.session_state.pop("users_type_err", None)
        if err:
            st.error(err)
        st.caption(
            "Admins see every feature; other types see Home and Clinical Trials. "
            "The change applies on the user's next click. You can also change "
            "types in the table below and press Save changes."
        )


def _render_view_as(users) -> None:
    """A 👁 View as button next to each user an Admin can view the site as."""
    from src.ui.login import can_view_as, start_view_as

    st.markdown("**👁 View the site as a user**")
    st.caption(
        "See exactly what a user sees. A bar at the top of every page shows "
        "who you're viewing as, with a button to stop. Admins aren't listed: "
        "they see what you see, apart from their own newsletters."
    )
    others = [u for u in users if can_view_as(u)]
    if not others:
        st.info("No active users who aren't Admins.")
        return
    box = st.container(height=320) if len(others) > 7 else st.container()
    with box:
        for u in others:
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            c1.markdown(
                f"{u['name']} · {u['email']} · <small>{u['user_type']}</small>",
                unsafe_allow_html=True,
            )
            c2.button(
                "👁 View as",
                key=f"view_as_{u['id']}",
                on_click=start_view_as,
                args=(u["id"],),
                use_container_width=True,
                help=f"Use the site as {u['name']} sees it",
            )


def _render_password_links(users) -> None:
    """Email a user a link to create or reset their password."""
    from src.ui.login import base_url, current_user

    active = [u for u in users if u["active"]]
    st.markdown("**🔑 Password reset**")
    st.caption(
        "Emails the user a link to create a password (if they don't have one) or "
        f"reset it. The link works once and expires in {ADMIN_LINK_HOURS} hours. "
        "Their current password keeps working until they use it."
    )
    if not active:
        st.info("No active users.")
        return
    by_id = {u["id"]: u for u in active}
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    uid = c1.selectbox(
        "User",
        list(by_id),
        key="users_pw_user",
        format_func=lambda i: (
            f"{by_id[i]['name']} · {by_id[i]['email']} · "
            + ("password set" if by_id[i]["has_password"] else "no password yet")
        ),
    )
    if c2.button(
        "📧 Email reset link",
        key="users_pw_send",
        type="primary",
        use_container_width=True,
    ):
        url = base_url()
        me = current_user() or {}
        if not url:
            st.error("Can't build the link: set APP_BASE_URL to the app's address.")
            return
        try:
            to = admin_send_link(uid, url, admin_email=me.get("email", ""))
        except AuthError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"The email could not be sent: {exc}")
            return
        kind = "reset" if by_id[uid]["has_password"] else "set-up"
        st.success(f"Sent a password {kind} link to {to}.")
