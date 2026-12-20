"""Password / access-token login for the dashboard.

No credentials are stored in code or YAML.  Configure one or more of these
environment variables (or ``dashboard/.env``):

* ``DASHBOARD_PASSWORD``      plain password (hashed in memory for comparison)
* ``DASHBOARD_PASSWORD_HASH`` PBKDF2 hash produced by
  ``python -m etf_dashboard.auth --hash``
* ``DASHBOARD_ACCESS_TOKEN``  long random token accepted in the password box

If auth is enabled and no credential is configured the dashboard fails closed
and explains how to configure one.  Set ``DASHBOARD_AUTH_ENABLED=false`` only
for local development on localhost.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from typing import Any

ALGORITHM = "pbkdf2_sha256"
ITERATIONS = 260_000
SESSION_KEY = "etf_dashboard_auth"


def hash_password(password: str, *, iterations: int = ITERATIONS, salt: str | None = None) -> str:
    """Return ``pbkdf2_sha256$iterations$salt$hash`` for ``password``."""
    if not password:
        raise ValueError("password must not be empty")
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), iterations)
    return f"{ALGORITHM}${iterations}${salt_hex}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    """Constant-time verification of a password against a stored hash."""
    try:
        algorithm, iterations, salt_hex, expected_hex = encoded.split("$")
        if algorithm != ALGORITHM:
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def credentials_configured() -> bool:
    return any(
        os.environ.get(name)
        for name in ("DASHBOARD_PASSWORD", "DASHBOARD_PASSWORD_HASH", "DASHBOARD_ACCESS_TOKEN")
    )


def check_credentials(supplied: str) -> bool:
    """Return True if ``supplied`` matches any configured credential."""
    if not supplied:
        return False
    supplied = supplied.strip()
    if not supplied:
        return False
    token = os.environ.get("DASHBOARD_ACCESS_TOKEN", "")
    if token and hmac.compare_digest(supplied, token):
        return True
    password = os.environ.get("DASHBOARD_PASSWORD", "")
    if password and hmac.compare_digest(supplied, password):
        return True
    encoded = os.environ.get("DASHBOARD_PASSWORD_HASH", "")
    if encoded and verify_password(supplied, encoded):
        return True
    return False


def session_valid(state: dict[str, Any], now: float | None = None) -> bool:
    auth = state.get(SESSION_KEY)
    if not isinstance(auth, dict):
        return False
    expires = float(auth.get("expires", 0))
    return (time.time() if now is None else now) < expires


def mark_session(state: dict[str, Any], *, minutes: int, now: float | None = None) -> None:
    current = time.time() if now is None else now
    state[SESSION_KEY] = {"expires": current + max(1, int(minutes)) * 60, "user": "dashboard"}


def clear_session(state: dict[str, Any]) -> None:
    state.pop(SESSION_KEY, None)


def require_login(cfg: Any) -> None:
    """Streamlit login gate.  Stops the page until the user authenticates."""
    import streamlit as st

    state = st.session_state
    if not cfg.auth_enabled:
        return
    if session_valid(state):
        return

    from .theme import apply_css

    apply_css(cfg.default_theme)
    st.markdown(
        "<div class='etf-login'><h2 style='margin-top:0'>ETF Trading Monitor</h2>"
        "<p class='etf-muted'>Read-only monitoring dashboard. Sign in to continue.</p></div>",
        unsafe_allow_html=True,
    )
    if not credentials_configured():
        st.error(
            "Dashboard login is enabled but no credentials are configured. "
            "Set DASHBOARD_PASSWORD, DASHBOARD_PASSWORD_HASH or DASHBOARD_ACCESS_TOKEN in "
            "`dashboard/.env` (see `.env.example`). For local-only testing on localhost you "
            "may set DASHBOARD_AUTH_ENABLED=false."
        )
        st.stop()

    with st.form("etf_login_form", clear_on_submit=False):
        supplied = st.text_input("Password or access token", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
    if submitted:
        if check_credentials(supplied):
            mark_session(state, minutes=cfg.auth_session_minutes)
            st.rerun()
        else:
            time.sleep(0.4)
            st.error("Invalid credentials.")
    st.caption("Credentials come from environment variables / dashboard/.env; nothing is stored in code.")
    st.stop()


def logout_button() -> None:
    import streamlit as st

    if st.sidebar.button("Log out", use_container_width=True, key="etf_logout"):
        clear_session(st.session_state)
        st.rerun()


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Hash a dashboard password")
    parser.add_argument("--hash", action="store_true", help="print a PBKDF2 hash for a password")
    args = parser.parse_args()
    if args.hash:
        import getpass

        password = getpass.getpass("Password: ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Passwords do not match.")
            return 1
        print(hash_password(password))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
