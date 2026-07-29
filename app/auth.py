
import os
from typing import Optional, Tuple

import streamlit as st
from supabase import create_client, Client

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

_admin_client: Optional[Client] = None


def get_supabase_client() -> Client:
    """One client per browser session (st.session_state), NOT a module-level
    global. A global client would be shared across every concurrent user on
    the same server process — once a session's auth token is set on it,
    every other user's requests would ride on that same authenticated
    session. Keeping it in session_state keeps each user's client isolated.

    This client uses the anon key and is used ONLY for auth (sign up, sign
    in, session restore) — not for database reads/writes. See
    get_admin_client() for those.
    """
    if "_supabase_client" not in st.session_state:
        if not SUPABASE_URL or not SUPABASE_ANON_KEY:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_ANON_KEY must be set in your environment (.env)."
            )
        st.session_state._supabase_client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
    return st.session_state._supabase_client


def get_admin_client() -> Client:
    """A single shared client using the SERVICE ROLE key, used for all
    server-side database reads/writes (chat history persistence).

    Unlike get_supabase_client(), this is safe to share as a module-level
    singleton: it's never tied to any individual user's auth session (it
    has no session state at all — it authenticates as the service role on
    every request), so there's no cross-user leakage risk the way there
    would be with a per-user JWT-bearing client.

    This bypasses RLS entirely. Every caller MUST explicitly filter/scope
    by the correct user_id — the database will not enforce it for you here.
    """
    global _admin_client
    if _admin_client is None:
        if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in your "
                "environment (.env) to persist chat history."
            )
        _admin_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    return _admin_client


def sign_up(email: str, password: str) -> Tuple[bool, str]:
    """Returns (success, message)."""
    client = get_supabase_client()
    try:
        client.auth.sign_up({"email": email, "password": password})
        return True, (
            "Account created. Check your inbox to confirm your email, then log in."
        )
    except Exception as e:
        return False, _friendly_error(e)


def sign_in(email: str, password: str):
    """Returns (success, session_or_None, message)."""
    client = get_supabase_client()
    try:
        result = client.auth.sign_in_with_password(
            {"email": email, "password": password}
        )
        return True, result.session, ""
    except Exception as e:
        return False, None, _friendly_error(e)


def sign_out() -> None:
    try:
        client = get_supabase_client()
        client.auth.sign_out()
    except Exception:
        pass
    finally:
        st.session_state.pop("_supabase_client", None)


def restore_session(access_token: str, refresh_token: str):
    """Re-hydrate a Supabase session from tokens persisted in a browser
    cookie, so a page refresh doesn't force the user to log in again.
    Returns the user object, or None if the tokens are no longer valid.
    """
    client = get_supabase_client()
    try:
        result = client.auth.set_session(access_token, refresh_token)
        return result.session
    except Exception:
        return None


def _friendly_error(e: Exception) -> str:
    msg = str(e)
    if "Invalid login credentials" in msg:
        return "Incorrect email or password."
    if "User already registered" in msg:
        return "An account with this email already exists. Try logging in instead."
    if "Password should be" in msg:
        return "Password is too weak — use at least 6 characters."
    return "Something went wrong. Please try again."