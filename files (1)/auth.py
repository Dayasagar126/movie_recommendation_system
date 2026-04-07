# ==============================================================================
#  auth.py  —  User Authentication, Session State & Watch-History Management
# ==============================================================================

import json
import hashlib
import os
from datetime import datetime
from typing import Optional, Dict, Any, List

import streamlit as st
from config import USER_PROFILES_PATH


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def _load_db() -> Dict[str, Any]:
    if not os.path.exists(USER_PROFILES_PATH):
        return {}
    with open(USER_PROFILES_PATH, "r") as f:
        return json.load(f)


def _save_db(db: Dict[str, Any]) -> None:
    with open(USER_PROFILES_PATH, "w") as f:
        json.dump(db, f, indent=2)


# ──────────────────────────────────────────────────────────────────────────────
#  Account Operations
# ──────────────────────────────────────────────────────────────────────────────

def register_user(username: str, password: str, display_name: str = "") -> tuple[bool, str]:
    """Create a new user account. Returns (success, message)."""
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    db = _load_db()
    if username.lower() in {k.lower() for k in db}:
        return False, "Username already exists. Please choose another."

    db[username] = {
        "password_hash": _hash_password(password),
        "display_name": display_name or username,
        "created_at": datetime.now().isoformat(),
        "watched": [],           # list of {movie_id, title, genre, watched_at, rating}
        "preferences": {},       # {genre: weight}  updated as user watches
    }
    _save_db(db)
    return True, "Account created successfully! You can now log in."


def login_user(username: str, password: str) -> tuple[bool, str]:
    """Validate credentials. Returns (success, message)."""
    db = _load_db()
    if username not in db:
        return False, "Username not found."
    if db[username]["password_hash"] != _hash_password(password):
        return False, "Incorrect password."
    return True, "Login successful!"


def get_user_profile(username: str) -> Optional[Dict[str, Any]]:
    db = _load_db()
    return db.get(username)


# ──────────────────────────────────────────────────────────────────────────────
#  Watch History
# ──────────────────────────────────────────────────────────────────────────────

def mark_watched(username: str, movie: Dict[str, Any], rating: Optional[int] = None) -> None:
    """Add a movie to the user's watched list (idempotent — updates rating if re-added)."""
    db = _load_db()
    if username not in db:
        return

    watched = db[username]["watched"]
    # Check if already present
    existing = next((w for w in watched if str(w["movie_id"]) == str(movie.get("movie_id", ""))), None)
    if existing:
        if rating is not None:
            existing["rating"] = rating
            existing["watched_at"] = datetime.now().isoformat()
    else:
        watched.append({
            "movie_id":  str(movie.get("movie_id", "")),
            "title":     movie.get("title", "Unknown"),
            "genre":     movie.get("genre", ""),
            "overview":  movie.get("overview", ""),
            "watched_at": datetime.now().isoformat(),
            "rating":    rating,
        })

    # Update genre preferences
    genre = movie.get("genre", "")
    prefs = db[username].get("preferences", {})
    for g in str(genre).split(","):
        g = g.strip()
        prefs[g] = prefs.get(g, 0) + 1
    db[username]["preferences"] = prefs
    db[username]["watched"] = watched
    _save_db(db)

    # Mirror to session state
    if "watched_ids" in st.session_state:
        st.session_state.watched_ids.add(str(movie.get("movie_id", "")))


def unmark_watched(username: str, movie_id: str) -> None:
    """Remove a movie from the user's watched list."""
    db = _load_db()
    if username not in db:
        return
    db[username]["watched"] = [
        w for w in db[username]["watched"] if str(w["movie_id"]) != str(movie_id)
    ]
    _save_db(db)
    if "watched_ids" in st.session_state:
        st.session_state.watched_ids.discard(str(movie_id))


def get_watched_movies(username: str) -> List[Dict[str, Any]]:
    profile = get_user_profile(username)
    if not profile:
        return []
    return profile.get("watched", [])


def update_rating(username: str, movie_id: str, rating: int) -> None:
    db = _load_db()
    if username not in db:
        return
    for w in db[username]["watched"]:
        if str(w["movie_id"]) == str(movie_id):
            w["rating"] = rating
            break
    _save_db(db)


# ──────────────────────────────────────────────────────────────────────────────
#  Session-State Helpers
# ──────────────────────────────────────────────────────────────────────────────

def init_session() -> None:
    """Initialise all session-state keys on first run."""
    defaults = {
        "logged_in":        False,
        "username":         "",
        "display_name":     "",
        "watched_ids":      set(),      # fast O(1) lookup
        "selected_genre":   "All",
        "search_query":     "",
        "page":             "login",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def set_logged_in(username: str) -> None:
    profile = get_user_profile(username)
    st.session_state.logged_in    = True
    st.session_state.username     = username
    st.session_state.display_name = profile.get("display_name", username) if profile else username
    st.session_state.watched_ids  = {
        str(w["movie_id"]) for w in (profile.get("watched", []) if profile else [])
    }


def logout() -> None:
    for key in ["logged_in", "username", "display_name", "watched_ids"]:
        if key in st.session_state:
            del st.session_state[key]
    init_session()


def require_login() -> bool:
    """
    Call at the top of every page.
    Returns True if user is logged in, otherwise renders a warning and returns False.
    """
    init_session()
    if not st.session_state.get("logged_in", False):
        st.warning("⚠️  Please log in first.  Go to the main page.")
        st.stop()
        return False
    return True
