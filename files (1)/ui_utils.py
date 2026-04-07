# ==============================================================================
#  ui_utils.py  —  Reusable Streamlit UI Components
# ==============================================================================

from typing import Optional, Dict, Any, Callable
import pandas as pd
import streamlit as st
from config import ACCENT, CARD_BG, PAGE_BG, GENRE_COLOURS


# ──────────────────────────────────────────────────────────────────────────────
#  Global CSS
# ──────────────────────────────────────────────────────────────────────────────

def inject_global_css() -> None:
    st.markdown(
        f"""
        <style>
        /* ── Base layout ─────────────────────────────────────── */
        .stApp {{
            background-color: {PAGE_BG};
            color: #f0f0f0;
        }}
        [data-testid="stSidebar"] {{
            background: #111122 !important;
            border-right: 1px solid #2a2a4a;
        }}
        [data-testid="stSidebar"] * {{
            color: #e0e0e0 !important;
        }}

        /* ── Buttons ──────────────────────────────────────────── */
        .stButton > button {{
            background: {ACCENT};
            color: white !important;
            border: none;
            border-radius: 8px;
            padding: 0.45rem 1.1rem;
            font-weight: 600;
            font-size: 0.88rem;
            transition: opacity 0.2s;
        }}
        .stButton > button:hover {{
            opacity: 0.88;
        }}

        /* ── Movie Card ───────────────────────────────────────── */
        .movie-card {{
            background: {CARD_BG};
            border-radius: 12px;
            padding: 14px;
            margin-bottom: 12px;
            border: 1px solid #2a2a4a;
            transition: transform 0.15s, box-shadow 0.15s;
            height: 100%;
        }}
        .movie-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 8px 24px rgba(229,9,20,0.25);
            border-color: {ACCENT};
        }}
        .movie-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 4px;
            line-height: 1.3;
        }}
        .movie-meta {{
            font-size: 0.76rem;
            color: #aaaacc;
            margin-bottom: 6px;
        }}
        .movie-overview {{
            font-size: 0.80rem;
            color: #c0c0d8;
            line-height: 1.5;
            display: -webkit-box;
            -webkit-line-clamp: 3;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }}
        .genre-badge {{
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.70rem;
            font-weight: 600;
            margin: 2px 2px 6px 0;
        }}
        .score-bar-label {{
            font-size: 0.72rem;
            color: #aaa;
            margin-bottom: 2px;
        }}

        /* ── Section headers ──────────────────────────────────── */
        .section-header {{
            font-size: 1.4rem;
            font-weight: 800;
            color: #ffffff;
            padding-bottom: 6px;
            border-bottom: 3px solid {ACCENT};
            margin-bottom: 18px;
        }}
        .rank-badge {{
            background: {ACCENT};
            color: white;
            font-size: 0.65rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 4px;
            margin-right: 8px;
            vertical-align: middle;
        }}

        /* ── Progress / stat cards ────────────────────────────── */
        .stat-card {{
            background: #1a1a2e;
            border-radius: 10px;
            padding: 18px;
            text-align: center;
            border: 1px solid #2a2a4a;
        }}
        .stat-number {{
            font-size: 2rem;
            font-weight: 800;
            color: {ACCENT};
        }}
        .stat-label {{
            font-size: 0.78rem;
            color: #aaa;
            margin-top: 4px;
        }}

        /* ── Input fields ─────────────────────────────────────── */
        .stTextInput > div > input,
        .stSelectbox > div > div {{
            background: #1a1a2e !important;
            color: #f0f0f0 !important;
            border: 1px solid #2a2a4a !important;
            border-radius: 8px !important;
        }}
        .stTextArea > div > textarea {{
            background: #1a1a2e !important;
            color: #f0f0f0 !important;
            border: 1px solid #2a2a4a !important;
            border-radius: 8px !important;
        }}

        /* ── Poster placeholder ───────────────────────────────── */
        .poster-placeholder {{
            width: 100%;
            aspect-ratio: 2/3;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 2.5rem;
            margin-bottom: 10px;
        }}

        /* ── Progress unlock bar ──────────────────────────────── */
        .unlock-bar-container {{
            background: #1a1a2e;
            border-radius: 20px;
            height: 12px;
            width: 100%;
            margin: 8px 0;
            overflow: hidden;
            border: 1px solid #2a2a4a;
        }}
        .unlock-bar-fill {{
            height: 100%;
            border-radius: 20px;
            background: linear-gradient(90deg, {ACCENT}, #ff6b35);
            transition: width 0.5s ease;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Movie Card Component
# ──────────────────────────────────────────────────────────────────────────────

def movie_card(
    movie: Dict[str, Any],
    show_score: bool = False,
    show_reason: bool = False,
    watched_ids: set = None,
    on_watch: Optional[Callable] = None,
    key_prefix: str = "",
) -> None:
    """Render a single movie card inside a Streamlit column."""
    watched_ids = watched_ids or set()
    mid = str(movie.get("movie_id", ""))
    is_watched = mid in watched_ids

    # Genre badges HTML
    genres = [g.strip() for g in str(movie.get("genre", "")).split(",") if g.strip()]
    badge_html = "".join(
        f'<span class="genre-badge" style="background:{GENRE_COLOURS.get(g, "#555")}22;'
        f'color:{GENRE_COLOURS.get(g, "#aaa")};border:1px solid {GENRE_COLOURS.get(g, "#555")}55">'
        f'{g}</span>'
        for g in genres[:3]
    )

    # Poster or emoji placeholder
    poster_url = movie.get("poster_url", "")
    if poster_url and str(poster_url).startswith("http"):
        poster_html = f'<img src="{poster_url}" style="width:100%;aspect-ratio:2/3;object-fit:cover;border-radius:8px;margin-bottom:8px;">'
    else:
        genre_colour = GENRE_COLOURS.get(genres[0] if genres else "Other", "#333")
        poster_html = (
            f'<div class="poster-placeholder" '
            f'style="background:linear-gradient(135deg,{genre_colour}33,{CARD_BG});">🎬</div>'
        )

    rating   = movie.get("rating", 0)
    year     = movie.get("release_year", "")
    runtime  = movie.get("runtime", 0)
    wc       = movie.get("watch_count", 0)
    stars    = "⭐" * int(round(rating / 2)) if rating else ""

    score_html = ""
    if show_score and "final_score" in movie:
        pct = int(min(max(float(movie["final_score"]) * 100, 0), 100))
        score_html = f"""
        <div class="score-bar-label">Match: {pct}%</div>
        <div class="unlock-bar-container">
          <div class="unlock-bar-fill" style="width:{pct}%"></div>
        </div>
        """

    reason_html = ""
    if show_reason and movie.get("rec_reason"):
        reason_html = f'<div style="font-size:0.70rem;color:#e50914;margin-top:6px;font-style:italic;">💡 {movie["rec_reason"]}</div>'

    watched_badge = '<span style="color:#2ecc71;font-size:0.72rem;">✔ Watched</span>' if is_watched else ""

    st.markdown(
        f"""
        <div class="movie-card">
            {poster_html}
            {badge_html}
            <div class="movie-title">{movie.get("title", "Unknown")}</div>
            <div class="movie-meta">
                {f"{year}  ·  " if year else ""}{f"{runtime} min  ·  " if runtime else ""}
                {f"⭐ {rating:.1f}" if rating else ""}
                &nbsp;{f"· 👁 {wc:,}" if wc else ""}
                &nbsp;{watched_badge}
            </div>
            <div class="movie-overview">{movie.get("overview", "")}</div>
            {score_html}
            {reason_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action buttons
    col_a, col_b = st.columns(2)
    with col_a:
        label = "✔ Watched" if is_watched else "➕ Mark Watched"
        if st.button(label, key=f"{key_prefix}_watch_{mid}", use_container_width=True):
            if on_watch:
                on_watch(movie, "unwatch" if is_watched else "watch")
    with col_b:
        if st.button("ℹ Info", key=f"{key_prefix}_info_{mid}", use_container_width=True):
            _show_movie_detail_modal(movie)


def _show_movie_detail_modal(movie: Dict[str, Any]) -> None:
    """Show expanded movie info in a Streamlit expander."""
    with st.expander(f"📽 {movie.get('title', 'Movie Details')}", expanded=True):
        c1, c2 = st.columns([1, 2])
        with c1:
            poster_url = movie.get("poster_url", "")
            if poster_url and str(poster_url).startswith("http"):
                st.image(poster_url, use_column_width=True)
            else:
                st.markdown(
                    '<div style="font-size:4rem;text-align:center;padding:20px;">🎬</div>',
                    unsafe_allow_html=True,
                )
        with c2:
            st.markdown(f"### {movie.get('title', '')}")
            st.markdown(f"**Genre:** {movie.get('genre', 'N/A')}")
            st.markdown(f"**Year:** {movie.get('release_year', 'N/A')}")
            st.markdown(f"**Rating:** ⭐ {movie.get('rating', 'N/A')}")
            st.markdown(f"**Runtime:** {movie.get('runtime', 'N/A')} min")
            st.markdown(f"**Director:** {movie.get('director', 'N/A')}")
            st.markdown(f"**Cast:** {movie.get('cast', 'N/A')}")
            st.markdown(f"**Language:** {movie.get('language', 'N/A')}")
            st.markdown(f"**Watch Count:** 👁 {int(movie.get('watch_count', 0)):,}")
        st.markdown("**Overview:**")
        st.info(movie.get("overview", "No overview available."))


# ──────────────────────────────────────────────────────────────────────────────
#  Grid Renderer
# ──────────────────────────────────────────────────────────────────────────────

def render_movie_grid(
    df: pd.DataFrame,
    cols: int = 3,
    show_score: bool = False,
    show_reason: bool = False,
    watched_ids: set = None,
    on_watch: Optional[Callable] = None,
    key_prefix: str = "grid",
) -> None:
    """Render a DataFrame of movies as a responsive card grid."""
    if df.empty:
        st.info("No movies to display.")
        return

    rows = [df.iloc[i : i + cols] for i in range(0, len(df), cols)]
    for row in rows:
        columns = st.columns(cols)
        for col, (_, movie) in zip(columns, row.iterrows()):
            with col:
                movie_card(
                    movie.to_dict(),
                    show_score=show_score,
                    show_reason=show_reason,
                    watched_ids=watched_ids,
                    on_watch=on_watch,
                    key_prefix=f"{key_prefix}_{movie['movie_id']}",
                )


# ──────────────────────────────────────────────────────────────────────────────
#  Stat Card Row
# ──────────────────────────────────────────────────────────────────────────────

def stat_card(number: Any, label: str) -> str:
    return f"""
    <div class="stat-card">
        <div class="stat-number">{number}</div>
        <div class="stat-label">{label}</div>
    </div>
    """


# ──────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar() -> None:
    from auth import logout
    from config import APP_TITLE

    with st.sidebar:
        st.markdown(
            f'<div style="font-size:1.4rem;font-weight:800;color:#e50914;margin-bottom:4px;">'
            f'{APP_TITLE}</div>',
            unsafe_allow_html=True,
        )
        display = st.session_state.get("display_name", "User")
        watched_count = len(st.session_state.get("watched_ids", set()))
        st.markdown(
            f'<div style="font-size:0.85rem;color:#aaa;">👤 {display} &nbsp;·&nbsp; '
            f'🎬 {watched_count} watched</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        st.page_link("app.py",                       label="🔐 Login / Home",       )
        st.page_link("pages/1_Home.py",               label="🏠 Popular Movies",     )
        st.page_link("pages/2_Recommendations.py",    label="🎯 My Recommendations", )
        st.page_link("pages/3_Prompt_Search.py",      label="💬 Ask for a Movie",    )
        st.page_link("pages/4_Watched.py",            label="✅ Watched List",       )

        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            logout()
            st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
#  Unlock Progress Bar
# ──────────────────────────────────────────────────────────────────────────────

def unlock_progress_bar(watched: int, required: int = 5) -> None:
    pct = min(int(watched / required * 100), 100)
    remaining = max(required - watched, 0)
    st.markdown(
        f"""
        <div style="margin:12px 0 20px 0;">
          <div style="font-size:0.82rem;color:#aaa;margin-bottom:4px;">
            🔒 Personalised recommendations unlock at {required} movies watched
            — <b style="color:#e50914;">{remaining} more to go!</b>
          </div>
          <div class="unlock-bar-container">
            <div class="unlock-bar-fill" style="width:{pct}%"></div>
          </div>
          <div style="font-size:0.70rem;color:#666;margin-top:3px;">{watched}/{required} movies</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
