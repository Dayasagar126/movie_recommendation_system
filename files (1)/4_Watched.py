# ==============================================================================
#  pages/4_Watched.py  —  Watch History, Ratings & Analytics
# ==============================================================================

from datetime import datetime
from collections import Counter

import pandas as pd
import streamlit as st

from config import APP_TITLE, ACCENT
from auth import require_login, get_watched_movies, unmark_watched, update_rating
from ui_utils import inject_global_css, render_sidebar, stat_card

st.set_page_config(
    page_title=f"Watched List — {APP_TITLE}", page_icon="✅", layout="wide"
)
inject_global_css()
require_login()
render_sidebar()

username    = st.session_state.username
watched_ids = st.session_state.get("watched_ids", set())

# ── Load watched movies ────────────────────────────────────────────────────────
watched_movies = get_watched_movies(username)

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="margin-bottom:24px;">
        <div style="font-size:1.8rem;font-weight:900;color:#fff;">✅ My Watched List</div>
        <div style="font-size:0.88rem;color:#aaa;margin-top:4px;">
            Your complete movie history · Rate movies to improve recommendations
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Empty state ───────────────────────────────────────────────────────────────
if not watched_movies:
    st.markdown(
        """
        <div style="background:#1a1a2e;border-radius:14px;padding:48px;text-align:center;
                    border:1px dashed #2a2a4a;margin:30px 0;">
            <div style="font-size:3.5rem;margin-bottom:12px;">🎬</div>
            <div style="font-size:1.2rem;font-weight:700;color:#fff;margin-bottom:8px;">
                Nothing watched yet!
            </div>
            <div style="color:#aaa;font-size:0.88rem;">
                Head to the Home page, browse movies, and click ➕ Mark Watched.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("🏠 Go to Home", use_container_width=False):
        st.switch_page("pages/1_Home.py")
    st.stop()

# ── Build DataFrame from watch history ────────────────────────────────────────
wdf = pd.DataFrame(watched_movies)
wdf["watched_at"] = pd.to_datetime(wdf["watched_at"], errors="coerce")
wdf["rating"]     = pd.to_numeric(wdf.get("rating", 0), errors="coerce").fillna(0)
wdf["primary_genre"] = wdf["genre"].str.split(",").str[0].str.strip()
wdf = wdf.sort_values("watched_at", ascending=False).reset_index(drop=True)

# ── Stats row ──────────────────────────────────────────────────────────────────
genre_counts  = Counter(wdf["primary_genre"].tolist())
top_genre     = genre_counts.most_common(1)[0][0] if genre_counts else "—"
rated_count   = int((wdf["rating"] > 0).sum())
avg_rating    = wdf[wdf["rating"] > 0]["rating"].mean() if rated_count > 0 else 0

sc1, sc2, sc3, sc4 = st.columns(4)
with sc1:
    st.markdown(stat_card(len(wdf), "Total Watched"), unsafe_allow_html=True)
with sc2:
    st.markdown(stat_card(top_genre, "Top Genre"), unsafe_allow_html=True)
with sc3:
    st.markdown(stat_card(f"{avg_rating:.1f} ⭐" if avg_rating else "—", "Avg Your Rating"), unsafe_allow_html=True)
with sc4:
    st.markdown(stat_card(rated_count, "Rated Movies"), unsafe_allow_html=True)

st.divider()

# ── Genre analytics panel ─────────────────────────────────────────────────────
with st.expander("📊 My Taste Analytics", expanded=True):
    tab_genre, tab_timeline, tab_ratings = st.tabs(
        ["🎭 Genre Breakdown", "📅 Watch Timeline", "⭐ My Ratings"]
    )

    with tab_genre:
        st.markdown("**Movies watched by genre:**")
        genre_df = pd.DataFrame(
            genre_counts.most_common(), columns=["Genre", "Count"]
        ).head(15)
        if not genre_df.empty:
            # Horizontal bar chart
            st.bar_chart(genre_df.set_index("Genre")["Count"])

            # Genre distribution text summary
            total = genre_df["Count"].sum()
            st.markdown(
                " &nbsp;·&nbsp; ".join(
                    f'<span style="color:#e50914;font-weight:700;">{row["Genre"]}</span> '
                    f'<span style="color:#aaa;font-size:0.78rem;">({row["Count"]} · {row["Count"]/total*100:.0f}%)</span>'
                    for _, row in genre_df.iterrows()
                ),
                unsafe_allow_html=True,
            )

    with tab_timeline:
        st.markdown("**Movies watched over time:**")
        timeline_df = (
            wdf.dropna(subset=["watched_at"])
            .set_index("watched_at")
            .resample("W")["title"]
            .count()
            .reset_index()
            .rename(columns={"title": "Movies Watched", "watched_at": "Week"})
        )
        if not timeline_df.empty and len(timeline_df) > 1:
            st.area_chart(timeline_df.set_index("Week")["Movies Watched"])
        else:
            st.caption("Watch more movies over time to see a timeline chart.")

    with tab_ratings:
        st.markdown("**Your personal rating distribution:**")
        rated = wdf[wdf["rating"] > 0].copy()
        if rated.empty:
            st.info("You haven't rated any movies yet. Rate them below!")
        else:
            rating_dist = (
                rated["rating"]
                .apply(lambda r: int(r))
                .value_counts()
                .sort_index()
                .reset_index()
                .rename(columns={"index": "Rating", "rating": "Count"})
            )
            st.bar_chart(rating_dist.set_index("Rating"))

            top_rated = rated.sort_values("rating", ascending=False).head(5)
            st.markdown("**Your top-rated movies:**")
            for _, m in top_rated.iterrows():
                stars = "⭐" * int(m["rating"])
                st.markdown(
                    f'<div style="font-size:0.88rem;padding:4px 0;color:#f0f0f0;">'
                    f'{stars} &nbsp; <b>{m["title"]}</b> '
                    f'<span style="color:#aaa;font-size:0.75rem;">'
                    f'({m.get("primary_genre","")}) — {m["rating"]}/5</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

st.divider()

# ── Search / filter bar ────────────────────────────────────────────────────────
st.markdown(
    '<div class="section-header">📋 Full Watch History</div>',
    unsafe_allow_html=True,
)

filter_c1, filter_c2, filter_c3 = st.columns([2, 2, 2])
with filter_c1:
    search_q = st.text_input(
        "🔍 Search title", placeholder="Filter by title …", key="watch_search"
    )
with filter_c2:
    unique_genres = ["All"] + sorted(wdf["primary_genre"].dropna().unique().tolist())
    filter_genre  = st.selectbox("Genre", unique_genres, key="watch_genre_filter")
with filter_c3:
    sort_order = st.selectbox(
        "Sort by",
        ["Recently Watched", "Title A→Z", "Highest Rated", "Lowest Rated"],
        key="watch_sort",
    )

# ── Apply filters ─────────────────────────────────────────────────────────────
display_wdf = wdf.copy()

if search_q.strip():
    display_wdf = display_wdf[
        display_wdf["title"].str.contains(search_q.strip(), case=False, na=False)
    ]

if filter_genre != "All":
    display_wdf = display_wdf[
        display_wdf["genre"].str.contains(filter_genre, case=False, na=False)
    ]

sort_map = {
    "Recently Watched": ("watched_at",  False),
    "Title A→Z":        ("title",        True),
    "Highest Rated":    ("rating",       False),
    "Lowest Rated":     ("rating",       True),
}
sort_col, asc = sort_map[sort_order]
display_wdf = display_wdf.sort_values(sort_col, ascending=asc).reset_index(drop=True)

st.caption(f"Showing {len(display_wdf)} of {len(wdf)} watched movies")

# ── Watched movie list ─────────────────────────────────────────────────────────
for _, movie in display_wdf.iterrows():
    mid        = str(movie["movie_id"])
    title      = movie.get("title", "Unknown")
    genre      = movie.get("genre", "")
    overview   = movie.get("overview", "")
    watched_at = movie.get("watched_at")
    current_rating = int(movie.get("rating", 0))
    primary_g  = movie.get("primary_genre", "")

    from config import GENRE_COLOURS
    gc = GENRE_COLOURS.get(primary_g, "#555")

    # Date string
    date_str = watched_at.strftime("%b %d, %Y") if pd.notna(watched_at) else "Unknown date"

    with st.container():
        row_c1, row_c2 = st.columns([5, 2])
        with row_c1:
            st.markdown(
                f"""
                <div style="background:#1a1a2e;border-radius:10px;padding:14px 18px;
                            border-left:4px solid {gc};margin-bottom:8px;">
                    <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                        <div style="font-size:1.05rem;font-weight:700;color:#fff;">{title}</div>
                        <span style="background:{gc}22;color:{gc};font-size:0.70rem;
                              padding:2px 9px;border-radius:999px;border:1px solid {gc}44;">
                            {primary_g}
                        </span>
                    </div>
                    <div style="font-size:0.75rem;color:#888;margin:4px 0 6px;">
                        📅 Watched {date_str}
                    </div>
                    <div style="font-size:0.80rem;color:#c0c0d8;
                                display:-webkit-box;-webkit-line-clamp:2;
                                -webkit-box-orient:vertical;overflow:hidden;">
                        {overview or "No overview available."}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with row_c2:
            st.markdown("<br>", unsafe_allow_html=True)
            # Star rating
            new_rating = st.select_slider(
                "Your rating",
                options=[0, 1, 2, 3, 4, 5],
                value=current_rating,
                format_func=lambda v: "—" if v == 0 else "⭐" * v,
                key=f"rating_{mid}",
                label_visibility="collapsed",
            )
            if new_rating != current_rating:
                update_rating(username, mid, new_rating)
                st.rerun()

            # Remove button
            if st.button(
                "🗑 Remove", key=f"remove_{mid}", use_container_width=True
            ):
                unmark_watched(username, mid)
                st.session_state.watched_ids.discard(mid)
                st.success(f'"{title}" removed from watched list.')
                st.rerun()

# ── Bulk actions ──────────────────────────────────────────────────────────────
st.divider()
danger_col, _ = st.columns([2, 6])
with danger_col:
    with st.expander("⚠️ Danger Zone", expanded=False):
        st.warning("Clearing your history will reset your personalised recommendations.")
        if st.button("🗑 Clear All Watch History", type="secondary", use_container_width=True):
            for m in watched_movies:
                unmark_watched(username, str(m["movie_id"]))
            st.session_state.watched_ids = set()
            st.success("Watch history cleared.")
            st.rerun()
