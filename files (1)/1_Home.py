# ==============================================================================
#  pages/1_Home.py  —  Home  |  Rank 1: Popularity-Based Recommendations
# ==============================================================================

import streamlit as st
from config import APP_TITLE, APP_ICON, MIN_WATCHED_FOR_RANK2
from auth import require_login, mark_watched, unmark_watched, get_watched_movies
from data_loader import load_movies, get_all_genres, filter_by_genre, get_movie_embeddings
from recommender import rank1_popular
from ui_utils import inject_global_css, render_sidebar, render_movie_grid, stat_card, unlock_progress_bar

st.set_page_config(page_title=f"Home — {APP_TITLE}", page_icon="🏠", layout="wide")
inject_global_css()
require_login()
render_sidebar()

username    = st.session_state.username
watched_ids = st.session_state.get("watched_ids", set())

# ── Load data ─────────────────────────────────────────────────────────────────
df = load_movies()
all_genres = get_all_genres(df)
watched_count = len(watched_ids)


# ── Handle watch / unwatch callbacks ─────────────────────────────────────────
def handle_watch(movie, action):
    if action == "watch":
        mark_watched(username, movie)
        st.session_state.watched_ids.add(str(movie["movie_id"]))
    else:
        unmark_watched(username, str(movie["movie_id"]))
    st.rerun()


# ── Page header ───────────────────────────────────────────────────────────────
display_name = st.session_state.get("display_name", "there")
st.markdown(
    f"""
    <div style="display:flex;align-items:center;justify-content:space-between;
                flex-wrap:wrap;gap:12px;margin-bottom:24px;">
        <div>
            <div style="font-size:1.8rem;font-weight:900;color:#fff;">
                👋 Welcome back, {display_name}!
            </div>
            <div style="font-size:0.88rem;color:#aaa;margin-top:4px;">
                🔥 Showing the most popular movies right now
                <span style="background:#e5091433;color:#e50914;padding:2px 8px;
                border-radius:4px;font-size:0.72rem;margin-left:8px;font-weight:700;">
                RANK 1</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Stats row ──────────────────────────────────────────────────────────────────
sc1, sc2, sc3, sc4 = st.columns(4)
with sc1:
    st.markdown(stat_card(f"{len(df):,}", "Movies in Library"), unsafe_allow_html=True)
with sc2:
    st.markdown(stat_card(watched_count, "You've Watched"), unsafe_allow_html=True)
with sc3:
    remaining = max(MIN_WATCHED_FOR_RANK2 - watched_count, 0)
    st.markdown(stat_card(remaining, "Until Personalised"), unsafe_allow_html=True)
with sc4:
    st.markdown(stat_card(len(all_genres) - 1, "Genres"), unsafe_allow_html=True)

# ── Unlock progress ───────────────────────────────────────────────────────────
if watched_count < MIN_WATCHED_FOR_RANK2:
    unlock_progress_bar(watched_count, MIN_WATCHED_FOR_RANK2)

st.divider()

# ── Genre filter ─────────────────────────────────────────────────────────────
st.markdown(
    '<div class="section-header">🎬 Browse by Genre</div>', unsafe_allow_html=True
)

# Build pill-style genre selector using columns
genre_cols_per_row = 6
genre_rows = [all_genres[i : i + genre_cols_per_row] for i in range(0, len(all_genres), genre_cols_per_row)]

selected_genre = st.session_state.get("selected_genre", "All")

for row in genre_rows:
    gcols = st.columns(len(row))
    for gcol, genre in zip(gcols, row):
        with gcol:
            is_active = selected_genre == genre
            btn_style = (
                "background:#e50914;color:white;border:none;"
                if is_active
                else "background:#1a1a2e;color:#ccc;border:1px solid #2a2a4a;"
            )
            if st.button(
                genre,
                key=f"genre_btn_{genre}",
                use_container_width=True,
            ):
                st.session_state.selected_genre = genre
                st.rerun()

selected_genre = st.session_state.get("selected_genre", "All")

st.markdown("<br>", unsafe_allow_html=True)

# ── Sort options ─────────────────────────────────────────────────────────────
sort_col, filter_col, _ = st.columns([2, 2, 4])
with sort_col:
    sort_by = st.selectbox(
        "Sort by",
        ["Most Watched", "Highest Rated", "Newest First", "Oldest First"],
        key="home_sort",
    )
with filter_col:
    min_rating = st.slider("Min Rating", 0.0, 10.0, 0.0, 0.5, key="home_min_rating")

# ── Filter & sort ─────────────────────────────────────────────────────────────
genre_df = filter_by_genre(df, selected_genre)
if min_rating > 0:
    genre_df = genre_df[genre_df["rating"] >= min_rating]

sort_map = {
    "Most Watched":   ("watch_count",   False),
    "Highest Rated":  ("rating",        False),
    "Newest First":   ("release_year",  False),
    "Oldest First":   ("release_year",  True),
}
sort_col_name, asc = sort_map[sort_by]
genre_df = genre_df.sort_values(sort_col_name, ascending=asc).head(24)

# ── Section header ────────────────────────────────────────────────────────────
genre_label = selected_genre if selected_genre != "All" else "All Genres"
st.markdown(
    f'<div class="section-header">'
    f'<span class="rank-badge">RANK 1</span>'
    f'🔥 {sort_by} — {genre_label}'
    f'</div>',
    unsafe_allow_html=True,
)
st.caption(f"Showing {len(genre_df)} movies  ·  {watched_count} already watched (hidden by default)")

# ── Toggle: show/hide watched ─────────────────────────────────────────────────
show_watched = st.toggle("Show already-watched movies", value=False, key="show_watched_toggle")
if not show_watched:
    display_df = genre_df[~genre_df["movie_id"].isin(watched_ids)]
else:
    display_df = genre_df

if display_df.empty:
    st.success("🎉 You've watched everything in this genre! Switch genre or toggle to see watched movies.")
else:
    render_movie_grid(
        display_df.head(24),
        cols=4,
        watched_ids=watched_ids,
        on_watch=handle_watch,
        key_prefix="home",
    )

# ── Quick-nav to recommendations ──────────────────────────────────────────────
st.divider()
if watched_count >= MIN_WATCHED_FOR_RANK2:
    st.success(
        f"🎯 You've watched {watched_count} movies — **Personalised Recommendations are ready!**"
    )
    if st.button("Go to My Recommendations →", use_container_width=False):
        st.switch_page("pages/2_Recommendations.py")
else:
    st.info(
        f"💡 Mark {MIN_WATCHED_FOR_RANK2 - watched_count} more movies as watched "
        "to unlock personalised Rank 2 + Rank 3 recommendations."
    )
