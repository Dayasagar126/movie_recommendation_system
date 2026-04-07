# ==============================================================================
#  pages/2_Recommendations.py  —  Rank 2 (Personalised) + Rank 3 (Explore)
# ==============================================================================

import numpy as np
import streamlit as st
from config import APP_TITLE, MIN_WATCHED_FOR_RANK2, LAMBDA, PERCENTILE_THRESHOLD
from auth import require_login, mark_watched, unmark_watched, get_watched_movies
from data_loader import load_movies, get_movie_embeddings
from recommender import (
    build_user_vector,
    rank2_personalised,
    rank3_explore,
    rank1_popular,
)
from ui_utils import (
    inject_global_css,
    render_sidebar,
    render_movie_grid,
    stat_card,
    unlock_progress_bar,
)

st.set_page_config(
    page_title=f"Recommendations — {APP_TITLE}", page_icon="🎯", layout="wide"
)
inject_global_css()
require_login()
render_sidebar()

username    = st.session_state.username
watched_ids = st.session_state.get("watched_ids", set())


# ── Callbacks ────────────────────────────────────────────────────────────────
def handle_watch(movie, action):
    if action == "watch":
        mark_watched(username, movie)
        st.session_state.watched_ids.add(str(movie["movie_id"]))
    else:
        unmark_watched(username, str(movie["movie_id"]))
    st.rerun()


# ── Load data ─────────────────────────────────────────────────────────────────
df            = load_movies()
text_blobs    = tuple(df["text_blob"].tolist())
movie_embs    = get_movie_embeddings(text_blobs)
watched_movies = get_watched_movies(username)
watched_count  = len(watched_ids)

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="margin-bottom:24px;">
        <div style="font-size:1.8rem;font-weight:900;color:#fff;">🎯 My Recommendations</div>
        <div style="font-size:0.88rem;color:#aaa;margin-top:4px;">
            Personalised picks using the Two-Tower deep learning model + community discovery
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Not enough watches: show unlock progress ─────────────────────────────────
if watched_count < MIN_WATCHED_FOR_RANK2:
    st.markdown(
        """
        <div style="background:#1a1a2e;border:1px solid #e5091455;border-radius:14px;
                    padding:32px;text-align:center;margin:30px 0;">
            <div style="font-size:3rem;">🔒</div>
            <div style="font-size:1.3rem;font-weight:800;color:#fff;margin:12px 0 8px;">
                Personalised Recommendations Locked
            </div>
            <div style="color:#aaa;font-size:0.9rem;max-width:480px;margin:auto;">
                Watch at least <b style="color:#e50914;">{required}</b> movies to activate
                the Two-Tower model and community-based discovery.
                Your taste profile is built from your watch history!
            </div>
        </div>
        """.format(required=MIN_WATCHED_FOR_RANK2),
        unsafe_allow_html=True,
    )
    unlock_progress_bar(watched_count, MIN_WATCHED_FOR_RANK2)

    st.markdown(
        '<div class="section-header">🔥 Meanwhile — Popular Picks for You</div>',
        unsafe_allow_html=True,
    )
    fallback = rank1_popular(df, watched_ids=watched_ids, top_n=12)
    render_movie_grid(
        fallback, cols=4,
        watched_ids=watched_ids,
        on_watch=handle_watch,
        key_prefix="rec_fallback",
    )
    st.stop()

# ── Build user vector ─────────────────────────────────────────────────────────
with st.spinner("🧠 Building your taste profile …"):
    user_vec = build_user_vector(watched_movies)

# ── Config sidebar expander ───────────────────────────────────────────────────
with st.sidebar:
    with st.expander("⚙️ Recommendation Settings", expanded=False):
        custom_lambda = st.slider(
            "Popularity Penalty (λ)", 0.0, 1.0, LAMBDA, 0.05,
            help="Higher = more diverse, less popular  |  Default: 0.2"
        )
        custom_percentile = st.slider(
            "Exploration Threshold (percentile)", 10, 90, int(PERCENTILE_THRESHOLD), 5,
            help="Movies below this similarity percentile are used for Rank 3 exploration"
        )
        genre_filter = st.selectbox(
            "Filter by Genre",
            ["All"] + sorted(df["primary_genre"].dropna().unique().tolist()),
            key="rec_genre_filter",
        )

# ── Stats row ─────────────────────────────────────────────────────────────────
sc1, sc2, sc3 = st.columns(3)
with sc1:
    st.markdown(stat_card(watched_count, "Movies Watched"), unsafe_allow_html=True)
with sc2:
    top_genre = max(
        {m.get("genre", "").split(",")[0].strip() for m in watched_movies if m.get("genre")},
        key=lambda g: sum(1 for m in watched_movies if g in m.get("genre", "")),
        default="—",
    )
    st.markdown(stat_card(top_genre, "Favourite Genre"), unsafe_allow_html=True)
with sc3:
    st.markdown(stat_card("Active", "AI Model Status"), unsafe_allow_html=True)

st.divider()

# ── Rank 2: Personalised Recommendations ─────────────────────────────────────
st.markdown(
    '<div class="section-header">'
    '<span class="rank-badge">RANK 2</span>'
    '🎯 Personalised For You'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <div style="background:#1a1a2e;border-radius:10px;padding:14px 18px;
                border-left:4px solid #e50914;margin-bottom:20px;font-size:0.82rem;color:#ccc;">
        <b style="color:#fff;">How it works:</b>  Your watched movies are encoded into a dense
        user vector via BERT → the Two-Tower model computes similarity with each candidate movie
        → a popularity penalty <b style="color:#e50914;">(λ={custom_lambda})</b> is subtracted
        to reduce bias toward already-hyped films.
        <br><br>
        <code style="color:#aaa;">S_final = CosineSim(U, M) − {custom_lambda} · log(1 + Popularity)</code>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner("🔮 Computing personalised recommendations …"):
    pool_df = df.copy()
    if genre_filter != "All":
        genre_mask = df["genre"].str.contains(genre_filter, case=False, na=False)
        pool_embs  = movie_embs.copy()
        # Keep full index alignment; rank2 will filter internally
    rank2_results = rank2_personalised(
        df, user_vec, movie_embs,
        watched_ids=watched_ids,
        top_n=10,
        lmbda=custom_lambda,
    )
    if genre_filter != "All":
        rank2_results = rank2_results[
            rank2_results["genre"].str.contains(genre_filter, case=False, na=False)
        ]

if rank2_results.empty:
    st.info("No new personalised recommendations — try adjusting the genre filter or watch more movies!")
else:
    render_movie_grid(
        rank2_results, cols=4,
        show_score=True, show_reason=True,
        watched_ids=watched_ids,
        on_watch=handle_watch,
        key_prefix="rank2",
    )

st.divider()

# ── Rank 3: Exploration / Community Discovery ─────────────────────────────────
st.markdown(
    '<div class="section-header">'
    '<span class="rank-badge">RANK 3</span>'
    '🌐 Discover Something New'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <div style="background:#1a1a2e;border-radius:10px;padding:14px 18px;
                border-left:4px solid #3498db;margin-bottom:20px;font-size:0.82rem;color:#ccc;">
        <b style="color:#fff;">How it works:</b>  Movies are clustered by content similarity using
        K-Means.  We find your community cluster, then select movies whose similarity to you
        falls <b style="color:#3498db;">below the {custom_percentile}th percentile</b>
        (novelty zone — Rank 2 already covered the obvious matches).
        Cluster popularity scoring with popularity penalty surfaces hidden gems.
        <br><br>
        <code style="color:#aaa;">
        Score(m) = cluster_watch_fraction(m) / (1 + log(1 + Popularity_m))
        </code>
    </div>
    """,
    unsafe_allow_html=True,
)

rank2_ids = set(rank2_results["movie_id"].tolist()) if not rank2_results.empty else set()

with st.spinner("🔬 Exploring the community cluster …"):
    rank3_results = rank3_explore(
        df, user_vec, movie_embs,
        watched_ids=watched_ids,
        rank2_ids=rank2_ids,
        top_n=6,
        percentile=custom_percentile,
    )
    if genre_filter != "All":
        rank3_results = rank3_results[
            rank3_results["genre"].str.contains(genre_filter, case=False, na=False)
        ] if not rank3_results.empty else rank3_results

if rank3_results.empty:
    st.info("No exploration recommendations found.  Try a lower percentile threshold.")
else:
    render_movie_grid(
        rank3_results, cols=3,
        show_reason=True,
        watched_ids=watched_ids,
        on_watch=handle_watch,
        key_prefix="rank3",
    )

# ── Pipeline summary ─────────────────────────────────────────────────────────
st.divider()
with st.expander("📊 Full Recommendation Pipeline Summary", expanded=False):
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("#### 🔥 Rank 1 — Popularity")
        st.markdown(
            "- Serves **new / less-active** users\n"
            "- Ranks movies by raw watch count\n"
            "- Genre-filtered results\n"
            "- Solves the **cold-start problem**"
        )
    with col_b:
        st.markdown("#### 🎯 Rank 2 — Two-Tower")
        st.markdown(
            f"- Activates after **{MIN_WATCHED_FOR_RANK2}+ watched** movies\n"
            "- BERT encodes user + movies → dense vectors\n"
            "- Cosine similarity via Two-Tower architecture\n"
            f"- Popularity penalty λ = **{custom_lambda}** applied"
        )
    with col_c:
        st.markdown("#### 🌐 Rank 3 — Community")
        st.markdown(
            f"- K-Means clusters movies by content\n"
            f"- Selects movies **below {custom_percentile}th percentile** similarity\n"
            "- Cluster-level popularity scoring\n"
            "- Introduces **novelty & diversity**"
        )
