# ==============================================================================
#  pages/3_Prompt_Search.py  —  Natural Language Movie Search (BERT-Powered)
# ==============================================================================

import streamlit as st
from config import APP_TITLE, LAMBDA
from auth import require_login, mark_watched, unmark_watched
from data_loader import load_movies, get_movie_embeddings, get_all_genres
from recommender import prompt_search
from ui_utils import inject_global_css, render_sidebar, render_movie_grid

st.set_page_config(
    page_title=f"Ask for a Movie — {APP_TITLE}", page_icon="💬", layout="wide"
)
inject_global_css()
require_login()
render_sidebar()

username    = st.session_state.username
watched_ids = st.session_state.get("watched_ids", set())


def handle_watch(movie, action):
    if action == "watch":
        mark_watched(username, movie)
        st.session_state.watched_ids.add(str(movie["movie_id"]))
    else:
        unmark_watched(username, str(movie["movie_id"]))
    st.rerun()


# ── Load data ─────────────────────────────────────────────────────────────────
df         = load_movies()
text_blobs = tuple(df["text_blob"].tolist())
movie_embs = get_movie_embeddings(text_blobs)
all_genres = get_all_genres(df)

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="margin-bottom:28px;">
        <div style="font-size:1.8rem;font-weight:900;color:#fff;">💬 Ask for a Movie</div>
        <div style="font-size:0.88rem;color:#aaa;margin-top:4px;">
            Describe what you want to watch in plain English — our AI finds the best matches
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Example prompts ────────────────────────────────────────────────────────────
st.markdown(
    '<div style="font-size:0.82rem;color:#888;margin-bottom:8px;">💡 Try one of these:</div>',
    unsafe_allow_html=True,
)

example_prompts = [
    "A mind-bending sci-fi thriller with unexpected plot twists",
    "Heartwarming animated movie for the whole family",
    "Dark psychological horror that keeps you on edge",
    "A romantic drama set in Paris or Europe",
    "Superhero action with great humour and teamwork",
    "Historical war drama based on true events",
    "Dark comedy with sharp social commentary",
    "A mystery where you don't see the ending coming",
]

# Render example prompt pills in rows of 4
rows = [example_prompts[i : i + 4] for i in range(0, len(example_prompts), 4)]
for row in rows:
    cols = st.columns(len(row))
    for col, ep in zip(cols, row):
        with col:
            if st.button(
                f'"{ep[:40]}…"' if len(ep) > 40 else f'"{ep}"',
                key=f"example_{ep[:20]}",
                use_container_width=True,
            ):
                st.session_state["prompt_text"] = ep
                st.rerun()

st.markdown("<br>", unsafe_allow_html=True)

# ── Search form ────────────────────────────────────────────────────────────────
st.markdown(
    '<div style="background:#1a1a2e;border-radius:14px;padding:24px;border:1px solid #2a2a4a;">',
    unsafe_allow_html=True,
)

prompt_text = st.text_area(
    "🔍 Describe the movie you want to watch",
    value=st.session_state.get("prompt_text", ""),
    height=90,
    placeholder=(
        "Examples:\n"
        "  • A gripping thriller about corporate espionage and betrayal\n"
        "  • Funny road-trip comedy for a Friday night\n"
        "  • Emotional story about family, loss and second chances"
    ),
    key="prompt_input",
)

# Sync textarea back to session state
st.session_state["prompt_text"] = prompt_text

cfg_col1, cfg_col2, cfg_col3, search_col = st.columns([2, 2, 2, 1])
with cfg_col1:
    genre_filter = st.selectbox(
        "Genre Filter", all_genres, key="prompt_genre"
    )
with cfg_col2:
    top_n = st.selectbox(
        "Number of Results", [6, 10, 15, 20], index=1, key="prompt_top_n"
    )
with cfg_col3:
    diversity = st.slider(
        "Diversity (λ)", 0.0, 0.8, LAMBDA, 0.05,
        key="prompt_lambda",
        help="Higher = more diverse, less mainstream results",
    )
with search_col:
    st.markdown("<br>", unsafe_allow_html=True)
    search_clicked = st.button(
        "Search →", use_container_width=True, key="btn_search"
    )

st.markdown("</div>", unsafe_allow_html=True)

# ── Run search ────────────────────────────────────────────────────────────────
if search_clicked or st.session_state.get("prompt_text", "").strip():
    q = st.session_state.get("prompt_text", "").strip()
    if q:
        with st.spinner("🧠 Encoding your prompt and searching the library …"):
            results = prompt_search(
                df, movie_embs,
                prompt=q,
                genre_filter=genre_filter,
                top_n=top_n,
                lmbda=diversity,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-header">🔎 Results for: <em style="color:#e50914;">"{q[:70]}{"…" if len(q)>70 else ""}"</em></div>',
            unsafe_allow_html=True,
        )

        if results.empty:
            st.warning(
                "No movies matched your description. "
                "Try different keywords or remove the genre filter."
            )
        else:
            st.caption(
                f"Found {len(results)} matching movies "
                f"({'with' if genre_filter!='All' else 'across all'} "
                f"{genre_filter if genre_filter!='All' else 'genres'})"
            )

            # Match quality breakdown
            if "sim_score" in results.columns:
                avg_score = results["sim_score"].mean()
                max_score = results["sim_score"].max()
                mc1, mc2, mc3 = st.columns(3)
                with mc1:
                    from ui_utils import stat_card
                    st.markdown(
                        stat_card(f"{max_score:.2f}", "Best Match Score"),
                        unsafe_allow_html=True,
                    )
                with mc2:
                    st.markdown(
                        stat_card(f"{avg_score:.2f}", "Avg Match Score"),
                        unsafe_allow_html=True,
                    )
                with mc3:
                    st.markdown(
                        stat_card(len(results), "Movies Found"),
                        unsafe_allow_html=True,
                    )
                st.markdown("<br>", unsafe_allow_html=True)

            render_movie_grid(
                results, cols=4,
                show_score=True, show_reason=True,
                watched_ids=watched_ids,
                on_watch=handle_watch,
                key_prefix="prompt_result",
            )

            # Show similarity distribution chart
            with st.expander("📈 Similarity Score Distribution", expanded=False):
                import pandas as pd
                score_data = results[["title", "sim_score"]].sort_values("sim_score", ascending=True)
                st.bar_chart(score_data.set_index("title")["sim_score"])

# ── How it works ──────────────────────────────────────────────────────────────
with st.expander("🔬 How Prompt Search Works", expanded=False):
    st.markdown(
        """
        1. **Your text prompt** is encoded into a 384-dimensional dense vector using
           the BERT sentence-transformer model (`all-MiniLM-L6-v2`).

        2. **Every movie** in the library also has a pre-computed vector built from
           its title, genre, and overview.

        3. **Cosine similarity** is computed between your prompt vector and each
           movie vector — capturing semantic meaning, not just keyword overlap.

        4. A **popularity penalty** `(λ · log(1 + watch_count))` is subtracted from
           each score so highly popular movies don't drown out hidden gems.

        5. The **top-N movies** by adjusted score are returned, ranked by relevance.

        > **Tip:** The more descriptive your prompt, the better the results.
        > Mention mood, setting, themes, and the kind of story you want.
        """
    )
