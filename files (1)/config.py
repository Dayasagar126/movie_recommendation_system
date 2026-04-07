# ==============================================================================
#  config.py  —  THE ONLY FILE YOU NEED TO EDIT BEFORE RUNNING
# ==============================================================================

# ── 1. DATA PATH ──────────────────────────────────────────────────────────────
# Path to your movie dataset CSV.
# Required columns : movie_id, title, genre, overview, watch_count
# Optional columns : release_year, cast, director, rating, poster_url, language
DATA_PATH = "/path/to/your/movies.csv"          # <── SET THIS

# ── 2. TWO-TOWER MODEL PATH ───────────────────────────────────────────────────
# Path to your trained Two-Tower model file.
# Supported formats : .pt / .pth  (PyTorch)
#                     .h5         (Keras / TensorFlow)
#                     .pkl        (scikit-learn / pickle)
# The model must be callable:  model(user_vec, movie_vec) -> similarity_score
# OR expose  model.predict([[user_vec, movie_vec]])  (sklearn-style)
TWO_TOWER_MODEL_PATH = "/path/to/your/two_tower_model.pt"  # <── SET THIS

# ── 3. USER PROFILES STORAGE ─────────────────────────────────────────────────
# JSON file where user accounts & watch history are saved (auto-created).
USER_PROFILES_PATH = "./user_profiles.json"

# ── 4. RECOMMENDATION HYPER-PARAMETERS ───────────────────────────────────────
LAMBDA              = 0.2   # Popularity penalty strength (empirically chosen)
PERCENTILE_THRESHOLD = 50   # Similarity percentile for Rank-3 exploration
RANK1_TOP_N         = 12    # Movies shown per genre  (Rank 1)
RANK2_TOP_N         = 10    # Personalised recs shown (Rank 2)
RANK3_TOP_N         = 6     # Exploration recs shown  (Rank 3)
MIN_WATCHED_FOR_RANK2 = 5   # Minimum watched movies to unlock Rank 2 & 3
N_CLUSTERS          = 10    # K-Means clusters for community-based recs

# ── 5. BERT / SENTENCE-TRANSFORMER MODEL ─────────────────────────────────────
# Used to encode movie metadata (title + genre + overview) into dense vectors.
# "all-MiniLM-L6-v2" is fast and accurate; swap for a larger model if needed.
BERT_MODEL_NAME = "all-MiniLM-L6-v2"

# ── 6. APP SETTINGS ───────────────────────────────────────────────────────────
APP_TITLE   = "🎬 CineMatch — AI Movie Recommender"
APP_ICON    = "🎬"
ACCENT      = "#E50914"      # Netflix-red accent colour used in the UI
CARD_BG     = "#1a1a2e"      # Movie-card background
PAGE_BG     = "#0f0f1a"      # App background

# ── 7. GENRE COLOUR MAP (optional, purely cosmetic) ───────────────────────────
GENRE_COLOURS = {
    "Action":      "#e74c3c",
    "Comedy":      "#f39c12",
    "Drama":       "#3498db",
    "Horror":      "#8e44ad",
    "Romance":     "#e91e63",
    "Sci-Fi":      "#00bcd4",
    "Thriller":    "#2ecc71",
    "Animation":   "#ff9800",
    "Documentary": "#607d8b",
    "Fantasy":     "#9c27b0",
    "Other":       "#95a5a6",
}
